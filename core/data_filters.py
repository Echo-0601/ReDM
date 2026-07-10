"""文件用途：提供数据集筛选、路径解析与样本过滤逻辑。

主线定位：当前实验的数据过滤与样本组织模块，供训练与评估流程复用。
"""

import os
import re
from typing import Dict, List, Optional, Tuple

import torch
from tqdm import tqdm


def get_label_value(fname: str, labels_map: Dict[str, int]) -> int:
    """Return label in {0,1} or -1 if missing."""
    c_fname = fname.replace('.pt', '.c')
    return int(labels_map.get(c_fname, labels_map.get(fname, -1)))


def get_graph_label_value(graph_obj, fname: str = "", labels_map: Optional[Dict[str, int]] = None) -> int:
    """Return a binary graph label from JSON labels or graph attributes.

    CodeXGLUE keeps labels in ``labels.json`` while BigVul/baseline_sub graph
    files often carry ``y`` or ``label`` directly.  This helper provides one
    shared path for detector training, diffusion-pair collection and eval-time
    filtering so dataset-specific label storage does not leak into callers.
    """
    if labels_map:
        mapped = get_label_value(fname, labels_map)
        if mapped in {0, 1}:
            return mapped

    raw_label = getattr(graph_obj, "y", getattr(graph_obj, "label", None))
    if raw_label is None:
        return -1
    try:
        if torch.is_tensor(raw_label):
            return int(raw_label.reshape(-1)[0].item())
        if isinstance(raw_label, (list, tuple)):
            return int(raw_label[0])
        return int(raw_label)
    except Exception:
        return -1


def resolve_vpp_graph_path(
    codexglue_fname: str,
    codex_to_vpp_map: Dict[str, str],
    vpp_dir: str,
) -> Optional[str]:
    """Resolve a graph name to an existing VPP pair path.

    Historical CodeXGLUE experiments used an explicit filename map, while the
    BigVul baseline subset stores samples as numeric ``<id>.pt`` files and VPP
    pairs as ``vpp_pair_<id>.pt``.  Keep the old map-based behavior, but add a
    numeric fallback so all evaluation paths can enforce the same VPP-aligned
    sample pool.
    """
    direct = os.path.join(vpp_dir, codexglue_fname)
    if os.path.exists(direct):
        return direct

    base_name = os.path.basename(str(codexglue_fname))
    stem = os.path.splitext(base_name)[0]

    numeric_match = re.search(r"(\d+)$", stem)
    if numeric_match:
        numeric_fallback = os.path.join(vpp_dir, f"vpp_pair_{numeric_match.group(1)}.pt")
        if os.path.exists(numeric_fallback):
            return numeric_fallback

    mapped = codex_to_vpp_map.get(codexglue_fname)
    if not mapped:
        return None

    mapped_base = os.path.basename(str(mapped))
    mapped_with_ext = mapped_base if mapped_base.endswith('.pt') else mapped_base + '.pt'

    candidate = os.path.join(vpp_dir, mapped_with_ext)
    if os.path.exists(candidate):
        return candidate

    match = re.search(r"(\d+)$", mapped_base)
    if match:
        fallback = os.path.join(vpp_dir, f"vpp_pair_{match.group(1)}.pt")
        if os.path.exists(fallback):
            return fallback

    return None


def collect_train_positive_pairs(
    indices: List[int],
    all_train_files: List[str],
    labels_map: Dict[str, int],
    codex_to_vpp_map: Dict[str, str],
    vpp_dir: str,
    min_nodes: int = 3,
    max_nodes: int = 0,
    progress_desc: Optional[str] = None,
    allow_unaligned: bool = False,
) -> List[Tuple[object, object]]:
    """Build (vul, fix) training pairs from positive-label samples only."""
    pairs: List[Tuple[object, object]] = []
    iterator = tqdm(indices, desc=progress_desc, leave=False) if progress_desc else indices
    max_nodes_eff = max(0, int(max_nodes)) if max_nodes else 0

    for idx in iterator:
        file_path = all_train_files[idx]
        fname = os.path.basename(file_path)
        graph_obj = None
        label_val = get_label_value(fname, labels_map) if labels_map else -1
        if label_val not in {0, 1}:
            try:
                graph_obj = torch.load(file_path, map_location='cpu', weights_only=False)
                label_val = get_graph_label_value(graph_obj, fname, labels_map)
            except Exception:
                label_val = -1
        if label_val != 1:
            continue

        vpp_fpath = resolve_vpp_graph_path(fname, codex_to_vpp_map, vpp_dir)
        if not vpp_fpath or not os.path.exists(vpp_fpath):
            if not allow_unaligned:
                continue
            if graph_obj is None:
                try:
                    graph_obj = torch.load(file_path, map_location='cpu', weights_only=False)
                except Exception:
                    continue
            if not hasattr(graph_obj, 'num_nodes') or graph_obj.num_nodes < min_nodes:
                continue
            if max_nodes_eff > 0 and graph_obj.num_nodes > max_nodes_eff:
                continue
            pairs.append((graph_obj, graph_obj))
            continue

        try:
            pair = torch.load(vpp_fpath, map_location='cpu', weights_only=False)
        except Exception:
            continue
        if not (isinstance(pair, dict) and 'vul' in pair and 'fix' in pair):
            continue

        g_vuln = pair['vul']
        g_fix = pair['fix']
        if not hasattr(g_vuln, 'num_nodes') or g_vuln.num_nodes < min_nodes:
            continue
        if not hasattr(g_fix, 'num_nodes') or g_fix.num_nodes < min_nodes:
            continue
        if max_nodes_eff > 0 and (g_vuln.num_nodes > max_nodes_eff or g_fix.num_nodes > max_nodes_eff):
            continue

        pairs.append((g_vuln, g_fix))

    return pairs


import os
import torch

def collect_eval_valid_samples(fold_test_files, labels_map, codex_to_vpp_map, vpp_dir, min_nodes=3, allow_unaligned=True):
    """
    收集评估用的有效图样本。
    :param allow_unaligned: 如果为 True，则开启“不过滤”模式。找不到 fix 图的样本会用 vuln 图兜底。
    """
    valid_samples = []
    
    for file_path in fold_test_files:
        fname = os.path.basename(file_path)
        try:
            g_vuln = torch.load(file_path, map_location='cpu', weights_only=False)
        except Exception:
            continue

        # 只保留 Label=1 (真实漏洞) 的样本用于攻击；支持 labels.json 或图内置 y/label。
        label_val = get_graph_label_value(g_vuln, fname, labels_map)
        if label_val != 1:
            continue
            
        if not hasattr(g_vuln, 'num_nodes') or g_vuln.num_nodes < min_nodes:
            continue

        # 👑 优化点：直接复用上方极其完善的路径解析逻辑
        vpp_fpath = resolve_vpp_graph_path(fname, codex_to_vpp_map, vpp_dir)

        # ====== 核心分流逻辑 ======
        if vpp_fpath and os.path.exists(vpp_fpath):
            try:
                # 注意：eval 时我们也需要读取 pair 里的 'fix' 图，跟 train 逻辑对齐
                # 如果你的 vpp_fpath 指向的是 pair 图，需要取出 pair['fix']
                pair_data = torch.load(vpp_fpath, map_location='cpu', weights_only=False)
                if isinstance(pair_data, dict) and 'fix' in pair_data:
                    g_fix = pair_data['fix']
                else:
                    g_fix = pair_data # 兼容直接存为图的情况
                
                if hasattr(g_fix, 'num_nodes') and g_fix.num_nodes >= min_nodes:
                    valid_samples.append((label_val, g_vuln, g_fix, fname))
                else:
                    raise ValueError("Fix graph nodes too small")
            except Exception:
                # 修复图加载失败，按找不到真实修复图处理
                if allow_unaligned:
                    valid_samples.append((label_val, g_vuln, g_vuln, fname))
        else:
            # 找不到真实的修复图
            if allow_unaligned:
                # 【不过滤模式】直接使用 g_vuln 作为 Dummy g_fix
                valid_samples.append((label_val, g_vuln, g_vuln, fname))
            else:
                # 【过滤模式】严格丢弃
                continue

    return valid_samples