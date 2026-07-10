"""文件用途：提供训练与评估中的通用工具函数。

主线定位：当前实验的基础工具模块，支撑统计指标与路径辅助。
"""

import os
from typing import Tuple


def resolve_project_root(current_file: str) -> str:
    """Return project root by going one level up from scripts folder."""
    return os.path.abspath(os.path.join(os.path.dirname(current_file), ".."))


def calc_f1(tp: int, fp: int, fn: int) -> float:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0


def calc_recall(tp: int, fn: int) -> float:
    return tp / (tp + fn) if (tp + fn) > 0 else 0.0


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def mean_std(values) -> Tuple[float, float]:
    if not values:
        return 0.0, 0.0
    m = sum(values) / len(values)
    var = sum((x - m) ** 2 for x in values) / len(values)
    return m, var ** 0.5
