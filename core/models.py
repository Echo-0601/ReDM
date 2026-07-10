"""文件用途：定义漏洞检测器与攻击模型的核心网络结构。

主线定位：当前实验的模型定义模块，包含目标检测器与条件图扩散攻击组件。
"""

import math
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch_geometric.nn import global_max_pool, global_mean_pool
from torch_geometric.nn import RGCNConv, GlobalAttention,GATConv,GCNConv, GINConv
import warnings
warnings.filterwarnings("ignore", message=".*The usage of `scatter(reduce='max')` can be accelerated.*")
# =================================================================
# 1. Baseline 目标检测器 (RGCN) - 保持不变
# =================================================================
class RGCNDetector(nn.Module):
    def __init__(self, in_channels=768, hidden_channels=128, num_relations=2, num_classes=2):
        super(RGCNDetector, self).__init__()
        self.feature_proj = nn.Linear(in_channels, hidden_channels)
        self.bn0 = nn.BatchNorm1d(hidden_channels)
        self.dropout = nn.Dropout(0.3)

        self.conv1 = RGCNConv(hidden_channels, hidden_channels, num_relations)
        self.bn1 = nn.BatchNorm1d(hidden_channels)
        self.conv2 = RGCNConv(hidden_channels, hidden_channels, num_relations)
        self.bn2 = nn.BatchNorm1d(hidden_channels)
        self.conv3 = RGCNConv(hidden_channels, hidden_channels, num_relations)
        self.bn3 = nn.BatchNorm1d(hidden_channels)

        self.att_gate = nn.Sequential(
            nn.Linear(hidden_channels, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )
        self.pool = GlobalAttention(gate_nn=self.att_gate)

        self.lin1 = nn.Linear(hidden_channels, 64)
        self.lin2 = nn.Linear(64, num_classes)

    def forward(self, x, edge_index, edge_type, batch=None):
        if batch is None: batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        if edge_type is None:
            # baseline_dataset_sub / BigVul graphs may not carry relation IDs.
            # RGCNConv requires edge_type, so fall back to relation 0 for all edges
            # to keep the same structural graph usable across all target models.
            edge_type = torch.zeros(edge_index.size(1), dtype=torch.long, device=edge_index.device)
        else:
            edge_type = edge_type.to(device=edge_index.device, dtype=torch.long).view(-1)
            if edge_type.numel() != edge_index.size(1):
                if edge_type.numel() < edge_index.size(1):
                    pad = torch.zeros(edge_index.size(1) - edge_type.numel(), dtype=torch.long, device=edge_index.device)
                    edge_type = torch.cat([edge_type, pad], dim=0)
                else:
                    edge_type = edge_type[: edge_index.size(1)]
            edge_type = torch.clamp(edge_type, 0, self.conv1.num_relations - 1).contiguous()
        x = self.feature_proj(x)
        x = self.bn0(x)
        x = F.relu(x)
        x = self.dropout(x)
        x1 = self.conv1(x, edge_index, edge_type)
        x1 = self.bn1(x1)
        x1 = F.relu(x1)
        x1 = self.dropout(x1)
        x2 = self.conv2(x1, edge_index, edge_type)
        x2 = self.bn2(x2)
        x2 = F.relu(x2)
        x3 = self.conv3(x2, edge_index, edge_type)
        x3 = self.bn3(x3)
        x = self.pool(x3, batch)
        x = F.relu(self.lin1(x))
        logits = self.lin2(x)
        return logits


class RelationalGGNNLayer(nn.Module):
    """Relation-aware GGNN message passing layer.

    Uses relation embeddings to condition messages and GRUCell to perform
    recurrent state updates on node features.
    """

    def __init__(self, hidden_channels=128, num_relations=2):
        super().__init__()
        self.rel_emb = nn.Embedding(num_relations, hidden_channels)
        self.msg_linear = nn.Linear(hidden_channels * 2, hidden_channels)
        self.update_gru = nn.GRUCell(hidden_channels, hidden_channels)

    def forward(self, x, edge_index, edge_type):
        if edge_index.numel() == 0:
            return x

        src, dst = edge_index[0], edge_index[1]
        if edge_type is None:
            rel_idx = torch.zeros(src.size(0), dtype=torch.long, device=x.device)
        else:
            rel_idx = edge_type.long()

        rel_feat = self.rel_emb(rel_idx)
        msg_input = torch.cat([x[src], rel_feat], dim=-1)
        messages = self.msg_linear(msg_input)

        aggregated = torch.zeros_like(x)
        aggregated.index_add_(0, dst, messages)
        return self.update_gru(aggregated, x)

class GAT_TARGET(nn.Module):
    def __init__(self, in_channels=768, hidden_channels=128, num_relations=2, num_classes=2, num_layers=3, heads=4):
        super().__init__()
        # 1. 节点特征映射
        self.feature_proj = nn.Linear(in_channels, hidden_channels)
        self.bn0 = nn.BatchNorm1d(hidden_channels)
        self.dropout = nn.Dropout(0.3)

        # 2. 边类型嵌入（关键修复：将离散 ID 映射为连续向量）
        self.edge_emb = nn.Embedding(num_relations, hidden_channels)

        # 3. GAT 卷积层
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        for _ in range(num_layers):
            # edge_dim 必须等于边嵌入的维度
            self.convs.append(GATConv(hidden_channels, hidden_channels, heads=heads, edge_dim=hidden_channels, concat=False))
            self.bns.append(nn.BatchNorm1d(hidden_channels))

        # 4. 注意力全局池化 (与 RGCN/GGNN 完全对齐)
        self.att_gate = nn.Sequential(
            nn.Linear(hidden_channels, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )
        self.pool = GlobalAttention(gate_nn=self.att_gate)

        # 5. 分类头
        self.lin1 = nn.Linear(hidden_channels, 64)
        self.lin2 = nn.Linear(64, num_classes)

    def forward(self, x, edge_index, edge_type, batch=None):
        if batch is None: batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)

        x = self.feature_proj(x)
        x = self.bn0(x)
        x = F.relu(x)
        x = self.dropout(x)

        if edge_type is None:
            edge_type = torch.zeros(edge_index.size(1), dtype=torch.long, device=edge_index.device)
        else:
            # baseline_sub / BigVul 中部分结构攻击在原图无 edge_type 时可能只为新增边返回
            # 少量关系 ID。GATConv 要求 edge_attr 与 edge_index 一一对应，否则会在
            # remove_self_loops/add_self_loops 内部触发 mask 长度不匹配。这里统一按
            # RGCNDetector 的口径补齐/截断，避免评估阶段被异常样本大量吞成 0 指标。
            edge_type = edge_type.to(device=edge_index.device, dtype=torch.long).view(-1)
            if edge_type.numel() != edge_index.size(1):
                if edge_type.numel() < edge_index.size(1):
                    pad = torch.zeros(edge_index.size(1) - edge_type.numel(), dtype=torch.long, device=edge_index.device)
                    edge_type = torch.cat([edge_type, pad], dim=0)
                else:
                    edge_type = edge_type[: edge_index.size(1)]

        # 🛡️ 补丁 1：强制截断越界 ID，防止底层 C++ 算子崩溃
        edge_type = torch.clamp(edge_type.long(), 0, self.edge_emb.num_embeddings - 1).contiguous()
        edge_attr = self.edge_emb(edge_type)
        
        # 🛡️ 补丁 2：强制所有进入 PyG GATConv 的张量内存连续 (极其重要！)
        x = x.contiguous()
        edge_index = edge_index.contiguous()
        edge_attr = edge_attr.contiguous()

        for conv, bn in zip(self.convs, self.bns):
            x = conv(x, edge_index, edge_attr)
            x = bn(x)
            x = F.relu(x)
            x = self.dropout(x)

        x = self.pool(x, batch)
        x = F.relu(self.lin1(x))
        logits = self.lin2(x)
        return logits
    
class GGNNDetector(nn.Module):
    def __init__(self, in_channels=768, hidden_channels=128, num_relations=2, num_classes=2, num_steps=3):
        super().__init__()
        self.feature_proj = nn.Linear(in_channels, hidden_channels)
        self.bn0 = nn.BatchNorm1d(hidden_channels)
        self.dropout = nn.Dropout(0.3)

        self.ggnn_layers = nn.ModuleList(
            [RelationalGGNNLayer(hidden_channels, num_relations) for _ in range(num_steps)]
        )
        self.state_bns = nn.ModuleList([nn.BatchNorm1d(hidden_channels) for _ in range(num_steps)])

        self.att_gate = nn.Sequential(
            nn.Linear(hidden_channels, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )
        self.pool = GlobalAttention(gate_nn=self.att_gate)

        self.lin1 = nn.Linear(hidden_channels, 64)
        self.lin2 = nn.Linear(64, num_classes)

    def forward(self, x, edge_index, edge_type, batch=None):
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)

        h = self.feature_proj(x)
        h = self.bn0(h)
        h = F.relu(h)
        h = self.dropout(h)

        for layer, bn in zip(self.ggnn_layers, self.state_bns):
            h = layer(h, edge_index, edge_type)
            h = bn(h)
            h = F.relu(h)
            h = self.dropout(h)

        g = self.pool(h, batch)
        g = F.relu(self.lin1(g))
        logits = self.lin2(g)
        return logits
    
class GCNDetector(nn.Module):
    def __init__(self, in_channels, hidden_channels, num_relations=None, **kwargs):
        super(GCNDetector, self).__init__()
        self.node_emb = nn.Linear(in_channels, hidden_channels)
        
        # 卷积层 + 批归一化 (防止特征坍塌的核心！)
        self.conv1 = GCNConv(hidden_channels, hidden_channels)
        self.bn1 = nn.BatchNorm1d(hidden_channels)
        
        self.conv2 = GCNConv(hidden_channels, hidden_channels)
        self.bn2 = nn.BatchNorm1d(hidden_channels)

        self.conv3 = GCNConv(hidden_channels, hidden_channels)
        self.bn3 = nn.BatchNorm1d(hidden_channels)
        
        self.classifier = nn.Sequential(
            nn.Linear(hidden_channels * 2, hidden_channels),
            nn.BatchNorm1d(hidden_channels), # 分类器也加上 BN
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_channels, 2)
        )

    def forward(self, x, edge_index, edge_type, batch):
        x = self.node_emb(x)
        
        # Layer 1
        x = self.conv1(x, edge_index)
        x = self.bn1(x)
        x = F.relu(x)
        x = F.dropout(x, p=0.2, training=self.training)
        
        # Layer 2
        x = self.conv2(x, edge_index)
        x = self.bn2(x)
        x = F.relu(x)

        # Layer 3
        x = self.conv3(x, edge_index)
        x = self.bn3(x)
        x = F.relu(x)
        
        # 强化读出
        x_max = global_max_pool(x, batch)
        x_mean = global_mean_pool(x, batch)
        x_pool = torch.cat([x_max, x_mean], dim=1)
        
        return self.classifier(x_pool)


class RGCNDetectorGCNStyle(nn.Module):
    """RGCN 检测器，但网络拓扑与 GCNDetector 完全一致。

    唯一区别：GCNConv 替换为 RGCNConv，用于在完全相同的
    hidden size、层数、dropout、激活函数、读出、分类头配置下
    公平对比 GCN 与 RGCN 的表达能力差异。
    """
    def __init__(self, in_channels=768, hidden_channels=128, num_relations=2, num_classes=2):
        super(RGCNDetectorGCNStyle, self).__init__()
        self.node_emb = nn.Linear(in_channels, hidden_channels)

        # 与 GCNDetector 对齐：3 层卷积 + BatchNorm
        self.conv1 = RGCNConv(hidden_channels, hidden_channels, num_relations)
        self.bn1 = nn.BatchNorm1d(hidden_channels)
        self.conv2 = RGCNConv(hidden_channels, hidden_channels, num_relations)
        self.bn2 = nn.BatchNorm1d(hidden_channels)
        self.conv3 = RGCNConv(hidden_channels, hidden_channels, num_relations)
        self.bn3 = nn.BatchNorm1d(hidden_channels)

        # 与 GCNDetector 对齐：max+mean 池化 + 相同分类头
        self.classifier = nn.Sequential(
            nn.Linear(hidden_channels * 2, hidden_channels),
            nn.BatchNorm1d(hidden_channels),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_channels, num_classes)
        )

    def _normalize_edge_type(self, edge_index, edge_type):
        if edge_type is None:
            return torch.zeros(edge_index.size(1), dtype=torch.long, device=edge_index.device)
        edge_type = edge_type.to(device=edge_index.device, dtype=torch.long).view(-1)
        if edge_type.numel() != edge_index.size(1):
            if edge_type.numel() < edge_index.size(1):
                pad = torch.zeros(edge_index.size(1) - edge_type.numel(), dtype=torch.long, device=edge_index.device)
                edge_type = torch.cat([edge_type, pad], dim=0)
            else:
                edge_type = edge_type[:edge_index.size(1)]
        return torch.clamp(edge_type, 0, self.conv1.num_relations - 1).contiguous()

    def forward(self, x, edge_index, edge_type, batch):
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        edge_type = self._normalize_edge_type(edge_index, edge_type)

        x = self.node_emb(x)

        # Layer 1
        x = self.conv1(x, edge_index, edge_type)
        x = self.bn1(x)
        x = F.relu(x)
        x = F.dropout(x, p=0.2, training=self.training)

        # Layer 2
        x = self.conv2(x, edge_index, edge_type)
        x = self.bn2(x)
        x = F.relu(x)

        # Layer 3
        x = self.conv3(x, edge_index, edge_type)
        x = self.bn3(x)
        x = F.relu(x)

        # 强化读出（与 GCNDetector 完全一致）
        x_max = global_max_pool(x, batch)
        x_mean = global_mean_pool(x, batch)
        x_pool = torch.cat([x_max, x_mean], dim=1)

        return self.classifier(x_pool)
    
class GINDetector(nn.Module):
    def __init__(self, in_channels, hidden_channels, num_relations=None, **kwargs):
        super(GINDetector, self).__init__()
        self.node_emb = nn.Linear(in_channels, hidden_channels)
        
        # 🔥 核心修改 1：GIN 的内部 MLP 必须每一层都加上 BatchNorm1d
        nn1 = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels),
            nn.BatchNorm1d(hidden_channels),  # 稳压器 1
            nn.ReLU(),
            nn.Linear(hidden_channels, hidden_channels),
            nn.BatchNorm1d(hidden_channels),  # 稳压器 2
            nn.ReLU()
        )
        self.conv1 = GINConv(nn1, train_eps=True)
        
        nn2 = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels),
            nn.BatchNorm1d(hidden_channels),  # 稳压器 3
            nn.ReLU(),
            nn.Linear(hidden_channels, hidden_channels),
            nn.BatchNorm1d(hidden_channels),  # 稳压器 4
            nn.ReLU()
        )
        self.conv2 = GINConv(nn2, train_eps=True)

        nn3 = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels),
            nn.BatchNorm1d(hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, hidden_channels),
            nn.BatchNorm1d(hidden_channels),
            nn.ReLU()
        )
        self.conv3 = GINConv(nn3, train_eps=True)
        
        # 🔥 核心修改 2：分类器接收拼接特征，也要加 BN
        self.classifier = nn.Sequential(
            nn.Linear(hidden_channels * 2, hidden_channels),
            nn.BatchNorm1d(hidden_channels),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_channels, 2)
        )

    def forward(self, x, edge_index, edge_type, batch):
        x = self.node_emb(x)
        
        x = self.conv1(x, edge_index)
        x = F.dropout(x, p=0.2, training=self.training) # 卷积间加入 Dropout 防过拟合
        
        x = self.conv2(x, edge_index)

        x = F.dropout(x, p=0.2, training=self.training)

        x = self.conv3(x, edge_index)
        
        # 🔥 核心修改 3：强化读出，同时捕获局部异常(max)和全局轮廓(mean)
        x_max = global_max_pool(x, batch)
        x_mean = global_mean_pool(x, batch)
        x_pool = torch.cat([x_max, x_mean], dim=1)
        
        return self.classifier(x_pool)

# =================================================================
# 3. Conditional Graph Diffusion (以修复图为条件的结构扩散)
# =================================================================
class TimeEmbedding(nn.Module):
    """时间步的物理嵌入 (模拟扩散衰减)"""
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings


def cosine_beta_schedule(timesteps, s=0.008):
    """Cosine noise schedule from improved DDPM, stable for latent diffusion."""
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps, dtype=torch.float32)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * torch.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clamp(betas, 1e-4, 0.9999)


class CondEdgeDenoiser(nn.Module):
    """条件去噪网络：引入 Fix 图全局语义作为 ΔGraph 的推演锚点"""
    def __init__(self, in_feats=768, hidden_dim=256, time_dim=64):
        super().__init__()
        self.time_mlp = nn.Sequential(
            TimeEmbedding(time_dim),
            nn.Linear(time_dim, time_dim * 2),
            nn.GELU(),
            nn.Linear(time_dim * 2, time_dim)
        )
        
        # 主干图编码器 (编码漏洞图)
        self.gnn = RGCNConv(in_feats, hidden_dim, num_relations=4)
        
        # 👑 新增：修复图 (Fix Graph) 专属语义编码器与全局池化
        self.fix_gnn = RGCNConv(in_feats, hidden_dim, num_relations=4)
        self.fix_att_gate = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )
        self.fix_pool = GlobalAttention(gate_nn=self.fix_att_gate)
        
        # 边缘预测 MLP：增加了 hidden_dim 维度用于接收 Fix 图的条件特征
        self.edge_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2 + time_dim + 1 + hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1)
        )
        self.edge_checkpoint = os.getenv("DIFFUSION_EDGE_CHECKPOINT", "0").strip().lower() in {"1", "true", "yes", "y", "on"}

    def encode_nodes(self, x, edge_index, edge_type):
        if edge_type is None:
            edge_type = torch.zeros(edge_index.size(1), dtype=torch.long, device=edge_index.device)
        return F.relu(self.gnn(x, edge_index, edge_type))

    # 👑 新增：提取安全代码的全局修复语义 (Root Cause Anchor)
    def encode_fix_condition(self, x_fix, edge_index_fix, edge_type_fix, batch_fix):
        if batch_fix is None:
            batch_fix = torch.zeros(x_fix.size(0), dtype=torch.long, device=x_fix.device)
        if edge_type_fix is None:
            edge_type_fix = torch.zeros(edge_index_fix.size(1), dtype=torch.long, device=edge_index_fix.device)
        h_fix = F.relu(self.fix_gnn(x_fix, edge_index_fix, edge_type_fix))
        z_fix_global = self.fix_pool(h_fix, batch_fix) # [batch_size, hidden_dim]
        return z_fix_global

    def predict_edges_chunk(self, h, z_fix_global, query_edges_chunk, A_t_chunk, t):
        t_emb = self.time_mlp(t)
        src, dst = query_edges_chunk[0], query_edges_chunk[1]
        h_src, h_dst = h[src], h[dst]
        
        # 维度广播
        t_emb_expanded = t_emb.expand(src.size(0), -1)
        z_fix_expanded = z_fix_global.expand(src.size(0), -1)
        
        # 核心拼装：[漏洞源节点, 漏洞目标节点, 时间步, 带噪连边值, 👑修复图全局语义条件]
        edge_features = torch.cat([h_src, h_dst, t_emb_expanded, A_t_chunk.unsqueeze(-1), z_fix_expanded], dim=-1)
        if self.training and self.edge_checkpoint and edge_features.requires_grad:
            try:
                out = checkpoint(self.edge_mlp, edge_features, use_reentrant=False)
            except Exception:
                # Fallback for older PyTorch builds or edge cases.
                out = checkpoint(self.edge_mlp, edge_features, use_reentrant=True)
        else:
            out = self.edge_mlp(edge_features)
        return out.squeeze(-1)


class GraphDiffusionAttack(nn.Module):
    def __init__(
        self,
        in_feats=768,
        hidden_dim=256,
        num_steps=100,
        beta_start=1e-4,
        beta_end=0.02,
        schedule_type="cosine",
        cosine_s=0.008,
        cfg_drop_prob=0.1,
        loss_mode="eps",
        loss_weight_eps=1.0,
        loss_weight_x0_mse=1.0,
        loss_weight_x0_bce=0.1,
        loss_pos_weight_cap=50.0,
    ):
        super().__init__()
        self.denoiser = CondEdgeDenoiser(in_feats, hidden_dim)
        self.num_steps = num_steps
        self.schedule_type = str(schedule_type).lower()
        if self.schedule_type not in {"linear", "cosine"}:
            self.schedule_type = "cosine"
        self.cosine_s = float(cosine_s)
        self.cfg_drop_prob = min(1.0, max(0.0, float(cfg_drop_prob)))
        self.loss_mode, self.loss_terms = self._resolve_loss_terms(loss_mode)
        self.loss_weight_eps = max(0.0, float(loss_weight_eps))
        self.loss_weight_x0_mse = max(0.0, float(loss_weight_x0_mse))
        self.loss_weight_x0_bce = max(0.0, float(loss_weight_x0_bce))
        self.loss_pos_weight_cap = max(1.0, float(loss_pos_weight_cap))

        if self.schedule_type == "cosine":
            betas = cosine_beta_schedule(num_steps, s=self.cosine_s)
        else:
            betas = torch.linspace(beta_start, beta_end, num_steps)
        alphas = 1. - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        
        self.register_buffer('betas', betas)
        self.register_buffer('alphas', alphas)
        self.register_buffer('alphas_cumprod', alphas_cumprod)
        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(alphas_cumprod))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', torch.sqrt(1. - alphas_cumprod))

    @staticmethod
    def _resolve_loss_terms(loss_mode):
        """Normalize configurable diffusion-loss ablation modes.

        Supported modes:
          - eps: original DDPM epsilon/noise MSE baseline
          - eps_x0mse: epsilon MSE + clean-adjacency reconstruction MSE
          - eps_x0bce: epsilon MSE + clean-adjacency BCE
          - eps_x0mse_x0bce: all three terms
          - x0mse / x0bce / x0mse_x0bce: reconstruction-only ablations
        """
        raw = str(loss_mode or "eps").strip().lower()
        normalized = raw.replace("+", "_").replace("-", "_").replace(" ", "_")
        normalized = normalized.replace("x0mse", "x0_mse").replace("x0bce", "x0_bce")
        while "__" in normalized:
            normalized = normalized.replace("__", "_")
        normalized = normalized.strip("_")

        aliases = {
            "baseline": "eps",
            "mse": "eps",
            "noise": "eps",
            "noise_mse": "eps",
            "eps_mse": "eps",
            "epsilon": "eps",
            "epsilon_mse": "eps",
        }
        normalized = aliases.get(normalized, normalized)

        mode_to_terms = {
            "eps": {"eps"},
            "eps_x0_mse": {"eps", "x0_mse"},
            "eps_x0_bce": {"eps", "x0_bce"},
            "eps_x0_mse_x0_bce": {"eps", "x0_mse", "x0_bce"},
            "x0_mse": {"x0_mse"},
            "x0_bce": {"x0_bce"},
            "x0_mse_x0_bce": {"x0_mse", "x0_bce"},
        }
        if normalized not in mode_to_terms:
            normalized = "eps"
        return normalized, mode_to_terms[normalized]

    def q_sample(self, A_0, t, noise=None):
        if noise is None: noise = torch.randn_like(A_0)
        sqrt_alphas_cumprod_t = self.sqrt_alphas_cumprod[t]
        sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t]
        return sqrt_alphas_cumprod_t * A_0 + sqrt_one_minus_alphas_cumprod_t * noise

    # 👑 更新：现在的计算需要强行挂载 Fix 图 (g_fix) 作为输入
    def compute_loss(self, g_vuln, g_fix, query_edges, A_0, chunk_size=30000, return_components=False):
        batch_size = 1
        device = g_vuln.x.device
        t = torch.randint(0, self.num_steps, (batch_size,), device=device).long()
        noise = torch.randn_like(A_0)
        A_t = self.q_sample(A_0, t, noise)
        
        # 1. 提取漏洞图的节点特征
        h = self.denoiser.encode_nodes(g_vuln.x, g_vuln.edge_index, getattr(g_vuln, 'edge_type', None))
        
        # 2. 提取修复图的全局条件约束特征 (The Semantic Anchor)
        g_fix_data = g_fix if g_fix is not None else g_vuln
        z_fix_global = self.denoiser.encode_fix_condition(
            g_fix_data.x,
            g_fix_data.edge_index,
            getattr(g_fix_data, 'edge_type', None),
            getattr(g_fix_data, 'batch', None)
        )

        # Classifier-free guidance training trick:
        # randomly drop condition so the model learns an unconditional branch.
        if self.training and self.cfg_drop_prob > 0.0:
            if torch.rand(1, device=device).item() < self.cfg_drop_prob:
                z_fix_global = torch.zeros_like(z_fix_global)
        
        total_edges = query_edges.size(1)
        total_loss = A_0.new_tensor(0.0)
        component_totals = {
            "eps_mse": A_0.new_tensor(0.0),
            "x0_mse": A_0.new_tensor(0.0),
            "x0_bce": A_0.new_tensor(0.0),
        }

        pos_count = torch.clamp(A_0.sum(), min=1.0)
        neg_count = torch.clamp(A_0.numel() - A_0.sum(), min=1.0)
        pos_weight = torch.clamp(neg_count / pos_count, max=self.loss_pos_weight_cap).detach()
        sqrt_alpha_t = self.sqrt_alphas_cumprod[t].view(1)
        sqrt_one_minus_t = self.sqrt_one_minus_alphas_cumprod[t].view(1)
        
        # 3. 带条件的分块预测
        for i in range(0, total_edges, chunk_size):
            end = min(i + chunk_size, total_edges)
            q_chunk = query_edges[:, i:end]
            A_t_chunk = A_t[i:end]
            noise_chunk = noise[i:end]
            
            # 引入 z_fix_global 共同参与噪声推演
            noise_pred_chunk = self.denoiser.predict_edges_chunk(h, z_fix_global, q_chunk, A_t_chunk, t)
            eps_loss = F.mse_loss(noise_pred_chunk, noise_chunk)
            component_totals["eps_mse"] = component_totals["eps_mse"] + eps_loss * ((end - i) / total_edges)

            loss_chunk = A_0.new_tensor(0.0)
            if "eps" in self.loss_terms and self.loss_weight_eps > 0.0:
                loss_chunk = loss_chunk + self.loss_weight_eps * eps_loss

            if "x0_mse" in self.loss_terms or "x0_bce" in self.loss_terms:
                A_0_chunk = A_0[i:end]
                x0_pred = (A_t_chunk - sqrt_one_minus_t * noise_pred_chunk) / torch.clamp(sqrt_alpha_t, min=1e-8)
                if "x0_mse" in self.loss_terms:
                    x0_mse = F.mse_loss(torch.sigmoid(x0_pred), A_0_chunk)
                    component_totals["x0_mse"] = component_totals["x0_mse"] + x0_mse * ((end - i) / total_edges)
                    if self.loss_weight_x0_mse > 0.0:
                        loss_chunk = loss_chunk + self.loss_weight_x0_mse * x0_mse
                if "x0_bce" in self.loss_terms:
                    x0_bce = F.binary_cross_entropy_with_logits(
                        x0_pred,
                        A_0_chunk,
                        pos_weight=pos_weight,
                    )
                    component_totals["x0_bce"] = component_totals["x0_bce"] + x0_bce * ((end - i) / total_edges)
                    if self.loss_weight_x0_bce > 0.0:
                        loss_chunk = loss_chunk + self.loss_weight_x0_bce * x0_bce
            
            weight = (end - i) / total_edges
            total_loss += loss_chunk * weight

        if return_components:
            components = {k: float(v.detach().item()) for k, v in component_totals.items()}
            components["total"] = float(total_loss.detach().item())
            components["pos_weight"] = float(pos_weight.detach().item())
            return total_loss, components
        return total_loss

    def _prepare_fix_condition(self, g_vuln, g_fix):
        """编码修复图全局条件（供所有采样器复用）。"""
        g_fix_data = g_fix if g_fix is not None else g_vuln
        return self.denoiser.encode_fix_condition(
            g_fix_data.x,
            g_fix_data.edge_index,
            getattr(g_fix_data, 'edge_type', None),
            getattr(g_fix_data, 'batch', None)
        )

    def _predict_noise(self, A_t, t, g_vuln, z_fix_global, z_uncond_global, query_edges, chunk_size, guidance_scale):
        """统一噪声预测：支持 classifier-free guidance 与分块推理。"""
        total_edges = query_edges.size(1)
        h = self.denoiser.encode_nodes(g_vuln.x, g_vuln.edge_index, getattr(g_vuln, 'edge_type', None))
        noise_pred = torch.zeros_like(A_t)
        use_cfg = z_uncond_global is not None and float(guidance_scale) > 0.0

        for start_idx in range(0, total_edges, chunk_size):
            end_idx = min(start_idx + chunk_size, total_edges)
            q_chunk = query_edges[:, start_idx:end_idx]
            A_t_chunk = A_t[start_idx:end_idx]

            cond_pred = self.denoiser.predict_edges_chunk(h, z_fix_global, q_chunk, A_t_chunk, t)
            if use_cfg:
                uncond_pred = self.denoiser.predict_edges_chunk(h, z_uncond_global, q_chunk, A_t_chunk, t)
                noise_pred[start_idx:end_idx] = uncond_pred + float(guidance_scale) * (cond_pred - uncond_pred)
            else:
                noise_pred[start_idx:end_idx] = cond_pred
        return noise_pred

    @torch.no_grad()
    def p_sample_loop(self, g_vuln, g_fix, query_edges, chunk_size=30000, guidance_scale=0.0):
        """标准 DDPM 采样器（默认 baseline）。"""
        device = g_vuln.x.device
        total_edges = query_edges.size(1)
        A_t = torch.randn((total_edges,), device=device)

        z_fix_global = self._prepare_fix_condition(g_vuln, g_fix)
        use_cfg = float(guidance_scale) > 0.0
        z_uncond_global = torch.zeros_like(z_fix_global) if use_cfg else None

        for i in reversed(range(self.num_steps)):
            t = torch.tensor([i], device=device).long()
            noise_pred = self._predict_noise(
                A_t, t, g_vuln, z_fix_global, z_uncond_global,
                query_edges, chunk_size, guidance_scale
            )

            alpha = self.alphas[t]
            alpha_cumprod = self.alphas_cumprod[t]
            beta = self.betas[t]

            noise = torch.randn_like(A_t) if i > 0 else torch.zeros_like(A_t)
            A_t = (1 / torch.sqrt(alpha)) * (
                A_t - (beta / torch.sqrt(1 - alpha_cumprod)) * noise_pred
            ) + torch.sqrt(beta) * noise

        return torch.sigmoid(A_t)

    @torch.no_grad()
    def ddim_sample_loop(self, g_vuln, g_fix, query_edges, chunk_size=30000, guidance_scale=0.0, eta=0.0):
        """DDIM 确定性采样器（eta=0）。

        适用于把推理步数降到训练步数以下（如 150 -> 50/20），
        同时保持与 DDPM 相近的样本质量。
        """
        device = g_vuln.x.device
        total_edges = query_edges.size(1)
        A_t = torch.randn((total_edges,), device=device)

        z_fix_global = self._prepare_fix_condition(g_vuln, g_fix)
        use_cfg = float(guidance_scale) > 0.0
        z_uncond_global = torch.zeros_like(z_fix_global) if use_cfg else None

        timesteps = list(reversed(range(self.num_steps)))
        for step_idx, i in enumerate(timesteps):
            t = torch.tensor([i], device=device).long()
            noise_pred = self._predict_noise(
                A_t, t, g_vuln, z_fix_global, z_uncond_global,
                query_edges, chunk_size, guidance_scale
            )

            alpha_prod_t = self.alphas_cumprod[t]
            sqrt_alpha_prod_t = torch.sqrt(alpha_prod_t)
            sqrt_one_minus_alpha_prod_t = torch.sqrt(1.0 - alpha_prod_t)

            # 从 epsilon 预测反解 x0
            pred_x0 = (A_t - sqrt_one_minus_alpha_prod_t * noise_pred) / torch.clamp(sqrt_alpha_prod_t, min=1e-8)

            # 下一时刻（前一步）的 alpha_prod
            if step_idx == len(timesteps) - 1:
                # 最后一步直接返回 x0 估计
                A_t = pred_x0
                break
            i_prev = timesteps[step_idx + 1]
            alpha_prod_t_prev = self.alphas_cumprod[i_prev]
            sqrt_alpha_prod_t_prev = torch.sqrt(alpha_prod_t_prev)
            sqrt_one_minus_alpha_prod_t_prev = torch.sqrt(1.0 - alpha_prod_t_prev)

            # DDIM 方向性噪声
            pred_noise_direction = torch.sqrt(1.0 - alpha_prod_t_prev) * noise_pred
            A_t = sqrt_alpha_prod_t_prev * pred_x0 + pred_noise_direction

        return torch.sigmoid(A_t)

    @torch.no_grad()
    def dpmpp_2m_sample_loop(self, g_vuln, g_fix, query_edges, chunk_size=30000, guidance_scale=0.0):
        """DPM-Solver++ 2M 采样器（epsilon-prediction 转换为 data-prediction）。

        参考：DPM-Solver++: Fast Solver for Guided Sampling of Diffusion Probabilistic Models
        """
        device = g_vuln.x.device
        total_edges = query_edges.size(1)
        A_t = torch.randn((total_edges,), device=device)

        z_fix_global = self._prepare_fix_condition(g_vuln, g_fix)
        use_cfg = float(guidance_scale) > 0.0
        z_uncond_global = torch.zeros_like(z_fix_global) if use_cfg else None

        timesteps = list(reversed(range(self.num_steps)))
        x0_prev = None

        for step_idx, i in enumerate(timesteps):
            t = torch.tensor([i], device=device).long()
            eps = self._predict_noise(
                A_t, t, g_vuln, z_fix_global, z_uncond_global,
                query_edges, chunk_size, guidance_scale
            )

            alpha_t = torch.sqrt(self.alphas_cumprod[t])
            sigma_t = torch.sqrt(1.0 - self.alphas_cumprod[t])

            # epsilon -> data prediction
            x0_t = (A_t - sigma_t * eps) / torch.clamp(alpha_t, min=1e-8)

            if step_idx == len(timesteps) - 1:
                A_t = x0_t
                break

            i_next = timesteps[step_idx + 1]
            alpha_next = torch.sqrt(self.alphas_cumprod[i_next])
            sigma_next = torch.sqrt(1.0 - self.alphas_cumprod[i_next])

            lambda_t = torch.log(alpha_t / torch.clamp(sigma_t, min=1e-8))
            lambda_next = torch.log(alpha_next / torch.clamp(sigma_next, min=1e-8))
            h = lambda_next - lambda_t

            if x0_prev is None:
                # 第一步：一阶更新
                A_t = (
                    (sigma_next / sigma_t) * A_t
                    + alpha_next * (1.0 - torch.exp(-h)) * x0_t
                )
            else:
                # 二阶多步更新
                h_prev = lambda_t - lambda_prev
                r = h_prev / h
                A_t = (
                    (sigma_next / sigma_t) * A_t
                    + alpha_next * (1.0 - torch.exp(-h)) * x0_t
                    + 0.5 * alpha_next * (1.0 - torch.exp(-h)) * (x0_t - x0_prev) * r
                )

            lambda_prev = lambda_t
            x0_prev = x0_t

        return torch.sigmoid(A_t)

    @torch.no_grad()
    def sample_loop(self, g_vuln, g_fix, query_edges, chunk_size=30000, guidance_scale=0.0, sampler="ddpm"):
        """统一采样器入口。"""
        sampler = str(sampler).strip().lower()
        if sampler in ("ddpm", ""):
            return self.p_sample_loop(g_vuln, g_fix, query_edges, chunk_size, guidance_scale)
        elif sampler == "ddim":
            return self.ddim_sample_loop(g_vuln, g_fix, query_edges, chunk_size, guidance_scale)
        elif sampler in ("dpmpp_2m", "dpmpp", "dpm++", "dpm++2m"):
            return self.dpmpp_2m_sample_loop(g_vuln, g_fix, query_edges, chunk_size, guidance_scale)
        else:
            print(f"⚠️ 未知扩散采样器 {sampler}，回退为 ddpm")
            return self.p_sample_loop(g_vuln, g_fix, query_edges, chunk_size, guidance_scale)
    
