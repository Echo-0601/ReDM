"""文件用途：聚合导出核心模型、工具函数与数据过滤器的统一入口。

主线定位：当前实验的核心模块导出层，供训练与评估脚本统一导入。
"""

# Central export surface for shared models, utilities, and data filters.

# 1. 从 models.py 导入所有核心网络结构
from .models import (
    RGCNDetector,
    GGNNDetector,
    GAT_TARGET,
    GCNDetector,
    GINDetector,
    GraphDiffusionAttack,
)

# 2. 从 utils.py 导入常用工具函数
from .utils import (
    calc_f1,
    calc_recall,
    ensure_dir,
    mean_std 
)

from .data_filters import (
    resolve_vpp_graph_path,
    get_label_value,
    get_graph_label_value,
    collect_train_positive_pairs,
    collect_eval_valid_samples,
)

# 3. 显式声明允许外部调用的模块 (这是顶会开源代码库的标准规范)
# 只有在这个列表里的东西，才能被外部通过 from core import * 拿到
__all__ = [
    "RGCNDetector",
    "GGNNDetector",
    "GAT_TARGET",
    "GCNDetector",
    "GINDetector",
    "GraphDiffusionAttack",
    "calc_f1",
    "calc_recall",
    "ensure_dir",
    "resolve_vpp_graph_path",
    "get_label_value",
    "get_graph_label_value",
    "collect_train_positive_pairs",
    "collect_eval_valid_samples",
]