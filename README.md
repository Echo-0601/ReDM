# Conditional Graph Diffusion Attack on Vulnerability Detectors

基于条件图扩散模型的代码漏洞检测器结构对抗攻击。

## 核心思路

利用漏洞修复图 (Fix Graph) 作为语义锚点，通过条件扩散过程生成针对图神经网络漏洞检测器的结构扰动（边增删），在有限预算下最大化攻击成功率。

## 项目结构

```
Attack/
├── core/                          # 核心模块
│   ├── models.py                  #   靶模型 + 条件图扩散攻击模型
│   ├── utils.py                   #   工具函数
│   └── data_filters.py            #   数据过滤与 VPP 配对
├── scripts_data/                  # 数据构建 (CodeXGLUE/VPP 图化)
├── scripts_train/                 # 训练 (5折检测器 + 扩散模型)
├── scripts_eval/                  # 评估 (统一对标入口)
├── scripts_analysis/              # 结果分析与汇总
├── dataset/                       # 数据集
├── models/                        # 训练权重
├── results/                       # 实验结果
├── logs/                          # 运行日志
├── docs/                          # 项目文档
│   └── PAPER_GUIDE.md             #   ★ 论文写作资源索引
├── scripts/                       # 通用编排脚本
│   └── run_full_plan.ps1          #   双数据集全量评估编排
├── 对标论文/                       # 对标方法论文
└── run_5fold_pipeline.py          # 单数据集一键流程
```

## 快速开始

```bash
# 环境安装
pip install -r requirements-rebuild-py310-cu130.txt

# 一键流程 (训练 RGCN → 训练扩散 → 评估)
python run_5fold_pipeline.py

# 或分步执行
python scripts_train/train_models_5fold.py --model RGCN
python scripts_train/train_models_5fold.py --model GAT
python scripts_train/train_models_5fold.py --model GCN
python scripts_train/train_models_5fold.py --model GIN
python scripts_train/train_diffusion_5fold.py
python scripts_eval/eval_master.py
```

## 实验配置

| 项目 | 设置 |
|------|------|
| 靶模型 | RGCN, GAT(heads=4), GCN, GIN, GGNN |
| 图卷积层数 | 3 (统一) |
| hidden_dim | 128 |
| 对标方法 | MHM, UGBA, GHAttack(adapted), Nettack, CFExplainer |
| 评估指标 | ASR, AdvF1, Pert |
| 攻击预算 | Edge ∈ {1, 3, 5} |
| 扩散调度 | Cosine (s=0.008) |
| Rerank | K=112, P=24, CFG=1.5, S=50 (DPM++ 2M) |

## 论文写作

详见 [`docs/PAPER_GUIDE.md`](docs/PAPER_GUIDE.md) — 包含论文各章节对应的代码、数据和结果索引。

## 文档

- [论文写作指南](docs/PAPER_GUIDE.md)
- [环境重建指南](docs/ENV_REBUILD_GUIDE.md)
- [项目结构与路径规范](docs/PROJECT_STRUCTURE_AND_PATHS.md)
- [归档与主线说明](docs/ARCHIVE_AND_CURRENT_WORKFLOW.md)
