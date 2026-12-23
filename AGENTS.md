# AGENTS.md - 项目技术规范与 AI 开发指南

本项目为《深度学习与大模型》课程期末研究项目：**基于稀疏自编码器（SAE）的开源大语言模型机制可解释性与激活转向控制**。
请严格遵循本文档的架构设计、硬件约束与合规红线进行代码开发。

---

## 1. 硬件环境与外部资源约束（CRITICAL）

1. **本地开发机**：16GB 内存 + 8GB 显存（CUDA）。
   - **用途**：代码开发、单元测试、小批量数据跑通（Debug 模式）、最终的激活转向（Activation Steering）推理与图表绘制。
   - **注意**：本地跑基座模型时默认支持 `bfloat16` / `float16` 或 `4-bit` 量化加载，严禁在本地直接加载全量未分片激活缓存导致 OOM。
2. **云端训练环境**：Kaggle（免费双 T4，单卡 16GB 显存，单次运行上限 12 小时）。
   - **用途**：提取大规模残差流激活值、正式训练多种 SAE 变体并跑完消融实验。
   - **注意**：必须提供一键可运行的 `notebooks/kaggle_train.ipynb` 或支持命令行一键启动的训练脚本，且所有训练过程需支持断点续训（Checkpoint）。
3. **外部大模型 API**：GPT-6.3 Astra（纯文本模式，**不支持图片与音频**）。
   - **性能特征**：单路输出较慢（20–40 token/s），但支持高并发（**上限 50 并发**）。
   - **工程要求**：所有调用必须使用 `asyncio` + `asyncio.Semaphore(50)` 异步并发实现，内置指数退避重试（Exponential Backoff）与 JSONL 断点续传，防止中途断网重跑。

---

## 2. 绝对合规红线（ZERO DISTILLATION）

- **严禁蒸馏**：GPT-6.3 Astra 的任何输出**绝对禁止**用于训练、微调、筛选数据或打分过滤任何本地/开源模型（包括基座模型和 SAE）。
- **唯一允许用途**：仅在 SAE **彻底训练完成并冻结权重**后，用于：
  1. 阶段三 `AutoInterp`：事后解释已冻结 SAE 的特征语义，并进行盲测准确率评估。
  2. 阶段四（可选）：作为客观裁判对激活转向后的生成文本进行质量/属性打分。
- 所有 API 输出仅写入 `outputs/eval_logs/` 用于统计表格与论文绘图，形成严格的单向数据流。

---

## 3. 推荐目录结构

```text
llm-sae-interp/
├── AGENTS.md                   # 本规范文件
├── HUMAN_GUIDE.md              # 人类操作手册
├── .env.example                # API Key 与环境变量模板
├── requirements.txt            # 依赖清单
├── configs/
│   └── default.yaml            # 统一超参数配置（模型名、层数、扩展倍率等）
├── src/
│   ├── data/
│   │   └── activation_store.py # 基于 PyTorch Forward Hook 的残差流激活提取与流式缓存
│   ├── models/
│   │   ├── base_sae.py         # SAE 基类（含解码器列向量单位范数约束与梯度投影）
│   │   ├── l1_sae.py           # Standard ReLU + L1 SAE（基线）
│   │   ├── topk_sae.py         # TopK-SAE + AuxK 死特征复活损失
│   │   └── jumprelu_sae.py     # JumpReLU-SAE（直通估计器 STE）
│   ├── train.py                # 统一训练入口（支持 --debug 本地8G显存快速验证）
│   ├── evaluate.py             # 计算 MSE、L0、Dead Latents %、CE Loss Recovered
│   ├── autointerp.py           # 50 并发异步 GPT-6.3 Astra 特征解释与盲测脚本
│   ├── steering.py             # 推理期 Forward Hook 激活转向干预与参数扫描脚本
│   └── plot_results.py         # 自动生成论文级高分辨率图表（PNG/PDF）
├── notebooks/
│   └── kaggle_train.ipynb      # 适配 Kaggle T4 的完整训练与消融实验 Notebook
└── outputs/
    ├── checkpoints/            # 训练好的 SAE 权重
    ├── eval_logs/              # AutoInterp 与 Steering 的 JSONL 日志
    └── figures/                # 论文用图（帕累托曲线、消融表、特征高亮、转向矩阵）
```

---

## 4. 核心算法与模块实现要求

### 4.1 基座模型与语料
- **基座模型**：默认选用 `Qwen/Qwen2.5-1.5B`（或 `Qwen/Qwen3-1.7B`，需无 HuggingFace 权限门槛，方便 Kaggle 直接拉取），冻结全部权重，提取中间层（如第 12 层或总层数的 50%–65% 处）残差流输出 $\mathbf{z} \in \mathbb{R}^{d}$。
- **公开语料**：使用 HuggingFace 流式加载（`streaming=True`）公开纯文本数据集（如 `HuggingFaceFW/fineweb-edu` 的 `sample-10BT` 子集），正式训练截取 10M–20M tokens，`--debug` 模式仅截取 50k tokens。

### 4.2 三种 SAE 变体（必须从零用 PyTorch 手写）
所有变体默认隐层维度 $M = 8d$（消融实验需支持 $4d, 8d, 16d$）：
1. **Standard L1-SAE**：$\hat{\mathbf{z}} = \mathbf{W}_{\text{dec}} \text{ReLU}(\mathbf{W}_{\text{enc}}(\mathbf{z} - \mathbf{b}_{\text{dec}}) + \mathbf{b}_{\text{enc}}) + \mathbf{b}_{\text{dec}}$，损失为 $\text{MSE} + \alpha \|h(\mathbf{z})\|_1$。
2. **TopK-SAE**：编码后仅保留前 $k$ 个最大激活值（如 $k \in \{32, 64, 128\}$），其余置零；必须实现 **AuxK 辅助损失**，对连续多步未激活的死亡特征计算残差重构损失以复活特征。
3. **JumpReLU-SAE**：引入可学习阈值向量 $\theta$，前向为 $h(\mathbf{z}) \odot \mathbb{I}(h(\mathbf{z}) > \theta)$，反向传播使用直通估计器（STE）更新 $\theta$。
4. **核心工程细节**：每步优化后必须将 $\mathbf{W}_{\text{dec}}$ 的每一列归一化为单位 $L_2$ 范数，并在反向传播后移除梯度中平行于 $\mathbf{W}_{\text{dec}}$ 列方向的分量。

### 4.3 评估指标与消融实验（用于论文图表）
`src/evaluate.py` 需输出结构化 JSON/CSV，包含：
- **Reconstruction MSE**：重构均方误差。
- **$L_0$ Sparsity**：平均每个 Token 激活的非零特征数。
- **Dead Latents (%)**：在验证集上从未激活的特征比例。
- **CE Loss Recovered (%)**：将原模型该层激活替换为 $\hat{\mathbf{z}}$ 后，相对零消融（Zero Ablation）恢复的交叉熵损失百分比。

### 4.4 50 并发 AutoInterp (`src/autointerp.py`)
1. 从最优且已冻结的 SAE 中，选取验证集上活跃的 200–500 个特征。
2. 为每个特征收集激活值最高的 Top-10 文本片段（标注触发激活的 Token 位置）以及随机负样本片段。
3. 并发调用 GPT-6.3 Astra：
   - **Step A (Explain)**：输入 Top-5 激活片段，输出一句话语义解释。
   - **Step B (Score)**：输入 Step A 的解释 + 隐藏标签的混合测试片段（正负各半），让模型预测是否激活，计算客观 **F1 分数与准确率**。

### 4.5 激活转向 (`src/steering.py`)
- 在推理生成时挂载 Forward Hook，对目标层激活施加干预：$\mathbf{z}' = \mathbf{z} + c \cdot \mathbf{d}_i$（$\mathbf{d}_i$ 为第 $i$ 个特征的解码器单位向量）。
- 支持对选定特征扫描不同系数 $c \in \{-3.0, -1.5, 0.0, 1.5, 3.0\}$，保存生成文本对比与困惑度（PPL）变化。

---

## 5. 开发工作流要求

1. **先跑通再扩展**：优先完成 `src/` 下所有模块并确保 `python src/train.py --debug` 在本地 8GB 显存上 2 分钟内无报错跑通。
2. **图表自动化**：`src/plot_results.py` 需直接读取 `outputs/eval_logs/`，一键生成高清中/英文双语可选的论文图表（MSE vs $L_0$ 帕累托图、消融对比柱状图、AutoInterp F1 分布直方图、Steering 效果展示图）。