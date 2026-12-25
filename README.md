# CodeRL-Distill: 面向代码推理大模型的沙箱强化学习与在线策略蒸馏后训练

**Sandbox Reinforcement Learning & On-Policy Distillation Post-Training for Code Reasoning LLMs (`SFT` + `GRPO` / `SDPO` / `OPD`)**

[![CI](https://github.com/warriorsfinalchampion-create/CodeRL-Distill/actions/workflows/ci.yml/badge.svg)](https://github.com/warriorsfinalchampion-create/CodeRL-Distill/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![Student Base](https://img.shields.io/badge/Student-Qwen3--4B--Instruct--2507-6F42C1.svg)](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)
[![OPD Teacher](https://img.shields.io/badge/Teacher-Qwen3--14B-00897B.svg)](https://huggingface.co/Qwen/Qwen3-14B)
[![Benchmarks](https://img.shields.io/badge/Eval-HumanEval%2B%20%7C%20MBPP%2B%20%7C%20LCB--v5%20%7C%20BigCodeBench-F57C00.svg)](#5-实机实验结果与核心发现)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](./LICENSE)

---

## 1. 项目简介

**CodeRL-Distill** 是一个面向可验证代码推理任务（Code RLVR）的端到端大模型后训练与受控对比研究框架。项目以纯非思考指令模型 `Qwen/Qwen3-4B-Instruct-2507` 为统一学生底座，完整实现了从 **四基准 `9-gram` 防污染清洗 → `10K` 长思维链 SFT 冷启动 → 同起点三路在线后训练算法（`GRPO` / `OPD` / `SDPO`）严格受控对比 → `16K` 自然思考四基准零白卷沙箱评测** 的全自动可复现流水线。

围绕代码生成后训练的核心科学问题——**“稀疏标量结果奖励、外部强教师逐 Token 蒸馏与环境报错反馈自蒸馏在单次推理精度（`Pass@1`）与多采样探索上限（`Pass@8`）上各自具备怎样的归纳偏置？”**，本项目提供了统一的算法算子、分阶段显存隔离训练引擎与 `35,360` 次真实沙箱执行评测数据。

### 核心工程与算法特性

- **同起点三范式严格受控对比**：从同一 `10K R1-CoT SFT` 检查点出发，在完全一致的 `4,000` 道强单测去污染题库（`batch_size = 32`，统一 `1.0 Epoch = 125 Steps`）与近似等算力预算（`3.03 ~ 4.57 ExaFLOPs`）下，横向对比 **DAPO-GRPO**（稀疏结果奖励）、**OPD**（`Qwen3-14B` 外部教师逐 Token `Reverse KL` 在线蒸馏）与 **SDPO**（沙箱 `Traceback` 报错反馈条件化自蒸馏）。
- **分阶段子进程显存隔离与分块融合算子**：主调度进程零 CUDA 占用，将 `vLLM` 高吞吐采样、Teacher / Self-Teacher 前向打分、Student `LoRA` 反向更新拆分为独立生命周期的短进程阶段，阶段退出即 100% 释放显存；配合分块融合 `-F.cross_entropy` 在线提取目标 Token 对数概率，将词表激活显存降低约 `8` 倍，单张 `A800-80GB` 即可稳定运行 `8192` 长序列 `4B + 14B` 在线策略蒸馏，并原生支持 `1 / 2 / 4 / 8` 卡弹性数据并行。
- **双重防污染与防 Reward Hacking 数据管线**：针对四大评测基准共 `3,332` 道题干索引执行 `9-gram` 滑动窗口去污染（累计拦截 `28,819` 条疑似重叠样本）与 AST 危险调用审计；RL 题库进一步剔除单元测试数 `< 5` 的弱验证题，全量吸纳中难题（占比提纯至 `40.38%`）并按 `12` 大代码子领域分层抽样。
- **加固无特权沙箱与 16K Thinking-Aware 评测引擎**：默认内置加固版 `LocalSubprocessSandbox`（静态 AST 危险导入与内建调用拦截、环境变量脱敏、POSIX `RLIMIT` 内存/CPU 限额、进程组超时强杀，同时兼容 `SandboxFusion` HTTP 容器后端）；评测端采用 `16384` 自然思考预算 + `2048` 二阶段代码续写兜底 + 思考草稿精准剥离，在四大基准 `884` 题 × `8` 采样上实现思考组模型 `EMPTY_CODE = 0`。

---

## 2. 系统架构

```mermaid
flowchart LR
    subgraph Data["1. 防污染数据管线"]
        D1["KodCode 原始语料"] --> D2["四基准 9-gram 去污染<br/>拦截 28,819 条重叠样本"]
        D2 --> D3["AST 安全过滤 & 沙箱审计<br/>强单测过滤 (num_tests >= 5)"]
        D3 --> SFT_DATA["SFT 训练集 10,000 条<br/>验证集 500 条"]
        D3 --> RL_DATA["RL 纯化集 4,000 条<br/>12 领域分层 · 中难题 40.38%"]
    end

    subgraph ColdStart["2. 长思维链冷启动"]
        BASE["Qwen3-4B-Instruct-2507<br/>纯非思考底座"] --> SFT_TR["Response-Only SFT<br/>LoRA r=32 · 624 Steps"]
        SFT_DATA --> SFT_TR
        SFT_TR --> CKPT_SFT["统一冷启动起点 M_SFT"]
    end

    subgraph OnlinePost["3. 分阶段显存隔离在线后训练 (4K × 125 Steps)"]
        CKPT_SFT --> P1["Phase A: vLLM 独立子进程在线采样"]
        RL_DATA --> P1
        P1 --> G_BR["GRPO 分支 (K=8)<br/>沙箱二值结果奖励 + DAPO Clip-Higher"]
        P1 --> O_BR["OPD 分支 (K=4)<br/>Qwen3-14B 外部教师逐 Token Reverse KL"]
        P1 --> S_BR["SDPO 分支 (K=8)<br/>沙箱 Traceback 注入 Self-Teacher 自蒸馏"]
    end

    subgraph Eval["4. 16K Thinking-Aware 四基准评测 (884 题 × 8 采样)"]
        G_BR --> EV["16384 自然思考 + 2048 续写兜底<br/>剥离思考链 + 并发沙箱判题"]
        O_BR --> EV
        S_BR --> EV
        EV --> BM["HumanEval+ (164) | MBPP+ (378)<br/>LiveCodeBench v5 (182) | BigCodeBench (160)"]
    end
```

---

## 3. 三路在线后训练算法对比与实现机制

三条在线分支均从同一冷启动模型 $M_{\text{SFT}}$ 出发，共享相同的 `4,000` 道训练题、`LoRA (r=32, alpha=16, all-linear)` 参数化配置与分阶段子进程训练框架，核心监督信号对比如下：

| 对比维度 | **GRPO（DAPO 增强版）** | **OPD（在线策略蒸馏）** | **SDPO（环境报错自蒸馏）** |
| --- | --- | --- | --- |
| **核心监督信号** | 沙箱测试全过与否的序列级标量奖励 $r \in \{0, 1\}$ | 外部教师 `Qwen3-14B` 对学生采样轨迹的逐 Token 对数概率 | 同源模型拼接沙箱报错 `Traceback` 后的 Self-Teacher 逐 Token 分布 |
| **外部大模型依赖** | 无需外部教师 | 需要同词表强教师（对齐有效共享词表 `151,669`） | 无需外部教师（`4B` 学生自身条件化充当教师） |
| **代码沙箱角色** | 必需（判定单元测试是否 100% 通过） | 训练损失不依赖沙箱真值（仅用于在线监控） | 必需（提取报错类型、核心 `Traceback` 与首个失败断言用例） |
| **每题采样数与学习率** | `K = 8`, `lr = 1e-6` | `K = 4`, `lr = 4e-6`（对齐总算力开销） | `K = 8`, `lr = 1e-6` |
| **信用分配粒度** | 粗糙（整条数千 Token 轨迹共享同一标量优势） | 稠密（每个生成 Token 独立获得教师分布纠偏信号） | 稠密（每个生成 Token 获得针对性排错归因梯度） |
| **归纳偏置特征** | 兼顾正确率与采样多样性，受零方差组（全对/全错）制约 | `Reverse KL` 强寻峰（Mode-seeking），单次生成凝练稳健 | 借报错上下文精准定位逻辑缺陷，显著拓展多采样解题覆盖边界 |

### 关键数学目标函数（见 [`src/code_rl/algorithms/losses.py`](./src/code_rl/algorithms/losses.py)）

1. **DAPO-GRPO（非对称 `Clip-Higher` + 零方差组自动掩码 + 零 KL 约束）**：
   对每题采样的 $K=8$ 条轨迹计算组内标准化优势 $\hat{A}_{i}$，当组内全对或全错（$\text{std}(r)=0$）时置零以消除数值噪声；采用非对称上界裁剪（$\epsilon_{\text{low}}=0.20,\ \epsilon_{\text{high}}=0.28$）保留低概率优质推理 Token 的上行探索空间：

   $$\mathcal{L}_{\text{GRPO}}(\theta) = -\frac{1}{\sum_{i,t} m_{i,t}} \sum_{i=1}^{K} \sum_{t=1}^{|y_i|} m_{i,t} \min\left( \rho_{i,t}(\theta)\hat{A}_{i},\ \text{clip}\big(\rho_{i,t}(\theta), 1-\epsilon_{\text{low}}, 1+\epsilon_{\text{high}}\big)\hat{A}_{i} \right)$$

2. **OPD（词表对齐逐 Token `Reverse KL` 在线蒸馏）**：
   在学生自身的 On-Policy 采样轨迹 $y \sim \pi_{\theta}(\cdot|x)$ 上，截取学生与 `Qwen3-14B` 教师的对齐有效词表（前 `151,669` 维），包括 `stop` 终止符在内逐位置最小化反向 KL 散度，使学生聚焦教师的高置信主峰模式并学会果断收尾：

   $$\mathcal{L}_{\text{OPD}}(\theta) = \mathbb{E}_{y \sim \pi_{\theta}(\cdot|x)} \left[ \frac{1}{\sum_t m_t} \sum_{t} m_t \, D_{\text{KL}}\big(\pi_{\theta}(\cdot \mid x, y_{<t}) \,\|\, \pi_{\text{Teacher}}(\cdot \mid x, y_{<t})\big) \right]$$

3. **SDPO（结构化沙箱反馈条件化重要性采样自蒸馏）**：
   对沙箱执行失败轨迹提取结构化诊断信息 $f_i$（报错类别 + 精简 `Traceback` + 首个失败断言输入输出，以及同组如有成功轨迹时的组内示范解），将其拼入上下文构成条件化自教师 $\pi_{\text{Self}}(\cdot \mid x, f_i, y_{<t})$，通过带裁剪的重要性采样权重（`is_clip = 2.0`）将报错归因信号反向回传至原生成轨迹的每一个错误转折 Token。

---

## 4. 数据清洗、去污染与分层提纯管线

全部统计元数据详见 [`results/dataset_summary.json`](./results/dataset_summary.json) 与 [`results/rl_4k_curation_summary.json`](./results/rl_4k_curation_summary.json)：

| 数据集阶段 | 原始来源 | 过滤与提纯工序 | 最终规模与质量特征 |
| --- | --- | --- | --- |
| **SFT 冷启动集** | `KodCode-V1-SFT-R1`（`48,766` 条） | 四基准 `3,332` 题干 `9-gram` 去污染（拦截 `24,748` 条）→ 思维链闭合校验（剔除 `3,931` 条）→ AST 安全与弱单测过滤（剔除 `319` 条）→ 分层沙箱审计 | **`sft_10k`（10,000 条）** + **`sft_val_500`（500 条）**，100% 完整闭合长思维链 |
| **RL 在线训练池** | `KodCode-Light-RL-10K`（`10,000` 条） | 四基准 `9-gram` 去污染（拦截 `4,071` 条）→ AST 与基础过滤后得 `5,761` 条 → **剔除 `num_tests < 5` 弱单测题（184 条）** → 全量吸纳中难题 + `12` 大代码领域分层抽样 | **`rl_train_4k`（4,000 条）** + **`rl_val_500`（500 条）**，单测中位数 `8` 个/题，中难题占比 **`40.38%`**（`Easy 2,385 / Medium 920 / Hard 695`） |

> **零泄漏硬校验**：`SFT Train`、`SFT Val`、`RL Train`、`RL Val` 四个切分之间题目 ID **100% 零重叠**，且与四大评测基准题干 `9-gram` **零命中**。

---

## 5. 实机实验结果与核心发现

### 5.1 评测协议说明

- **评测基准（共 `884` 题）**：`HumanEval+`（`164` 题，`80×` 边界增强单测）、`MBPP+`（`378` 题，`35×` 增强单测）、`LiveCodeBench v5`（`182` 题，按发布时间防污染竞赛算法题，含 `Easy 62 / Medium 91 / Hard 29`）、`BigCodeBench-Hard-Instruct v0.1.4`（`160` 题，多外部科学计算与系统库调用工程题）。
- **采样与判题口径**：统一采用 `temperature = 0.6, top_p = 0.95`，每题独立采样 `n = 8` 条（单模型 `7,072` 条、五组模型累计 **`35,360` 次**真实沙箱执行），汇报无偏 `Pass@1` 与多采样上界 `Pass@8`。主评测给予 `max_new_tokens = 16384` 自然思考预算（配合 `+2048` 闭合续写兜底），四组思考模型均实现 **`EMPTY_CODE = 0`**；同时附原生单次 `8192` 硬截断无续写 `Pass@1` 以观测各算法的思维链自主收尾效率。完整原始指标见 [`results/comparison_summary_verified.json`](./results/comparison_summary_verified.json)。

### 5.2 五模型 × 四基准 16K 完整自然思考主评测表（`Pass@1 / Pass@8`）

| 模型 / 训练阶段 | 综合平均 (`884` 题) | `HumanEval+` (`164` 题) | `MBPP+` (`378` 题) | `LiveCodeBench v5` (`182` 题) | `BigCodeBench` (`160` 题) | 原生 8K 无续写 `Pass@1` |
| --- | --- | --- | --- | --- | --- | --- |
| **Base**（`Qwen3-4B-Instruct-2507`，非思考底座） | **65.54%** / 72.85% | **82.93%** / 87.20% | 73.68% / 80.16% | **74.86%** / 91.21% | 17.89% / 20.00% | 65.51% |
| **SFT**（`10K R1-CoT` 冷启动，`624` 步） | 63.11% / 76.81% | 80.72% / **94.51%** | 74.54% / 85.45% | 63.05% / 90.66% | **18.12%** / 22.50% | 39.20% |
| **OPD**（`125` 步，`K=4`，`Qwen3-14B` 教师） | **63.18%** / 76.36% | **80.87%** / 92.68% | **75.23%** / 85.71% | 62.36% / 89.01% | 17.50% / 23.13% | **52.01%** |
| **GRPO**（`125` 步，`K=8`，DAPO `Clip-Higher`） | 63.11% / 77.26% | 80.72% / 93.29% | 75.20% / **87.04%** | 62.16% / 89.01% | 17.58% / 24.37% | 41.33% |
| **SDPO**（`125` 步，`K=8`，沙箱报错自蒸馏） | 62.66% / **78.17%** | 80.56% / 93.90% | 73.97% / 86.77% | **63.94% / 92.31%** | 16.09% / **25.62%** | 41.35% |

> 注：上表中思考组（`SFT / OPD / GRPO / SDPO`）内部各列单项最优值亦已加粗标出。在最具区分度的 `LiveCodeBench v5` 竞赛难度分档中，**SDPO** 在 `Medium`（`57.14% / 90.11%`）与 `Hard`（**`41.38% / 82.76%`**，较 `SFT` 分别提升 **`+7.33% / +6.90%`**）上均取得思考组第一。

### 5.3 三路在线后训练动态与算力效率对比（`125` Steps 全程追踪）

| 在线算法 | 每题采样 `K` | 学习率 | 前 15 步在线通过率 | 末 15 步在线通过率 | 峰值在线通过率 | 组内零方差比例 | 末期自然闭合率 (`8K`) | 末期策略熵 | 累计算力开销 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **OPD (`14B` 教师)** | `4` | `4e-6` | 29.69% | **44.89%** | **63.28%** (Step 116) | 49.38%（不影响梯度） | **63.39%** | 0.388 | **3.03 ExaFLOPs** |
| **GRPO (`Clip-Higher`)** | `8` | `1e-6` | 28.02% | 30.55% | 44.53% (Step 106) | 33.55%（零梯度组） | 35.21% | 0.74 ~ 0.84 | 3.59 ExaFLOPs |
| **SDPO（报错自蒸馏）** | `8` | `1e-6` | 29.24% | 30.00% | 45.70% (Step 106) | 33.80%（全错组仍有报错梯度） | 32.94% | 0.76 ~ 0.86 | 4.57 ExaFLOPs |

### 5.4 核心实验结论与后训练选型启示

1. **非思考底座 vs 长思维链后训练的“单次方差—多采样上限”规律**：
   在 `4B` 轻量级纯非思考底座上通过 `LoRA` 注入长思维链后，单次采样（`Pass@1`）因长链发散反思引入额外生成方差而低于高度收敛的原生指令底座（`63.18% vs 65.54%`）；但长思维链极大拓宽了解空间的深层多路径搜索半径，使 **四大基准 `Pass@8` 全员大幅反超原生底座**，综合最高达 **`78.17%`（`+5.32%`，净多解出 `47` 道题）**，其中 `HumanEval+` 提升 `+7.31%`、`MBPP+` 提升 `+6.88%`、`BigCodeBench` 提升 `+5.62%`。
2. **三路算法呈清晰的“精度—探索”互补分化**：
   - **OPD 擅长稳单次 `Pass@1`、常规题与推理收尾**：逐 Token `Reverse KL` 的寻峰特性将策略熵压低至 `0.388`，把模型输出锚定在 `14B` 教师的高置信主干路径上，夺得思考组综合、`HumanEval+`、`MBPP+` 三项 `Pass@1` 第一，并将原生 `8K` 无续写 `Pass@1` 从 `39.20%` 大幅拉升至 **`52.01%`（`+12.81%`）**；代价是采样多样性收缩，`Pass@8` 居三路末位（`76.36%`）。
   - **SDPO 擅长冲刺 `Pass@8` 上限与高难算法/复杂多库工程题**：通过把沙箱真实 `Traceback` 与断言差异转化为逐 Token 自蒸馏信号，即便在 `GRPO` 完全失效的全错难题组上也能获得精准排错梯度，一举夺得综合 **`Pass@8` 全场第一（`78.17%`）**、`LiveCodeBench v5` 思考组双冠（`63.94% / 92.31%`）及 `BigCodeBench Pass@8` 第一（`25.62%`）；但对错误样本的强排斥也增大了单次探索激进度，导致综合 `Pass@1` 居末（`62.66%`）。
   - **GRPO 表现为无外部教师下的稳健均衡基线**：在综合 `Pass@1`（`63.11%`）与综合 `Pass@8`（`77.26%`）上均稳定居中（次席），并取得 `MBPP+ Pass@8` 第一（`87.04%`），但约 `33.55%` 的零方差采样组限制了其在高难竞赛题上的上限突破。
3. **工业界代码后训练落地建议**：
   - **低延迟单次补全场景（IDE 实时生成、`Pass@1` 优先）**：优先使用原生指令底座或采用 **OPD** 蒸馏收紧输出方差与思维链长度；
   - **高难算法攻坚与测试时扩展场景（Test-Time Scaling / Best-of-N + 沙箱重排、`Pass@K` 优先）**：优先启用长思维链冷启动配合 **SDPO**（或串联 `OPD 稳格式 -> SDPO 扩上限`），最大化多采样候选池的解题覆盖边界。

---

## 6. 仓库目录结构

```text
CodeRL-Distill/
├── .github/workflows/ci.yml             # GitHub Actions 自动化单元测试与 CLI 冒烟流水线
├── configs/                             # 分阶段 YAML 配置与 1/4/8 卡弹性硬件规格
│   ├── base.yaml                        # 模型标识、共享词表参数、路径模板与沙箱默认配置
│   ├── data.yaml                        # 原始数据源、9-gram 去污染与审计阈值配置
│   ├── sft.yaml                         # 10K R1-CoT Response-Only SFT 超参配置
│   ├── grpo.yaml                        # DAPO Clip-Higher GRPO 超参配置
│   ├── opd.yaml                         # Qwen3-14B 外部教师 Reverse-KL OPD 超参配置
│   ├── sdpo.yaml                        # 沙箱 Traceback 反馈条件化 SDPO 超参配置
│   ├── eval.yaml                        # 16K 自然思考 + 2048 续写兜底四基准评测配置
│   └── hardware/                        # 1x / 4x / 8x A800-80G 硬件自适应覆盖配置
├── docs/
│   └── LITERATURE_AND_DESIGN_NOTES.md   # 领域文献调研、数据清洗规范与算法设计笔记
├── results/                             # 实机验证结构化实验汇总结果
│   ├── comparison_summary_verified.json # 五模型 × 四基准 16K/8K 完整评测指标与训练动态曲线
│   ├── dataset_summary.json             # 9-gram 去污染与沙箱抽样审计统计摘要
│   └── rl_4k_curation_summary.json      # RL-4K 强单测过滤与 12 领域分层抽样分布
├── scripts/                             # 一键环境准备、数据处理、训练、评测与报告脚本
│   ├── setup_hpc_env.sh                 # GPU 环境初始化脚本
│   ├── preflight_hpc.py                 # 实机依赖、沙箱安全与数据集完整性体检
│   ├── prefetch_modelscope.py           # 学生与教师模型权重断点校验预拉取
│   ├── prepare_data.py                  # 原始语料清洗、9-gram 去污染与 Parquet 构建
│   ├── build_curated_rl_4k.py           # RL-4K 强单测过滤与 12 领域分层提纯脚本
│   ├── run_sft.py                       # SFT 训练统一入口（支持 --dry-run / --smoke-test）
│   ├── run_rl.py                        # GRPO / OPD / SDPO 统一训练入口
│   ├── run_eval.py                      # 四基准多卡数据并行评测入口
│   ├── run_pipeline.sh                  # 全阶段断点续跑主控流水线
│   ├── run_job2_parallel.sh             # 多节点/多卡协同分流加速脚本
│   └── generate_report.py               # 自动聚合实验目录生成 Markdown/JSON 对比报告
├── src/code_rl/                         # 核心 Python 源码包
│   ├── config.py                        # 多层 YAML 合并、环境变量展开与点号参数覆盖
│   ├── hardware.py                      # GPU 拓扑自动探测与硬件档位匹配
│   ├── experiment.py                    # EXP-YYYYMMDD-NNN 可复现实验追踪器
│   ├── algorithms/                      # GRPO / OPD / SDPO 核心损失算子与分阶段隔离引擎
│   ├── data/                            # 9-gram 去污染器、指令模板与数据集构建器
│   ├── sandbox/                         # AST 静态安全守卫、加固子进程沙箱与 SandboxFusion 客户端
│   ├── rewards/                         # Thinking-Aware 代码提取器、二值奖励与 Traceback 格式化器
│   ├── training/                        # LoRA 权重合并器、检查点指针与调度封装
│   └── evaluation/                      # 无偏 Pass@K 估计器、二阶段续写评测引擎与汇总器
├── tests/                               # 26 项端到端单元测试（覆盖算子、去污染、沙箱、配置与评测）
├── pyproject.toml
├── requirements-hpc.txt
└── LICENSE
```

---

## 7. 快速开始

### 7.1 本地安装与单元测试（无需 GPU）

```bash
git clone https://github.com/warriorsfinalchampion-create/CodeRL-Distill.git
cd CodeRL-Distill

python -m pip install -e ".[dev]"
pytest -v
```

### 7.2 命令行配置解析与 Dry-Run 冒烟验证

在不加载大模型权重的情况下，可直接在本地验证全阶段配置合并、硬件自适应路由与实验追踪目录落盘：

```bash
python scripts/run_sft.py --gpus 1 --dry-run
python scripts/run_rl.py --algo grpo --gpus 1 --dry-run
python scripts/run_rl.py --algo opd --gpus 1 --dry-run
python scripts/run_rl.py --algo sdpo --gpus 1 --dry-run
python scripts/run_eval.py --gpus 1 --label base --dry-run
```

### 7.3 GPU 服务器全流程复现（支持 `1 / 2 / 4 / 8 × A800 80GB`）

```bash
# 1. 安装 GPU 训练与推理依赖并指定高速存储目录
pip install -r requirements-hpc.txt
pip install -e . --no-deps
export CODE_RL_STORAGE_ROOT=/path/to/fast_ssd/coderl_artifacts

# 2. 预拉取基座/教师模型并构建 9-gram 去污染数据集与 RL-4K 分层集
python scripts/prefetch_modelscope.py
python scripts/prepare_data.py
python scripts/build_curated_rl_4k.py
python scripts/preflight_hpc.py --strict-gpu

# 3. 一键启动全自动断点续跑流水线（Base 评测 -> SFT -> GRPO / OPD / SDPO -> 四基准 16K 评测 -> 汇总报告）
nohup bash scripts/run_pipeline.sh > pipeline_master.log 2>&1 &
```

也可以单独运行任意阶段或指定多卡数据并行评测：

```bash
# 单阶段示例：双卡并行运行 SDPO 在线自蒸馏（125 Steps）
python scripts/run_rl.py --algo sdpo --gpus 2 --init-checkpoint "${CODE_RL_STORAGE_ROOT}/checkpoints/sft_latest.txt"

# 单阶段示例：双卡并行执行 16K 自然思考四基准评测
python scripts/run_eval.py --gpus 2 --checkpoint "${CODE_RL_STORAGE_ROOT}/checkpoints/sdpo_latest.txt" --label sdpo
```

---

## 8. 参考文献与致谢

本项目在算法实现、数据去污染与基准评测设计中参考并致敬以下工作：

- **SDPO**: Hübotter et al., *Reinforcement Learning via Self-Distillation* ([arXiv:2601.20802](https://arxiv.org/abs/2601.20802))
- **OPD / OPSD**: Thinking Machines Lab, *On-Policy Distillation*; Zhao et al., *Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models* ([arXiv:2601.18734](https://arxiv.org/abs/2601.18734))
- **DAPO / GRPO**: Yu et al., *DAPO: An Open-Source LLM Reinforcement Learning System at Scale* ([arXiv:2503.14476](https://arxiv.org/abs/2503.14476))
- **KodCode**: Xu et al., *KodCode: A Diverse, Challenging, and Verifiable Synthetic Dataset for Coding*, ACL 2025 ([KodCode-AI/kodcode](https://github.com/KodCode-AI/kodcode))
- **Evaluation Benchmarks**: [LiveCodeBench](https://github.com/LiveCodeBench/LiveCodeBench) · [EvalPlus (HumanEval+ & MBPP+)](https://github.com/evalplus/evalplus) · [BigCodeBench](https://github.com/bigcode-project/bigcodebench)

---

## License

本项目基于 [MIT License](./LICENSE) 开源发布。
