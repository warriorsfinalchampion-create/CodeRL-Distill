> 本文档整理了代码强化学习（Code RLVR）与在线策略蒸馏（OPD / SDPO）领域的代表性论文实验配置、数据清洗标准与基准评测规范，作为本项目方案设计的文献索引。
# 技术选型提案与参考文献库（Code RL 后训练全流程）


---

## 一、场景与整体骨架评估

### 1.1 Code 代码生成场景适配度评估

1. **天然具备可验证奖励（RLVR）**：代码可通过编译器、解释器与单元测试进行客观判定，无需完全依赖易被 Hack 的参数化 Reward Model。
2. **契合 `SDPO` 的理想实验场**：在 `SDPO`（*Reinforcement Learning via Self-Distillation*, arXiv:2601.20802）中，模型需要环境提供**丰富文本反馈（Rich Textual Feedback）**以充当 Self-Teacher 的上下文条件。代码场景的语法报错、Runtime Traceback、失败断言及具体错误用例天然构成高信息密度文本反馈，优势远高于仅能返回对/错的常规数学任务。

### 1.2 对「固定 `SFT + DPO` 后接 `GRPO / OPD / SDPO` 横向对比」骨架的评估

- **方案优势**：
  - 全流程环节完整（冷启动监督微调 $\rightarrow$ 离线偏好对齐 $\rightarrow$ 在线强化/蒸馏横评）。
  - 由同一套 `SFT + DPO` 产出的检查点作为统一起点 $M_{\text{init}}$，可保证 `GRPO`、`OPD`、`SDPO` 三条分支在严格对齐初始能力的前提下进行受控对比。
- **关键风险提示（需提前规避）**：
  1. **DPO 引起的熵坍缩（Entropy Collapse）风险**：多轮离线 DPO 容易拉高模型置信度、压低输出熵与采样多样性（`Pass@K` 下降）。若进入 `GRPO` 前采样多样性已被过度压缩，会导致 Rollout 组内频繁出现“全对或全错”，从而产生零方差梯度消失。
  2. **主流文献路线差异**：`DeepCoder`、`KodCode`、`AceCoder` 等开源 RLVR 工程实践中，常见主线是 `Base / Instruct -> SFT (CoT 冷启动) -> GRPO / SDPO`，通常会跳过离线 DPO 直接进入在线 RL。
- **建议缓解策略（待确认）**：
  - 在 DPO 阶段采用 `CodeDPO`（ACL 2025）验证过的 **DPO + RPO 损失**（对 Chosen 样本附加加权 SFT 正则项）、较小学习率（如 $5 \times 10^{-6}$）与基于验证集损失的早停机制；
  - 每次 DPO 检查点必须同步监控验证集 `Pass@1`、`Pass@8` 与平均 Token 熵，确保不以牺牲探索上界换取单次贪心指标；
  - 若算力允许，建议额外增加 1 组 `SFT -> GRPO` 消融对照组，量化 DPO 对后续在线 RL 探索能力究竟是正增益还是负影响。

---

## 二、原始数据合成、来源与清洗流水线（参考论文配置）

不建议从零闭门造车爬取无验证网页代码，优先复用经过同行评审和开源社区验证的种子题库与合成管线：

### 2.1 参考数据源与公开规模（客观事实）

| 类别 | 论文 / 开源项目 | 数据规模与特征 | 核心用途定位 |
| --- | --- | --- | --- |
| 通用多域 + 单元测试 | **KodCode**（ACL 2025，`KodCode-V1`） | **447K** 题-解-单元测试三元组，覆盖 12 个领域与多梯度难度 | SFT 与 RL 核心底座题库 |
| 自动化测试合成 | **AceCoder**（arXiv:2502.01718，`AceCode-87K`） | GPT-4o-mini 合成，平均每题 **16 个**单元测试（含 `AceCode-87K-hard` ~22K） | 补充 DPO 偏好对与高覆盖测试 |
| 开源指令合成 | **Magicoder**（ICML，`OSS-Instruct-75K`） | **75K** 基于真实开源代码片段启发的指令对（另有 Evol-110K） | 扩充题型多样性，防竞赛模板单一化 |
| 竞赛代码 RL | **DeepCoder**（`DeepCoder-Preview-Dataset`） | 约 **24K** 唯一题-测对（整合 `TACO-Verified`、`PrimeIntellect SYNTHETIC-1`、早期 `LiveCodeBench v5`） | `GRPO` / `SDPO` 竞赛推理核心题库 |
| 长 CoT 推理蒸馏 | **OpenCodeReasoning**（NVIDIA OCR-1 / OCR-2） | OCR-1：约 **28.3K** 唯一题 / **735K** Python 样本；OCR-2：约 **35K** 题 / **2.5M** 题-解-critique 三元组 | SFT 阶段高质量长 CoT 语料参考 |
| 高难竞赛与互验 | **rStar-Coder**（Microsoft） | **418K** 竞赛题 + **580K** 长推理参考解与大规模单元测试 | 借鉴解耦输入生成与交叉验证（Mutual Verification）管线 |

### 2.2 原始数据清洗与防污染规范（对标论文实现）

1. **双重去污染（Decontamination）**：
   - **N-gram 精确匹配**：参照 `KodCode` 衍生训练实践，对 `LiveCodeBench`、`EvalPlus (HumanEval+/MBPP+)`、`BigCodeBench` 执行 **9-gram 文本重叠过滤**；
   - **语义相似度 + LLM 复核**：参照 `OpenCodeReasoning-II` 管线，计算题目 Embedding 余弦相似度（阈值 $\ge 0.7$ 标记候选冲突），并用强 LLM Judge 复核改写变体；
   - **时间窗口隔离**：严格依据 `LiveCodeBench` 的题目发布日期切分训练集与评测集，确保评测时间段之后或重合题绝对不进入 SFT / DPO / RL 数据池。
2. **执行自验证与题目过滤**：
   - 参照 `KodCode`（`pytest` 并行沙箱）与 `rStar-Coder`（三步解耦输入生成 + 互验），剔除无参考解、参考解无法通过全部自身单元测试、存在非确定性/网络/本地文件 IO 或执行超时的脏样本。
3. **CoT 与格式卫生过滤**：
   - 参照 `KodCode` SFT 预处理规则，过滤推理链未闭合（缺少结束标记或截断）、过短无实质推理、过长超出上下文预算，以及题目要求函数签名却生成多余类封装等格式异常样本。

---

## 三、阶段一：SFT 高质量 CoT 正确代码构造与数据量

### 3.1 构造方式
采用 **拒绝采样（Rejection Sampling）+ 沙箱单元测试验证**：
- 利用强推理教师模型（如 `DeepSeek-R1` 或 `Qwen3-32B` 推理模式）对清洗后的去污染题目池采样生成带完整 `<think>` 思维链的代码响应，或直接筛选 `KodCode-V1-SFT-R1` / `OpenCodeReasoning` 中经沙箱复验的语料；
- 仅保留**格式解析合法、CoT 完整闭合且通过 100% 单元测试**的轨迹（若一题多解，参照 `KodCode-SFT-50K` 原则优先控制单题重复度、保障难度与领域覆盖均衡）。

### 3.2 论文参考数据量与超参（客观事实）

- **主参考配置（`KodCode`, ACL 2025）**：
  - `KodCode-SFT-50K`：**50,000 条**混合难度验证样本（主实验推荐档位）；
  - `KodCode-SFT-Hard-18K`：**18,000 条**高难度子集；
  - `KodCode` 消融轻量版：**10,000 条**（适合低算力快速闭环验证）。
  - 论文在 `Qwen2.5-Coder-32B-Instruct` 上的训练超参：Cosine 学习率调度，峰值学习率 $1 \times 10^{-5}$，最大序列长度 `16,384` tokens。
- **其他顶会参照规模**：
  - `SelfCodeAlign`（NeurIPS）：**74,000 条**（基于自生成概念与沙箱验证过滤）；
  - `Magicoder-OSS-Instruct`（ICML）：**75,000 条**；
  - `OpenCodeReasoning-1`：**735,000 条**（源自 28.3K 唯一题目，一题多采样）。

---

## 四、阶段二：DPO 偏好数据对构造与数据量

### 4.1 构造方式（On-Policy 执行反馈 + 多样性控制）

1. **划题隔离**：从与 SFT 存在差异或独立保留的题目池出发（避免在 SFT 已背熟的完全相同题目上反复构造简单偏好对）。
2. **On-Policy 采样**：使用阶段一产出的 SFT 模型进行采样（参照 `CodeDPO` ACL 2025：每题采样 `15` 个候选，`temperature = 1.5`；若长 CoT 算力受限，待选折中为每题 `8` 候选）。
3. **测试驱动的 Chosen / Rejected 配对**：
   - 在隔离沙箱中对每个候选运行完整单元测试，计算通过率与运行耗时；
   - **`Chosen`**：单元测试 100% 通过（若多个全过，优先选择代码执行耗时更短/更简洁的解，参考 `CodeDPO` 兼顾正确性与效率的目标）；
   - **`Rejected`**：测试未全部通过的样本（优先选择语法合法、接近成功但存在边界或逻辑错误的“硬负例”，避免全是无意义截断或乱码）；
   - 若部分开源题缺乏足够真值单测，可引入 `CodeDPO` 提出的**自生成解 + 自生成测试 + 类 PageRank 迭代互验打分**方法补充构造。

### 4.2 论文参考数据量与超参（客观事实）

| 论文 / 方法 | 偏好对总数 | 唯一题目数 | 论文关键超参与损失设计 |
| --- | --- | --- | --- |
| **CodeDPO**（ACL 2025, Table 16） | **114K** | **114K**（一题一对） | `lr = 5e-6`，linear warmup，最多 10 epochs（按最低 val loss 选优）；`max_len = 2048`（长 CoT 场景需放宽）；**DPO + RPO 损失（对 Chosen 附加加权 SFT loss）** |
| **PLUM** | 最多 **120K** | 最多 **1,500** | 自动生成测试驱动 On-Policy 偏好学习（DPO / KTO） |
| **AceCodePair**（AceCoder, 2025） | **300K** | 源自 `AceCode-87K` | 按采样程序测试通过率差构造偏好对（论文用于训练 Bradley-Terry RM `AceCodeRM`） |

- **待确认折中建议**：若面向 `7B/8B` 模型执行长 CoT DPO，参照 `CodeDPO` “高唯一题目覆盖”原则，建议构造 **`10K ~ 50K` 条高多样性（尽量一题一对）**偏好对，**强制启用 DPO + RPO（SFT 正则）**，并严格限制 epoch（通常 1~3 epochs 或按验证集 `Pass@8` 早停），防止熵坍缩破坏后续在线 RL。

---

## 五、阶段三：GRPO vs OPD vs SDPO 三路在线强化/蒸馏对比规划

### 5.1 算法机制与论文实验配置总览（客观事实）

> **工程底座优势**：三条算法路线均可统一基于 **`verl`**（`verl-project/verl`）构建：`GRPO / DAPO` 为 `verl` 原生能力；`OPD / OPSD` 可参考 `HJSang/OPSD_OnPolicyDistillation` 与 `ConstantWangheng/OPSD`；`SDPO` 官方仓库 `lasgroup/SDPO` 直接基于 `verl` 开发，有利于最大化控制工程变量一致。

| 对比维度 | **GRPO / GRPO+** | **OPD / OPSD** | **SDPO** |
| --- | --- | --- | --- |
| **核心监督信号** | 组内相对标量结果奖励（Outcome Reward） | 教师模型对学生 Rollout 逐 Token 概率分布（Reverse-KL） | 自教师（同模型拼接环境文本反馈）对学生 Rollout 逐 Token 分布（Self-Distillation） |
| **是否需要外部教师** | 否 | **OPD**：需要更大同词表强教师（如 `Qwen3-32B`）<br>**OPSD**：否（单模型条件于参考解上下文） | 否（当前策略自身充当 Self-Teacher） |
| **是否需要代码执行沙箱** | **需要**（计算 Pass/Fail 标量奖励） | **纯 OPD / OPSD**：可不用（或仅作评测/过滤）<br>**混合扩展**：可结合奖励或筛选 | **强烈需要**（提取编译器报错、Traceback 与失败用例文本） |
| **核心参考文献与代码** | `DeepCoder`、`DAPO` (arXiv:2503.14476)、`AceCoder` (arXiv:2502.01718)、`KodCode` | Thinking Machines Lab OPD、`Rethinking-OPD` (`Thinking-Space/Rethinking-OPD`)、`OPSD` (arXiv:2601.18734, `ConstantWangheng/OPSD`)、`HJSang/OPSD_OnPolicyDistillation` | *Reinforcement Learning via Self-Distillation* (arXiv:2601.20802, `lasgroup/SDPO`) |
| **论文参考数据量** | `DeepCoder`：约 **24K** 题<br>`AceCode-87K-hard`：**~22K** 题<br>`KodCode-Light-RL-10K`：**10K** 题 | `OPSD` (arXiv:2601.18734)：**30K** 题-解对<br>Thinking Machines OPD：数万级别 Prompt 池，样本效率比稀疏 RL 高 **$7\times\text{--}10\times$** | 原论文 LiveCodeBench v6 测试集为 **131** 题（仅测同题/公开测试反馈设定；**跨题泛化对比需改用统一 10K~24K 题库**） |
| **论文关键超参事实** | `DeepCoder` GRPO+：去除 KL Loss 与 Entropy Loss、Clip-Higher（不对称裁剪）、Overlong Loss Mask | **OPD 示例**：`lr=1e-4`（或微调级）, `n=4` rollouts, `reverse_kl`, $K_1$ 估计；<br>**OPSD**：effective batch `32`, `lr=2e-5`, Adam, 约 `100~200` 步 | **SDPO Appendix E**：`Qwen3-8B` / `Olmo-3-7B`, `AdamW` ($\beta_1=0.9, \beta_2=0.999$, wd `0.01`, clip `1.0`), `lr=1e-6`（默认）/ `1e-5`（on-policy）, `batch=32`, `mini_batch=8/32`, `K=8` rollouts, `max_prompt=2048`, `max_resp=8192`, `temp=1.0`, `IS clip=2.0`, `KL=0.0` |

### 5.2 本项目对比实验设计关键注意点

1. **公平 Prompt 池与评测隔离**：原 `SDPO` 论文在 LiveCodeBench v6 上使用了 131 题的 train/test 同题（50% 公开测试反馈）设定，后续研究亦指出该设定偏重同域样本效率而非跨题泛化。因此本项目进行三算法横评时，建议**让 `GRPO`、`OPD/OPSD`、`SDPO` 共享完全相同的去污染训练 Prompt 池（例如 `10K` 或 `24K` 规模）**，并在独立隔离的基准上测泛化。
2. **明确 OPD 路线二选一**：
   - 若具备多卡显存部署同系列强教师（如 `Qwen3-32B -> Qwen3-8B` / `Qwen2.5-Coder-32B -> 7B`），走典型 **OPD**；
   - 若单机显存受限无法同时加载 32B 教师，可走 **OPSD**（单模型将 Ground-truth 解作为特权上下文），但须明确其前提是训练集需配备高质量参考解。
3. **步数与计算预算对齐**：鉴于 `SDPO`（声称 $4\times$ 生成效率超越 GRPO）与 `OPD`（声称 $7\times\text{--}10\times$ 样本效率优势）均显著快于稀疏奖励 `GRPO`，横评时建议同时记录**相同优化步数 / 相同生成 Token 预算 / 相同 Wall-clock 时间**三条收敛曲线，而非只看单一终点快照。

---

## 六、规则奖励、测试用例与代码执行沙箱设计

### 6.1 测试用例构造与防作弊划分
- **来源**：优先直接复用 `KodCode-V1`（`pytest`）、`AceCode-87K`（平均 16 个单测）与 `DeepCoder`（`TACO-Verified`）的已验证测试用例；仅对无单测的补充题使用“输入生成 + 参考解互验（rStar-Coder 风格）”合成。
- **防 Reward Hacking 划分**：对多测试题，可显式区分「执行反馈测试子集」（用于提供失败样例/报错文本）与「隐含完整判分测试集」（或训练后评测用完整测试），避免模型退化为硬编码特判公开样例。

### 6.2 规则奖励与结构化文本反馈设计
- **GRPO 规则奖励**：
  - 主方案参照 `DeepCoder` 采用**严格二值奖励**：所有单元测试全部通过且无超时/异常给 `1.0`，否则 `0.0`（可选格式违规惩罚或空输出惩罚；另可将 `AceCoder` 的“测试通过率连续奖励”作为备选对照）。
- **SDPO 丰富文本反馈模板**：
  - 从沙箱提取标准化反馈：`[状态类型]`（SyntaxError / RuntimeError / AssertionError / Timeout）+ `[核心 Traceback]` + `[首个失败用例: Input / Expected / Actual]`（严格截断至固定长度，如 $\le 512\text{--}1024$ tokens，防止长报错撑爆 Self-Teacher 的 `max_prompt`）。

### 6.3 代码生成与执行沙箱环境
- **首选方案：`bytedance/SandboxFusion`**
  - 开源仓库：`https://github.com/bytedance/SandboxFusion`
  - 依据：`verl` 官方生态原生集成该沙箱服务，支持高达 20 种编程语言与容器/FaaS 隔离；可将高 CPU 负载的测试执行卸载至独立沙箱服务，配合超时、内存限制与进程隔离，杜绝 RL Rollout 不可信代码破坏宿主机环境。
- **单机轻量备选**：独立 Docker 容器池 + `pytest` + Python `resource` 内存/CPU 时间限制（绝对禁止直接在宿主机裸跑 `exec()`）。

---

## 七、评估与评测体系（完全对标顶会基准）

### 7.1 三维防污染基准组合

| 评测基准 | 顶会/开源出处 | 核心考察能力 | 采用该基准的代表工作 |
| --- | --- | --- | --- |
| **LiveCodeBench (v5 / v6)** | ICLR (`livecodebench`) | 竞赛级算法设计与长程推理（按发布时间防污染） | `DeepCoder`、`rStar-Coder`、`SDPO`、`OpenCodeReasoning` |
| **EvalPlus（HumanEval+ & MBPP+）** | NeurIPS (`evalplus/evalplus`) | 基础函数级编程与 80× 增强边界测试鲁棒性 | `CodeDPO`、`AceCoder`、`KodCode` |
| **BigCodeBench（Complete / Instruct / Hard）** | ICLR (`bigcode-project/bigcodebench`) | 真实 Python 生态库调用与复杂工程指令遵循 | `AceCoder`、`KodCode` |

> **关键防偏置作用**：引入 `BigCodeBench` 可防止模型在竞赛刷题 RL 后过拟合 `stdin/stdout` 格式而丧失日常函数库调用与软件工程代码能力。

### 7.2 评测协议与过程诊断指标

- **生成采样协议**：对于长推理（CoT）检查点，统一参照 `SDPO` 与 `DeepSeek-R1` 惯例采用 `temperature = 0.6, top_p = 0.95`，每题采样 `n = 8` 或 `16` 次计算无偏 `Pass@1`（即 `avg@K`）并同时汇报 `Pass@K` 观测能力上界；对于非长推理对比分支可同时补充 Greedy（`temp = 0.0`）结果。
- **过程诊断指标**（用于深度误差分析）：
  1. 平均生成长度与截断比例（Overlong Truncation Rate）；
  2. 训练期间策略熵（Policy Entropy）演化曲线；
  3. 失败案例错误分布（Syntax / Runtime / Assertion / Time Limit Exceeded）。

---

## 八、数据侧优化方法与消融实验设计（Before vs After）

在确定对比 `GRPO`、`OPD`、`SDPO` 的基础上，围绕**「训练前数据筛选与难度课程优化」**设计一组高信息量的可控消融实验，直接引用 `DeepCoder`、`DAPO`、`LIMR` 与 `Polaris` 的核心思想：

### 8.1 数据优化方案（Before vs After）

- **对照组（Before — 未优化基线数据池）**：
  - 从去污染验证池随机抽取 $N$ 道题（如 `10K` 或 `24K`），不区分难度、不做初始模型能力匹配、也不做高难/易题剔除。
- **实验组（After — 离线难度过滤 + 可学性筛选 + 课程调度）**：
  1. **离线难度标定**（参照 `DeepCoder` 离线过滤与 `Polaris` 难度分布估算）：使用阶段二产出的统一起点模型 $M_{\text{init}}$ 对候选池每题预采样 $K = 8$ 次并过沙箱测算实测通过率 $p_i \in [0, 1]$；
  2. **剔除零信息量简单题与弱测脏题**：移除 $p_i = 1.0$（模型已完全掌握、在 GRPO 下零方差且易引发过拟合的题）以及单元测试数量过少（如 $< 3$ 个单测易被猜测绕过）的低质量题；
  3. **可学性/难度带划分与课程排布**（参照 `LIMR` arXiv:2502.11886 精选高学习影响样本与 `Polaris` 难度课程）：按难度由浅入深或重点保留处于“能力边界带（$0 < p_i < 1$）”的题目，并单独标注出“全错高难题（$p_i = 0$）”。

### 8.2 跨算法消融亮点设计

建议运行一组 **2（数据：Before 随机池 vs After 难度过滤优化池） $\times$ 3（算法：GRPO vs OPD vs SDPO）** 对比矩阵（若资源紧张，可先对 GRPO 与 SDPO 完整跑通，或用子集对比）：
- **验证假说 1（GRPO 效率增益）**：在过滤掉 $p_i = 1$ 与噪声题后，GRPO 是否能在更少数据（如仿 `LIMR` 以约 $15\%\text{--}20\%$ 精选子集）和更少训练步数下追平甚至超越全量随机集？
- **验证假说 2（Zero-Pass 难题突破机制差异，重点洞察）**：当数据池专门包含或保留一批 $p_i = 0$（全错）高难题时：
  - `GRPO` 因组内全 0 奖励、优势函数全 0，预期难以从该区学到信号；
  - `SDPO` 借助沙箱返回的失败 Traceback/断言文本，以及 `OPD` 借助教师 Token 级概率反馈，是否能在 $p_i = 0$ 难题上产生显著高于 `GRPO` 的转化率？
- **可选第二消融（面向 SDPO 文本反馈质量）**：原始冗长未清洗报错 vs 提炼后“报错类型 + 首个失败样例”结构化精简反馈模板，验证反馈信噪比对 SDPO 性能与 Token 显存开销的影响。

---

## 九、参考文献与开源项目索引

### 9.1 算法与机制核心文献
1. **SDPO**：*Reinforcement Learning via Self-Distillation* (Hübotter et al., 2026) — [arXiv:2601.20802](https://arxiv.org/abs/2601.20802) | GitHub: [lasgroup/SDPO](https://github.com/lasgroup/SDPO)
2. **OPSD**：*Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models* (2026) — [arXiv:2601.18734](https://arxiv.org/abs/2601.18734) | GitHub: [ConstantWangheng/OPSD](https://github.com/ConstantWangheng/OPSD)
3. **OPD 开源实现与机制分析**：
   - Thinking Machines Lab On-Policy Distillation 实践与 `verl` 实现：[HJSang/OPSD_OnPolicyDistillation](https://github.com/HJSang/OPSD_OnPolicyDistillation)
   - *Rethinking On-Policy Distillation of Large Language Models: Phenomenology, Mechanism, and Recipe* — GitHub: [Thinking-Space/Rethinking-OPD](https://github.com/Thinking-Space/Rethinking-OPD)
   - 专题整理库：[thinkwee/AwesomeOPD](https://github.com/thinkwee/AwesomeOPD) / [nick7nlp/Awesome-LLM-On-Policy-Distillation](https://github.com/nick7nlp/Awesome-LLM-On-Policy-Distillation)
4. **DAPO**：*DAPO: An Open-Source LLM Reinforcement Learning System at Scale* — [arXiv:2503.14476](https://arxiv.org/abs/2503.14476)
5. **DeepCoder**：Agentica / UC Berkeley (`GRPO+`, 24K 题-测集) — Dataset: `agentica-org/DeepCoder-Preview-Dataset`（框架：`rLLM`）

### 9.2 数据合成、SFT、DPO 与测试生成文献
6. **KodCode**：*KodCode: A Diverse, Challenging, and Verifiable Synthetic Dataset for Coding* (ACL 2025) — GitHub: [KodCode-AI/kodcode](https://github.com/KodCode-AI/kodcode)
7. **AceCoder**：*AceCoder: Acing Coder RL via Automated Test-Case Synthesis* — [arXiv:2502.01718](https://arxiv.org/abs/2502.01718) | GitHub: [TIGER-AI-Lab/AceCoder](https://github.com/TIGER-AI-Lab/AceCoder)
8. **rStar-Coder**：*rStar-Coder: Scaling Competitive Code Reasoning with a Large-Scale Verified Dataset* — GitHub: [microsoft/rStar](https://github.com/microsoft/rStar)
9. **OpenCodeReasoning / OCR-II**：NVIDIA（Hugging Face `nvidia/OpenCodeReasoning`）
10. **CodeDPO**：*CodeDPO: Aligning Code Models with Self Generated and Verified Source Code* (ACL 2025)
11. **PLUM**：*PLUM: Improving Code LMs with Execution-Guided On-Policy Preference Learning Driven By Synthetic Test Cases* — GitHub: [research4pan/Plum](https://github.com/research4pan/Plum)
12. **Magicoder**：*Magicoder: Empowering Code Generation with OSS-Instruct* (ICML) — GitHub: [codefuse-ai/Magicoder](https://github.com/codefuse-ai/Magicoder)
13. **SelfCodeAlign**：*SelfCodeAlign: Self-Alignment for Code Generation* (NeurIPS) — GitHub: [bigcode-project/selfcodealign](https://github.com/bigcode-project/selfcodealign)

### 9.3 数据优化消融、框架、沙箱与评测基准
14. **LIMR**：*LIMR: Less is More for RL Scaling* (Li et al., 2025) — [arXiv:2502.11886](https://arxiv.org/abs/2502.11886)
15. **Polaris**：Polaris Post-Training Recipe（离线难度分布估算与 Mirror-J 课程调度）
16. **训练框架**：[verl-project/verl](https://github.com/verl-project/verl)
17. **代码执行沙箱**：[bytedance/SandboxFusion](https://github.com/bytedance/SandboxFusion)
18. **评测基准**：
    - *LiveCodeBench: Holistic and Contamination Free Evaluation of Large Language Models for Code* (ICLR)
    - [evalplus/evalplus](https://github.com/evalplus/evalplus)（HumanEval+ / MBPP+）
    - [bigcode-project/bigcodebench](https://github.com/bigcode-project/bigcodebench)（BigCodeBench）