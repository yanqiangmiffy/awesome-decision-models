# Awesome Decision Models [![Awesome](https://awesome.re/badge.svg)](https://awesome.re)

[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

> [English](README.md) | **中文**

一个跨范式的**决策模型（Decision Models）**精选总导航仓库——全面打通 **System One（类型化、非自回归概率决策模型）**、**System Two（大模型规划、博弈与策略推理）**、**序贯决策模型（RL、Decision Transformer、扩散规划器与世界模型）** 以及 **定量与企业决策体系（因果 ML、多臂老虎机、运筹优化、决策专注学习 DFL、GBDT 与 DMN 规则引擎）**。

---

## 四大范式全景对比

GitHub 上现有的决策类列表往往只聚焦单一技术分支。本仓库将四大决策范式统一梳理，方便研究者与工程师在完整决策技术栈中横向比较与选型：

| 范式 | 代表模型 / 方法 | 输出契约 | 典型延迟 | 最适场景 |
|---|---|---|---|---|
| **1. System One / 类型化决策模型** | Jev、Kev、Cloudflare Clef、OpenAI Decisions API、Gemini Decisions | 单次前向推理（不生成文本），返回 `Noul` / `Choice` / `Score` 校准概率分布 | 毫秒级 | Agent 安全护栏、工具调用门控、高并发路由、评分量表打分、SQL 内联分类 |
| **2. System Two / LLM 慢思考决策** | 决策微调 LLM、MCTS/ToT 规划器、博弈与多智能体 LLM | 深度规划路径、多步推理动作、谈判策略与多准则权衡 | 秒级 | 复杂任务规划、多准则权衡、策略博弈、经济与政策仿真 |
| **3. 序贯决策与 RL 基础模型** | Decision Transformer、扩散规划器、世界模型、Offline RL、VLA | 连续/离散动作轨迹与闭环控制策略 | 毫秒级 – 秒级 | 机器人控制、自动驾驶决策规划、长程交互环境 |
| **4. 定量、因果与企业决策体系** | Bandits/OPE、Uplift/因果 RL、DFL（Predict-then-Optimize）、OR 求解器、GBDT、DMN | 最优资源分配、干预策略、可审计确定性业务规则 | 亚毫秒级 – 秒级 | 定价与增长实验、供应链组合优化、强合规企业决策引擎 |

---

## 按目标快速导航

- **搭建低延迟 Agent 护栏、意图路由或自动化打分？** 直达 [类型化与 System One 决策模型](#2-类型化与-system-one-决策模型) 与 [运行时、SDK 与 Agent 集成](#6-运行时sdk-与-agent-集成)。
- **追踪最新 Jev 与 System One 学术论文（2026 年 9–12 月）？** 直达 [Jev 与 System One 类型化决策模型论文](#jev-与-system-one-类型化决策模型论文-2026)。
- **研究 LLM 规划、博弈论、概率校准或多智能体理性？** 直达 [大模型决策、规划与策略推理](#3-大模型决策规划与策略推理)。
- **聚焦 RL、Decision Transformer、扩散规划、世界模型或自动驾驶/具身控制？** 直达 [序贯决策、强化学习与世界模型](#4-序贯决策强化学习与世界模型)。
- **关注因果决策、多臂老虎机、组合优化或企业规则引擎？** 直达 [定量决策、因果推断与运筹优化](#5-定量决策因果推断与运筹优化)。

---

## 目录

1. [基础概念与范式分类](#1-基础概念与范式分类)
2. [类型化与 System One 决策模型](#2-类型化与-system-one-决策模型)
3. [大模型决策、规划与策略推理](#3-大模型决策规划与策略推理)
4. [序贯决策、强化学习与世界模型](#4-序贯决策强化学习与世界模型)
5. [定量决策、因果推断与运筹优化](#5-定量决策因果推断与运筹优化)
6. [运行时、SDK 与 Agent 集成](#6-运行时sdk-与-agent-集成)
7. [典型应用场景与落地案例](#7-典型应用场景与落地案例)
8. [评测基准、榜单与评估体系](#8-评测基准榜单与评估体系)
9. [精选里程碑论文](#9-精选里程碑论文)
10. [关联 Awesome 列表与社区](#10-关联-awesome-列表与社区)

---

## 1. 基础概念与范式分类

### 类型化（System One）决策模型的核心原语
与逐 Token 自回归生成文本的传统 LLM 不同，**类型化决策模型**接收当前状态（文本、JSON、图像或多模态输入）以及显式声明的类型化问题，在单次前向推理中并行评估固定候选空间，围绕三大核心原语（由 `/v1/systemone` 协议普及）输出经过校准的概率分布：
- **`Noul`** — 二元真值判断，输出某一断言或条件成立的概率。
- **`Choice`** — 离散多选，输出预定义选项集合上的校准概率分布。
- **`Score`** — 序数评分，按给定评分量表输出等级或连续分值。

### 核心综述与入门阅读
- [Awesome-Decision-Science](https://github.com/valeman/Awesome-Decision-Science) `综述` `书籍` — 决策科学综合资源库，涵盖定量决策理论、认知偏差、假设检验、课程、论文与开源库。
- [A Survey on Large Language Model-Based Game Agents](https://arxiv.org/abs/2404.02039) `论文` `ACM CSUR` — 系统梳理单智能体与多智能体在博弈环境中的策略决策方法（[配套论文库](https://github.com/git-disl/awesome-LLM-game-agent-papers)）。
- [Decision-Focused Learning: Foundations, State of the Art, Benchmark and Future Opportunities](https://arxiv.org/abs/2307.13565) `论文` `JAIR` — 端到端融合预测模型与带约束优化求解器的权威综述（[配套论文库](https://github.com/FinJun/Awesome-DFL-papers)）。
- [Learning to Model the World: A Survey of World Models in AI](https://github.com/JiahuaDong/Awesome-World-Models) `综述` — 系统覆盖 RL、生成式、隐空间与对象级世界模型在规划控制中的应用。

---

## 2. 类型化与 System One 决策模型

### 主流托管 API 与开源权重家族

| 模型 / 平台 | 形态 | 核心特点 | 入口 |
|---|---|---|---|
| **TypeSafe AI Jev** | `托管 API` | 开创 System One 范式与 `/v1/systemone` 协议（`Noul` / `Choice` / `Score`），专注低延迟非自回归概率决策。 | [typesafe.ai](https://typesafe.ai) |
| **Kev** | `开源权重` `Apache-2.0` | 基于 Qwen 基座构建的开源决策模型家族，自带兼容 `/v1/systemone` 的本地推理服务端，支持私有部署与微调。 | [jaredpalmer/kev](https://github.com/jaredpalmer/kev) |
| **Mapika Decider** | `开源权重` `多模态` | 2B–31B（含视觉版）非自回归开源决策模型家族，沿用 `Choice` / `Score` / `Noul` 三原语单次前向输出校准概率，支持 CUDA、MPS 与 CPU。 | [Mapika/decider](https://github.com/Mapika/decider) |
| **imajev** | `开源权重` `多模态` | 2B / 4B / 9B 开放多模态决策模型，读取照片、业务记录与文本并带显式不确定拒答以便转人工复核（`imajev-4b` 在 JevBench v1.4.2.2 91 个模型中排名第一）。 | [mohit67890/imajev](https://github.com/mohit67890/imajev) |
| **SonicDecision** | `开源权重` `JEPA` | 63.5–327.3 MiB 超紧凑多语言 System-1 决策路由模型家族（Nano/Pro/Ultra，Pure-JEPA 架构，A100 上 Nano P50 延迟 9.35 ms），支持置信度不足升级 System-2 并提供 5 语言 SDK。 | [agentex-ai/SonicDecision](https://github.com/agentex-ai/SonicDecision) |
| **GLiDE** | `开源权重` `论文` | 0.4B–27B Qwen 混合架构决策模型，移除全注意力层因果掩码实现上下文-问题-选项双向交互，并由推理教师模型蒸馏训练。 | [arXiv:2611.26509](https://arxiv.org/abs/2611.26509) |
| **LEV** | `开源权重` `论文` | 循环决策模型（"快慢结合思考"），在不生成文本的前提下按问题难度动态循环 Transformer 层数。 | [arXiv:2610.20951](https://arxiv.org/abs/2610.20951) |
| **SII-Decision (InnerJev)** | `开源权重` `论文` | 4B / 27B 中英双语决策模型，采用 Reasoning-to-Readout 自蒸馏训练，随 JEVal 基准一同发布。 | [arXiv:2610.03935](https://arxiv.org/abs/2610.03935) |
| **Nullspan** | `开源权重` `论文` | 双引擎编码器框架，零输出 Token 完成单次前向抽取、校准拒答及树隔离 8K 类型化决策。 | [arXiv:2612.12539](https://arxiv.org/abs/2612.12539) |
| **SenseNova-Decision (4B)** | `开源权重` `多模态` | 商汤开源的 4B 轻量多模态决策与定位模型，支持文本、图像与视频单步非自回归输出结构化分类、检测框与时间定位。 | [OpenSenseNova/SenseNova-Decision](https://github.com/OpenSenseNova/SenseNova-Decision) |
| **vLLM-SR Mobius-1** | `开源权重` `在线体验` | vLLM Semantic Router 推出的开源基础决策模型系列，单次前向处理文本、图像与 PDF，面向 Mixture-of-Models 路由、槽位决策与校准评分。 | [vLLM-SR Playground](https://app.vllm-sr.ai/playground?tab=one) |
| **THX-03 Lite** | `开源权重` `多模态` | HAL-X AI 的 2B 决策模型，支持文本、图片与 PDF（`Choice`、`Score`、`Noul`、边界框），附本地 `/v1/systemone` 服务端；可按需标出答案所依据的句子，或说明文中没有依据。 | [HAL-X-AI/THX-03-Lite](https://huggingface.co/HAL-X-AI/THX-03-Lite) |
| **RSI-Jev** | `开源权重` `RSI` | 由 Shanghua Gao 发起的递归自我改进（RSI）开源研究项目：由自主 AI 智能体提出假设、预注册预测并自动迭代训练多模态 System One 决策模型，支持按 Transformer 层深度动态调节推理算力。 | [Shanghua-Gao/RSI-Jev](https://github.com/Shanghua-Gao/RSI-Jev) |
| **Cloudflare Clef / Clef-flash** | `开源权重` `Workers AI` | 基于 27B 架构的多模态决策模型，支持文本、JSON、图像与视频输入，兼容 Jev API 协议。 | [Cloudflare](https://www.cloudflare.com) |
| **OpenAI Decisions API** | `托管 API` | 原生 `/openai/v1/decisions` 接口，面向条件校验、Agent 动作路由及文本/图像量表评分，返回结构化概率。 | [OpenAI](https://openai.com) |
| **Gemini Decisions (1 & 2)** | `托管 API` | Google 多模态决策接口，支持文本、PDF、音频、图像与视频输入，在毫秒级返回置信度分数与离散选择。 | [Google AI](https://blog.google) |
| **decisionmodels.io** | `托管 API` `本地运行` | 兼容 `/v1/systemone` 的托管与路由平台（含 EU 及 P2P 节点），并提供本地开源执行工具 `dm-local`。 | [decisionmodels.io](https://decisionmodels.io) |

*(社区持续追踪的新兴开源决策权重与训练套件还包括 **DecideAnything** ([Ritvik19/DecideAnything](https://github.com/Ritvik19/DecideAnything))、**NanoJev**、**Laya**、**OpenDecider**、**AnyJev**、**REAX** 以及 Nvidia **Nemotron Decision** 系列。)*

### System One 与 Jev 专题目录
- [AnotiaWang/awesome-decision-models](https://github.com/AnotiaWang/awesome-decision-models) `精选` — 类型化 / System One 决策模型核心目录，涵盖托管 API、开源模型、运行时、SDK、护栏、基准与论文。
- [andyrewlee/awesome-system-one](https://github.com/andyrewlee/awesome-system-one) `精选` — System One 模型全景目录，收录开源/托管方案、Agent 工具与基准（配套检索站 [system-one-models.com](https://system-one-models.com)）。
- [cobanov/awesome-jev](https://github.com/cobanov/awesome-jev) `生态` — 大规模来源核实的 Jev 生态索引（1,700+ 条目），覆盖应用、SDK、护栏及主流 Agent 框架集成。
- [OmniJev/awesome-jev-gallery](https://github.com/OmniJev/awesome-jev-gallery) `案例` `评测` — Jev 与 System One 社区画廊，记录开源复现项目、基准与独立评测结果。
- [yibie/awesome-jev](https://github.com/yibie/awesome-jev) `生态` — Jev 应用、SDK、MCP 工具、护栏与开源复现社区雷达。
- [wh000wh000/awesome-jev-live](https://github.com/wh000wh000/awesome-jev-live) `生态` — 实时追踪 Jev 生态新项目与复现的动态列表。
- [BeatAPI/awesome-jev](https://github.com/BeatAPI/awesome-jev) `生态` — 聚焦 Jev 工具链、SDK、MCP 集成与安全护栏的社区目录。

---

## 3. 大模型决策、规划与策略推理

### LLM 决策与组合优化综合目录
- [Awesome-llms-labs/awesome-decisions-llms](https://github.com/Awesome-llms-labs/awesome-decisions-llms) `精选` `CI 校验` — 全面梳理大模型决策：决策微调模型、博弈策略推理、多准则决策（MCDM）、偏差/校准与理性、辩论/搜索、预测市场与评测基准。
- [123penny123/Awesome-LLM-RL](https://github.com/123penny123/Awesome-LLM-RL) `论文` `代码` — 融合 LLM/VLM 基础模型与强化学习的决策研究，覆盖奖励模型、世界模型、规划架构与数据集。
- [ai4co/awesome-fm4co](https://github.com/ai4co/awesome-fm4co) `论文` — 基础模型求解组合优化（FM4CO）与运筹决策资源库。

### 任务规划、搜索与符号推理
- [Quester-one/Awesome-LLM-Planning](https://github.com/Quester-one/Awesome-LLM-Planning) `综述` `论文` — 系统整理 LLM 规划方法：外部模块增强、搜索遍历优化、工作流引导、任务分解、符号验证与自我纠错。
- [AGI-Edgerunners/LLM-Planning-Papers](https://github.com/AGI-Edgerunners/LLM-Planning-Papers) `论文` — 广受引用的 LLM 规划能力与推理模型必读论文清单。
- [wll199566/Awesome-LLM-Planning-Capability](https://github.com/wll199566/Awesome-LLM-Planning-Capability) `论文` — 聚焦 PlanGenLLMs、形式化验证与基于模型的任务规划。
- [samkhur006/awesome-llm-planning-reasoning](https://github.com/samkhur006/awesome-llm-planning-reasoning) `论文` `基准` — 覆盖策略规划、自动决策、WebArena/Natural Plan 基准、拍卖竞技场与推理局限。
- [Masoudjafaripour/Awesome-LLM-Planning-Spatial-Reasoning](https://github.com/Masoudjafaripour/Awesome-LLM-Planning-Spatial-Reasoning) `论文` — 空间推理以及 LLM/VLM 与 MCTS、RRT、A* 经典搜索算法融合的路径规划。
- [jindongli-Ai/A-Survey-on-LLM-Symbolic-Reasoning](https://github.com/jindongli-Ai/A-Survey-on-LLM-Symbolic-Reasoning) `综述` — LLM 符号推理、逻辑构建与形式化决策机制。
- [AL-377/Awesome-LLM-Reasoning-Techniques](https://github.com/AL-377/Awesome-LLM-Reasoning-Techniques) `论文` — CoT、自我纠错等支撑复杂策略智能体的推理增强技术。

### 博弈论、谈判与多智能体决策
- [git-disl/awesome-LLM-game-agent-papers](https://github.com/git-disl/awesome-LLM-game-agent-papers) `综述` `论文` — 带标签分类的 LLM 博弈智能体论文库，覆盖谈判、协作、对抗与博弈基准（ALYMPICS、MAgIC）。
- [Wenyueh/game_theory](https://github.com/Wenyueh/game_theory) `代码` `论文` — 引导 LLM 求解纳什均衡与理性谈判的博弈论工作流（*Game-Theoretic LLMs*）。
- [richardblythman/awesome-multi-agent-systems](https://github.com/richardblythman/awesome-multi-agent-systems) `精选` — 多智能体 LLM 系统库，专设博弈论（理性、竞价、合作）与经济金融板块。
- [taichengguo/LLM_MultiAgents_Survey_Papers](https://github.com/taichengguo/LLM_MultiAgents_Survey_Papers) `综述` — LLM 多智能体通信、协作规划与群体决策综述论文集。
- [kyegomez/awesome-multi-agent-papers](https://github.com/kyegomez/awesome-multi-agent-papers) `论文` — 多智能体框架与社会/经济仿真论文（如 *LLM Economist*、*Sotopia-RL*）。
- [js-lee-AI/awesome-llm-agent-papers](https://github.com/js-lee-AI/awesome-llm-agent-papers) `论文` — 200+ 篇分类论文，涵盖规划、记忆、工具使用与多智能体协作。
- [Paitesanshi/LLM-Agent-Survey](https://github.com/Paitesanshi/LLM-Agent-Survey) `综述` — 自主智能体综述库，梳理画像、记忆、规划与动作决策模块。

### 行为仿真、经济学与市场预测决策
- [FreedomIntelligence/Awesome-Economic-World-Models](https://github.com/FreedomIntelligence/Awesome-Economic-World-Models) `精选` — 经济世界模型（EWM），研究有限理性 LLM 智能体在制度、市场与资源约束下的交易与决策。
- [Persdre/awesome-llm-human-simulation](https://github.com/Persdre/awesome-llm-human-simulation) `论文` — LLM 模拟人类行为决策、行为经济学与理性决策对齐。
- [LLMQuant/awesome-trading-agents](https://github.com/LLMQuant/awesome-trading-agents) `工具` `MCP` — 金融与预测市场决策智能体开源项目、MCP 服务器与 Agent Skills。
- [hanlulong/awesome-ai-for-economists](https://github.com/hanlulong/awesome-ai-for-economists) `工具` — 经济学 AI 工具链、数据库 MCP（FRED/World Bank/IMF）、宏观建模与政策预测工作流。
- [TROUBADOUR000/Awesome-Agentic-Time-Series](https://github.com/TROUBADOUR000/Awesome-Agentic-Time-Series) `论文` — 基于智能体循环的时序预测与动态决策流水线。

---

## 4. 序贯决策、强化学习与世界模型

### Decision Transformer 与序列建模
- [opendilab/awesome-decision-transformer](https://github.com/opendilab/awesome-decision-transformer) `精选` — Decision Transformer 变体、条件序列建模求解离线 RL 的权威论文与代码库。
- [hammer-wang/Awesome-Transformers-for-Sequential-Decision-Making](https://github.com/hammer-wang/Awesome-Transformers-for-Sequential-Decision-Making) `论文` — 梳理 Decision Transformer、Trajectory Transformer、RL Transformer 稳定化与世界模型。
- [kzl/decision-transformer](https://github.com/kzl/decision-transformer) `代码` — 论文 *Decision Transformer: Reinforcement Learning via Sequence Modeling* 官方实现。

### 扩散模型与流模型规划 / RL
- [opendilab/awesome-diffusion-model-in-rl](https://github.com/opendilab/awesome-diffusion-model-in-rl) `精选` — 扩散模型用于轨迹规划（Diffuser、Decision Diffuser）、策略优化（Diffusion-QL）与序贯决策。
- [AquaHorseM/Awesome-Diffusion-Flow-RL](https://github.com/AquaHorseM/Awesome-Diffusion-Flow-RL) `论文` — 基于扩散模型与流模型的 RL、奖励优化与机器人控制决策。
- [showlab/Awesome-Robotics-Diffusion](https://github.com/showlab/Awesome-Robotics-Diffusion) `论文` — 面向机器人操作、导航与规划的 Diffusion Policy 清单。
- [Josh00-Lu/DiffusionVeteran](https://github.com/Josh00-Lu/DiffusionVeteran) `代码` `论文` — *What Makes a Good Diffusion Planner for Decision Making?* 实证分析与代码库。
- [cloneofsimo/planning-with-diffusion-tutorial](https://github.com/cloneofsimo/planning-with-diffusion-tutorial) `教程` — 扩散模型轨迹规划精简实战教程。

### 离线强化学习与序贯控制
- [hanjuku-kaso/awesome-offline-rl](https://github.com/hanjuku-kaso/awesome-offline-rl) `精选` — 离线强化学习（Offline RL）算法、论文与开源库专库。
- [linhlpv/awesome-offline-to-online-RL-papers](https://github.com/linhlpv/awesome-offline-to-online-RL-papers) `论文` — 离线预训练到在线交互微调的 RL 决策论文集。
- [jiachenli94/Awesome-Decision-Making-Reinforcement-Learning](https://github.com/jiachenli94/Awesome-Decision-Making-Reinforcement-Learning) `论文` `代码` — 决策规划、运动规划、轨迹预测、深度 RL 与逆强化学习（IRL）。
- [benchflow-ai/awesome-rl](https://github.com/benchflow-ai/awesome-rl) `精选` — 面向 LLM、Agentic RL、验证机制与长程决策环境的 RL 资源。
- [JiwenJ/Awesome-RL](https://github.com/JiwenJ/Awesome-RL) `精选` — 综合 RL 目录，涵盖经典 RL、离线 RL、多智能体 RL、机器人学习与世界模型。
- [corl-team/CORL](https://github.com/corl-team/CORL) `代码` — 高质量单文件 SOTA Offline RL 算法实现库。

### 世界模型与基于模型的强化学习（MBRL）
- [JiahuaDong/Awesome-World-Models](https://github.com/JiahuaDong/Awesome-World-Models) `综述` — *Learning to Model the World* 伴随仓库，覆盖 RL、生成式、隐空间与对象级世界模型。
- [sun254667/awesome-world-models](https://github.com/sun254667/awesome-world-models) `精选` — 交互式世界模型、World Action Models (WAM)、VLA 融合、MBRL 与仿真基准。
- [opendilab/awesome-model-based-RL](https://github.com/opendilab/awesome-model-based-RL) `精选` — MBRL、隐动力学建模、规划控制与世界模型环境。
- [LMD0311/Awesome-World-Model](https://github.com/LMD0311/Awesome-World-Model) `论文` — 面向自动驾驶与机器人控制的世界模型清单。
- [chaytonmin/Awesome-Papers-World-Models-Autonomous-Driving](https://github.com/chaytonmin/Awesome-Papers-World-Models-Autonomous-Driving) `论文` — 自动驾驶生成式仿真、视觉预测与安全 RL 论文库。

### 自动驾驶与具身智能（VLA）决策
- [ys-qu/Awesome-Reinforcement-Learning-for-Autonomous-Driving](https://github.com/ys-qu/Awesome-Reinforcement-Learning-for-Autonomous-Driving) `精选` — 结合 RL、VLM 与世界模型的自动驾驶安全决策控制。
- [opendilab/awesome-end-to-end-autonomous-driving](https://github.com/opendilab/awesome-end-to-end-autonomous-driving) `精选` — 端到端感知-预测-规划一体化自动驾驶架构。
- [Emiyalzn/Awesome-Vehicle-Planning](https://github.com/Emiyalzn/Awesome-Vehicle-Planning) `论文` — 车辆运动规划、轨迹生成与交互场景推理。
- [autonomousdrivingkr/Awesome-Autonomous-Driving](https://github.com/autonomousdrivingkr/Awesome-Autonomous-Driving) `精选` — 自动驾驶综合目录，含决策、规划、控制、RL 与基础模型专题。
- [FANnn100/Awesome-Survey-on-Foundation-Models-for-RL-Robotics](https://github.com/FANnn100/Awesome-Survey-on-Foundation-Models-for-RL-Robotics) `综述` — 统一基础模型、RL、扩散策略与机器人规划的综述汇总。
- [GT-RIPL/Awesome-LLM-Robotics](https://github.com/GT-RIPL/Awesome-LLM-Robotics) `精选` — LLM 与多模态基础模型用于机器人交互式决策。
- [ai4s-research/awesome-vision-language-action](https://github.com/ai4s-research/awesome-vision-language-action) `精选` — Vision-Language-Action (VLA) 架构、基准与数据集。
- [keon/awesome-physical-ai](https://github.com/keon/awesome-physical-ai) `精选` — Physical AI（VLA + 世界模型 + 物理世界 RL）。
- [jonyzhang2023/awesome-embodied-vla-va-vln](https://github.com/jonyzhang2023/awesome-embodied-vla-va-vln) `精选` — 具身智能 VLA、视觉-动作（VA）与视觉-语言导航（VLN）。
- [MengyangGao/Awesome-Robotics-Embodied-AI](https://github.com/MengyangGao/Awesome-Robotics-Embodied-AI) `精选` — 机械臂操作、抓取与端到端 VLA 基础模型。
- [zchoi/Awesome-Embodied-Robotics-and-Agent](https://github.com/zchoi/Awesome-Embodied-Robotics-and-Agent) `精选` — 具身智能体、LLM/VLM 融合与 VLA 路线图。
- [openvla/openvla](https://github.com/openvla/openvla) `开源权重` — 开源通用机器人视觉-语言-动作（VLA）决策模型。

---

## 5. 定量决策、因果推断与运筹优化

### 因果决策与增益建模（Uplift）
- [JackHCC/Awesome-Uplift-Model](https://github.com/JackHCC/Awesome-Uplift-Model) `精选` — 增益模型算法、工业界因果干预决策场景与经典书籍。
- [libo-huang/Awesome-Causal-Reinforcement-Learning](https://github.com/libo-huang/Awesome-Causal-Reinforcement-Learning) `精选` — 因果强化学习（CRL），融合因果推断、离策略评估（OPE）、Bandits 与序贯决策。
- [rguo12/awesome-causality-algorithms](https://github.com/rguo12/awesome-causality-algorithms) `论文` — 因果发现、处理效应估计以及面向决策的策略学习算法。
- [matteocourthoud/awesome-causal-inference](https://github.com/matteocourthoud/awesome-causal-inference) `精选` — 因果推断课程、教材、开源工具与论文基础库。

### 多臂老虎机、在线实验与 OPE
- [g0ulash/awesome-bandits](https://github.com/g0ulash/awesome-bandits) `精选` — 多臂老虎机（MAB）经典书籍、技术博客与软件库。
- [sahin/awesome-ab-testing](https://github.com/sahin/awesome-ab-testing) `精选` — 统计实验与 A/B 测试工具、文章与资料库。
- [dojinkimm/awesome-ab-testing](https://github.com/dojinkimm/awesome-ab-testing) `工程` — Uber、Grab 等大厂大规模实验决策平台架构案例。
- [st-tech/zr-obp](https://github.com/st-tech/zr-obp) `代码` `基准` — ZOZO 开源的 Open Bandit Pipeline，提供上下文老虎机与离策略评估（OPE）标准基准。
- [fidelity/mabwiser](https://github.com/fidelity/mabwiser) `代码` — 支持并行化的 Python 上下文多臂老虎机库。
- [VowpalWabbit/vowpal_wabbit](https://github.com/VowpalWabbit/vowpal_wabbit) `代码` — 高性能在线学习、主动学习与上下文老虎机引擎。

### 运筹优化（OR）、ML4CO、DFL 与多准则决策（MCDA）
- [SirMore/Awesome-Operations-Research](https://github.com/SirMore/Awesome-Operations-Research) `精选` — 运筹学求解器、建模语言（PuLP、Pyomo、JuMP、MiniZinc）、书籍与数据集。
- [ebrahimpichka/awesome-optimization](https://github.com/ebrahimpichka/awesome-optimization) `精选` — 凸优化、离散/组合优化、线性/非线性规划、动态规划与约束规划工具集。
- [Thinklab-SJTU/awesome-ml4co](https://github.com/Thinklab-SJTU/awesome-ml4co) `论文` — 机器学习求解组合优化（TSP、JSSP、VRP、混合整数规划 MIP）。
- [FinJun/Awesome-DFL-papers](https://github.com/FinJun/Awesome-DFL-papers) `论文` `代码` — 决策专注学习（Predict-then-Optimize）：KKT 梯度、SPO+ 代理损失与免求解器 DFL。
- [paulgrigas/SmartPredictThenOptimize](https://github.com/paulgrigas/SmartPredictThenOptimize) `代码` — SPO+（Smart Predict-then-Optimize）官方开源实现。
- [Valdecy/pyDecision](https://github.com/Valdecy/pyDecision) `代码` — 覆盖广泛的 Python 多准则决策（MCDA/MCDM）方法库（AHP、ANP、TOPSIS、ELECTRE、PROMETHEE）。
- [scikit-criteria/scikit-criteria](https://github.com/scikit-criteria/scikit-criteria) `代码` — 基于科学计算生态的 MCDA/MCDM 决策矩阵与排序库。

### 经典决策树 / GBDT 与企业决策引擎（DMN）
- [benedekrozemberczki/awesome-decision-tree-papers](https://github.com/benedekrozemberczki/awesome-decision-tree-papers) `论文` — 分类、回归与决策树经典及前沿论文与实现。
- [benedekrozemberczki/awesome-gradient-boosting-papers](https://github.com/benedekrozemberczki/awesome-gradient-boosting-papers) `论文` — 梯度提升与自适应提升顶会论文集。
- [jxucoder/awesome-gradient-boosting-machines](https://github.com/jxucoder/awesome-gradient-boosting-machines) `工具` — 现代 GBDT 生态与概率分布扩展（XGBoostLSS、LightGBMLSS、PGBM、GPBoost）。
- [szilard/awesome-GBMs](https://github.com/szilard/awesome-GBMs) `基准` — 主流 GBDT 工具库的速度与内存对比基准。
- [ishandutta2007/Awesome-Decision-Automation-Platform](https://github.com/ishandutta2007/Awesome-Decision-Automation-Platform) `企业级` — 开源与 SaaS 决策自动化平台、BRMS 与 OMG DMN 引擎（Drools、GoRules Zen、Camunda、Flowable）。
- [aks-builds/awesome-rule-engines](https://github.com/aks-builds/awesome-rule-engines) `企业级` — 业务规则引擎、前向/后向链推理引擎、DSL 与决策表库。

---

## 6. 运行时、SDK 与 Agent 集成

- [jaredpalmer/kev](https://github.com/jaredpalmer/kev) `运行时` `开源权重` — 开源决策模型本地 `/v1/systemone` 兼容推理服务端与训练栈。
- [sqwishai/ippon](https://github.com/sqwishai/ippon) `运行时` `macOS` `MCP` — 面向 Apple Silicon 的本地决策模型推理引擎（M5 Pro 上 100-token 文本最快 15 ms、10 秒音频 39 ms、1 MP 图片 249 ms），内置 MCP 服务并支持接入 Claude Code、Codex、Cursor、Pi 与 Hermes。
- [JevAgentHarness/JevAgentHarness](https://github.com/JevAgentHarness/JevAgentHarness) `调度框架` `基准` — 开源智能体调度框架、DecisionGym 环境与 `AgentDecision-0.8B/4B` 模型，支持基于置信度阈值的决策模型与 LLM 协同控制。
- [Shanghua-Gao/RSI-Jev](https://github.com/Shanghua-Gao/RSI-Jev) `RSI` `训练循环` — 由自主 AI 研究智能体驱动的递归自我改进（RSI）开源训练与实验闭环，持续迭代开源 System One 决策模型并公开成败实验记录。
- [jkrup/jeveryword](https://github.com/jkrup/jeveryword) `工具库` `信息抽取` — 基于 TypeSafe Jev 构建的 JS/Node.js 库与 Agent 技能，实现零幻觉逐字字段抽取、PII 敏感信息检测与带字符偏移及置信度的精确引用。
- [mizchi/jev-lint](https://github.com/mizchi/jev-lint) `代码检查` `CI` — 结合 `ast-grep` 与 Jev 校准概率的语义级代码检查器，捕获语法解析器无法发现的命名、注释与逻辑文字问题（支持 TypeSafe 与 OpenRouter API）。
- [vLLM-SR Playground](https://app.vllm-sr.ai/playground?tab=one) `路由器` `在线体验` — vLLM Semantic Router 交互式平台，支持在线体验 Mobius-1 等 System One 决策模型在多模型路由中的表现。
- [decisionmodels.io](https://decisionmodels.io) `运行时` `API` — 统一 `/v1/systemone` 路由 API 与本地开源模型运行器 `dm-local`。
- [cobanov/awesome-jev](https://github.com/cobanov/awesome-jev) `集成` — 汇集将类型化决策模型接入 LangChain、Pydantic AI、LiteLLM、Composio、Effect、BAML 与 browser-use 的 SDK 与中间件。
- [system-one-models.com](https://system-one-models.com) `门户` — `awesome-system-one` 配套可检索目录，覆盖运行时、SDK 与托管服务。
- [madewithjev.com](https://madewithjev.com) `案例` — 基于类型化决策模型构建的社区应用与 Agent 中间件展示墙。

---

## 7. 典型应用场景与落地案例

| 应用场景 | 主力范式 | 典型架构与参考入口 |
|---|---|---|
| **Agent 安全护栏与工具门控** | System One | 在执行敏感工具调用前，以影子模式或同步门控调用 `Noul` / `Choice` 检查提示注入与合规策略（见 [awesome-decision-models](https://github.com/AnotiaWang/awesome-decision-models)、[awesome-jev](https://github.com/cobanov/awesome-jev)）。 |
| **意图分发与模型路由** | System One + Bandits | 基于校准难度与置信度，实现毫秒级请求分类与大小模型动态路由（见 [SonicDecision](https://github.com/agentex-ai/SonicDecision)、[vLLM-SR](https://app.vllm-sr.ai/playground?tab=one)）。 |
| **量表打分与轨迹评估** | System One / LLM | 用确定性校准 `Score` 原语替代冗长的 LLM-as-a-Judge 文本生成，大幅降本提速。 |
| **精确文本抽取与 PII 检测** | System One | 基于词索引选择实现零幻觉逐字引用、字段抽取与 PII 识别，直接返回字符偏移与置信度（见 [jkrup/jeveryword](https://github.com/jkrup/jeveryword)、[Nullspan](https://arxiv.org/abs/2612.12539)）。 |
| **语义代码检查与审计** | System One | 结合 AST 选择器与校准概率决策，在本地开发与 CI 中自动检查命名、注释与代码逻辑一致性（见 [mizchi/jev-lint](https://github.com/mizchi/jev-lint)）。 |
| **金融交易与预测市场** | LLM + 定量决策 | 多智能体市场分析、定价预测与自动化执行（[LLMQuant/awesome-trading-agents](https://github.com/LLMQuant/awesome-trading-agents)、[Awesome-Economic-World-Models](https://github.com/FreedomIntelligence/Awesome-Economic-World-Models)）。 |
| **自动驾驶与机器人控制** | 序贯 RL / VLA | 端到端轨迹规划、安全 RL 与视觉-语言-动作控制（[awesome-end-to-end-autonomous-driving](https://github.com/opendilab/awesome-end-to-end-autonomous-driving)、[awesome-vision-language-action](https://github.com/ai4s-research/awesome-vision-language-action)）。 |
| **供应链优化与合规规则** | OR / DFL / DMN | 运筹排程、因果增益投放与可审计企业决策表（[Awesome-DFL-papers](https://github.com/FinJun/Awesome-DFL-papers)、[Awesome-Decision-Automation-Platform](https://github.com/ishandutta2007/Awesome-Decision-Automation-Platform)）。 |

---

## 8. 评测基准、榜单与评估体系

### 概率校准与类型化决策基准
- [ProbabilityBench](https://arxiv.org/abs/2610.17016) `基准` `论文` — *Model Evaluation and Calibration with Exact Ground-Truth Uncertainty*（Dai 等，2026）；基于精确样本级贝叶斯真值概率与 KL 散度评估模型不确定性校准能力。
- [JEVal](https://arxiv.org/abs/2610.03935) `基准` `双语` — 包含 11,257 条中英双语样本、覆盖 36 个数据集与 10 大应用领域，系统评测通用决策模型的局部可靠性、概率校准与长程工作流组合能力。
- [JevAdvBench](https://arxiv.org/abs/2609.31142) `基准` `鲁棒性` — 专门面向 Jev 风格类型化决策模型的对抗鲁棒性评测基准。
- [Decision Models 能力评测](https://arxiv.org/abs/2611.32368) `基准` `双语` — 覆盖 9 大业务任务套件（路由、分流、工具选择等）的 1,000 条中英双语评测集，衡量准确率、输出合法率与延迟。
- [AgentDecisionBench & DecisionGym](https://arxiv.org/abs/2610.21412) `基准` `智能体` — 来自 [JevAgentHarness](https://github.com/JevAgentHarness/JevAgentHarness) 的端到端智能体决策基准与仿真环境，覆盖从单点决策到在线 Agent 控制的全链路评测。
- [SWE-Decision](https://huggingface.co/datasets/uchicagobooth/SWE-Decision) `数据集` `软目标` — 芝加哥大学布斯商学院（Giulio Frey & Kawin Ethayarajh）发布的 1,700 万+ 样本大规模决策数据集，提供概率分布软标签用于软交叉熵训练与校准，覆盖代码测试通过预测与多 LLM 路由两大软件工程决策任务。
- **JevBench / JevBench-Open 与 Decision Indexes** `榜单` — 评估 System One 决策模型准确率、输出合法性、概率校准与延迟的生态榜单（被 [LEV](https://arxiv.org/abs/2610.20951)、[Releasing the Inner Jev](https://arxiv.org/abs/2610.17205) 采用，并由 [awesome-decision-models](https://github.com/AnotiaWang/awesome-decision-models)、[OmniJev/awesome-jev-gallery](https://github.com/OmniJev/awesome-jev-gallery) 与 [decisionmodels.io](https://decisionmodels.io) 持续索引）。

### 博弈、策略与规划评测基准
- [GTBench](https://arxiv.org/abs/2402.12348) `基准` `论文` — 跨完全/不完全信息、确定性/随机性博弈环境，系统揭示大模型策略推理短板。
- **规划与多智能体评测套件** — 收录 *WebArena*、*Natural Plan*、*ALYMPICS*、*MAgIC*、*GameBench* 与 *ForecastArena* 等基准（见 [Awesome-llms-labs/awesome-decisions-llms](https://github.com/Awesome-llms-labs/awesome-decisions-llms)、[Quester-one/Awesome-LLM-Planning](https://github.com/Quester-one/Awesome-LLM-Planning) 与 [git-disl/awesome-LLM-game-agent-papers](https://github.com/git-disl/awesome-LLM-game-agent-papers)）。

### 老虎机、OPE 与树模型基准
- [st-tech/zr-obp](https://github.com/st-tech/zr-obp) `基准` — 离策略评估（OPE）与上下文多臂老虎机标准数据集与评测器。
- [szilard/awesome-GBMs](https://github.com/szilard/awesome-GBMs) `基准` — 主流 GBDT 框架耗时与内存占用对比评测。

---

## 9. 精选里程碑论文

### Jev 与 System One 类型化决策模型论文 (2026)

自 TypeSafe AI 于 2026 年 9 月发布 **Jev** 以来，学术界围绕 System One / 类型化决策模型（Typed Decision Models, TDMs）在模型架构、概率校准审计、裁判/护栏替代与智能体控制方向迅速产出一批前沿论文：

#### 模型架构、训练方法与开源复现
- **2026.12** — *Nullspan: Single-Pass Grounded Extraction, Calibrated Abstention, and Tree-Isolated 8K Typed Decisions with Zero Output Tokens* [`论文`](https://arxiv.org/abs/2612.12539) — 开源双引擎编码器框架，无需自回归 JSON 生成即可单次前向完成有据抽取、校准拒答与树隔离 8K 类型化决策。
- **2026.12** — *Beyond Decodability: Visual-JEV for Auditing Frozen Multimodal Decisions* [`论文`](https://arxiv.org/abs/2612.03252) — 将 JEV 范式拓展至多模态视觉-语言模型，借助候选打分头与空间干预在不解码文本的情况下审计冻结 VLM 的决策机制。
- **2026.11** — *GLiDE: A Fast, Calibrated Decision Model Distilled from Reasoning Teachers* — Sahibzada Allahyar et al. [`论文`](https://arxiv.org/abs/2611.26509) — 提出 0.4B–27B 决策模型家族，移除全注意力层因果掩码以实现上下文-问题-选项双向交互，并通过推理教师模型软目标蒸馏兼顾速度与推理质量。
- **2026.11** — *Small Heads, Strong Decisions: A Controlled Study of Typed-Decision Models* — Ritvik Rastogi & Elvis Saravia (DAIR.AI) [`论文`](https://arxiv.org/abs/2611.15592) [`代码`](https://github.com/Ritvik19/DecideAnything) [`HF`](https://huggingface.co/dair-ai) — 对类型化决策模型的输出头与架构设计做受控消融研究（开源项目 *DecideAnything*），证明强基座配合轻量读出头即可达到复杂 TDM 的决策表现。
- **2026.11** — *Extending Reasoning in Typed Decision Models via Looping* [`论文`](https://arxiv.org/abs/2611.07736) — 在类型化决策模型内部引入轻量隐空间循环，不生成任何文本即可针对难题动态扩展测试时算力。
- **2026.10** — *LEV: Thinking Fast and Deep with Looped Decision Models* — Dingjie Song et al. [`论文`](https://arxiv.org/abs/2610.20951) — 通过循环 Transformer 层并联合训练各步候选评估，配合阈值早停器在 JevBench 上按需权衡深度与延迟。
- **2026.10** — *Releasing the Inner Jev: A Simple Recipe for Open Decision Models* — Jonathan Geuter [`论文`](https://arxiv.org/abs/2610.17205) — 展示开源指令微调 LLM 如何通过简洁的字母 Token 读出与轻量训练配方达到 Jev 级表现（基于 JevBench-Open 评测）。
- **2026.10** — *LLM-as-Jev: LLMs Are Already Jev-Style Decision Models — When and How to Fine-Tune Them* — Yinheng Li et al. [`论文`](https://arxiv.org/abs/2610.02076) — 系统研究通用 LLM 开箱即用的 Jev 风格决策能力，并总结何时及如何进行微调。
- **2026.10** — *AnyJev Technical Report* — Jiamu Zhang et al. (Nokia / 腾讯混元 / 港理工) [`论文`](https://arxiv.org/abs/2610.00831) — 通过单次 Prefill 从预训练指令模型读取类型化决策，并用循环轮换与标签先验消除修正选项位置偏差，全程免梯度更新。

#### 评测基准、概率校准与可信度审计
- **2026.12** — *When Can You Trust a Jev Probability? Typed Decision Models as Measurements* [`论文`](https://arxiv.org/abs/2612.07552) — 从「将概率视为形式化测量」视角剖析 SFT/RL 目标、过度自信、温度缩放与 Brier-score 奖励对 Jev 概率校准的影响。
- **2026.11** — *Decision Models: An Introduction and Capability Evaluation* — Rongtao Zhang & Mingjing Qi [`论文`](https://arxiv.org/abs/2611.32368) — 在 9 大业务任务套件的 1,000 条中英双语样本上评测 11 种决策模型配置的准确率、输出合法率与请求延迟。
- **2026.11** — *Can the Confidence and Decisions of System 1 Models Be Trusted? An Explainability and Perturbation Audit of Jev-Style Decision Models* [`论文`](https://arxiv.org/abs/2611.12521) — 在输入扰动下审计 Jev 风格模型的统计校准度、对数几率忠实性与事后可解释性。
- **2026.11** — *Beyond Ranking: Are Decision Models Calibrated Relevance Scorers?* [`论文`](https://arxiv.org/abs/2611.11480) — 检验 Jev 与开源决策模型作为信息检索逐点相关性打分器相对人类标注者的概率校准表现。
- **2026.10** — *ProbabilityBench: Model Evaluation and Calibration with Exact Ground-Truth Uncertainty* — Dai et al. [`论文`](https://arxiv.org/abs/2610.17016) — 引入精确样本级不确定性真值，以 KL 散度严格评测概率决策校准能力。
- **2026.10** — *General Decision Models: Benchmarking and Insights Beyond Jev* — Feiyu Duan et al. (复旦 / 上海创智学院) [`论文`](https://arxiv.org/abs/2610.03935) — 提出含 11,257 条双语样本的 **JEVal** 基准，剖析概率虚高与多步误差累积瓶颈，并推出自蒸馏开源模型 `SII-Decision-4B/27B`（*InnerJev*）。
- **2026.09** — *Evaluating and Benchmarking the System One Model Jev* — Tobias Deußer [`论文`](https://arxiv.org/abs/2609.37647) — 针对 TypeSafe AI System One 模型 Jev 的早期系统化基准评测。
- **2026.09** — *Typed Decision Models: An Early Evidence Audit and Evaluation Checklist* — Lijuan Tang et al. [`论文`](https://arxiv.org/abs/2609.32160) — 对 Jev 发布后首批类型化决策模型文献进行证据审计并提出评测核查清单。
- **2026.09** — *JevAdvBench*（Jev 风格决策模型对抗鲁棒性基准）[`论文`](https://arxiv.org/abs/2609.31142) — 系统评测 Jev 风格类型化决策模型在对抗扰动下的鲁棒性。

#### LLM-as-a-Judge 替代、安全护栏、检索推荐与级联路由
- **2026.12** — *Large Decision Model and JEV as Recommender System: A Diagnostic Perspective* [`论文`](https://arxiv.org/abs/2612.36042) — 从诊断视角评估三款大决策模型在序列推荐、对话推荐与生成式推荐中的零样本表现，系统揭示其增益边界与失效原因。
- **2026.12** — *J2List: Two-Level Listwise Scoring with JEV for Long-Document Reranking* — Minghan Li & Eric Gaussier (ECIR 2027) [`论文`](https://arxiv.org/abs/2612.29110) — 基于 JEV 的免训练两级列表式长文档重排框架（内层期望相关性证据抽取 + 外层跨文档比较），在 TREC DL19/DL23 上达到 0.759 / 0.481 nDCG@10，并将 DL19 请求量与输入 Token 分别降低 97.4% 与 57.3%。
- **2026.12** — *Confidence-Routed Cascades From Encoders to Large Language Models for Fast Detection of Unsafe and Jailbreak Prompts* [`论文`](https://arxiv.org/abs/2612.24715) — 提出本地编码器初筛 + 低置信度路由至 JEV 的两级安全级联架构，优化越狱检测的延迟与成本。
- **2026.11** — *Jev as an LLM Safety Guardrail: An Empirical Study of Input Filtering, Selective Output Review, and Over-Refusal* — Olivia Cognetti & Bhaskar Krishnamachari [`论文`](https://arxiv.org/abs/2611.08845) — 实证研究 Jev 用于概率输入过滤、选择性输出复核以及过度拒答权衡。
- **2026.11** — *To Jev or Not to Jev: When Can System-1 Decision Models Replace LLM Judges?* — Shreyas Subramanian [`论文`](https://arxiv.org/abs/2611.00505) — 在 JudgeBench 与 RewardBench 上量化 System-1 决策模型低成本替代生成式 LLM 裁判的适用边界。
- **2026.09** — *JEV as a Judge for Agent Trace Security: An Empirical Comparison with Generative LLM Judges* — Zhiqiang Wang & Yichao Gao [`论文`](https://arxiv.org/abs/2609.34862) — 对比 JEV 与生成式 LLM 裁判在 Agent 执行轨迹事后安全分类任务中的表现。
- **2026.09** — *JEV-as-a-Judge: Accept When Confident, Escalate When Unsure* — Yubo Li et al. [`论文`](https://arxiv.org/abs/2609.26550) — 提出基于置信度路由的决策裁判：高置信直接采纳，不确定样本自动升级交由推理大模型复判。

#### 智能体控制、记忆系统与具身导航
- **2026.12** — *JevAgent: Bringing Decision Models into Agent Systems* — Tao Zhang et al. [`论文`](https://arxiv.org/abs/2612.26255) [`HF`](https://huggingface.co/papers/2612.26255) — 将视觉-语言模型的词表头替换为线性决策头，经监督适配与强化学习微调后单次前向选择下一步动作，在 BALROG 与 AndroidControl 等交互与移动端 GUI 基准上实现低延迟与高步级准确率。
- **2026.12** — *Action Decision Models for Computer Use* — Zixian Ma et al. [`论文`](https://arxiv.org/abs/2612.11711) — 让 Teacher 提前观察候选动作的未来轨迹并将前瞻决策能力蒸馏给仅看当前状态的 Student；仅需复用 Actor 隐藏层表征的 4M 参数决策头即可匹敌独立 4B 决策模型，且同一决策模型统一支持 Test-Time Scaling、DPO 与 Online RL。
- **2026.11** — *Think Once, Act Fast: Cost-Effective Recursive Self-Improvement for Decision Model Harness* — Siqi Lai, Haitao Li & Hao Liu [`论文`](https://arxiv.org/abs/2611.22432) — 将低延迟 Jev 动作选择与异步 System-2 LLM 结合，构建低成本递归自改进 Agent 调度框架。
- **2026.11** — *System 1 Agents: A Method for Local, Reliable and Fast Agentic AI* [`论文`](https://arxiv.org/abs/2611.21053) — 将工具 Schema 与请求编译为多选决策查询，由单次前向决策模型驱动免文本生成的本地智能体。
- **2026.11** — *AgenticJevNav: Agentic Object Search and Navigation via Event-Driven Verification* [`论文`](https://arxiv.org/abs/2611.19912) — 将目标导向规划与 Jev 事件触发校验结合，用于稳健的机器人目标搜索与导航。
- **2026.10** — *JevAgentHarness: Benchmarking, Deploying and Training Decision Models That Share Control with LLMs* — Kunlun Zhu et al. (UIUC / Princeton / Google) [`论文`](https://arxiv.org/abs/2610.21412) [`代码`](https://github.com/JevAgentHarness/JevAgentHarness) — 提出 **AgentDecisionBench** 与 **DecisionGym**，构建基于轨迹拟合置信度阈值的决策模型/LLM 协同控制框架，并基于智能体真实错误状态训练开源模型（`AgentDecision-0.8B/4B`）。
- **2026.09** — *REFLEX with Jev for Efficient Selective Control in LLM Agents* — Tiantong Wu et al. [`论文`](https://arxiv.org/abs/2609.26532) — 将 Jev 作为快速类型化决策层，在需要时按需回退至慢思考推理以实现高效智能体选择性控制。
- **2026.09** — *Jev-Mem: System-One-Controlled Agentic Memory for Efficient AI Agents* — Dongming Jiang et al. [`论文`](https://arxiv.org/abs/2609.23986) — 提出由 System-One 决策路由驱动的 Agent 记忆控制器，大幅降低记忆读写开销。

### 跨范式基础里程碑论文
- **2024** — *A Survey on Large Language Model-Based Game Agents* — Hu et al. (ACM CSUR) [`论文`](https://arxiv.org/abs/2404.02039) [`列表`](https://github.com/git-disl/awesome-LLM-game-agent-papers) — 全面总结 LLM 智能体在协作、对抗与策略博弈中的架构与挑战。
- **2024** — *GTBench: Uncovering the Strategic Reasoning Limitations of LLMs via Game-Theoretic Evaluations* — Duan et al. [`论文`](https://arxiv.org/abs/2402.12348) — 系统评估大模型在博弈论环境下的理性与策略推理边界。
- **2023** — *Decision-Focused Learning: Foundations, State of the Art, Benchmark and Future Opportunities* — Mandi et al. (JAIR) [`论文`](https://arxiv.org/abs/2307.13565) [`列表`](https://github.com/FinJun/Awesome-DFL-papers) — 统一预测建模与下游带约束优化的决策专注学习权威综述。
- **2022** — *Planning with Diffusion for Flexible Behavior Synthesis* — Janner et al. (ICML) [`论文`](https://arxiv.org/abs/2205.09991) — 提出 **Diffuser**，将长程轨迹规划转化为迭代去噪生成过程。
- **2021** — *Decision Transformer: Reinforcement Learning via Sequence Modeling* — Chen et al. (NeurIPS) [`论文`](https://arxiv.org/abs/2106.01345) [`代码`](https://github.com/kzl/decision-transformer) — 将离线强化学习转化为回报条件的自回归序列建模问题。

---

## 10. 关联 Awesome 列表与社区

为避免重复造轮子，本仓库按方向精选收录各细分领域最具代表性的 `awesome-*` 列表，方便按需深挖：

- **类型化 / System One：** [AnotiaWang/awesome-decision-models](https://github.com/AnotiaWang/awesome-decision-models) · [cobanov/awesome-jev](https://github.com/cobanov/awesome-jev) · [andyrewlee/awesome-system-one](https://github.com/andyrewlee/awesome-system-one) · [OmniJev/awesome-jev-gallery](https://github.com/OmniJev/awesome-jev-gallery)
- **LLM 决策与规划：** [Awesome-llms-labs/awesome-decisions-llms](https://github.com/Awesome-llms-labs/awesome-decisions-llms) · [Quester-one/Awesome-LLM-Planning](https://github.com/Quester-one/Awesome-LLM-Planning) · [git-disl/awesome-LLM-game-agent-papers](https://github.com/git-disl/awesome-LLM-game-agent-papers) · [123penny123/Awesome-LLM-RL](https://github.com/123penny123/Awesome-LLM-RL)
- **RL、扩散规划与世界模型：** [opendilab/awesome-decision-transformer](https://github.com/opendilab/awesome-decision-transformer) · [opendilab/awesome-diffusion-model-in-rl](https://github.com/opendilab/awesome-diffusion-model-in-rl) · [opendilab/awesome-model-based-RL](https://github.com/opendilab/awesome-model-based-RL) · [JiahuaDong/Awesome-World-Models](https://github.com/JiahuaDong/Awesome-World-Models) · [hanjuku-kaso/awesome-offline-rl](https://github.com/hanjuku-kaso/awesome-offline-rl)
- **决策科学、因果与运筹优化：** [valeman/Awesome-Decision-Science](https://github.com/valeman/Awesome-Decision-Science) · [SirMore/Awesome-Operations-Research](https://github.com/SirMore/Awesome-Operations-Research) · [Thinklab-SJTU/awesome-ml4co](https://github.com/Thinklab-SJTU/awesome-ml4co) · [FinJun/Awesome-DFL-papers](https://github.com/FinJun/Awesome-DFL-papers) · [libo-huang/Awesome-Causal-Reinforcement-Learning](https://github.com/libo-huang/Awesome-Causal-Reinforcement-Learning)
- **树模型、GBDT 与企业 DMN：** [jxucoder/awesome-gradient-boosting-machines](https://github.com/jxucoder/awesome-gradient-boosting-machines) · [ishandutta2007/Awesome-Decision-Automation-Platform](https://github.com/ishandutta2007/Awesome-Decision-Automation-Platform) · [aks-builds/awesome-rule-engines](https://github.com/aks-builds/awesome-rule-engines)

---

## 参与贡献

非常欢迎提交 Pull Request 或通过 Issue 推荐优质资源！提交前请先阅读 [贡献指南 (CONTRIBUTING.md)](CONTRIBUTING.md)。

## 开源协议

本仓库基于 [Apache License 2.0](LICENSE) 开源。
