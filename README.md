# Awesome Decision Models [![Awesome](https://awesome.re/badge.svg)](https://awesome.re)

[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

> **English** | [中文](README_zh.md)

A curated, cross-paradigm hub of **Decision Models** — bridging **System One (typed, non-autoregressive probabilistic decision models)**, **System Two (LLM planning, game-theoretic & strategic reasoning)**, **Sequential Decision-Making (RL, Decision Transformers, Diffusion Planners & World Models)**, and **Quantitative / Enterprise Decisions (Causal ML, Bandits, Operations Research, DFL, GBDT & DMN)**.

---

## Paradigm Overview

Most repositories track only one slice of "decision models." This repository unifies all four major paradigms so researchers and engineers can compare trade-offs across the entire decision stack:

| Paradigm | Representative Models / Methods | Output Contract | Typical Latency | Best Fit |
|---|---|---|---|---|
| **1. System One / Typed Decision Models** | Jev, Kev, Cloudflare Clef, OpenAI Decisions API, Gemini Decisions | Calibrated probabilities over typed `Noul` / `Choice` / `Score` primitives (single forward pass, no text generation) | Milliseconds | Agent guardrails, tool-call gating, high-volume routing, rubric grading, inline SQL classification |
| **2. System Two / LLM Strategic Decisions** | Decision-tuned LLMs, MCTS/ToT planners, game-theoretic & multi-agent LLMs | Deliberative plans, actions, negotiations, structured multi-step reasoning | Seconds | Complex planning, multi-criteria trade-offs, strategic games, policy & economic simulation |
| **3. Sequential Decision & RL Models** | Decision Transformer, Diffusion Planners, World Models, Offline RL, VLA | Action trajectories & closed-loop control policies | Milliseconds – Seconds | Robotics, autonomous driving, continuous control, long-horizon interactive environments |
| **4. Quantitative, Causal & Enterprise Decisions** | Bandits/OPE, Uplift/Causal RL, DFL (Predict-then-Optimize), OR Solvers, GBDT, DMN | Optimal allocations, treatment policies, deterministic business rules | Sub-millisecond – Seconds | Pricing, growth/experimentation, supply chain/combinatorial optimization, regulated enterprise rules |

---

## Quick Start by Goal

- **Building low-latency agent guardrails, routers, or rubric evaluators?** Start with [Typed / System One Decision Models](#2-typed--system-one-decision-models) and [Runtimes & Integrations](#6-runtimes-sdks--agent-integrations).
- **Tracking the latest Jev & System One research papers (Sep–Dec 2026)?** Jump straight to [Jev & System One Papers](#jev--system-one-typed-decision-models-papers-2026).
- **Researching LLM planning, game theory, calibration, or multi-agent rationality?** Jump to [LLM Decision-Making & Strategic Reasoning](#3-llm-decision-making-planning--strategic-reasoning).
- **Working on RL, Decision Transformers, Diffusion Planning, World Models, or Embodied/AD control?** Jump to [Sequential Decision-Making & RL](#4-sequential-decision-making-rl--world-models).
- **Applying causal inference, bandits, combinatorial optimization, or business rule engines?** Jump to [Quantitative, Causal & Optimization Decisions](#5-quantitative-causal--optimization-based-decisions).

---

## Contents

1. [Foundations & Taxonomy](#1-foundations--taxonomy)
2. [Typed / System One Decision Models](#2-typed--system-one-decision-models)
3. [LLM Decision-Making, Planning & Strategic Reasoning](#3-llm-decision-making-planning--strategic-reasoning)
4. [Sequential Decision-Making, RL & World Models](#4-sequential-decision-making-rl--world-models)
5. [Quantitative, Causal & Optimization-Based Decisions](#5-quantitative-causal--optimization-based-decisions)
6. [Runtimes, SDKs & Agent Integrations](#6-runtimes-sdks--agent-integrations)
7. [Applications & Use Cases](#7-applications--use-cases)
8. [Benchmarks, Leaderboards & Evaluation](#8-benchmarks-leaderboards--evaluation)
9. [Selected Landmark Papers](#9-selected-landmark-papers)
10. [Related Awesome Lists & Communities](#10-related-awesome-lists--communities)

---

## 1. Foundations & Taxonomy

### Core Primitives of Typed ("System One") Decision Models
Unlike autoregressive LLMs that generate free-form tokens one by one, **typed decision models** take a state (text, JSON, images, or multimodal inputs) plus explicitly declared questions and evaluate fixed answer spaces in a single forward pass, returning calibrated probabilities across three canonical primitives (popularized by the `/v1/systemone` convention):
- **`Noul`** — Binary truth judgment / probability that a claim or condition holds.
- **`Choice`** — Calibrated probability distribution over a discrete, predefined set of options.
- **`Score`** — Numerical rating or level along an ordered rubric.

### Foundational Surveys & Reading Guides
- [Awesome-Decision-Science](https://github.com/valeman/Awesome-Decision-Science) `Survey` `Books` — Comprehensive collection covering quantitative decision theory, cognitive biases, hypothesis testing, courses, and open-source libraries.
- [A Survey on Large Language Model-Based Game Agents](https://arxiv.org/abs/2404.02039) `Paper` `ACM CSUR` — Systematic taxonomy of single-agent and multi-agent strategic decision-making in games ([companion list](https://github.com/git-disl/awesome-LLM-game-agent-papers)).
- [Decision-Focused Learning: Foundations, State of the Art, Benchmark and Future Opportunities](https://arxiv.org/abs/2307.13565) `Paper` `JAIR` — End-to-end integration of machine learning predictions with constrained decision optimization ([companion list](https://github.com/FinJun/Awesome-DFL-papers)).
- [Learning to Model the World: A Survey of World Models in AI](https://github.com/JiahuaDong/Awesome-World-Models) `Survey` — Comprehensive index of RL-based, generative, latent, and object-centric world models for planning and control.

---

## 2. Typed / System One Decision Models

### Major Hosted APIs & Open-Weight Model Families

| Model / Platform | Distribution | Key Characteristics | Reference |
|---|---|---|---|
| **TypeSafe AI Jev** | `Hosted API` | Pioneered the System One paradigm and `/v1/systemone` API contract (`Noul`, `Choice`, `Score`) for non-autoregressive probabilistic decisions. | [typesafe.ai](https://typesafe.ai) |
| **Kev** | `Open-Weight` `Apache-2.0` | Open-source family of decision models built on Qwen backbones with a drop-in local `/v1/systemone` server for self-hosting and fine-tuning. | [jaredpalmer/kev](https://github.com/jaredpalmer/kev) |
| **Mapika Decider** | `Open-Weight` `Multimodal` | 2B–31B (+ vision) non-autoregressive decision model family (`Choice`, `Score`, `Noul`) returning calibrated option probabilities in a single forward pass across CUDA, MPS, and CPU. | [Mapika/decider](https://github.com/Mapika/decider) |
| **imajev** | `Open-Weight` `Multimodal` | 2B / 4B / 9B multimodal decision models evaluating photos, records, and text with calibrated probabilities and explicit abstention for human escalation (`imajev-4b` ranked #1 on JevBench v1.4.2.2 across 91 models). | [mohit67890/imajev](https://github.com/mohit67890/imajev) |
| **SonicDecision** | `Open-Weight` `JEPA` | Ultra-compact (63.5–327.3 MiB; Nano/Pro/Ultra) calibrated multilingual System-1 decision routing models (Pure-JEPA, ~9.35 ms P50 on A100) with System-2 escalation and 5-language SDKs. | [agentex-ai/SonicDecision](https://github.com/agentex-ai/SonicDecision) |
| **GLiDE** | `Open-Weight` `Paper` | 0.4B–27B Qwen-hybrid decision models removing causal masking for bidirectional context-question-choice attention, distilled from reasoning teachers. | [arXiv:2611.26509](https://arxiv.org/abs/2611.26509) |
| **LEV** | `Open-Weight` `Paper` | Looped decision model ("thinking fast and deep") that dynamically adjusts transformer loop depth per query without text generation. | [arXiv:2610.20951](https://arxiv.org/abs/2610.20951) |
| **SII-Decision (InnerJev)** | `Open-Weight` `Paper` | 4B / 27B bilingual decision models trained via Reasoning-to-Readout Self-Distillation alongside the JEVal benchmark. | [arXiv:2610.03935](https://arxiv.org/abs/2610.03935) |
| **Nullspan** | `Open-Weight` `Paper` | Dual-engine encoder architecture for single-pass grounded extraction, calibrated abstention, and tree-isolated 8K typed decisions with zero output tokens. | [arXiv:2612.12539](https://arxiv.org/abs/2612.12539) |
| **SenseNova-Decision (4B)** | `Open-Weight` `Multimodal` | SenseTime's lightweight 4B multimodal decision and grounding model handling text, images, and video in a single non-autoregressive step to output classifications, bounding boxes, and temporal timestamps. | [OpenSenseNova/SenseNova-Decision](https://github.com/OpenSenseNova/SenseNova-Decision) |
| **vLLM-SR Mobius-1** | `Open-Weight` `Playground` | Open foundation decision model series from vLLM Semantic Router evaluating text, images, and PDFs in a single forward pass for Mixture-of-Models routing, slot decisions, and calibrated scoring. | [vLLM-SR Playground](https://app.vllm-sr.ai/playground?tab=one) |
| **THX-03 Lite** | `Open-Weight` `Multimodal` | HAL-X AI's 2B decision model for text, images, and PDFs (`Choice`, `Score`, `Noul`, bounding boxes) with a local `/v1/systemone` server; on request it marks the sentences an answer rests on or reports that there is no evidence. | [HAL-X-AI/THX-03-Lite](https://huggingface.co/HAL-X-AI/THX-03-Lite) |
| **RSI-Jev** | `Open-Weight` `RSI` | Recursively self-improving (RSI) open research project by Shanghua Gao where autonomous AI agents hypothesize, benchmark, and evolve System One multimodal decision models with layer-depth decision heads for adaptive compute effort. | [Shanghua-Gao/RSI-Jev](https://github.com/Shanghua-Gao/RSI-Jev) |
| **Cloudflare Clef / Clef-flash** | `Open-Weight` `Workers AI` | Multimodal 27B-architecture decision models accepting text, JSON, images, and video; compatible with the Jev API standard. | [Cloudflare](https://www.cloudflare.com) |
| **OpenAI Decisions API** | `Hosted API` | Native `/openai/v1/decisions` endpoint designed to check conditions, route agent actions, and score text/images against rubrics with structured probabilities. | [OpenAI](https://openai.com) |
| **Gemini Decisions (1 & 2)** | `Hosted API` | Google's multimodal decision APIs evaluating text, PDFs, audio, images, and video to return confidence scores and categorical choices in milliseconds. | [Google AI](https://blog.google) |
| **decisionmodels.io** | `Hosted API` `Local` | Jev-compatible `/v1/systemone` hosting/routing platform (including EU & P2P tiers) and `dm-local` for local open-weight execution. | [decisionmodels.io](https://decisionmodels.io) |

*(Additional emerging open-weight variants and training suites tracked across community directories include **DecideAnything** ([Ritvik19/DecideAnything](https://github.com/Ritvik19/DecideAnything)), **NanoJev**, **Laya**, **OpenDecider**, **AnyJev**, **REAX**, and Nvidia's **Nemotron Decision** series.)*

### Dedicated System One & Jev Directories
- [AnotiaWang/awesome-decision-models](https://github.com/AnotiaWang/awesome-decision-models) `Curated` — Flagship directory dedicated to typed / System One decision models, covering hosted APIs, open-weight models, runtimes, SDKs, guardrails, benchmarks, and papers.
- [andyrewlee/awesome-system-one](https://github.com/andyrewlee/awesome-system-one) `Curated` — Structured catalog of System One models, open/hosted alternatives, agent tools, and benchmarks (with searchable portal [system-one-models.com](https://system-one-models.com)).
- [cobanov/awesome-jev](https://github.com/cobanov/awesome-jev) `Ecosystem` — High-scale, source-backed directory (1,700+ entries) cataloging Jev applications, SDKs, guardrails, and framework integrations.
- [OmniJev/awesome-jev-gallery](https://github.com/OmniJev/awesome-jev-gallery) `Gallery` `Evals` — Community showcase documenting open-source reproductions, projects, benchmarks, and independent evaluations around Jev / System One.
- [yibie/awesome-jev](https://github.com/yibie/awesome-jev) `Ecosystem` — Community radar tracking Jev apps, SDKs, MCP tools, guardrails, and open-weight reproductions.
- [wh000wh000/awesome-jev-live](https://github.com/wh000wh000/awesome-jev-live) `Ecosystem` — Live-tracked index of Jev projects and reproductions.
- [BeatAPI/awesome-jev](https://github.com/BeatAPI/awesome-jev) `Ecosystem` — Curated list of Jev tools, SDKs, MCP integrations, and guardrails.

---

## 3. LLM Decision-Making, Planning & Strategic Reasoning

### Core LLM Decision-Making & Optimization Hubs
- [Awesome-llms-labs/awesome-decisions-llms](https://github.com/Awesome-llms-labs/awesome-decisions-llms) `Curated` `CI-Tested` — Comprehensive directory on how LLMs decide: decision-tuned models, game-theoretic reasoning, MCDM, bias/calibration/rationality, deliberation/search, prediction markets, and decision benchmarks.
- [123penny123/Awesome-LLM-RL](https://github.com/123penny123/Awesome-LLM-RL) `Papers` `Code` — Decision-making with foundation models (LLMs & VLMs) combined with RL, reward models, world models, planning architectures, and datasets.
- [ai4co/awesome-fm4co](https://github.com/ai4co/awesome-fm4co) `Papers` — Foundation Models for Combinatorial Optimization (FM4CO) and operational decision-making.

### Planning, Search & Symbolic Reasoning
- [Quester-one/Awesome-LLM-Planning](https://github.com/Quester-one/Awesome-LLM-Planning) `Survey` `Papers` — Systematic hub for LLM agent planning: external-module augmentation, search/traversal optimization, workflow-guided planning, decomposition, symbolic verification, and self-correction.
- [AGI-Edgerunners/LLM-Planning-Papers](https://github.com/AGI-Edgerunners/LLM-Planning-Papers) `Papers` — Widely referenced reading list dedicated exclusively to LLM planning capabilities and reasoning models.
- [wll199566/Awesome-LLM-Planning-Capability](https://github.com/wll199566/Awesome-LLM-Planning-Capability) `Papers` — PlanGenLLMs, formal verification, and model-based task planning.
- [samkhur006/awesome-llm-planning-reasoning](https://github.com/samkhur006/awesome-llm-planning-reasoning) `Papers` `Benchmarks` — Strategic planning, automated decision-making, benchmarks (WebArena, Natural Plan), auction arenas, and reasoning limitations.
- [Masoudjafaripour/Awesome-LLM-Planning-Spatial-Reasoning](https://github.com/Masoudjafaripour/Awesome-LLM-Planning-Spatial-Reasoning) `Papers` — Spatial reasoning and hybrid LLM/VLM path planning with classical search (MCTS, RRT, A*).
- [jindongli-Ai/A-Survey-on-LLM-Symbolic-Reasoning](https://github.com/jindongli-Ai/A-Survey-on-LLM-Symbolic-Reasoning) `Survey` — Symbolic reasoning, logical structuring, and formal decision-making mechanics in LLMs.
- [AL-377/Awesome-LLM-Reasoning-Techniques](https://github.com/AL-377/Awesome-LLM-Reasoning-Techniques) `Papers` — Chain-of-thought, self-correction, and reasoning enhancement methods supporting strategic agents.

### Game Theory, Negotiation & Multi-Agent Decisions
- [git-disl/awesome-LLM-game-agent-papers](https://github.com/git-disl/awesome-LLM-game-agent-papers) `Survey` `Papers` — Tagged literature list on LLM game agents, strategic interaction, negotiation, cooperation, and game-theoretic benchmarks (ALYMPICS, MAgIC).
- [Wenyueh/game_theory](https://github.com/Wenyueh/game_theory) `Code` `Paper` — Game-theoretic workflows guiding LLMs toward Nash equilibria and rational negotiation (*Game-Theoretic LLMs*).
- [richardblythman/awesome-multi-agent-systems](https://github.com/richardblythman/awesome-multi-agent-systems) `Curated` — Multi-agent LLM systems with dedicated sections on Game Theory (rationality, bidding, cooperation) and Economics & Finance.
- [taichengguo/LLM_MultiAgents_Survey_Papers](https://github.com/taichengguo/LLM_MultiAgents_Survey_Papers) `Survey` — Academic paper list covering multi-agent communication, planning, and collective decision-making.
- [kyegomez/awesome-multi-agent-papers](https://github.com/kyegomez/awesome-multi-agent-papers) `Papers` — Multi-agent architectures and social/economic simulations (e.g., *LLM Economist*, *Sotopia-RL*).
- [js-lee-AI/awesome-llm-agent-papers](https://github.com/js-lee-AI/awesome-llm-agent-papers) `Papers` — 200+ categorized papers covering planning, memory, tool use, and multi-agent coordination.
- [Paitesanshi/LLM-Agent-Survey](https://github.com/Paitesanshi/LLM-Agent-Survey) `Survey` — Survey repository on LLM-based autonomous agents (profiling, memory, planning, and action modules).

### Behavioral Simulation, Economics & Forecasting
- [FreedomIntelligence/Awesome-Economic-World-Models](https://github.com/FreedomIntelligence/Awesome-Economic-World-Models) `Curated` — Economic World Models (EWMs) with boundedly rational LLM agents operating under institutional, market, and resource constraints.
- [Persdre/awesome-llm-human-simulation](https://github.com/Persdre/awesome-llm-human-simulation) `Papers` — LLMs simulating human behavior, behavioral vs. rational decision-making alignment, and social/economic dynamics.
- [LLMQuant/awesome-trading-agents](https://github.com/LLMQuant/awesome-trading-agents) `Tools` `MCP` — Open-source agents, MCP servers, and skills for financial and prediction-market decision-making.
- [hanlulong/awesome-ai-for-economists](https://github.com/hanlulong/awesome-ai-for-economists) `Tools` — AI tools, economic database MCP servers (FRED, World Bank, IMF), macro-modeling, and policy forecasting workflows.
- [TROUBADOUR000/Awesome-Agentic-Time-Series](https://github.com/TROUBADOUR000/Awesome-Agentic-Time-Series) `Papers` — Agentic time-series forecasting and temporal decision pipelines.

---

## 4. Sequential Decision-Making, RL & World Models

### Decision Transformers & Sequence Modeling
- [opendilab/awesome-decision-transformer](https://github.com/opendilab/awesome-decision-transformer) `Curated` — Comprehensive index of Decision Transformer variants, conditional sequence modeling for offline RL, surveys, and codebases.
- [hammer-wang/Awesome-Transformers-for-Sequential-Decision-Making](https://github.com/hammer-wang/Awesome-Transformers-for-Sequential-Decision-Making) `Papers` — Decision Transformer, Trajectory Transformer, RL transformer stabilization, and world models.
- [kzl/decision-transformer](https://github.com/kzl/decision-transformer) `Code` — Official implementation of *Decision Transformer: Reinforcement Learning via Sequence Modeling*.

### Diffusion & Flow Models for Planning / RL
- [opendilab/awesome-diffusion-model-in-rl](https://github.com/opendilab/awesome-diffusion-model-in-rl) `Curated` — Diffusion models for trajectory planning (Diffuser, Decision Diffuser), policy optimization (Diffusion-QL), and sequential decision-making.
- [AquaHorseM/Awesome-Diffusion-Flow-RL](https://github.com/AquaHorseM/Awesome-Diffusion-Flow-RL) `Papers` — RL, reward optimization, and robot control using diffusion and flow models.
- [showlab/Awesome-Robotics-Diffusion](https://github.com/showlab/Awesome-Robotics-Diffusion) `Papers` — Diffusion policies for robotic manipulation, navigation, and planning.
- [Josh00-Lu/DiffusionVeteran](https://github.com/Josh00-Lu/DiffusionVeteran) `Code` `Paper` — Empirical analysis and codebase for *What Makes a Good Diffusion Planner for Decision Making?*.
- [cloneofsimo/planning-with-diffusion-tutorial](https://github.com/cloneofsimo/planning-with-diffusion-tutorial) `Tutorial` — Clean tutorial on trajectory planning with diffusion models.

### Offline RL & Sequential Control
- [hanjuku-kaso/awesome-offline-rl](https://github.com/hanjuku-kaso/awesome-offline-rl) `Curated` — Dedicated curated index of Offline RL algorithms, papers, and libraries.
- [linhlpv/awesome-offline-to-online-RL-papers](https://github.com/linhlpv/awesome-offline-to-online-RL-papers) `Papers` — Bridging static offline datasets with continuous online RL fine-tuning.
- [jiachenli94/Awesome-Decision-Making-Reinforcement-Learning](https://github.com/jiachenli94/Awesome-Decision-Making-Reinforcement-Learning) `Papers` `Code` — Decision-making, motion planning, trajectory prediction, deep RL, and inverse RL.
- [benchflow-ai/awesome-rl](https://github.com/benchflow-ai/awesome-rl) `Curated` — RL for LLMs, agentic RL, verification, and long-horizon decision-making environments.
- [JiwenJ/Awesome-RL](https://github.com/JiwenJ/Awesome-RL) `Curated` — Broad RL catalog spanning classical RL, offline RL, MARL, robot learning, and world models.
- [corl-team/CORL](https://github.com/corl-team/CORL) `Code` — Clean, single-file implementations of SOTA Offline RL algorithms.

### World Models & Model-Based RL
- [JiahuaDong/Awesome-World-Models](https://github.com/JiahuaDong/Awesome-World-Models) `Survey` — Companion list to *Learning to Model the World*, spanning RL, generative, latent, and object-centric world models.
- [sun254667/awesome-world-models](https://github.com/sun254667/awesome-world-models) `Curated` — Interactive world models, World Action Models (WAM), VLA integration, MBRL, benchmarks, and simulators.
- [opendilab/awesome-model-based-RL](https://github.com/opendilab/awesome-model-based-RL) `Curated` — Model-Based RL, latent dynamics, planning, control, and world model environments.
- [LMD0311/Awesome-World-Model](https://github.com/LMD0311/Awesome-World-Model) `Papers` — World models for autonomous driving and robotic control.
- [chaytonmin/Awesome-Papers-World-Models-Autonomous-Driving](https://github.com/chaytonmin/Awesome-Papers-World-Models-Autonomous-Driving) `Papers` — Generative driving simulators, visual forecasting, and safety-aware RL for AD.

### Autonomous Driving & Embodied / VLA Decision-Making
- [ys-qu/Awesome-Reinforcement-Learning-for-Autonomous-Driving](https://github.com/ys-qu/Awesome-Reinforcement-Learning-for-Autonomous-Driving) `Curated` — Safe AD decision-making and control via RL, VLMs, and world models.
- [opendilab/awesome-end-to-end-autonomous-driving](https://github.com/opendilab/awesome-end-to-end-autonomous-driving) `Curated` — End-to-end perception-prediction-planning autonomous driving architectures.
- [Emiyalzn/Awesome-Vehicle-Planning](https://github.com/Emiyalzn/Awesome-Vehicle-Planning) `Papers` — Vehicle motion planning, trajectory generation, and interactive scenario reasoning.
- [autonomousdrivingkr/Awesome-Autonomous-Driving](https://github.com/autonomousdrivingkr/Awesome-Autonomous-Driving) `Curated` — Comprehensive AD index with strong decision-making, planning, RL, and foundation-model sections.
- [FANnn100/Awesome-Survey-on-Foundation-Models-for-RL-Robotics](https://github.com/FANnn100/Awesome-Survey-on-Foundation-Models-for-RL-Robotics) `Survey` — Surveys unifying foundation models, RL, diffusion policies, and robotic planning.
- [GT-RIPL/Awesome-LLM-Robotics](https://github.com/GT-RIPL/Awesome-LLM-Robotics) `Curated` — LLMs and multimodal foundation models for interactive robotic decision-making.
- [ai4s-research/awesome-vision-language-action](https://github.com/ai4s-research/awesome-vision-language-action) `Curated` — Vision-Language-Action (VLA) architectures, benchmarks, and datasets.
- [keon/awesome-physical-ai](https://github.com/keon/awesome-physical-ai) `Curated` — Physical AI combining VLA systems, world models, and RL.
- [jonyzhang2023/awesome-embodied-vla-va-vln](https://github.com/jonyzhang2023/awesome-embodied-vla-va-vln) `Curated` — Embodied AI across VLA, Vision-Action (VA), and Vision-Language Navigation (VLN).
- [MengyangGao/Awesome-Robotics-Embodied-AI](https://github.com/MengyangGao/Awesome-Robotics-Embodied-AI) `Curated` — Manipulation, grasping, and end-to-end VLA foundation models.
- [zchoi/Awesome-Embodied-Robotics-and-Agent](https://github.com/zchoi/Awesome-Embodied-Robotics-and-Agent) `Curated` — Embodied agents, LLM/VLM integration, and VLA roadmaps.
- [openvla/openvla](https://github.com/openvla/openvla) `Open-Weight` — Open-source Vision-Language-Action model for generalist robot control.

---

## 5. Quantitative, Causal & Optimization-Based Decisions

### Causal Decision Making & Uplift Modeling
- [JackHCC/Awesome-Uplift-Model](https://github.com/JackHCC/Awesome-Uplift-Model) `Curated` — Uplift modeling algorithms, industrial causal ML decision scenarios, and books.
- [libo-huang/Awesome-Causal-Reinforcement-Learning](https://github.com/libo-huang/Awesome-Causal-Reinforcement-Learning) `Curated` — Causal RL bridging causal inference, off-policy evaluation (OPE), bandits, and sequential decisions.
- [rguo12/awesome-causality-algorithms](https://github.com/rguo12/awesome-causality-algorithms) `Papers` — Causal discovery, treatment effect estimation, and policy learning algorithms.
- [matteocourthoud/awesome-causal-inference](https://github.com/matteocourthoud/awesome-causal-inference) `Curated` — Courses, books, libraries, and papers on causal inference foundations.

### Multi-Armed Bandits, Online Experimentation & OPE
- [g0ulash/awesome-bandits](https://github.com/g0ulash/awesome-bandits) `Curated` — Multi-armed bandit books, blogs, and software libraries.
- [sahin/awesome-ab-testing](https://github.com/sahin/awesome-ab-testing) `Curated` — Statistical experimentation libraries, tools, and guides.
- [dojinkimm/awesome-ab-testing](https://github.com/dojinkimm/awesome-ab-testing) `Engineering` — Large-scale experimentation platform architecture case studies (e.g., Uber, Grab).
- [st-tech/zr-obp](https://github.com/st-tech/zr-obp) `Code` `Benchmark` — Open Bandit Pipeline (ZOZO) for contextual bandit algorithms, datasets, and OPE benchmarking.
- [fidelity/mabwiser](https://github.com/fidelity/mabwiser) `Code` — Parallelized contextual multi-armed bandit library in Python.
- [VowpalWabbit/vowpal_wabbit](https://github.com/VowpalWabbit/vowpal_wabbit) `Code` — High-performance online learning, active learning, and contextual bandits engine.

### Operations Research, ML4CO, DFL & MCDA/MCDM
- [SirMore/Awesome-Operations-Research](https://github.com/SirMore/Awesome-Operations-Research) `Curated` — OR solvers, algebraic modeling languages (PuLP, Pyomo, JuMP, MiniZinc), books, and datasets.
- [ebrahimpichka/awesome-optimization](https://github.com/ebrahimpichka/awesome-optimization) `Curated` — Convex, discrete, linear/nonlinear, dynamic, and constraint programming tools and references.
- [Thinklab-SJTU/awesome-ml4co](https://github.com/Thinklab-SJTU/awesome-ml4co) `Papers` — Machine Learning for Combinatorial Optimization (TSP, JSSP, VRP, MIP).
- [FinJun/Awesome-DFL-papers](https://github.com/FinJun/Awesome-DFL-papers) `Papers` `Code` — Decision-Focused Learning (Predict-then-Optimize): KKT gradients, SPO+ surrogate losses, and solver-free DFL.
- [paulgrigas/SmartPredictThenOptimize](https://github.com/paulgrigas/SmartPredictThenOptimize) `Code` — Official repository for the Smart "Predict, then Optimize" (SPO+) framework.
- [Valdecy/pyDecision](https://github.com/Valdecy/pyDecision) `Code` — Broad Python catalog of Multi-Criteria Decision Analysis (MCDA/MCDM) methods (AHP, ANP, TOPSIS, ELECTRE, PROMETHEE).
- [scikit-criteria/scikit-criteria](https://github.com/scikit-criteria/scikit-criteria) `Code` — Scientific Python library for MCDA/MCDM decision matrices and ranking methods.

### Classical Decision Trees / GBDT & Enterprise Decision Engines (DMN)
- [benedekrozemberczki/awesome-decision-tree-papers](https://github.com/benedekrozemberczki/awesome-decision-tree-papers) `Papers` — Classification, regression, and decision tree research papers with implementations.
- [benedekrozemberczki/awesome-gradient-boosting-papers](https://github.com/benedekrozemberczki/awesome-gradient-boosting-papers) `Papers` — Gradient and adaptive boosting papers from top ML venues.
- [jxucoder/awesome-gradient-boosting-machines](https://github.com/jxucoder/awesome-gradient-boosting-machines) `Tools` — Modern GBDT libraries and probabilistic extensions (XGBoostLSS, LightGBMLSS, PGBM, GPBoost).
- [szilard/awesome-GBMs](https://github.com/szilard/awesome-GBMs) `Benchmark` — Speed and memory benchmarks for Gradient Boosting Machines.
- [ishandutta2007/Awesome-Decision-Automation-Platform](https://github.com/ishandutta2007/Awesome-Decision-Automation-Platform) `Enterprise` — Open-source and SaaS platforms for BRMS, OMG DMN engines, and Decision Automation (Drools, GoRules Zen, Camunda, Flowable).
- [aks-builds/awesome-rule-engines](https://github.com/aks-builds/awesome-rule-engines) `Enterprise` — Business rule engines, forward/backward-chaining engines, DSLs, and decision-table libraries.

---

## 6. Runtimes, SDKs & Agent Integrations

- [jaredpalmer/kev](https://github.com/jaredpalmer/kev) `Runtime` `Open-Weight` — Drop-in local `/v1/systemone` server and training/serving stack for open-weight decision models.
- [sqwishai/ippon](https://github.com/sqwishai/ippon) `Runtime` `macOS` `MCP` — On-device Apple Silicon decision-model inference engine (down to 15 ms text, 39 ms audio, 249 ms 1 MP image on M5 Pro) with MCP server and Claude Code, Codex, Cursor, Pi, and Hermes integrations.
- [JevAgentHarness/JevAgentHarness](https://github.com/JevAgentHarness/JevAgentHarness) `Harness` `Benchmark` — Open-source agent harness, DecisionGym environment, and `AgentDecision-0.8B/4B` models for confidence-routed shared control between decision models and LLMs.
- [Shanghua-Gao/RSI-Jev](https://github.com/Shanghua-Gao/RSI-Jev) `RSI` `Training` — Autonomous agent-driven recursive self-improvement (RSI) research loop that proposes hypotheses, pre-registers predictions, and trains/evolves open System One decision models.
- [jkrup/jeveryword](https://github.com/jkrup/jeveryword) `Library` `Extraction` — JavaScript/Node.js library and agent skill built on TypeSafe's Jev for verbatim field extraction, PII detection, and exact quotes with character offsets and confidence probabilities.
- [mizchi/jev-lint](https://github.com/mizchi/jev-lint) `Linter` `CI` — Semantic code linter combining `ast-grep` selectors with calibrated Jev probabilities to catch prose, naming, and comment-vs-logic issues that syntax parsers miss (supports TypeSafe & OpenRouter APIs).
- [vLLM-SR Playground](https://app.vllm-sr.ai/playground?tab=one) `Router` `Playground` — Live studio for testing vLLM Semantic Router's Mobius-1 and System One decision models in Mixture-of-Models routing workflows.
- [decisionmodels.io](https://decisionmodels.io) `Runtime` `API` — Unified `/v1/systemone` routing API and `dm-local` runner for self-hosted decision models.
- [cobanov/awesome-jev](https://github.com/cobanov/awesome-jev) `Integrations` — Comprehensive index of SDKs and middleware connecting typed decision models to LangChain, Pydantic AI, LiteLLM, Composio, Effect, BAML, and browser-use pipelines.
- [system-one-models.com](https://system-one-models.com) `Portal` — Searchable web directory companion to `awesome-system-one` covering runtimes, SDKs, and hosted endpoints.
- [madewithjev.com](https://madewithjev.com) `Showcase` — Community showcase of production apps and agent middleware powered by typed decision models.

---

## 7. Applications & Use Cases

| Use Case | Primary Paradigm | Typical Architecture & Resources |
|---|---|---|
| **Agent Guardrails & Tool-Call Gating** | System One | Shadow-mode tool-call validation, prompt-injection & policy gates using `Noul`/`Choice` checks before executing sensitive actions (see [awesome-decision-models](https://github.com/AnotiaWang/awesome-decision-models), [awesome-jev](https://github.com/cobanov/awesome-jev)). |
| **Intent & Model Routing** | System One + Bandits | Low-latency request classification and adaptive LLM routing based on calibrated difficulty/confidence scores (see [SonicDecision](https://github.com/agentex-ai/SonicDecision), [vLLM-SR](https://app.vllm-sr.ai/playground?tab=one)). |
| **Rubric Grading & Trajectory Eval** | System One / LLM | Deterministic, calibrated `Score` rubrics replacing verbose LLM-as-a-Judge prompts for high-throughput evaluation pipelines. |
| **Verbatim Extraction & PII Detection** | System One | Index-based span selection returning exact quotes, structured fields, and PII spans with character offsets and confidence scores without hallucinated text (see [jkrup/jeveryword](https://github.com/jkrup/jeveryword), [Nullspan](https://arxiv.org/abs/2612.12539)). |
| **Semantic Code Linting & Auditing** | System One | Combining AST selectors with calibrated decision probabilities to enforce natural-language code quality, naming, and doc-vs-code rules in local workflows and CI (see [mizchi/jev-lint](https://github.com/mizchi/jev-lint)). |
| **Financial & Prediction Markets** | LLM + Quantitative | Multi-agent market analysis, forecasting, and execution ([LLMQuant/awesome-trading-agents](https://github.com/LLMQuant/awesome-trading-agents), [FreedomIntelligence/Awesome-Economic-World-Models](https://github.com/FreedomIntelligence/Awesome-Economic-World-Models)). |
| **Autonomous Driving & Robotics** | Sequential RL / VLA | End-to-end trajectory planning, safe RL, and Vision-Language-Action control ([opendilab/awesome-end-to-end-autonomous-driving](https://github.com/opendilab/awesome-end-to-end-autonomous-driving), [ai4s-research/awesome-vision-language-action](https://github.com/ai4s-research/awesome-vision-language-action)). |
| **Operations & Regulated Rules** | OR / DFL / DMN | Supply-chain scheduling, uplift targeting, and auditable business decision tables ([FinJun/Awesome-DFL-papers](https://github.com/FinJun/Awesome-DFL-papers), [Awesome-Decision-Automation-Platform](https://github.com/ishandutta2007/Awesome-Decision-Automation-Platform)). |

---

## 8. Benchmarks, Leaderboards & Evaluation

### Probability Calibration & Typed Decision Benchmarks
- [ProbabilityBench](https://arxiv.org/abs/2610.17016) `Benchmark` `Paper` — *Model Evaluation and Calibration with Exact Ground-Truth Uncertainty* (Dai et al., 2026); evaluates true probability calibration via KL divergence against exact instance-level Bayes probabilities.
- [JEVal](https://arxiv.org/abs/2610.03935) `Benchmark` `Bilingual` — 11,257 English/Chinese instances across 36 datasets and 10 domains benchmarking local reliability, calibration, and multi-step composition of general decision models.
- [JevAdvBench](https://arxiv.org/abs/2609.31142) `Benchmark` `Robustness` — Adversarial robustness benchmark specifically targeting Jev-style typed decision models.
- [Decision Models Capability Evaluation](https://arxiv.org/abs/2611.32368) `Benchmark` `Bilingual` — 1,000 English/Chinese cases across 9 operational task suites (routing, triage, tool selection) measuring accuracy, output validity, and latency.
- [AgentDecisionBench & DecisionGym](https://arxiv.org/abs/2610.21412) `Benchmark` `Agent` — End-to-end benchmark and environment from [JevAgentHarness](https://github.com/JevAgentHarness/JevAgentHarness) evaluating decision models from isolated queries to live agent control.
- [SWE-Decision](https://huggingface.co/datasets/uchicagobooth/SWE-Decision) `Dataset` `Soft-Targets` — 17M+ example dataset by UChicago Booth (Giulio Frey & Kawin Ethayarajh) providing probabilistic targets for soft cross-entropy training and calibration across software-engineering test-pass prediction and multi-LLM routing.
- **JevBench / JevBench-Open & Decision Indexes** `Leaderboard` — Ecosystem benchmarks tracking accuracy, output validity, calibration, and latency of System One decision models (used in [LEV](https://arxiv.org/abs/2610.20951), [Releasing the Inner Jev](https://arxiv.org/abs/2610.17205), and indexed via [awesome-decision-models](https://github.com/AnotiaWang/awesome-decision-models), [OmniJev/awesome-jev-gallery](https://github.com/OmniJev/awesome-jev-gallery), and [decisionmodels.io](https://decisionmodels.io)).

### Strategic, Game-Theoretic & Planning Benchmarks
- [GTBench](https://arxiv.org/abs/2402.12348) `Benchmark` `Paper` — *Uncovering the Strategic Reasoning Limitations of LLMs via Game-Theoretic Evaluations* across complete/incomplete-information and deterministic/probabilistic games.
- **Planning & Multi-Agent Eval Suites** — Curated benchmark directories including *WebArena*, *Natural Plan*, *ALYMPICS*, *MAgIC*, *GameBench*, and *ForecastArena* (tracked in [Awesome-llms-labs/awesome-decisions-llms](https://github.com/Awesome-llms-labs/awesome-decisions-llms), [Quester-one/Awesome-LLM-Planning](https://github.com/Quester-one/Awesome-LLM-Planning), and [git-disl/awesome-LLM-game-agent-papers](https://github.com/git-disl/awesome-LLM-game-agent-papers)).

### Bandits, OPE & Tabular Benchmarks
- [st-tech/zr-obp](https://github.com/st-tech/zr-obp) `Benchmark` — Standardized datasets and estimators for Off-Policy Evaluation (OPE) and contextual bandits.
- [szilard/awesome-GBMs](https://github.com/szilard/awesome-GBMs) `Benchmark` — Runtime and memory benchmarks across major GBDT implementations.

---

## 9. Selected Landmark Papers

### Jev & System One Typed Decision Models Papers (2026)

Following TypeSafe AI's release of **Jev** (September 2026), academic research on System One / Typed Decision Models (TDMs) expanded rapidly across architectures, calibration audits, judge/guardrail replacements, and agent control:

#### Architectures, Training & Open-Weight Recipes
- **2026.12** — *Nullspan: Single-Pass Grounded Extraction, Calibrated Abstention, and Tree-Isolated 8K Typed Decisions with Zero Output Tokens* [`Paper`](https://arxiv.org/abs/2612.12539) — Open-weights dual-engine encoder delivering grounded extraction, abstention, and 8K typed decisions without autoregressive JSON decoding.
- **2026.12** — *Beyond Decodability: Visual-JEV for Auditing Frozen Multimodal Decisions* [`Paper`](https://arxiv.org/abs/2612.03252) — Extends JEV to vision-language models using candidate-scoring heads and spatial interventions to audit frozen VLMs without decoding text.
- **2026.11** — *GLiDE: A Fast, Calibrated Decision Model Distilled from Reasoning Teachers* — Sahibzada Allahyar et al. [`Paper`](https://arxiv.org/abs/2611.26509) — 0.4B–27B decision models removing causal masks in full-attention layers for bidirectional context-question-choice interaction, distilled from reasoning teachers.
- **2026.11** — *Small Heads, Strong Decisions: A Controlled Study of Typed-Decision Models* — Ritvik Rastogi & Elvis Saravia (DAIR.AI) [`Paper`](https://arxiv.org/abs/2611.15592) [`Code`](https://github.com/Ritvik19/DecideAnything) [`HF`](https://huggingface.co/dair-ai) — Controlled empirical study of readout heads and architecture choices for typed decision models (*DecideAnything*), showing minimal heads atop strong backbones match complex TDMs.
- **2026.11** — *Extending Reasoning in Typed Decision Models via Looping* [`Paper`](https://arxiv.org/abs/2611.07736) — Adds lightweight latent loops inside TDMs to scale test-time compute dynamically on hard queries with zero text generation.
- **2026.10** — *LEV: Thinking Fast and Deep with Looped Decision Models* — Dingjie Song et al. [`Paper`](https://arxiv.org/abs/2610.20951) — Evaluates candidate options after each transformer loop with a learned early-exit stopper, trading compute depth for accuracy on JevBench.
- **2026.10** — *Releasing the Inner Jev: A Simple Recipe for Open Decision Models* — Jonathan Geuter [`Paper`](https://arxiv.org/abs/2610.17205) — Demonstrates how open instruction-tuned LLMs match Jev-style performance via simple letter-token readout and lightweight recipes (evaluated on JevBench-Open).
- **2026.10** — *LLM-as-Jev: LLMs Are Already Jev-Style Decision Models — When and How to Fine-Tune Them* — Yinheng Li et al. [`Paper`](https://arxiv.org/abs/2610.02076) — Studies out-of-the-box TDM capabilities of general-purpose LLMs and establishes when and how fine-tuning helps.
- **2026.10** — *AnyJev Technical Report* — Jiamu Zhang et al. (Nokia / Tencent Hunyuan / PolyU) [`Paper`](https://arxiv.org/abs/2610.00831) — Extracts typed decisions from a single LLM prefill while correcting label-prior and option-position biases via cyclic rotations without gradient updates.

#### Benchmarks, Probability Calibration & Trustworthiness Audits
- **2026.12** — *When Can You Trust a Jev Probability? Typed Decision Models as Measurements* [`Paper`](https://arxiv.org/abs/2612.07552) — Analyzes how SFT vs. RL training, temperature scaling, and Brier-score rewards govern calibration when treating TDM probabilities as formal measurements.
- **2026.11** — *Decision Models: An Introduction and Capability Evaluation* — Rongtao Zhang & Mingjing Qi [`Paper`](https://arxiv.org/abs/2611.32368) — Benchmarks 11 typed decision configurations on 1,000 English/Chinese operational tasks (routing, triage, tool selection) for accuracy, validity, and latency.
- **2026.11** — *Can the Confidence and Decisions of System 1 Models Be Trusted? An Explainability and Perturbation Audit of Jev-Style Decision Models* [`Paper`](https://arxiv.org/abs/2611.12521) — Audits statistical calibration, log-odds faithfulness, and post-hoc explainability of Jev-style models under input perturbations.
- **2026.11** — *Beyond Ranking: Are Decision Models Calibrated Relevance Scorers?* [`Paper`](https://arxiv.org/abs/2611.11480) — Evaluates Jev and open-weight decision models as pointwise IR relevance scorers calibrated against human judgments.
- **2026.10** — *ProbabilityBench: Model Evaluation and Calibration with Exact Ground-Truth Uncertainty* — Dai et al. [`Paper`](https://arxiv.org/abs/2610.17016) — Introduces exact instance-level ground-truth uncertainty for rigorous probabilistic calibration via KL divergence.
- **2026.10** — *General Decision Models: Benchmarking and Insights Beyond Jev* — Feiyu Duan et al. (Fudan / SII) [`Paper`](https://arxiv.org/abs/2610.03935) — Introduces the 11,257-instance bilingual **JEVal** benchmark, analyzes overconfidence & workflow error compounding, and releases `SII-Decision-4B/27B` (*InnerJev*).
- **2026.09** — *Evaluating and Benchmarking the System One Model Jev* — Tobias Deußer [`Paper`](https://arxiv.org/abs/2609.37647) — Early systematic benchmark evaluation of TypeSafe AI's System One model Jev.
- **2026.09** — *Typed Decision Models: An Early Evidence Audit and Evaluation Checklist* — Lijuan Tang et al. [`Paper`](https://arxiv.org/abs/2609.32160) — Evidence audit and methodological evaluation checklist synthesizing early post-launch TDM studies.
- **2026.09** — *JevAdvBench* (Adversarial Robustness of Jev-Style Decision Models) [`Paper`](https://arxiv.org/abs/2609.31142) — Evaluates adversarial robustness of Jev-style typed decision models.

#### LLM-as-a-Judge, Guardrails, Retrieval, RecSys & Cascades
- **2026.12** — *Large Decision Model and JEV as Recommender System: A Diagnostic Perspective* [`Paper`](https://arxiv.org/abs/2612.36042) — Diagnoses three large decision models as zero-shot recommenders across sequential, conversational, and generative tasks, pinpointing where they help and where they fail.
- **2026.12** — *J2List: Two-Level Listwise Scoring with JEV for Long-Document Reranking* — Minghan Li & Eric Gaussier (ECIR 2027) [`Paper`](https://arxiv.org/abs/2612.29110) — Training-free two-level listwise reranker using JEV (inner expected-relevance evidence selection + outer cross-document comparison), achieving 0.759 / 0.481 nDCG@10 on TREC DL19/DL23 while cutting requests by 97.4% and input tokens by 57.3%.
- **2026.12** — *Confidence-Routed Cascades From Encoders to Large Language Models for Fast Detection of Unsafe and Jailbreak Prompts* [`Paper`](https://arxiv.org/abs/2612.24715) — Two-stage safety cascade where a local encoder screens inputs and defers uncertain prompts to JEV for low-latency jailbreak detection.
- **2026.11** — *Jev as an LLM Safety Guardrail: An Empirical Study of Input Filtering, Selective Output Review, and Over-Refusal* — Olivia Cognetti & Bhaskar Krishnamachari [`Paper`](https://arxiv.org/abs/2611.08845) — Empirical evaluation of Jev for probabilistic input filtering, selective output review, and over-refusal mitigation.
- **2026.11** — *To Jev or Not to Jev: When Can System-1 Decision Models Replace LLM Judges?* — Shreyas Subramanian [`Paper`](https://arxiv.org/abs/2611.00505) — Evaluates cost-accuracy boundaries of replacing generative LLM judges with System-1 models on JudgeBench and RewardBench.
- **2026.09** — *JEV as a Judge for Agent Trace Security: An Empirical Comparison with Generative LLM Judges* — Zhiqiang Wang & Yichao Gao [`Paper`](https://arxiv.org/abs/2609.34862) — Compares JEV against generative LLM judges for retrospective agent-trace security auditing.
- **2026.09** — *JEV-as-a-Judge: Accept When Confident, Escalate When Unsure* — Yubo Li et al. [`Paper`](https://arxiv.org/abs/2609.26550) — Confidence-routed decision-only judge accepting high-confidence verdicts and escalating uncertain instances to reasoning LLMs.

#### Agent Control, Memory, Harnesses & Embodied Navigation
- **2026.12** — *JevAgent: Bringing Decision Models into Agent Systems* — Tao Zhang et al. [`Paper`](https://arxiv.org/abs/2612.26255) [`HF`](https://huggingface.co/papers/2612.26255) — Replaces a VLM's vocabulary head with a linear decision head (trained via SFT + RL) to select next actions in a single forward pass, achieving fast response times and high step accuracy on BALROG and AndroidControl.
- **2026.12** — *Action Decision Models for Computer Use* — Zixian Ma et al. [`Paper`](https://arxiv.org/abs/2612.11711) — Distills future-trajectory lookahead preferences from a Teacher into a state-only Student; a 4M-parameter decision head reusing Actor hidden states matches a standalone 4B decision model and unifies Test-Time Scaling, DPO, and Online RL.
- **2026.11** — *Think Once, Act Fast: Cost-Effective Recursive Self-Improvement for Decision Model Harness* — Siqi Lai, Haitao Li & Hao Liu [`Paper`](https://arxiv.org/abs/2611.22432) — Combines low-latency Jev-style action selection with asynchronous System-2 LLMs for recursive self-improving agent harnesses.
- **2026.11** — *System 1 Agents: A Method for Local, Reliable and Fast Agentic AI* [`Paper`](https://arxiv.org/abs/2611.21053) — Compiles tool schemas and requests into multiple-choice queries executed by a single-pass decision model for text-free local agents.
- **2026.11** — *AgenticJevNav: Agentic Object Search and Navigation via Event-Driven Verification* [`Paper`](https://arxiv.org/abs/2611.19912) — Pairs goal-directed planning with Jev-style event-triggered verification for robotic object search and navigation.
- **2026.10** — *JevAgentHarness: Benchmarking, Deploying and Training Decision Models That Share Control with LLMs* — Kunlun Zhu et al. (UIUC / Princeton / Google) [`Paper`](https://arxiv.org/abs/2610.21412) [`Code`](https://github.com/JevAgentHarness/JevAgentHarness) — Introduces **AgentDecisionBench**, **DecisionGym**, a confidence-threshold delegation harness sharing control with LLMs, and error-state-trained open models (`AgentDecision-0.8B/4B`).
- **2026.09** — *REFLEX with Jev for Efficient Selective Control in LLM Agents* — Tiantong Wu et al. [`Paper`](https://arxiv.org/abs/2609.26532) — Uses Jev as a fast typed decision layer with selective System-2 fallback in LLM agents.
- **2026.09** — *Jev-Mem: System-One-Controlled Agentic Memory for Efficient AI Agents* — Dongming Jiang et al. [`Paper`](https://arxiv.org/abs/2609.23986) — Introduces a System-One/System-Two memory controller using Jev-style routing for efficient agent memory management.

### Foundational & Cross-Paradigm Landmark Papers
- **2024** — *A Survey on Large Language Model-Based Game Agents* — Hu et al. (ACM CSUR) [`Paper`](https://arxiv.org/abs/2404.02039) [`List`](https://github.com/git-disl/awesome-LLM-game-agent-papers) — Comprehensive taxonomy of LLM agents in strategic, cooperative, and competitive games.
- **2024** — *GTBench: Uncovering the Strategic Reasoning Limitations of LLMs via Game-Theoretic Evaluations* — Duan et al. [`Paper`](https://arxiv.org/abs/2402.12348) — Systematic game-theoretic benchmark exposing where LLMs fail to act rationally.
- **2023** — *Decision-Focused Learning: Foundations, State of the Art, Benchmark and Future Opportunities* — Mandi et al. (JAIR) [`Paper`](https://arxiv.org/abs/2307.13565) [`List`](https://github.com/FinJun/Awesome-DFL-papers) — Definitive survey unifying predictive modeling with constrained downstream optimization.
- **2022** — *Planning with Diffusion for Flexible Behavior Synthesis* — Janner et al. (ICML) [`Paper`](https://arxiv.org/abs/2205.09991) — Introduces **Diffuser**, casting long-horizon trajectory planning as iterative denoising.
- **2021** — *Decision Transformer: Reinforcement Learning via Sequence Modeling* — Chen et al. (NeurIPS) [`Paper`](https://arxiv.org/abs/2106.01345) [`Code`](https://github.com/kzl/decision-transformer) — Formulates offline RL as return-conditioned autoregressive sequence modeling.

---

## 10. Related Awesome Lists & Communities

To avoid duplicating specialized sub-field trackers, this list cross-links the best focused awesome lists by domain:

- **Typed / System One:** [AnotiaWang/awesome-decision-models](https://github.com/AnotiaWang/awesome-decision-models) · [cobanov/awesome-jev](https://github.com/cobanov/awesome-jev) · [andyrewlee/awesome-system-one](https://github.com/andyrewlee/awesome-system-one) · [OmniJev/awesome-jev-gallery](https://github.com/OmniJev/awesome-jev-gallery)
- **LLM Decisions & Planning:** [Awesome-llms-labs/awesome-decisions-llms](https://github.com/Awesome-llms-labs/awesome-decisions-llms) · [Quester-one/Awesome-LLM-Planning](https://github.com/Quester-one/Awesome-LLM-Planning) · [git-disl/awesome-LLM-game-agent-papers](https://github.com/git-disl/awesome-LLM-game-agent-papers) · [123penny123/Awesome-LLM-RL](https://github.com/123penny123/Awesome-LLM-RL)
- **RL, Diffusion & World Models:** [opendilab/awesome-decision-transformer](https://github.com/opendilab/awesome-decision-transformer) · [opendilab/awesome-diffusion-model-in-rl](https://github.com/opendilab/awesome-diffusion-model-in-rl) · [opendilab/awesome-model-based-RL](https://github.com/opendilab/awesome-model-based-RL) · [JiahuaDong/Awesome-World-Models](https://github.com/JiahuaDong/Awesome-World-Models) · [hanjuku-kaso/awesome-offline-rl](https://github.com/hanjuku-kaso/awesome-offline-rl)
- **Decision Science, Causal & OR:** [valeman/Awesome-Decision-Science](https://github.com/valeman/Awesome-Decision-Science) · [SirMore/Awesome-Operations-Research](https://github.com/SirMore/Awesome-Operations-Research) · [Thinklab-SJTU/awesome-ml4co](https://github.com/Thinklab-SJTU/awesome-ml4co) · [FinJun/Awesome-DFL-papers](https://github.com/FinJun/Awesome-DFL-papers) · [libo-huang/Awesome-Causal-Reinforcement-Learning](https://github.com/libo-huang/Awesome-Causal-Reinforcement-Learning)
- **Trees, GBDT & Enterprise DMN:** [jxucoder/awesome-gradient-boosting-machines](https://github.com/jxucoder/awesome-gradient-boosting-machines) · [ishandutta2007/Awesome-Decision-Automation-Platform](https://github.com/ishandutta2007/Awesome-Decision-Automation-Platform) · [aks-builds/awesome-rule-engines](https://github.com/aks-builds/awesome-rule-engines)

---

## Contributing

Contributions are warmly welcome! Please read [CONTRIBUTING.md](CONTRIBUTING.md) before opening a Pull Request or submitting a resource via Issues.

## License

This repository is licensed under the [Apache License 2.0](LICENSE).
