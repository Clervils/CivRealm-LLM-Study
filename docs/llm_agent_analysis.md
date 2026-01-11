# CivRealm LLM Agent (Mastaba) 技术实现文档

本文档详细解析 `civrealm-llm-baseline-dev` 代码库中 Mastaba Agent 的实现逻辑，帮助理解基于 LLM 的游戏智能体是如何构建的。

## 1. 架构总览 (Architecture Overview)

Mastaba 是一个**分层 (Hierarchical)** 的多智能体架构，旨在解决复杂策略游戏中的宏观规划与微观操作之间的冲突。

### 核心层级
1.  **Advisor (顾问/指挥官)**:
    *   **角色**: 全局战略家。
    *   **职责**: 观察全局信息（国家概况、总体敌情），制定宏观战略（如"Focus on military expansion" 或 "Develop economy"）。
    *   **输出**: 生成 `general_advise`，作为下层 Worker 的指导方针。
2.  **Workers (执行者)**:
    *   **角色**: 具体的单位或城市控制者。
    *   **职责**: 控制每一个具体的 Entity（Unit 或 City）。
    *   **输入**: 局部观察（Tile info）、可用动作列表、以及 Advisor 的 `general_advise`。
    *   **输出**: 具体的游戏动作指令（如 `move North`, `build city`）。

### 数据流 (Pipeline)
```mermaid
graph TD
    Env[Freeciv Environment] -->|Global Obs| Advisor
    Advisor -->|General Advise| Workers
    Env -->|Local Obs| Workers
    Workers -->|Action| Env
```

---

## 2. 核心类解析 (Core Classes)

代码位于 `agents/` 和 `agents/workers/` 目录下。

### 2.1 `MastabaAgent` (`agents/mastaba_agent.py`)
*   **继承自**: `BaseLangAgent`
*   **作用**: 整个智能体的入口类，负责协调 Advisor 和 Workers。
*   **关键属性**:
    *   `self.strategy_maker`: 一个特殊的 Worker，扮演 Advisor 角色。
    *   `self.workers`: 字典 `{(type, id): Worker}`，存储所有单位/城市的 Worker 实例。
    *   `self.general_advise`: 存储当前回合 Advisor 的战略建议。

### 2.2 `BaseLangAgent` (`agents/baselang_agent.py`)
*   **继承自**: `LanguageAgent`
*   **作用**: 提供了基础的多线程决策框架。
*   **核心逻辑**:
    *   维护一个 Worker 注册表。
    *   在每个回合，为每个 Entity 启动一个线程 (`threading.Thread`) 并行查询 LLM，提高决策速度。

### 2.3 `AzureGPTWorker` (`agents/workers/gpt_worker.py`)
*   **继承自**: `BaseWorker`
*   **作用**: 真正与 LLM (OpenAI/Azure) 交互的地方。
*   **核心功能**:
    *   `init_llm()`: 初始化 LangChain 的 ChatOpenAI 对象。
    *   `generate_command(prompt)`: 发送 Prompt 给 LLM 并获取回复。
    *   `process_command()`: 解析 LLM 返回的 JSON 格式指令。
    *   `memory`: 使用 `ConversationSummaryBufferMemory` 维护对话历史，让 LLM 记得之前的决策。

---

## 3. 关键方法流程详解 (Code-Level Flow)

当 `main.py` 调用 `agent.act(observations, info)` 时，发生了什么？

### 第一步：生成全局战略 (Advisor Phase)
**方法**: `MastabaAgent.generate_general_advise()`
1.  调用 `get_advisor_input_prompt()`：
    *   统计己方单位数量（军事/平民）、城市数量、敌方可见单位等。
    *   生成一段自然语言描述，例如："We have 3 units... We are under attack."
2.  调用 `self.strategy_maker.choose_action()`：
    *   将上述描述发给扮演 Advisor 的 LLM。
    *   LLM 返回战略建议，例如："Prioritize defense and build walls."
3.  保存建议到 `self.general_advise`。

### 第二步：并行决策 (Worker Phase)
**方法**: `MastabaAgent.make_decisions()` -> `BaseLangAgent.make_single_decision()`
1.  遍历所有单位和城市。
2.  为每个 Entity 启动一个线程，执行 `make_single_decision`：
    *   **构建 Prompt (`get_obs_input_prompt`)**:
        *   获取局部地图信息（`zoom_in_obs`, `zoom_out_obs`）。
        *   获取可用动作列表（`available_actions`）。
        *   **拼接 Advisor 的建议**：将 `self.general_advise` 加入 Prompt，告诉 Worker 当前的战略方针。
    *   **LLM 交互 (`worker.choose_action`)**:
        *   Worker 将完整的 Prompt 发送给 LLM。
        *   LLM 根据局部信息 + 全局方针，选择一个动作。
    *   **动作解析**:
        *   解析 LLM 返回的 JSON，提取 `command`。
        *   将动作放入执行队列。

### 第三步：执行动作
*   主循环收集所有 Worker 的动作，提交给环境执行 `env.step(action)`。

---

## 4. LLM 交互细节 (Prompt Engineering)

系统使用了复杂的 Prompt 模板（位于 `prompt_collections/` 目录），主要包含：

1.  **System Prompt**: 定义角色（"You are a ruler of a civilization..."），设定输出格式（JSON）。
2.  **Instruction Prompt**: 解释游戏规则、可用指令的含义。
3.  **Task Prompt**: 当前的具体任务描述。
4.  **Observation Prompt**:
    *   "You are Unit 101 (Settlers)."
    *   "You see Grassland at (10, 20)."
    *   "Advisor suggests: Explore the map."
    *   "Available actions: [move North, build city, ...]"

通过这种结构化的 Prompt，LLM 能够理解复杂的 CivRealm 游戏状态并做出符合语法的决策。
