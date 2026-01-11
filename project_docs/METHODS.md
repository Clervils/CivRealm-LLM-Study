# Methods Overview

This document provides a concise overview of the methods implemented in our enhanced LLM-based agent framework for CivRealm.

## Core Challenges

Our framework addresses four fundamental challenges in deploying LLM agents in complex strategic environments:

1. **Grounding**: LLMs may generate actions not available in the current state or produce reasoning that contradicts observable facts.
2. **Planning Depth**: Maintaining coherent long-horizon plans spanning tens or hundreds of steps remains challenging.
3. **Coordination**: Multi-agent scenarios require information sharing and joint planning to avoid redundant or conflicting actions.
4. **Continual Evolution**: Agents need mechanisms for accumulating experience across episodes to avoid repeating mistakes.

## Framework Components

### 1. Grounding Enhancement

#### Game Rules Knowledge Base
- Comprehensive game rules document (225 lines) covering production mechanics, unit capabilities, city growth dynamics, and coordinate systems
- Cached and injected into prompts to provide domain-specific context

#### Action Index Verification
- Requires LLM to output both `action_id` (numeric index) and `action_name` (text description)
- Code-level verification ensures:
  - `action_id` is within valid range
  - `action_name` matches the action at index `action_id`
  - Auto-correction using the index if mismatch occurs
- Reduces illegal action rates from 150% to under 10%

#### Grounding Guardrails
- Consistency checks between reasoning and action selection
- If LLM claims "action X is not available" but X exists, the system:
  - Rejects the response with `GROUNDING_ERROR`
  - Provides actual available actions list
  - Requests re-evaluation

#### Behavior Scoring
- Workers extract advisor's **Current Target** from suggestions
- Each available action receives a behavior score (high if matching target, low if contradicting)
- Worker must select the highest-scoring action
- Ensures workers follow advisor directives

### 2. Planning Enhancement

#### Subtask-Level Planning
- Each subtask formulated based on Advisor's recommendations and current task goal state
- LLM maintains active goal explicitly in prompt
- System updates goal to new subtask once completion conditions are satisfied
- Enables continuous, goal-directed planning throughout episodes

#### Causal Reasoning Chains
- Explicit causal reasoning for tasks with prerequisites:
  - What is the goal?
  - What prerequisites must be satisfied?
  - If direct action is blocked, what indirect path achieves prerequisites?
  - Trace complete chain: A → B → C → Goal

**Example**: Goal is infrastructure but production stalled (0 shields/turn) → Need to increase city size → Produce settlers → Settlers join city → Population increases → More tiles worked → Production resumes

#### Deliberative Planning
Four-step structured reasoning process:

1. **Think about Goal**: Extract current target from advisor suggestions; identify subtask and completion conditions
2. **Think about Now**: Assess own state (position, capabilities); assess relevant other entities' states; check coordination hints
3. **Think about Options**: For each relevant action, evaluate what it will achieve and compute behavior score
4. **Choose Action**: Select action with highest alignment to Current Target

### 3. Coordination Enhancement

#### SharedBlackboard Architecture
Central repository for cross-entity information:
- `unit_states`: Position, type, last action, transport status for all units
- `city_production`: Current production item and rates for all cities
- `city_plans`: Long-term production plans
- `coordination_requests`: Pending requests from other entities
- `skills`: Offering skills for current task

Each turn, blackboard updates with all entity states. Relevant information injected as `coordination_context` in prompts.

#### Coordination Request Mechanism
- Detects cross-entity actions in planned paths
- Generates coordination requests stored in blackboard
- Filters path to contain only self-executable actions
- Target entities receive requests via `coordination_context`
- Requests auto-clear upon fulfillment

#### Advisor Directive Enhancement
- Standardizes Advisor directive format to be clear, actionable, and unit-specific
- Avoids vague guidance like "should explore"
- Prefers precise commands: "Settler 103, execute `build city` action immediately"
- Diversifies worker assignments to prevent redundant actions

### 4. Reflection and Evolution

#### Skills Library System
Inspired by procedural knowledge abstraction, constructs reusable knowledge:

- **Advisor Skills** (`advisor_skills/`): Task-type-indexed strategic guidance
- **Worker Skills** (`worker_skills/`): Task-type and entity-type-indexed tactical knowledge
- **Common Skills** (`_common.txt`): Universal rules filtered by entity type

Skills are:
- Loaded on-demand based on current task and entity
- Cached to minimize I/O
- Injected into prompts
- Encode lessons learned from systematic testing

#### State Monitoring and Dynamic Prompts
Continuously monitors critical states and injects contextual warnings:

- **Production Stall Detection**: When shields/turn = 0, city size = 1, and `city_work` unavailable, injects guidance for indirect methods
- **Guided Examples**: ToT prompts include worked examples demonstrating causal reasoning

## System Architecture

The enhanced Mastaba Agent maintains the original hierarchical architecture:

- **Advisor**: Strategic planner observing global state and generating high-level suggestions
- **Workers**: Per-entity decision-makers receiving local observations, advisor suggestions, and available action lists

All four enhancement modules integrate into this architecture:
- Grounding mechanisms validate actions before execution
- Planning mechanisms guide multi-step reasoning
- Coordination mechanisms enable information sharing
- Skills library provides accumulated knowledge

## Workflow

For each game turn:

1. **Stage 1**: Initialize shared data repositories (SharedBlackboard)
2. **Stage 2**: Advisor Strategic Planning (runs once per turn)
   - Generates general advice via Advisor LLM
   - Updates SharedBlackboard
3. **Stage 3**: Parallel Worker Decision-Making
   - Each worker evaluates filtered advice, context, and specific skills
   - Uses reasoning and behavior scoring
   - Optionally bypasses via shortcut paths
4. **Stage 4**: Action Aggregation and Execution
   - Actions from all workers aggregated
   - Executed in environment
   - Turn loop completes, returns to Stage 1


## Implementation Details

### File Structure
```
prompt_collections/
├── civ_prompts/
│   ├── advisor_skills/      # Task-type indexed strategic guidance
│   ├── worker_skills/       # Task-type and entity-type indexed tactics
│   └── _common.txt         # Universal rules
└── tot_planning_prompt.txt # Deliberative planning structure

agents/
├── mastaba_agent.py        # Main agent with SharedBlackboard
├── workers/
│   ├── advisor_worker.py   # Strategic planning
│   └── gpt_worker.py       # Worker decision-making with grounding
└── skills_loader.py       # Skills library management
```

### Key Classes

- `MastabaAgent`: Main container managing Advisor, Workers, and SharedBlackboard
- `SharedBlackboard`: Central information repository
- `AdvisorWorker`: Generates strategic suggestions
- `GPTWorker`: Executes deliberative planning with grounding checks
- `SkillsLoader`: Manages skills library loading and caching

## References

For detailed experimental results and case studies, see the main paper. For environment setup and configuration, see `EXPERIMENT_ENVIRONMENT.md`.

