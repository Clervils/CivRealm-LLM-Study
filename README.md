# On Grounding, Planning, Coordination, and Evolution in LLM Agents: A Study in CivRealm

This repository is a course project for Peking University CoRE, Fall 2025. It implements an enhanced LLM-based agent framework for [CivRealm](https://www.github.com/bigai-ai/civrealm), a turn-based strategy game environment. Our framework addresses four fundamental challenges in deploying LLM agents: **grounding**, **planning depth**, **coordination**, and **continual evolution**.

## Overview

![Overview](imgs/Overview.png)

We present a comprehensive framework addressing the four fundamental challenges through interconnected mechanisms:

- **Grounding Enhancement**: Action Index Verification requires LLMs to output both action indices and names for automatic check. Grounding Guardrails flag inconsistencies between reasoning and valid actions, prompting re-evaluation. The Game Rules Knowledge Base supplies essential context. Behavior Scoring ensures workers follow advisor instructions.

- **Planning Enhancement**: We encourage the agent to decompose complex sequential tasks into hierarchical \textit{sub-tasks}, and to employ \textit{causal reasoning chains} to identify task prerequisites. Furthermore, we adopt \textit{Deliberative Planning} with a four-step structure: goal extraction, situation assessment, option analysis, and action selection.

- **Coordination Enhancement**: SharedBlackboard enables centralized state sharing. Coordination Requests let entities delegate tasks to suitable agents (e.g., city requesting a settler), with automated request tracking.

- **Reflection & Evolution**: Agents practice skills in mini-tasks, then extract and generalize reusable Skills—structured knowledge indexed by task and entity role, inspired by executable skills in modern AI assistants.


Details are in `project_docs/METHODS.md`.

## Installation

### Prerequisites

1. **CivRealm Environment**: Install `civrealm` from [CivRealm](https://www.github.com/bigai-ai/civrealm)
   - Ensure Freeciv-web Docker backend is properly configured
   - See [CivRealm documentation](https://www.github.com/bigai-ai/civrealm) for detailed setup

2. **Python Dependencies**: Install requirements
   ```bash
   pip install -r requirements.txt
   ```

3. **LLM API Access**: Prepare one of the following:
   - OpenAI API key (for GPT models)
   - Azure OpenAI API credentials
   - Local LLM URL (if using local inference)

4. **Pinecone API Key**: Required for knowledge base indexing
   - Sign up at [Pinecone](https://www.pinecone.io/)
   - Get your API key and environment name

### Environment Variables

Set the following environment variables:

```bash
# LLM API Configuration
# Use "azure" for Azure OpenAI, "openai" for OpenAI API
export AZURE_OPENAI_API_TYPE="openai"  # or "azure"
export AZURE_OPENAI_API_VERSION='<your_openai_api_version>'  # Required for Azure
export AZURE_OPENAI_API_BASE='<your_openai_api_base>'  # Required for Azure
export AZURE_OPENAI_API_KEY='<your_openai_api_key>'
export LOCAL_LLM_URL='<if_need_local_llm_inference>'  # Optional

# Pinecone Configuration
export MY_PINECONE_API_KEY='<your_pinecone_api_key>'
export MY_PINECONE_ENV='<your_pinecone_env_name>'
```

## Usage

### Running Full Game

```bash
python main.py
```

This will start a full game session with the enhanced Mastaba Agent. The agent will:
1. Initialize the SharedBlackboard
2. Run Advisor strategic planning each turn
3. Execute parallel worker decision-making
4. Aggregate and execute actions

### Configuration

Key configuration options in `config.py`:
- `USE_TOT_PLANNING`: Enable deliberative planning (default: True)
- `TOT_STUCK_THRESHOLD`: Number of turns without progress to trigger stuck state
- `ENABLE_STRATEGIC_PLANNING`: Enable global strategic planning
- `ENABLE_INTERMEDIATE_REWARDS`: Enable intermediate reward calculation

## Project Structure

```
civrealm-llm-baseline-dev/
├── agents/
│   ├── mastaba_agent.py          # Main agent with SharedBlackboard
│   ├── workers/
│   │   ├── advisor_worker.py     # Strategic planning
│   │   └── gpt_worker.py         # Worker decision-making with grounding
│   └── skills_loader.py          # Skills library management
├── prompt_collections/
│   ├── civ_prompts/
│   │   ├── advisor_skills/       # Task-type indexed strategic guidance
│   │   ├── worker_skills/        # Task-type and entity-type indexed tactics
│   │   └── _common.txt           # Universal rules
│   └── tot_planning_prompt.txt   # Deliberative planning structure
├── config.py                     # Configuration settings
├── main.py                       # Main entry point
├── requirements.txt              # Python dependencies
└── project_docs/
    ├── METHODS.md                # Detailed method documentation
    └── EXPERIMENT_ENVIRONMENT.md # Environment setup guide
```

## Citation

If you use this code in your research, please cite:

```bibtex
@article{chen2024grounding,
  title={On Grounding, Planning, Coordination, and Evolution in LLM Agents: A Study in Civrealm},
  author={Wenhao Chen, Runming Li, Zi'ang Wang, Zhicheng Pan, Jinrun Yin},
  journal={preprint},
  year={2026}
}
```

## License

This project is licensed under the GNU General Public License v3.0. See the LICENSE file for details.

## Acknowledgments

- Built on [CivRealm](https://www.github.com/bigai-ai/civrealm) environment
- Uses OpenAI GPT-4o-mini for LLM inference


