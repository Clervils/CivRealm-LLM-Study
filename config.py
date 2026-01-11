# Configuration mainly for the MastabaAgent Solution

INDIVIDUAL_PROMPT_DEFAULT = True

PROMPT_SOLUTIONS_DICT = {
    "vanilla": "civ_prompts",
    "Settlers": "test_prompts_01_settlers",
    # "city": "",
    "Explorer": "test_prompts_02_explorers",
    "Workers": "test_prompts_03_workers",
    "_final": "civ_prompts",
    # All other entities should use "other_prompts" if defined
}


class DictDefaultWrapper(dict):
    """
    Wrapper for dictionary with default fallback to '_final' key.
    """
    def __getitem__(self, key):
        if key in self.keys():
            return super().__getitem__(key)
        if "_final" in self.keys():
            return super().__getitem__("_final")
        else:
            raise KeyError(
                "`PROMPRT_SOLUTIONS_DICT` in config.py does not have key '_final' defined."
            )


PROMPT_SOLUTIONS = DictDefaultWrapper(PROMPT_SOLUTIONS_DICT)

# ========================================
# Planning Configuration
# ========================================
# NOTE: Currently using 4-step thinking process (Step 1-5 in tot_planning_prompt.txt)
# NOT using multi-path ToT anymore - the prompt uses single-path 4-step thinking:
# Step 1: Extract Current Target
# Step 2: Think about goal
# Step 3: Think about current situation
# Step 4: Think about options with Behavior Scoring
# Step 5: Choose action
USE_TOT_PLANNING = True  # Set to True to enable planning (uses 4-step thinking, NOT multi-path ToT)

# ToT Optimization Features
TOT_STUCK_THRESHOLD = 5  # Number of turns without progress to trigger stuck state
TOT_ENABLE_SCORE_MONITORING = True  # Enable score monitoring and progress tracking
TOT_ENABLE_ACTION_TRACKING = True  # Enable action effectiveness tracking
TOT_ENABLE_STUCK_REFLECTION = True  # Enable stuck state reflection generation

# ========================================
# Reflection Configuration
# ========================================
ENABLE_REFLECTION_ON_SUCCESS = False  # Set to True to generate reflection even when task succeeds (for testing)

# ========================================
# Strategic Planning Configuration (Phase 2)
# ========================================
ENABLE_STRATEGIC_PLANNING = True  # Enable global strategic planning every N turns
STRATEGIC_PLANNING_INTERVAL = 5  # How often to replan (in turns)
ENABLE_TACTICAL_COORDINATION = True  # Enable tactical task assignment to units
ENABLE_INTERMEDIATE_REWARDS = True  # Enable intermediate reward calculation