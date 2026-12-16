# Settings for the whole project. Everything the experiments depend on is here
# so we can point to one file in the report.

# The three models the router can pick from (folder names in LLMRouterBench).
# Ordered from cheapest to most expensive.
MODELS = ["deepseek-v3-0324", "deepseek-r1-0528", "gpt-5"]
MODEL_NAMES = ["DeepSeek-V3", "DeepSeek-R1", "GPT-5"]

RAW_DIR = "data/raw/bench-release/livecodebench/test"
PROCESSED_FILE = "data/processed/problems.csv"
RESULTS_DIR = "results"

# Prompt features the rules are allowed to look at. All of them come from the
# prompt text only, so the router never sees anything about the answers.
FEATURES = [
    "n_chars",          # length of the problem statement
    "max_value_log10",  # biggest number in the constraints, as a power of 10
    "has_starter_code", # 1 if it is a LeetCode style "class Solution" problem
    "n_examples",       # number of worked examples / sample inputs
    "mentions_modulo",  # 1 if the answer has to be printed modulo something
    "mentions_graph",   # 1 if it talks about graphs, trees, edges, vertices
    "mentions_queries", # 1 if it talks about queries
]

# Train / validation / test split (by problem, not by row)
SPLIT_SEED = 42
TRAIN_FRACTION = 0.6
VAL_FRACTION = 0.2  # the rest (0.2) is the test set

# Router (chromosome) settings
N_RULES = 4
GENES_PER_RULE = 4  # feature, comparison, threshold, model
N_THRESHOLDS = 9    # thresholds are the 10%, 20%, ... 90% quantiles of each feature

# Fitness settings
QUALITY_DROP = 0.05  # allowed pass rate drop below the best single model (5 percentage points)
PENALTY = 100        # penalty weight for every unit of pass rate below the floor
PENALTY_CHOICES = [1, 3, 10, 30, 100, 300, 1000]  # other weights tried in penalty_sensitivity.py

# Search settings. GA and random search get the same number of fitness evaluations.
POP_SIZE = 50
N_GENERATIONS = 40
CROSSOVER_PROB = 0.9
MUTATION_PROB = 1.0  # every child gets one small change (one gene of one rule, or the default model)
N_RUNS = 30          # independent seeds per method

# Safety margin. The search uses a floor that is a bit higher than the real one,
# because routers found right at the floor on the training set often fall under
# it on new problems. The margin is picked with cross validation on the training
# set (tune_margin.py), and then set here by hand.
MARGIN_CHOICES = [0.0, 0.005, 0.01, 0.015, 0.02, 0.025, 0.03]
N_FOLDS = 5
TUNING_SEEDS = list(range(1001, 1011))  # different from the seeds of the final runs
SAFETY_MARGIN = 0.025

# Seeds for tune_params.py (GA population size, generations and operator
# probabilities). Also different from the seeds of the final runs.
PARAM_TUNING_SEEDS = list(range(1001, 1021))

# Two objective version (NSGA-II). Objectives are cost relative to GPT-5 (lower
# is better) and pass rate (higher is better), with no floor during the search.
# Hypervolume is measured from this reference point (a router has to be cheaper
# than 1.1 x GPT-5 and pass more than 60% of problems to count).
HV_REF_COST = 1.1
HV_REF_PASS = 0.6
