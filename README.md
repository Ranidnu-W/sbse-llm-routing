# LLM Routing for Coding Tasks with a Genetic Algorithm

Final project for Search-Based Software Engineering (Prof. Saremi), by Deyon Wijewardana and Henry Li.

When you use LLMs to write code you have to decide which model to send each prompt to. The strongest model passes the most problems but costs the most. A cheap model is fine for easy problems. We treat the choice of a *router* (a small set of rules that picks a model from the prompt) as a search problem and use a genetic algorithm to find routers that cost less than always using the best model while staying within 5 percentage points of its pass rate. We compare the GA against random search with the same number of fitness evaluations.

## Data

We use LiveCodeBench results from [LLMRouterBench](https://github.com/ynulihao/LLMRouterBench) (MIT license). It already has every model's answer to 1,055 LiveCodeBench problems, whether the answer passed the tests (pass@1, 0 or 1) and what it cost in USD. So we don't call any LLM APIs and we don't need an LLM judge. We use three models:

| Model | Pass rate | Mean cost per problem |
|---|---|---|
| DeepSeek-V3 (0324) | 66.6% | $0.0014 |
| DeepSeek-R1 (0528) | 80.1% | $0.0289 |
| GPT-5 (medium reasoning) | 86.4% | $0.0521 |

All three have results for the same 1,055 problems, so nothing had to be dropped. `data/processed/problems.csv` has one row per problem with the prompt features and each model's score and cost. The problems are split 60/20/20 into train, validation and test (stratified so every set has the same mix of easy and hard problems).

## How the search is set up

### Representation

A router is a list of 4 rules plus a default model, stored as 17 integers. Each rule is `(feature, <= or >, threshold, model)`. The rules are checked in order and the first one that matches picks the model. Thresholds are the 10%, 20%, ..., 90% quantiles of each feature on the training set. The features only come from the prompt text (length, biggest number in the constraints, LeetCode starter code or not, number of examples, and whether it mentions modulo, graphs or queries).

### Search space

Each rule has 7 features x 2 comparisons x 9 thresholds x 3 models = 378 options, so there are 378^4 x 3, or about 61 billion, possible routers. That's way too many to try them all.

### Fitness

Lower is better.

```
fitness = cost(router) / cost(GPT-5) + 100 * max(0, floor - pass_rate(router))
floor   = pass_rate(GPT-5) - 0.05
```

The best single model (GPT-5) is picked on the training set only.

### Operators

We use one-point crossover that cuts the rule list in the middle, and a mutation that changes one part of one rule. We use [pymoo](https://pymoo.org/)'s GA (tournament selection, elitist survival) with our own sampling, crossover and mutation. Population is 50 for 40 generations (2,000 evaluations). Random search gets the same 2,000 evaluations.

### Experiment

We run 30 seeds per method. From each run, the router with the best validation fitness (out of the top 50) is kept and measured on the test set. We compare the methods with the Mann-Whitney U test and the Vargha-Delaney A12 effect size, and we use a bootstrap over test problems for the final routers. Baselines are always V3 / R1 / GPT-5, random routing, a hand-written length rule and an oracle (best possible, not usable in practice).

## Running it

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

./download_data.sh          # only needed to rebuild problems.csv (1.3 GB download)
python prepare_data.py      # makes data/processed/problems.csv from the raw files

python run_experiments.py   # baselines, 30 GA runs and 30 random search runs (takes a few seconds)
python analyze_results.py   # tables, tests and plots in results/
pytest                      # unit tests
```

`data/processed/problems.csv` is already in the repo, so you can skip the download.

## Files

```
config.py            all settings (models, features, fitness, GA budget, seeds)
prepare_data.py      builds the processed table from the raw benchmark files
run_experiments.py   runs everything and saves CSVs to results/
analyze_results.py   summary tables, statistics and plots
routing/
  features.py        prompt features
  policy.py          router representation and how it picks a model
  fitness.py         pass rate, cost and fitness
  operators.py       pymoo sampling, crossover and mutation for routers
  search.py          GA (pymoo) and random search
  baselines.py       fixed model, random, length rule, oracle
  stats.py           Mann-Whitney U, A12, bootstrap
tests/               unit tests
results/             experiment output (summary.md has the tables)
```

## Results so far

See `results/summary.md` for the full tables. In short, the GA finds clearly better routers on the training set than random search (A12 = 0.15, large effect). Both cut cost by about 40% compared to always using GPT-5. But the GA's routers sit right at the pass rate floor on the training set, so on the test set they fall under it more often (10 of 30 GA runs meet the test floor vs 26 of 30 for random search). The oracle shows that much bigger savings are possible with these three models, so the limit is how much the simple prompt features can tell us about difficulty.
