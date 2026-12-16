# LLM Routing for Coding Tasks with a Genetic Algorithm

Final project for Search-Based Software Engineering (Prof. Saremi), by Deyon Wijewardana and Henry Li.

When you use LLMs to write code you have to decide which model to send each prompt to. The strongest model passes the most problems but costs the most. A cheap model is fine for easy problems. We treat the choice of a *router* (a small set of rules that picks a model from the prompt) as a search problem and use a genetic algorithm to find routers that cost less than always using the best model while staying within 5 percentage points of its pass rate. We compare the GA against random search with the same number of fitness evaluations.

## Report and slides

- [`docs/report.pdf`](docs/report.pdf): final report
- [`docs/slides.pdf`](docs/slides.pdf): final presentation slides
- [`docs/demo_output.png`](docs/demo_output.png): output of the live search demo (`python demo_search.py --seed 4 --delay 0`, some generations left out)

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

During the search the floor is raised by a small safety margin (0.025, so the search aims for 2.5 points above the real floor). Without it the best router of a run sits right at the floor on the training set and falls under it on new problems most of the time (in cross validation only about a third stayed above it). The margin is picked with 5-fold cross validation on the training set (`tune_margin.py`). All results are reported against the real floor.

### Operators

We use one-point crossover that cuts the rule list in the middle, and a mutation that changes one part of one rule. We use [pymoo](https://pymoo.org/)'s GA (tournament selection, elitist survival) with our own sampling, crossover and mutation. Population is 50 for 40 generations (2,000 evaluations), crossover probability 0.9 and every child gets mutated. Random search gets the same 2,000 evaluations.

### Parameter tuning

`tune_params.py` tries 4 ways to split the 2,000 evaluations (population 20, 25, 50 or 100) and 12 combinations of crossover probability (0.6, 0.8, 0.9, 1.0) and mutation probability (0.2, 0.5, 1.0), with 20 tuning seeds each (1001 to 1020, not the seeds of the final runs) on the training and validation sets only. None of them was significantly different from our setting on training fitness (all p > 0.3), and ours had one of the best validation fitness values with all 20 runs meeting the validation floor, so we kept it. The table is in `results/summary.md`.

### Experiment

We run 30 seeds per method, once without the margin and once with it. The best router of each run (by training fitness) is measured on the validation and test sets. The validation set is only used as a check and to choose the one final router shown in `results/summary.md` (the best of the 30 GA runs on validation). The test set is only used for the final numbers. We compare the methods with the Mann-Whitney U test and the Vargha-Delaney A12 effect size, and we use a bootstrap over test problems for the final routers. Baselines are always V3 / R1 / GPT-5, random routing, a hand-written length rule and an oracle (best possible, not usable in practice).

### Two objectives (NSGA-II)

We also treat cost and pass rate as two separate objectives and use pymoo's NSGA-II with the same operators and the same 2,000 evaluations. Here there is no floor during the search. Each run gives a Pareto front (the routers that nothing else beats on both cost and pass rate), and we compare NSGA-II and random search with the hypervolume of their fronts, on train and on test. To get one router to actually use, we take the router on the front with the best training fitness, using the same fitness function as the GA (with the safety margin).

### Feature ablation

To see how much the prompt features matter, we rerun the GA and NSGA-II while only letting the router see some of the features (the others are set to 0 for every problem). As a control we also shuffle all 7 features between problems, so they look real but say nothing about the problem.

## Running it

We used Python 3.14 with the versions in `requirements.txt`.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

./download_data.sh          # only needed to rebuild problems.csv (1.3 GB download)
python prepare_data.py      # makes data/processed/problems.csv from the raw files

python tune_margin.py       # picks the safety margin with cross validation (about 1.5 minutes)
python tune_params.py       # tuning runs for population size and operator probabilities (under a minute)
python run_experiments.py   # baselines, then 30 GA and 30 random search runs with and without the margin
python run_pareto.py        # 30 NSGA-II and 30 random search runs with two objectives
python run_ablation.py      # GA and NSGA-II with fewer features and with shuffled features
python landscape.py         # fitness landscape numbers (needs results/runs.csv)
python penalty_sensitivity.py  # GA and random search with other penalty weights (under a minute)
python analyze_results.py   # tables, tests and plots in results/
pytest                      # unit tests

python demo_search.py               # live demo: one GA run, printed generation by generation (a few seconds)
python demo_search.py --seed 7      # same demo with another seed
python route_prompt.py problem.txt   # demo: which model would the final router pick for this problem?
```

`data/processed/problems.csv` is already in the repo, so you can skip the download.

### Reproducing the experiments

Run the commands above in that order. Every random part has a fixed seed, so the CSV files in `results/` should come out the same (only the `runtime_s` column changes from machine to machine):

- train / validation / test split: `SPLIT_SEED = 42`
- final GA, random search and NSGA-II runs: seeds 1 to 30
- safety margin tuning: seeds 1001 to 1010, parameter tuning: seeds 1001 to 1020
- random routers in `landscape.py` and the bootstrap: seed 0

### Changing parameters

Every setting is in `config.py`. The ones you would most likely change:

| Setting | What it does | Ours |
|---|---|---|
| `MODELS` | which models the router can pick from (folder names in LLMRouterBench) | V3, R1, GPT-5 |
| `QUALITY_DROP` | how far below the best model the pass rate is allowed to go | 0.05 |
| `PENALTY` | penalty weight for going under the floor | 100 |
| `N_RULES` | number of rules in a router | 4 |
| `POP_SIZE`, `N_GENERATIONS` | GA population and generations (budget = both multiplied) | 50, 40 |
| `CROSSOVER_PROB`, `MUTATION_PROB` | operator probabilities | 0.9, 1.0 |
| `N_RUNS` | independent runs per method | 30 |
| `SAFETY_MARGIN` | how much the floor is raised during the search | 0.025 |

After changing something, rerun the scripts from `run_experiments.py` down. Random search always gets the same number of evaluations as the GA, so you don't have to change it separately.

### Output logs and charts

Everything ends up in `results/`. The scripts also print progress to the terminal while they run.

- `summary.md`: all tables and statistical tests (start here)
- `runs.csv`: one row per GA / random search run (seed, best router, train / val / test pass rate, cost, fitness, runtime)
- `curves.csv`: best fitness so far, every 10 evaluations, for every run
- `baselines.csv`, `pareto_runs.csv`, `ablation.csv`, `margin_tuning.csv`, `param_tuning.csv`, `landscape.csv`, `penalty_sensitivity.csv`: raw results of the other experiments
- `convergence.png`: best fitness against evaluations (median and spread over 30 runs)
- `train_tradeoff.png`: cost vs pass rate of every router evaluated in seed 1
- `test_results.png`: test cost and pass rate of the best router of each run, with and without the margin
- `pareto_fronts.png`: NSGA-II and random search fronts for seed 1

## Files

```
config.py            all settings (models, features, fitness, GA budget, seeds)
prepare_data.py      builds the processed table from the raw benchmark files
tune_margin.py       picks the safety margin for the floor (cross validation on train)
tune_params.py       tuning runs for population size, generations and operator probabilities
landscape.py         fitness landscape numbers (random routers and neighbours of the GA bests)
penalty_sensitivity.py  reruns GA and random search with other penalty weights
run_experiments.py   runs the main experiment and saves CSVs to results/
run_pareto.py        two objective experiment (NSGA-II vs random search)
run_ablation.py      feature ablation
demo_search.py       live demo of one GA run and one random search run
route_prompt.py      demo that routes a new problem with the final router
analyze_results.py   summary tables, statistics and plots
routing/
  features.py        prompt features
  policy.py          router representation and how it picks a model
  fitness.py         pass rate, cost and fitness
  operators.py       pymoo sampling, crossover and mutation for routers
  search.py          GA and NSGA-II (pymoo) and random search
  pareto.py          Pareto front and hypervolume
  baselines.py       fixed model, random, length rule, oracle
  stats.py           Mann-Whitney U, A12, bootstrap
tests/               unit tests
results/             experiment output (summary.md has the tables)
docs/                final report, slides and the demo output picture
```

## Results

See `results/summary.md` for the full tables.

Without the margin, the GA finds clearly better routers on the training set than random search (A12 = 0.15, large effect), and both cut cost by about 40% compared to always using GPT-5. But those routers sit right at the floor, so on the test set most of them fall under it (9 of 30 GA runs and 5 of 30 random search runs meet the test floor).

With the margin, 22 of 30 GA runs and 27 of 30 random search runs meet the test floor, and the cost saving goes down to about 27% (GA) and 23% (random search). The GA routers are cheaper on test (p = 0.006) but pass slightly fewer problems, and the difference in training fitness is no longer significant (p = 0.12). So the safe saving is smaller than it first looked.

With two objectives, NSGA-II finds a better front than random search on the training set in all 30 runs (hypervolume, A12 = 1.0). On the test set the hypervolumes are the same (p = 0.52). The routers picked from the fronts (using the same fitness function as the GA) are not significantly different on test either (cost 0.753 vs 0.771 of GPT-5, p = 0.23). So in both versions the search clearly wins on the problems it was trained on, but most of that advantage does not carry over to new problems.

The ablation shows the features do help: the test hypervolume goes up with more features (no features 0.146, length only 0.196, length and biggest number 0.198, all 7 features 0.205), and every smaller set is significantly worse than all 7. With shuffled features the training hypervolume is almost as good as with the real ones (0.214 vs 0.216), but the test hypervolume is the lowest of all the settings that can mix models (0.191). That is the search fitting noise in the training problems, which is the same overfitting we saw with the floor.

The penalty weight of 100 is not a fragile choice. With any weight from 10 to 1000 the GA's test fitness is not significantly different from ours (all p > 0.2), and 1000 works like a hard constraint. For random search only a weight of 10 was a bit different (slightly better on test, p = 0.03). Only very small weights (1 or 3) break it, because then the search gives up the pass rate to save cost and no run meets the floor.

The oracle shows that much bigger savings are possible with these three models, so the limit is how much the simple prompt features can tell us about difficulty.
