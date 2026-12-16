# Results summary

Made by analyze_results.py. Costs are shown relative to always using GPT-5 (the best single model on the training set), so 0.6 means 40% cheaper.

Training floor: 0.814. Test floor: 0.817 (GPT-5 test pass rate 0.867 minus 0.05).

## Baselines

| Router | Train pass rate | Train cost (vs GPT-5) | Test pass rate | Test cost (vs GPT-5) | Meets test floor |
|---|---|---|---|---|---|
| always DeepSeek-V3 | 0.667 | 0.028 | 0.664 | 0.029 | no |
| always DeepSeek-R1 | 0.801 | 0.542 | 0.801 | 0.578 | no |
| always GPT-5 | 0.864 | 1.000 | 0.867 | 1.000 | yes |
| length rule | 0.801 | 0.745 | 0.801 | 0.739 | no |
| oracle (not deployable) | 0.907 | 0.337 | 0.910 | 0.401 | yes |
| random routing | 0.778 | 0.531 | 0.780 | 0.539 | no |

## Safety margin

Picked with 5-fold cross validation on the training set (10 seeds per fold, tune_margin.py). Each router is measured on the held out fold against the real floor. Lower fitness is better.

| Margin | GA held out fitness | RS held out fitness | Both | GA meets floor | RS meets floor | GA cost | RS cost |
|---|---|---|---|---|---|---|---|
| 0.0 | 2.491 | 2.434 | 2.463 | 0.34 | 0.38 | 0.576 | 0.602 |
| 0.005 | 2.334 | 1.743 | 2.039 | 0.32 | 0.40 | 0.581 | 0.617 |
| 0.01 | 1.981 | 1.671 | 1.826 | 0.48 | 0.36 | 0.617 | 0.635 |
| 0.015 | 1.417 | 1.253 | 1.335 | 0.54 | 0.62 | 0.657 | 0.671 |
| 0.02 | 1.471 | 0.893 | 1.182 | 0.54 | 0.80 | 0.693 | 0.708 |
| 0.025 | 1.007 | 1.035 | 1.021 | 0.68 | 0.66 | 0.744 | 0.762 |
| 0.03 | 1.082 | 1.230 | 1.156 | 0.64 | 0.68 | 0.764 | 0.790 |

Chosen margin: 0.025

Before and after, final runs (30 seeds each, medians):

| Margin | Method | Test cost (vs GPT-5) | Test pass rate | Runs meeting val floor | Runs meeting test floor |
|---|---|---|---|---|---|
| 0.0 | GA | 0.601 | 0.806 | 20/30 | 9/30 |
| 0.0 | Random search | 0.615 | 0.801 | 27/30 | 5/30 |
| 0.025 | GA | 0.734 | 0.829 | 30/30 | 22/30 |
| 0.025 | Random search | 0.771 | 0.841 | 30/30 | 27/30 |

## GA vs random search with the margin (30 runs each, 2000 evaluations per run)

Best train fitness is the search fitness, so it uses the raised floor.

Values are median (mean ± standard deviation).

| Method | Best train fitness | Train fitness after 500 evals | Test cost (vs GPT-5) | Test pass rate | Runs meeting val floor | Runs meeting test floor | Runtime per run (s) |
|---|---|---|---|---|---|---|---|
| GA | 0.740 (0.744 ± 0.033) | 0.769 | 0.734 (0.739 ± 0.042) | 0.829 (0.829 ± 0.015) | 30/30 | 22/30 | 0.150 |
| Random search | 0.752 (0.752 ± 0.017) | 0.787 | 0.771 (0.765 ± 0.045) | 0.841 (0.839 ± 0.016) | 30/30 | 27/30 | 0.087 |

## Statistical tests

A12 is the chance that a GA run has a higher value than a random search run. For fitness and cost lower is better, so A12 below 0.5 favours the GA.

| Measure | GA median | RS median | p-value (Mann-Whitney U) | A12 (GA > RS) | Effect |
|---|---|---|---|---|---|
| Best train fitness (lower is better) | 0.740 | 0.752 | 0.1188 | 0.38 | small |
| Train fitness after 500 evals (lower is better) | 0.769 | 0.787 | 0.5153 | 0.45 | negligible |
| Validation fitness (lower is better) | 0.750 | 0.779 | 0.1667 | 0.40 | small |
| Test cost vs GPT-5 (lower is better) | 0.734 | 0.771 | 0.0061 | 0.29 | medium |
| Test pass rate (higher is better) | 0.829 | 0.841 | 0.0076 | 0.30 | medium |
| Test fitness (lower is better) | 0.762 | 0.776 | 0.4035 | 0.44 | small |
| Runtime per run in seconds (lower is faster) | 0.148 | 0.087 | 0.0000 | 1.00 | large |

## Statistical tests without the margin

Same tests for the runs with no safety margin (search floor = real floor). Best train fitness here uses the real floor, so it can't be compared with the table above.

| Measure | GA median | RS median | p-value (Mann-Whitney U) | A12 (GA > RS) | Effect |
|---|---|---|---|---|---|
| Best train fitness (lower is better) | 0.565 | 0.589 | 0.0000 | 0.15 | large |
| Train fitness after 500 evals (lower is better) | 0.597 | 0.597 | 0.3327 | 0.43 | small |
| Validation fitness (lower is better) | 0.622 | 0.661 | 0.5893 | 0.46 | negligible |
| Test cost vs GPT-5 (lower is better) | 0.601 | 0.615 | 0.0138 | 0.31 | medium |
| Test pass rate (higher is better) | 0.806 | 0.801 | 0.6491 | 0.53 | negligible |
| Test fitness (lower is better) | 1.762 | 2.255 | 0.5791 | 0.46 | negligible |
| Runtime per run in seconds (lower is faster) | 0.151 | 0.087 | 0.0000 | 1.00 | large |

## Two objectives: NSGA-II vs random search (30 runs each)

Hypervolume reference point: cost 1.1 of GPT-5, pass rate 0.6. Higher hypervolume is better. The test hypervolume uses the same routers as the training front, measured on the test problems.

| Measure | NSGA-II median | RS median | p-value (Mann-Whitney U) | A12 (NSGA-II > RS) | Effect |
|---|---|---|---|---|---|
| Train hypervolume (higher is better) | 0.2162 | 0.2123 | 0.0000 | 1.00 | large |
| Test hypervolume (higher is better) | 0.2050 | 0.2053 | 0.5201 | 0.45 | negligible |
| Routers on the front | 71.0 | 61.5 | 0.0000 | 0.87 | large |
| Picked router: test cost vs GPT-5 (lower is better) | 0.753 | 0.771 | 0.2310 | 0.41 | small |
| Picked router: test pass rate (higher is better) | 0.834 | 0.841 | 0.2067 | 0.41 | small |
| Picked router: test fitness (lower is better) | 0.772 | 0.776 | 1.0000 | 0.50 | negligible |

The picked router is the one on the training front with the best training fitness, using the same fitness function as the GA (floor plus 0.025). Runs where it meets the test floor: NSGA-II 23/30, random search 27/30, single objective GA 22/30. Median test cost of the single objective GA: 0.734.

## Feature ablation (30 runs each)

Same GA (with the margin) and NSGA-II, but the router can only use some features. The shuffled control has all 7 features mixed up between problems. The p-value and A12 compare the test hypervolume with the all 7 features setting.

| Features | GA test cost (vs GPT-5) | GA test pass rate | GA runs meeting test floor | NSGA-II train hypervolume | NSGA-II test hypervolume | p-value | A12 |
|---|---|---|---|---|---|---|---|
| no features | 1.000 | 0.867 | 30/30 | 0.1527 | 0.1464 | 0.0000 | 0.00 |
| length only | 0.768 | 0.848 | 27/30 | 0.2081 | 0.1961 | 0.0000 | 0.13 |
| length + biggest number | 0.754 | 0.839 | 26/30 | 0.2129 | 0.1976 | 0.0000 | 0.16 |
| all 7 features | 0.734 | 0.829 | 22/30 | 0.2162 | 0.2050 | - | - |
| all 7, shuffled (control) | 0.816 | 0.820 | 22/30 | 0.2143 | 0.1912 | 0.0000 | 0.04 |

## Parameter tuning

Made by tune_params.py on the training and validation sets with the tuning seeds (20 runs per setting, safety margin on). The p-value (Mann-Whitney U) and A12 compare the best train fitness with the setting in config.py. Lower fitness is better, so A12 below 0.5 means the other setting did better.

| Part | Population x generations | Crossover prob | Mutation prob | Evaluations | Best train fitness, mean (median) | Validation fitness, mean (median) | Runs meeting val floor | p-value vs ours | A12 vs ours |
|---|---|---|---|---|---|---|---|---|---|
| budget split | 20 x 100 | 0.9 | 1.0 | 2000 | 0.747 (0.751) | 0.782 (0.786) | 19/20 | 0.829 | 0.52 |
| budget split | 25 x 80 | 0.9 | 1.0 | 2000 | 0.758 (0.753) | 0.770 (0.780) | 20/20 | 0.330 | 0.59 |
| budget split | 50 x 40 | 0.9 | 1.0 | 2000 | 0.746 (0.737) | 0.751 (0.747) | 20/20 | (ours) | - |
| budget split | 100 x 20 | 0.9 | 1.0 | 2000 | 0.740 (0.743) | 0.782 (0.745) | 18/20 | 0.695 | 0.46 |
| operator probabilities | 50 x 40 | 0.6 | 0.2 | 2000 | 0.751 (0.762) | 0.757 (0.769) | 20/20 | 0.579 | 0.55 |
| operator probabilities | 50 x 40 | 0.6 | 0.5 | 2000 | 0.738 (0.739) | 0.766 (0.772) | 19/20 | 0.507 | 0.44 |
| operator probabilities | 50 x 40 | 0.6 | 1.0 | 2000 | 0.733 (0.737) | 0.741 (0.735) | 20/20 | 0.304 | 0.40 |
| operator probabilities | 50 x 40 | 0.8 | 0.2 | 2000 | 0.750 (0.745) | 0.765 (0.766) | 20/20 | 0.626 | 0.55 |
| operator probabilities | 50 x 40 | 0.8 | 0.5 | 2000 | 0.736 (0.737) | 0.779 (0.771) | 18/20 | 0.433 | 0.43 |
| operator probabilities | 50 x 40 | 0.8 | 1.0 | 2000 | 0.737 (0.731) | 0.756 (0.765) | 20/20 | 0.543 | 0.44 |
| operator probabilities | 50 x 40 | 0.9 | 0.2 | 2000 | 0.753 (0.759) | 0.796 (0.798) | 20/20 | 0.457 | 0.57 |
| operator probabilities | 50 x 40 | 0.9 | 0.5 | 2000 | 0.743 (0.743) | 0.770 (0.760) | 20/20 | 0.776 | 0.47 |
| operator probabilities | 50 x 40 | 0.9 | 1.0 | 2000 | 0.746 (0.737) | 0.751 (0.747) | 20/20 | (ours) | - |
| operator probabilities | 50 x 40 | 1.0 | 0.2 | 2000 | 0.741 (0.741) | 0.756 (0.764) | 20/20 | 0.675 | 0.46 |
| operator probabilities | 50 x 40 | 1.0 | 0.5 | 2000 | 0.742 (0.744) | 0.778 (0.771) | 20/20 | 0.829 | 0.48 |
| operator probabilities | 50 x 40 | 1.0 | 1.0 | 2000 | 0.752 (0.747) | 0.773 (0.780) | 20/20 | 0.617 | 0.55 |

## Penalty weight sensitivity

Made by penalty_sensitivity.py. The GA and random search are rerun with other penalty weights (same seeds 1-30, same budget, safety margin on). Only the search uses the other weight. The routers are measured on test with the normal fitness (penalty 100), so the rows can be compared. Values are medians over the runs. The p-value (Mann-Whitney U) and A12 compare the test fitness with penalty 100 for the same method.

| Penalty weight | Method | Test cost (vs GPT-5) | Test pass rate | Runs meeting val floor | Runs meeting test floor | Test fitness (penalty 100) | p-value vs ours | A12 vs ours |
|---|---|---|---|---|---|---|---|---|
| 1 | GA | 0.030 | 0.664 | 0/30 | 0/30 | 15.408 | 0.0000 | 1.00 |
| 1 | Random search | 0.029 | 0.664 | 0/30 | 0/30 | 15.408 | 0.0000 | 1.00 |
| 3 | GA | 0.177 | 0.692 | 0/30 | 0/30 | 12.709 | 0.0000 | 1.00 |
| 3 | Random search | 0.172 | 0.704 | 0/30 | 0/30 | 11.552 | 0.0000 | 1.00 |
| 10 | GA | 0.705 | 0.827 | 27/30 | 18/30 | 0.768 | 0.8015 | 0.52 |
| 10 | Random search | 0.728 | 0.832 | 27/30 | 24/30 | 0.754 | 0.0276 | 0.33 |
| 30 | GA | 0.723 | 0.829 | 29/30 | 24/30 | 0.741 | 0.2707 | 0.42 |
| 30 | Random search | 0.757 | 0.834 | 29/30 | 27/30 | 0.765 | 0.1411 | 0.39 |
| 100 | GA | 0.734 | 0.829 | 30/30 | 22/30 | 0.762 | (ours) | - |
| 100 | Random search | 0.771 | 0.841 | 30/30 | 27/30 | 0.776 | (ours) | - |
| 300 | GA | 0.771 | 0.836 | 30/30 | 24/30 | 0.786 | 0.2009 | 0.60 |
| 300 | Random search | 0.774 | 0.839 | 30/30 | 27/30 | 0.777 | 0.8072 | 0.52 |
| 1000 | GA | 0.758 | 0.839 | 30/30 | 25/30 | 0.769 | 0.7618 | 0.52 |
| 1000 | Random search | 0.774 | 0.839 | 30/30 | 27/30 | 0.777 | 0.8072 | 0.52 |

## Fitness landscape

Made by landscape.py, on the training set with the search floor (floor + 0.025).

- Random routers (10000): 20.9% meet the floor, 73.7% have fitness above 2 (big penalty), median fitness 5.111.
- Changing one gene of a GA best router (2100 neighbours of the 30 GA bests): 29.4% neutral (same fitness), 0.6% better, 70.0% worse.
- The 30 GA runs end on 30 different routers, with best train fitness from 0.696 to 0.809.

## Final routers (best validation fitness out of all runs)

GA router (seed 4, validation fitness 0.676, test pass rate 0.839, test cost 0.732 of GPT-5)
```
IF has_starter_code > 0.0 THEN GPT-5
IF max_value_log10 > 5.0 THEN DeepSeek-R1
IF mentions_queries > 0.0 THEN DeepSeek-V3
IF mentions_graph > 0.0 THEN DeepSeek-R1
ELSE GPT-5
```
Random search router (seed 15, validation fitness 0.681, test pass rate 0.834, test cost 0.724 of GPT-5)
```
IF max_value_log10 > 8.0 THEN DeepSeek-R1
IF n_chars <= 760.4 THEN GPT-5
IF mentions_modulo > 0.0 THEN GPT-5
IF max_value_log10 <= 5.0 THEN GPT-5
ELSE DeepSeek-R1
```

Bootstrap (2000 resamples of the test problems), 95% intervals:

| Comparison | Mean cost difference (USD per problem) | Pass rate difference |
|---|---|---|
| GA minus Random search | 0.00046 [-0.00103, 0.00213] | +0.005 [-0.009, +0.024] |
| GA minus always GPT-5 | -0.01425 [-0.02192, -0.00721] | -0.028 [-0.057, +0.000] |
| Random search minus always GPT-5 | -0.01470 [-0.02225, -0.00763] | -0.033 [-0.066, +0.000] |

## Problems with starter code

LeetCode style problems come with starter code ("class Solution"). This explains the first rule of the GA router, which sends them to GPT-5.

444 of 1055 problems (42.1%) have starter code.

| Model | Pass rate with starter code | Avg. cost with (USD) | Pass rate without | Avg. cost without (USD) |
|---|---|---|---|---|
| DeepSeek-V3 | 0.712 | 0.0012 | 0.633 | 0.0016 |
| DeepSeek-R1 | 0.867 | 0.0266 | 0.753 | 0.0306 |
| GPT-5 | 0.937 | 0.0369 | 0.812 | 0.0631 |
