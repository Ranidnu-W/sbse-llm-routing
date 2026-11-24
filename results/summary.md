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

## GA vs random search (30 runs each, 2000 evaluations per run)

Values are median (mean ± standard deviation).

| Method | Best train fitness | Train fitness after 500 evals | Test cost (vs GPT-5) | Test pass rate | Runs meeting test floor | Runtime per run (s) |
|---|---|---|---|---|---|---|
| GA | 0.565 (0.566 ± 0.019) | 0.597 | 0.601 (0.602 ± 0.021) | 0.806 (0.812 ± 0.018) | 10/30 | 0.159 |
| Random search | 0.589 (0.588 ± 0.010) | 0.597 | 0.613 (0.618 ± 0.033) | 0.832 (0.827 ± 0.014) | 26/30 | 0.088 |

## Statistical tests

A12 is the chance that a GA run has a higher value than a random search run. For fitness and cost lower is better, so A12 below 0.5 favours the GA.

| Measure | GA median | RS median | p-value (Mann-Whitney U) | A12 (GA > RS) | Effect |
|---|---|---|---|---|---|
| Best train fitness (lower is better) | 0.565 | 0.589 | 0.0000 | 0.15 | large |
| Train fitness after 500 evals (lower is better) | 0.597 | 0.597 | 0.3327 | 0.43 | small |
| Validation fitness of picked router (lower is better) | 0.604 | 0.591 | 0.0326 | 0.66 | medium |
| Test cost vs GPT-5 (lower is better) | 0.601 | 0.613 | 0.0275 | 0.33 | medium |
| Test pass rate (higher is better) | 0.806 | 0.832 | 0.0014 | 0.26 | large |
| Test fitness (lower is better) | 1.759 | 0.619 | 0.0007 | 0.75 | large |

## Final routers (best validation fitness out of all runs)

GA router (seed 17, validation fitness 0.545, test pass rate 0.820, test cost 0.580 of GPT-5)
```
IF has_starter_code > 0.0 THEN GPT-5
IF n_chars <= 1814.8 THEN DeepSeek-R1
IF max_value_log10 <= 8.0 THEN DeepSeek-V3
IF mentions_modulo <= 0.0 THEN DeepSeek-R1
ELSE DeepSeek-V3
```
Random search router (seed 11, validation fitness 0.549, test pass rate 0.782, test cost 0.527 of GPT-5)
```
IF n_chars > 2083.6 THEN DeepSeek-V3
IF n_examples > 2.0 THEN DeepSeek-R1
IF mentions_modulo <= 0.0 THEN GPT-5
IF mentions_graph <= 0.0 THEN DeepSeek-V3
ELSE DeepSeek-R1
```

Bootstrap (2000 resamples of the test problems), 95% intervals:

| Comparison | Mean cost difference (USD per problem) | Pass rate difference |
|---|---|---|
| GA minus Random search | 0.00284 [-0.00118, 0.00683] | +0.038 [+0.005, +0.071] |
| GA minus always GPT-5 | -0.02235 [-0.03136, -0.01427] | -0.047 [-0.090, -0.009] |
| Random search minus always GPT-5 | -0.02518 [-0.03443, -0.01668] | -0.085 [-0.133, -0.043] |
