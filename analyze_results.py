"""Makes the summary tables, statistical tests and plots from the CSVs in results/.

Run run_experiments.py first. Writes results/summary.md and a few PNG plots.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from routing.data import load_problems, make_splits, score_and_cost_arrays
from routing.fitness import Reference, best_single_model
from routing.policy import describe, make_thresholds, route
from routing.stats import bootstrap_difference, compare
from tune_params import tuning_table
from penalty_sensitivity import penalty_table

GA_COLOR = "#2a78d6"
RS_COLOR = "#eb6834"
GRAY = "#6b6a63"
METHODS = ["GA", "Random search"]
COLORS = {"GA": GA_COLOR, "Random search": RS_COLOR}


def out_path(name):
    return os.path.join(config.RESULTS_DIR, name)


def summary_table(runs):
    lines = ["| Method | Best train fitness | Train fitness after 500 evals | Test cost (vs GPT-5) "
             "| Test pass rate | Runs meeting val floor | Runs meeting test floor | Runtime per run (s) |",
             "|---|---|---|---|---|---|---|---|"]
    for method in METHODS:
        r = runs[runs["method"] == method]
        lines.append(
            f"| {method} "
            f"| {r['best_train_fitness'].median():.3f} ({r['best_train_fitness'].mean():.3f} ± {r['best_train_fitness'].std():.3f}) "
            f"| {r['fitness_at_500'].median():.3f} "
            f"| {r['test_cost_vs_best'].median():.3f} ({r['test_cost_vs_best'].mean():.3f} ± {r['test_cost_vs_best'].std():.3f}) "
            f"| {r['test_pass_rate'].median():.3f} ({r['test_pass_rate'].mean():.3f} ± {r['test_pass_rate'].std():.3f}) "
            f"| {int(r['val_meets_floor'].sum())}/{len(r)} "
            f"| {int(r['test_meets_floor'].sum())}/{len(r)} "
            f"| {r['runtime_s'].mean():.3f} |")
    return "\n".join(lines)


def stats_table(runs):
    ga = runs[runs["method"] == "GA"]
    rs = runs[runs["method"] == "Random search"]
    measures = [
        ("best_train_fitness", "Best train fitness (lower is better)"),
        ("fitness_at_500", "Train fitness after 500 evals (lower is better)"),
        ("val_fitness", "Validation fitness (lower is better)"),
        ("test_cost_vs_best", "Test cost vs GPT-5 (lower is better)"),
        ("test_pass_rate", "Test pass rate (higher is better)"),
        ("test_fitness", "Test fitness (lower is better)"),
        ("runtime_s", "Runtime per run in seconds (lower is faster)"),
    ]
    lines = ["| Measure | GA median | RS median | p-value (Mann-Whitney U) | A12 (GA > RS) | Effect |",
             "|---|---|---|---|---|---|"]
    for column, label in measures:
        result = compare(list(ga[column]), list(rs[column]))
        lines.append(f"| {label} | {ga[column].median():.3f} | {rs[column].median():.3f} "
                     f"| {result['p_value']:.4f} | {result['a12']:.2f} | {result['effect']} |")
    return "\n".join(lines)


def baseline_table(base):
    lines = ["| Router | Train pass rate | Train cost (vs GPT-5) | Test pass rate | Test cost (vs GPT-5) | Meets test floor |",
             "|---|---|---|---|---|---|"]
    for method in base["method"].unique():
        tr = base[(base["method"] == method) & (base["split"] == "train")].iloc[0]
        te = base[(base["method"] == method) & (base["split"] == "test")].iloc[0]
        if te["meets_floor"]:
            meets = "yes"
        else:
            meets = "no"
        lines.append(f"| {method} | {tr['pass_rate']:.3f} | {tr['cost_vs_best']:.3f} "
                     f"| {te['pass_rate']:.3f} | {te['cost_vs_best']:.3f} | {meets} |")
    return "\n".join(lines)


def margin_section(all_runs):
    """Tables for the safety margin: the cross validation used to pick it, and before vs after."""
    lines = []
    cv = pd.read_csv(out_path("margin_tuning.csv"))
    lines.append(f"Picked with {config.N_FOLDS}-fold cross validation on the training set "
                 f"({len(config.TUNING_SEEDS)} seeds per fold, tune_margin.py). Each router is measured "
                 "on the held out fold against the real floor. Lower fitness is better.\n")
    lines.append("| Margin | GA held out fitness | RS held out fitness | Both | GA meets floor | RS meets floor | GA cost | RS cost |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for margin in sorted(cv["margin"].unique()):
        ga = cv[(cv["margin"] == margin) & (cv["method"] == "GA")]
        rs = cv[(cv["margin"] == margin) & (cv["method"] == "Random search")]
        both = cv[cv["margin"] == margin]
        lines.append(f"| {margin} | {ga['fitness'].mean():.3f} | {rs['fitness'].mean():.3f} "
                     f"| {both['fitness'].mean():.3f} | {ga['meets_floor'].mean():.2f} | {rs['meets_floor'].mean():.2f} "
                     f"| {ga['cost_vs_best'].mean():.3f} | {rs['cost_vs_best'].mean():.3f} |")
    lines.append("")
    lines.append(f"Chosen margin: {config.SAFETY_MARGIN}\n")

    lines.append(f"Before and after, final runs ({config.N_RUNS} seeds each, medians):\n")
    lines.append("| Margin | Method | Test cost (vs GPT-5) | Test pass rate | Runs meeting val floor | Runs meeting test floor |")
    lines.append("|---|---|---|---|---|---|")
    for margin in [0.0, config.SAFETY_MARGIN]:
        for method in METHODS:
            r = all_runs[(all_runs["margin"] == margin) & (all_runs["method"] == method)]
            lines.append(f"| {margin} | {method} | {r['test_cost_vs_best'].median():.3f} "
                         f"| {r['test_pass_rate'].median():.3f} | {int(r['val_meets_floor'].sum())}/{len(r)} "
                         f"| {int(r['test_meets_floor'].sum())}/{len(r)} |")
    return "\n".join(lines)


def pareto_section(pareto, runs):
    """NSGA-II vs random search (two objectives), from run_pareto.py."""
    ns = pareto[pareto["method"] == "NSGA-II"]
    rs = pareto[pareto["method"] == "Random search"]
    lines = []
    lines.append(f"Hypervolume reference point: cost {config.HV_REF_COST} of GPT-5, pass rate {config.HV_REF_PASS}. "
                 "Higher hypervolume is better. The test hypervolume uses the same routers as the "
                 "training front, measured on the test problems.\n")
    lines.append("| Measure | NSGA-II median | RS median | p-value (Mann-Whitney U) | A12 (NSGA-II > RS) | Effect |")
    lines.append("|---|---|---|---|---|---|")
    measures = [
        ("train_hv", "Train hypervolume (higher is better)", 4),
        ("test_hv", "Test hypervolume (higher is better)", 4),
        ("front_size", "Routers on the front", 1),
        ("test_cost_vs_best", "Picked router: test cost vs GPT-5 (lower is better)", 3),
        ("test_pass_rate", "Picked router: test pass rate (higher is better)", 3),
        ("test_fitness", "Picked router: test fitness (lower is better)", 3),
    ]
    for column, label, digits in measures:
        result = compare(list(ns[column]), list(rs[column]))
        lines.append(f"| {label} | {ns[column].median():.{digits}f} | {rs[column].median():.{digits}f} "
                     f"| {result['p_value']:.4f} | {result['a12']:.2f} | {result['effect']} |")
    lines.append("")
    ga = runs[runs["method"] == "GA"]
    lines.append(f"The picked router is the one on the training front with the best training fitness, using the "
                 f"same fitness function as the GA (floor plus {config.SAFETY_MARGIN}). Runs where it meets the test floor: "
                 f"NSGA-II {int(ns['test_meets_floor'].sum())}/{len(ns)}, random search "
                 f"{int(rs['test_meets_floor'].sum())}/{len(rs)}, single objective GA "
                 f"{int(ga['test_meets_floor'].sum())}/{len(ga)}. Median test cost of the single objective GA: "
                 f"{ga['test_cost_vs_best'].median():.3f}.")
    return "\n".join(lines)


def ablation_section(ablation):
    """Feature ablation table, from run_ablation.py."""
    lines = []
    lines.append("Same GA (with the margin) and NSGA-II, but the router can only use some features. "
                 "The shuffled control has all 7 features mixed up between problems. "
                 "The p-value and A12 compare the test hypervolume with the all 7 features setting.\n")
    lines.append("| Features | GA test cost (vs GPT-5) | GA test pass rate | GA runs meeting test floor "
                 "| NSGA-II train hypervolume | NSGA-II test hypervolume | p-value | A12 |")
    lines.append("|---|---|---|---|---|---|---|---|")
    full = ablation[ablation["features"] == "all 7 features"]
    for name in ablation["features"].unique():
        a = ablation[ablation["features"] == name]
        if name == "all 7 features":
            p_text = "-"
            a12_text = "-"
        else:
            result = compare(list(a["nsga_test_hv"]), list(full["nsga_test_hv"]))
            p_text = f"{result['p_value']:.4f}"
            a12_text = f"{result['a12']:.2f}"
        lines.append(f"| {name} | {a['ga_test_cost_vs_best'].median():.3f} | {a['ga_test_pass_rate'].median():.3f} "
                     f"| {int(a['ga_test_meets_floor'].sum())}/{len(a)} | {a['nsga_train_hv'].median():.4f} "
                     f"| {a['nsga_test_hv'].median():.4f} | {p_text} | {a12_text} |")
    return "\n".join(lines)


def final_router_section(runs, test, thresholds):
    """Takes the router with the best validation fitness from each method and compares them on test."""
    lines = []
    chosen = {}
    for method in METHODS:
        r = runs[runs["method"] == method].sort_values("val_fitness").iloc[0]
        genes = np.array([int(g) for g in r["router_genes"].split()])
        chosen[method] = genes
        lines.append(f"{method} router (seed {int(r['seed'])}, validation fitness {r['val_fitness']:.3f}, "
                     f"test pass rate {r['test_pass_rate']:.3f}, test cost {r['test_cost_vs_best']:.3f} of GPT-5)")
        lines.append("```")
        lines.append(describe(genes, thresholds))
        lines.append("```")

    rows = np.arange(test.n)
    per_problem = {}
    for method in METHODS:
        choice = route(chosen[method], test.features, thresholds)
        per_problem[method] = (test.costs[rows, choice], test.scores[rows, choice])
    gpt5 = len(config.MODELS) - 1
    per_problem["always GPT-5"] = (test.costs[:, gpt5], test.scores[:, gpt5])

    lines.append("")
    lines.append("Bootstrap (2000 resamples of the test problems), 95% intervals:")
    lines.append("")
    lines.append("| Comparison | Mean cost difference (USD per problem) | Pass rate difference |")
    lines.append("|---|---|---|")
    pairs = [("GA", "Random search"), ("GA", "always GPT-5"), ("Random search", "always GPT-5")]
    for a, b in pairs:
        cost_diff = bootstrap_difference(per_problem[a][0], per_problem[b][0])
        pass_diff = bootstrap_difference(per_problem[a][1], per_problem[b][1])
        lines.append(f"| {a} minus {b} | {cost_diff[0]:.5f} [{cost_diff[1]:.5f}, {cost_diff[2]:.5f}] "
                     f"| {pass_diff[0]:+.3f} [{pass_diff[1]:+.3f}, {pass_diff[2]:+.3f}] |")
    return "\n".join(lines)


def plot_convergence(curves):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for method in METHODS:
        c = curves[curves["method"] == method]
        grouped = c.groupby("evaluation")["best_fitness"]
        x = grouped.median().index
        ax.plot(x, grouped.median().values, color=COLORS[method], linewidth=2, label=method + " (median)")
        ax.fill_between(x, grouped.quantile(0.25).values, grouped.quantile(0.75).values,
                        color=COLORS[method], alpha=0.2, linewidth=0)
    ax.set_xlabel("Fitness evaluations")
    ax.set_ylabel("Best training fitness so far (lower is better)")
    ax.set_title("Search progress over 30 runs (shaded = middle 50% of runs)")
    ax.set_ylim(0.7, 0.9)
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path("convergence.png"), dpi=150)
    plt.close(fig)


def non_dominated(points):
    """Points (cost, pass_rate) that no other point beats on both."""
    points = sorted(points, key=lambda p: (p[0], -p[1]))
    front = []
    best_pass = -1
    for cost, pass_rate in points:
        if pass_rate > best_pass:
            front.append((cost, pass_rate))
            best_pass = pass_rate
    return front


def plot_train_tradeoff(evals, base, train_ref):
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for method in METHODS:
        e = evals[evals["method"] == method]
        ax.scatter(e["cost"] / train_ref.cost, e["pass_rate"], s=8, alpha=0.25,
                   color=COLORS[method], label=method + " (all routers tried, seed 1)")
        front = non_dominated(list(zip(e["cost"] / train_ref.cost, e["pass_rate"])))
        ax.plot([p[0] for p in front], [p[1] for p in front], color=COLORS[method], linewidth=2, drawstyle="steps-post")

    tr = base[base["split"] == "train"]
    # where to put each label so they don't overlap
    label_offsets = {"always DeepSeek-V3": (6, -4), "always DeepSeek-R1": (-20, -16),
                     "always GPT-5": (6, -4), "length rule": (6, -12), "oracle (not deployable)": (6, -4)}
    for name in label_offsets:
        row = tr[tr["method"] == name].iloc[0]
        ax.scatter(row["cost_vs_best"], row["pass_rate"], s=50, marker="D", color="#222222", zorder=5)
        ax.annotate(name, (row["cost_vs_best"], row["pass_rate"]), textcoords="offset points",
                    xytext=label_offsets[name], fontsize=8, color="#222222")

    ax.axhline(train_ref.floor, color=GRAY, linestyle="--", linewidth=1)
    ax.annotate("pass rate floor (GPT-5 minus 5 points)", (0.02, train_ref.floor), textcoords="offset points",
                xytext=(0, -10), fontsize=8, color=GRAY)
    search_floor = train_ref.floor + config.SAFETY_MARGIN
    ax.axhline(search_floor, color=GRAY, linestyle=":", linewidth=1)
    ax.annotate(f"floor used by the search (+{config.SAFETY_MARGIN})", (0.02, search_floor),
                textcoords="offset points", xytext=(0, 4), fontsize=8, color=GRAY)
    ax.set_xlabel("Mean cost per problem (1.0 = always GPT-5)")
    ax.set_ylabel("Pass rate on training problems")
    ax.set_title("Cost vs pass rate of routers (lines = non-dominated)")
    ax.set_xlim(-0.03, 1.15)
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path("train_tradeoff.png"), dpi=150)
    plt.close(fig)


def plot_test_results(all_runs, test_ref):
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 4))
    columns = [("test_cost_vs_best", "Test cost (1.0 = always GPT-5)"), ("test_pass_rate", "Test pass rate")]
    margins = [0.0, config.SAFETY_MARGIN]
    for ax, (column, label) in zip(axes, columns):
        data = []
        positions = []
        colors = []
        for i in range(len(margins)):
            for j in range(len(METHODS)):
                r = all_runs[(all_runs["margin"] == margins[i]) & (all_runs["method"] == METHODS[j])]
                data.append(r[column].values)
                positions.append(i * 3 + j + 1)
                colors.append(COLORS[METHODS[j]])
        box = ax.boxplot(data, positions=positions, patch_artist=True, widths=0.7)
        for patch, color in zip(box["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.5)
        for median in box["medians"]:
            median.set_color("#222222")
        ax.set_xticks([1.5, 4.5])
        ax.set_xticklabels(["no margin", f"margin {config.SAFETY_MARGIN}"])
        ax.set_title(label)
        ax.grid(alpha=0.3, axis="y")
    axes[1].axhline(test_ref.floor, color=GRAY, linestyle="--", linewidth=1)
    axes[1].annotate("floor", (2.6, test_ref.floor), textcoords="offset points", xytext=(0, 3),
                     fontsize=8, color=GRAY)
    handles = []
    for method in METHODS:
        handles.append(plt.Rectangle((0, 0), 1, 1, color=COLORS[method], alpha=0.5))
    axes[0].legend(handles, METHODS, frameon=False, fontsize=8)
    fig.suptitle(f"Best router of each run measured on the test set ({config.N_RUNS} runs each)")
    fig.tight_layout()
    fig.savefig(out_path("test_results.png"), dpi=150)
    plt.close(fig)


def plot_pareto_fronts(fronts, base):
    """Fronts of seed 1 on the training set and the same routers on the test set."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
    colors = {"NSGA-II": GA_COLOR, "Random search": RS_COLOR}
    for ax, split in zip(axes, ["train", "test"]):
        for method in ["NSGA-II", "Random search"]:
            f = fronts[fronts["method"] == method]
            ax.scatter(f[split + "_cost_vs_best"], f[split + "_pass_rate"], s=14, color=colors[method],
                       alpha=0.8, label=method)
        b = base[(base["split"] == split) & (base["method"].isin(["always DeepSeek-V3", "always DeepSeek-R1", "always GPT-5"]))]
        ax.scatter(b["cost_vs_best"], b["pass_rate"], s=50, marker="D", color="#222222", zorder=5,
                   label="single models")
        ax.set_xlabel("Mean cost per problem (1.0 = always GPT-5)")
        ax.set_title(split.capitalize() + " problems")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Pass rate")
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("Pareto front of one run (seed 1), found on train and measured on test")
    fig.tight_layout()
    fig.savefig(out_path("pareto_fronts.png"), dpi=150)
    plt.close(fig)


def starter_code_table(df):
    """Pass rate and average cost of each model on problems with and without starter code (all problems)."""
    scores, costs = score_and_cost_arrays(df)
    has_code = df["has_starter_code"].values == 1
    lines = [f"{has_code.sum()} of {len(df)} problems ({has_code.mean():.1%}) have starter code.\n",
             "| Model | Pass rate with starter code | Avg. cost with (USD) | Pass rate without | Avg. cost without (USD) |",
             "|---|---|---|---|---|"]
    for j in range(len(config.MODELS)):
        lines.append(f"| {config.MODEL_NAMES[j]} | {scores[has_code, j].mean():.3f} | {costs[has_code, j].mean():.4f} "
                     f"| {scores[~has_code, j].mean():.3f} | {costs[~has_code, j].mean():.4f} |")
    return "\n".join(lines)


def landscape_section(random_df, neighbours, runs):
    ga = runs[runs["method"] == "GA"]
    shares = neighbours["change"].value_counts(normalize=True)
    lines = []
    lines.append(f"Made by landscape.py, on the training set with the search floor (floor + {config.SAFETY_MARGIN}).\n")
    lines.append(f"- Random routers ({len(random_df)}): {random_df['meets_floor'].mean():.1%} meet the floor, "
                 f"{(random_df['fitness'] > 2).mean():.1%} have fitness above 2 (big penalty), "
                 f"median fitness {random_df['fitness'].median():.3f}.")
    lines.append(f"- Changing one gene of a GA best router ({len(neighbours)} neighbours of the {len(ga)} GA bests): "
                 f"{shares.get('neutral', 0):.1%} neutral (same fitness), {shares.get('better', 0):.1%} better, "
                 f"{shares.get('worse', 0):.1%} worse.")
    lines.append(f"- The {len(ga)} GA runs end on {ga['router_genes'].nunique()} different routers, "
                 f"with best train fitness from {ga['best_train_fitness'].min():.3f} to {ga['best_train_fitness'].max():.3f}.")
    return "\n".join(lines)


def main():
    all_runs = pd.read_csv(out_path("runs.csv"))
    runs = all_runs[all_runs["margin"] == config.SAFETY_MARGIN]
    curves = pd.read_csv(out_path("curves.csv"))
    base = pd.read_csv(out_path("baselines.csv"))
    evals = pd.read_csv(out_path("seed1_all_evaluations.csv"))

    df = load_problems()
    train, val, test = make_splits(df)
    best = best_single_model(train)
    train_ref = Reference(train, best)
    test_ref = Reference(test, best)
    thresholds = make_thresholds(train.features)

    text = []
    text.append("# Results summary\n")
    text.append("Made by analyze_results.py. Costs are shown relative to always using GPT-5 "
                "(the best single model on the training set), so 0.6 means 40% cheaper.\n")
    text.append(f"Training floor: {train_ref.floor:.3f}. Test floor: {test_ref.floor:.3f} "
                f"(GPT-5 test pass rate {test_ref.pass_rate:.3f} minus 0.05).\n")
    text.append("## Baselines\n")
    text.append(baseline_table(base) + "\n")
    text.append("## Safety margin\n")
    text.append(margin_section(all_runs) + "\n")
    text.append(f"## GA vs random search with the margin ({config.N_RUNS} runs each, "
                f"{int(runs['n_evals'].iloc[0])} evaluations per run)\n")
    text.append("Best train fitness is the search fitness, so it uses the raised floor.\n")
    text.append("Values are median (mean ± standard deviation).\n")
    text.append(summary_table(runs) + "\n")
    text.append("## Statistical tests\n")
    text.append("A12 is the chance that a GA run has a higher value than a random search run. "
                "For fitness and cost lower is better, so A12 below 0.5 favours the GA.\n")
    text.append(stats_table(runs) + "\n")
    text.append("## Statistical tests without the margin\n")
    text.append("Same tests for the runs with no safety margin (search floor = real floor). "
                "Best train fitness here uses the real floor, so it can't be compared with the table above.\n")
    text.append(stats_table(all_runs[all_runs["margin"] == 0.0]) + "\n")
    pareto = pd.read_csv(out_path("pareto_runs.csv"))
    text.append(f"## Two objectives: NSGA-II vs random search ({config.N_RUNS} runs each)\n")
    text.append(pareto_section(pareto, runs) + "\n")
    text.append(f"## Feature ablation ({config.N_RUNS} runs each)\n")
    text.append(ablation_section(pd.read_csv(out_path("ablation.csv"))) + "\n")
    text.append("## Parameter tuning\n")
    text.append("Made by tune_params.py on the training and validation sets with the tuning seeds "
                f"({len(config.PARAM_TUNING_SEEDS)} runs per setting, safety margin on). The p-value (Mann-Whitney U) "
                "and A12 compare the best train fitness with the setting in config.py. "
                "Lower fitness is better, so A12 below 0.5 means the other setting did better.\n")
    text.append(tuning_table(pd.read_csv(out_path("param_tuning.csv"))) + "\n")
    text.append("## Penalty weight sensitivity\n")
    text.append(f"Made by penalty_sensitivity.py. The GA and random search are rerun with other penalty weights "
                f"(same seeds 1-{config.N_RUNS}, same budget, safety margin on). Only the search uses the other "
                f"weight. The routers are measured on test with the normal fitness (penalty {config.PENALTY}), "
                "so the rows can be compared. Values are medians over the runs. The p-value (Mann-Whitney U) and "
                f"A12 compare the test fitness with penalty {config.PENALTY} for the same method.\n")
    text.append(penalty_table(pd.read_csv(out_path("penalty_sensitivity.csv"))) + "\n")
    text.append("## Fitness landscape\n")
    text.append(landscape_section(pd.read_csv(out_path("landscape_random.csv")),
                                  pd.read_csv(out_path("landscape.csv")), runs) + "\n")
    text.append("## Final routers (best validation fitness out of all runs)\n")
    text.append(final_router_section(runs, test, thresholds) + "\n")
    text.append("## Problems with starter code\n")
    text.append("LeetCode style problems come with starter code (\"class Solution\"). This explains the first rule "
                "of the GA router, which sends them to GPT-5.\n")
    text.append(starter_code_table(df) + "\n")

    with open(out_path("summary.md"), "w") as f:
        f.write("\n".join(text))

    plot_convergence(curves)
    plot_train_tradeoff(evals, base, train_ref)
    plot_test_results(all_runs, test_ref)
    plot_pareto_fronts(pd.read_csv(out_path("pareto_fronts_seed1.csv")), base)
    print("\n".join(text))


if __name__ == "__main__":
    main()
