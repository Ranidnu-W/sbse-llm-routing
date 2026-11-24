"""Builds data/processed/problems.csv from the raw LLMRouterBench files.

Run download_data.sh first. The output has one row per LiveCodeBench problem
with the prompt features plus the recorded pass/fail score and cost of each of
our three models.
"""
import hashlib

import pandas as pd

import config
from routing.data import load_raw_records
from routing.features import compute_features


def main():
    records = []
    for model in config.MODELS:
        recs, path = load_raw_records(model)
        print(f"{model}: {len(recs)} records from {path}")
        records.append(recs)

    n = len(records[0])
    for j in range(len(config.MODELS)):
        if len(records[j]) != n:
            raise ValueError("models have a different number of records")

    rows = []
    for i in range(n):
        first = records[0][i]

        # make sure row i is the same problem for every model
        for j in range(1, len(config.MODELS)):
            other = records[j][i]
            if other["index"] != first["index"] or other["origin_query"] != first["origin_query"]:
                raise ValueError(f"row {i} is not the same problem for all models")

        row = {}
        row["problem_id"] = first["index"]
        row["question_hash"] = hashlib.md5(first["origin_query"].encode()).hexdigest()[:12]
        row.update(compute_features(first["origin_query"], first["prompt"]))

        for j in range(len(config.MODELS)):
            rec = records[j][i]
            if rec["score"] not in (0.0, 1.0):
                raise ValueError(f"unexpected score {rec['score']} for row {i}")
            if rec["cost"] is None:
                raise ValueError(f"missing cost for row {i}")
            row["score_" + str(j)] = int(rec["score"])
            row["cost_" + str(j)] = rec["cost"]

        row["question"] = first["origin_query"]
        rows.append(row)

    df = pd.DataFrame(rows)
    if df["question_hash"].nunique() != len(df):
        print("warning: some questions appear more than once")

    df.to_csv(config.PROCESSED_FILE, index=False)
    print(f"saved {len(df)} problems to {config.PROCESSED_FILE}")

    print("\npass rate and mean cost per problem:")
    for j in range(len(config.MODELS)):
        print(f"  {config.MODEL_NAMES[j]:12s} pass rate {df['score_' + str(j)].mean():.3f}"
              f"   mean cost ${df['cost_' + str(j)].mean():.5f}")


if __name__ == "__main__":
    main()
