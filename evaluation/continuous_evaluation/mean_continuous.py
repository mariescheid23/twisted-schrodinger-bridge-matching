import csv
import math
import os
import statistics


THIS_DIR = os.path.dirname(__file__)
RAW_RESULTS_PATH = os.path.join(THIS_DIR, "continuous_eval_results.csv")
MEAN_RESULTS_PATH = os.path.join(THIS_DIR, "mean_continuous_results.csv")

ID_COLUMNS = {"run_name", "seed",}
REQUIRED_RAW_COLUMNS = {"run_name", "seed"}


def parse_float(value):
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(parsed):
        return None
    return parsed


def main():
    with open(RAW_RESULTS_PATH, newline="") as f:
        reader = csv.DictReader(f)
        raw_rows = list(reader)
        fieldnames = reader.fieldnames

    if fieldnames is None:
        raise ValueError(f"No header found in {RAW_RESULTS_PATH}")
    missing_columns = REQUIRED_RAW_COLUMNS - set(fieldnames)
    if missing_columns:
        raise ValueError(
            f"{RAW_RESULTS_PATH} does not look like the per-seed CSV. "
            f"Missing columns: {sorted(missing_columns)}"
        )

    metric_columns = [column for column in fieldnames if column not in ID_COLUMNS]
    if any(column.endswith("_se") for column in metric_columns):
        raise ValueError(
            f"{RAW_RESULTS_PATH} still has standard-error columns. "
            "Regenerate it with eval_continuous_setting.py before running this script."
        )

    rows_by_run = {}
    run_order = []
    for row in raw_rows:
        run_name = row["run_name"]
        if run_name not in rows_by_run:
            rows_by_run[run_name] = []
            run_order.append(run_name)
        rows_by_run[run_name].append(row)

    columns = ["run_name", "num_seeds"]
    for metric in metric_columns:
        columns.append(f"{metric}_mean")
        columns.append(f"{metric}_std")

    averaged_rows = []
    for run_name in run_order:
        rows = rows_by_run[run_name]
        averaged = {
            "run_name": f"{run_name}_avg",
            "num_seeds": len(rows),
        }

        for metric in metric_columns:
            values = [parse_float(row.get(metric, "")) for row in rows]
            values = [value for value in values if value is not None]
            averaged[f"{metric}_mean"] = statistics.mean(values) if values else math.nan
            averaged[f"{metric}_std"] = statistics.stdev(values) if len(values) > 1 else math.nan

        averaged_rows.append(averaged)

    with open(MEAN_RESULTS_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(averaged_rows)


if __name__ == "__main__":
    main()
