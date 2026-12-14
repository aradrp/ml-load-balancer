"""Predict processing times, schedule test requests, and evaluate the schedules."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor


ROOT = Path(__file__).resolve().parent
SEED = 42
SERVERS = ("A", "B")
REQUEST_TYPES = {"CPU-intensive", "IO-intensive"}
REQUEST_ID = "Request_ID"
TARGET = "Processing_Time"
ACTUAL = "Actual_Processing_Time"
KEYS = [REQUEST_ID, "Server"]
NUMERIC = ["Request_Size", "Server_Speed"]
CATEGORICAL = ["Request_Type", "Server"]
FEATURES = ("Request_Size", "Request_Type", "Server", "Server_Speed")
TEST_IDS = [f"TEST-{index:03d}" for index in range(1, 49)]


def read_table(path, columns, row_count, key, numeric=(), nonnegative=()):
    frame = pd.read_csv(path, encoding="utf-8-sig", usecols=columns)
    if len(frame) != row_count or frame.isna().any().any():
        raise ValueError(f"{path.name}: expected {row_count} complete rows.")
    if frame.duplicated(key).any():
        raise ValueError(f"{path.name}: duplicate key {key}.")
    for column in numeric:
        frame[column] = pd.to_numeric(frame[column], errors="raise")
        below_minimum = frame[column] < 0 if column in nonnegative else frame[column] <= 0
        if not np.isfinite(frame[column]).all() or below_minimum.any():
            raise ValueError(f"{path.name}: invalid values in {column}.")
    return frame


def read_inputs(data_dir):
    training = read_table(data_dir / "training_data.csv", [REQUEST_ID, *FEATURES, TARGET],
                          480, KEYS, [*NUMERIC, TARGET], nonnegative=["Request_Size"])
    requests = read_table(data_dir / "test_requests.csv",
                          [REQUEST_ID, "Request_Size", "Request_Type"], 48, REQUEST_ID,
                          ["Request_Size"], nonnegative=["Request_Size"])
    servers = read_table(data_dir / "server_specs.csv", ["Server", "Server_Speed"],
                         2, "Server", ["Server_Speed"])
    groups = training.groupby(REQUEST_ID)
    if (set(training["Server"]) != set(SERVERS) or not groups.size().eq(2).all()
            or not groups[["Request_Size", "Request_Type"]].nunique().eq(1).all().all()):
        raise ValueError("training_data.csv: expected 240 consistent requests paired with A and B.")
    if set(servers["Server"]) != set(SERVERS):
        raise ValueError("server_specs.csv: expected exactly servers A and B.")
    if sorted(requests[REQUEST_ID]) != TEST_IDS or set(training[REQUEST_ID]) & set(TEST_IDS):
        raise ValueError("Expected TEST-001 through TEST-048, disjoint from training IDs.")
    if not (set(training["Request_Type"]) | set(requests["Request_Type"])) <= REQUEST_TYPES:
        raise ValueError("Request_Type must be CPU-intensive or IO-intensive.")
    return training, requests.sort_values(REQUEST_ID), servers


def read_actual_times(path, pairs):
    actual = read_table(path, [*KEYS, TARGET], len(pairs), KEYS, [TARGET])
    if set(actual[KEYS].itertuples(index=False, name=None)) != set(
            pairs[KEYS].itertuples(index=False, name=None)):
        raise ValueError(f"{path.name}: expected exact test request–server pairs.")
    return actual.rename(columns={TARGET: ACTUAL})


def feature_frame(frame):
    return frame.loc[:, list(FEATURES)]


def build_test_pairs(requests, servers):
    return requests.merge(servers, how="cross").sort_values(KEYS, ignore_index=True)


def build_models():
    estimators = {
        "Ridge": Ridge(alpha=1.0),
        "Decision Tree": DecisionTreeRegressor(min_samples_leaf=3, random_state=SEED),
        "Random Forest": RandomForestRegressor(n_estimators=200, min_samples_leaf=2,
                                               random_state=SEED, n_jobs=1),
    }
    return {
        name: make_pipeline(
            ColumnTransformer([
                ("numeric", StandardScaler() if name == "Ridge" else "passthrough", NUMERIC),
                ("categories", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                 CATEGORICAL),
            ]),
            estimator,
        )
        for name, estimator in estimators.items()
    }


def positive_predictions(values):
    if not np.isfinite(values).all():
        raise ValueError("A model produced a non-finite prediction.")
    return np.where(values <= 0, 0.01, values)


def round_robin(request_ids):
    rows = [(request_id, SERVERS[index % len(SERVERS)])
            for index, request_id in enumerate(sorted(request_ids))]
    return pd.DataFrame(rows, columns=KEYS)


def greedy_schedule(predictions):
    loads = dict.fromkeys(SERVERS, 0.0)
    assignments = []
    for request_id, time_a, time_b in predictions.sort_index()[list(SERVERS)].itertuples():
        finish_a = loads["A"] + time_a
        finish_b = loads["B"] + time_b
        if finish_a <= finish_b:
            server, duration, finish = "A", time_a, finish_a
        else:
            server, duration, finish = "B", time_b, finish_b
        loads[server] = finish
        assignments.append((request_id, server, duration, finish_a, finish_b))
    return pd.DataFrame(assignments, columns=[
        *KEYS, "Predicted_Time", "Estimated_Finish_A", "Estimated_Finish_B",
    ])


def evaluate_predictions(predicted, actual_times):
    joined = predicted.merge(actual_times, on=KEYS, how="left", validate="one_to_one")
    actual, forecast = joined[ACTUAL], joined["Predicted_Time"]
    return float(mean_absolute_error(actual, forecast)), float(mean_squared_error(
        actual, forecast,
    ) ** 0.5)


def replay(assignments, actual_times):
    timeline = assignments.merge(actual_times, on=KEYS, how="left", validate="one_to_one")
    if timeline[ACTUAL].isna().any():
        raise ValueError("A scheduled request–server pair has no actual time.")
    loads = dict.fromkeys(SERVERS, 0.0)
    starts, finishes = [], []
    for server, duration in timeline[["Server", ACTUAL]].itertuples(index=False, name=None):
        start = loads[server]
        finish = start + duration
        starts.append(start)
        finishes.append(finish)
        loads[server] = finish
    timeline["Start_Time"] = starts
    timeline["Finish_Time"] = finishes
    timeline["Waiting_Time"] = starts
    return timeline, max(finishes), float(timeline["Waiting_Time"].mean())


def run(data_dir, output_dir):
    from presentation import write_outputs

    training, requests, servers = read_inputs(data_dir)
    pairs = build_test_pairs(requests, servers)
    forecasts = {}
    schedules = {"Round Robin": round_robin(requests[REQUEST_ID])}
    for name, model in build_models().items():
        model.fit(feature_frame(training), training[TARGET])
        forecast = pairs[KEYS].copy()
        forecast["Predicted_Time"] = positive_predictions(model.predict(feature_frame(pairs)))
        forecasts[name] = forecast
        schedules[f"{name} + LB"] = greedy_schedule(
            forecast.pivot(index=REQUEST_ID, columns="Server", values="Predicted_Time"),
        )

    # All four assignments are fixed before the answer file is opened.
    actual_times = read_actual_times(data_dir / "test_actual_times.csv", pairs)
    errors = {f"{name} + LB": evaluate_predictions(forecast, actual_times)
              for name, forecast in forecasts.items()}
    metrics, timelines = [], {}
    for method, assignments in schedules.items():
        timeline, makespan, mean_wait = replay(assignments, actual_times)
        mae, rmse = errors.get(method, (None, None))
        metrics.append((method, mae, rmse, makespan, mean_wait))
        timelines[method] = timeline

    summary = pd.DataFrame(metrics, columns=[
        "Method", "MAE", "RMSE", "Makespan", "Average_Waiting_Time",
    ])
    write_outputs(output_dir, summary, forecasts, timelines, actual_times, pairs, servers, SEED)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data",
                        help="Directory holding the four assignment CSV files.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results",
                        help="Directory for CSVs, plots, and the HTML report.")
    args = parser.parse_args()
    try:
        summary = run(args.data_dir, args.output_dir)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")
    print(summary.fillna("-").to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"Outputs: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
