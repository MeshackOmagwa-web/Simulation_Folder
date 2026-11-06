# ============================================================
# Rerun CostSensitive x SVM only, after the v3 decision-rule fix.
#
# Hard labels now come from the class-weighted SVM margin, not
# from predict_proba >= 0.5. Seeds, samples, and 5-fold CV match
# Simulation_code_v3.py, so the other 35 cells in the joined file
# stay valid.
#
# Input : results_summary_v3_joined.csv  (from join_machine_results.R)
# Output: the same file, with CostSensitive x SVM rows replaced.
# A backup is written first. Progress is saved every scenario and
# in checkpoint_costsensitive_svm.json so the job can resume.
# ============================================================
import importlib.util
import json
import os
import time
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
JOINED_PATH = os.path.join(HERE, "results_summary_v3_joined.csv")
CHECKPOINT_PATH = os.path.join(HERE, "checkpoint_costsensitive_svm.json")
METHOD = "CostSensitive"
CLF_NAME = "SVM"
CLF_LABEL = "SVM"
N_WORKERS = 2
CHECKPOINT_EVERY = 25


def _load_v3():
    path = os.path.join(HERE, "Simulation_code_v3.py")
    spec = importlib.util.spec_from_file_location("simv3", path)
    sim = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sim)
    return sim


def run_one_cs_svm_iteration(sim, scenario, seed):
    """One MC iteration: shared sample and CV, CostSensitive x SVM only."""
    X, y, fold_splits = sim.build_iteration_folds(scenario, seed=seed)
    fold_metrics = []
    for train_idx, test_idx in fold_splits:
        X_tr_raw, X_te = X.iloc[train_idx], X.iloc[test_idx]
        y_tr_raw, y_te = y.iloc[train_idx], y.iloc[test_idx]
        fold_metrics.append(
            sim.run_single_fit(
                X_tr_raw,
                y_tr_raw,
                X_te,
                y_te,
                scenario["predictors"],
                METHOD,
                CLF_NAME,
                seed,
            )
        )
    return {
        metric: float(np.mean([f[metric] for f in fold_metrics]))
        for metric in sim.METRICS
    }


def _init_worker(n_threads):
    sim = _load_v3()
    sim._configure_runtime_threads(n_threads)
    global _SIM
    _SIM = sim


def _iteration_task(payload):
    scenario, seed, it = payload
    metrics = run_one_cs_svm_iteration(_SIM, scenario, seed)
    return it, metrics


def fresh_acc(sim):
    return {
        "counts": 0,
        "means": {m: 0.0 for m in sim.METRICS},
        "m2": {m: 0.0 for m in sim.METRICS},
    }


def update_acc(sim, acc, metric_values):
    acc["counts"] += 1
    n = acc["counts"]
    for metric in sim.METRICS:
        x_val = metric_values[metric]
        delta = x_val - acc["means"][metric]
        acc["means"][metric] += delta / n
        delta2 = x_val - acc["means"][metric]
        acc["m2"][metric] += delta * delta2


def acc_to_row(sim, scenario, acc):
    n = acc["counts"]
    row = {
        "scenario_id": scenario["scenario_id"],
        "ir_label": scenario["ir_label"],
        "n_total": scenario["n_total"],
        "k_cat": scenario["k_categorical"],
        "p_percent": scenario["p_percent"],
        "method": METHOD,
        "classifier": CLF_LABEL,
        "n_mc_iterations": n,
    }
    for metric in sim.METRICS:
        variance = acc["m2"][metric] / (n - 1) if n > 1 else 0.0
        row[f"{metric}_mean"] = acc["means"][metric]
        row[f"{metric}_sd"] = variance**0.5
    return row


def save_ckpt(sid, it_count, acc):
    payload = {"scenario_id": sid, "it_count": it_count, "accumulator": acc}
    tmp = CHECKPOINT_PATH + ".tmp"
    with open(tmp, "w") as f:
        json.dump(payload, f)
    os.replace(tmp, CHECKPOINT_PATH)


def load_ckpt(sid):
    if not os.path.exists(CHECKPOINT_PATH):
        return None
    try:
        with open(CHECKPOINT_PATH) as f:
            ckpt = json.load(f)
    except (json.JSONDecodeError, OSError):
        return None
    if ckpt.get("scenario_id") != sid:
        return None
    return ckpt["it_count"], ckpt["accumulator"]


def replace_row(joined, new_row):
    mask = (
        (joined["scenario_id"] == new_row["scenario_id"])
        & (joined["method"] == METHOD)
        & (joined["classifier"] == CLF_LABEL)
    )
    if not mask.any():
        raise RuntimeError(
            f"No CostSensitive x SVM row for scenario {new_row['scenario_id']}"
        )
    for col, val in new_row.items():
        joined.loc[mask, col] = val
    return joined


def run_iterations(sim, scenario, it_start, iteration_seeds, acc):
    todo = list(range(it_start, sim.N_MC_ITERATIONS))
    completed = it_start
    pending = {}
    sid = scenario["scenario_id"]

    def apply_ready():
        nonlocal completed
        while completed in pending:
            update_acc(sim, acc, pending.pop(completed))
            completed += 1
            if completed % CHECKPOINT_EVERY == 0:
                save_ckpt(sid, completed, acc)
                print(
                    f"  scenario {sid} checkpoint {completed}/{sim.N_MC_ITERATIONS}"
                )
        return completed

    try:
        if N_WORKERS <= 1 or len(todo) <= 1:
            for it in todo:
                pending[it] = run_one_cs_svm_iteration(
                    sim, scenario, int(iteration_seeds[it])
                )
                apply_ready()
        else:
            ctx = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(
                max_workers=N_WORKERS,
                mp_context=ctx,
                initializer=_init_worker,
                initargs=(sim.THREADS_PER_WORKER,),
            ) as pool:
                futures = [
                    pool.submit(
                        _iteration_task,
                        (scenario, int(iteration_seeds[it]), it),
                    )
                    for it in todo
                ]
                for fut in as_completed(futures):
                    it, metrics = fut.result()
                    pending[it] = metrics
                    apply_ready()
    except Exception:
        save_ckpt(sid, completed, acc)
        raise
    return completed, acc


def main():
    if not os.path.exists(JOINED_PATH):
        raise FileNotFoundError(
            f"{JOINED_PATH} not found. Run join_machine_results.R first."
        )

    print("Loading Simulation_code_v3.py ...")
    sim = _load_v3()
    sim._configure_runtime_threads(sim.THREADS_PER_WORKER)

    joined = pd.read_csv(JOINED_PATH)
    done_ids = sorted(
        joined.loc[
            (joined["method"] == METHOD) & (joined["classifier"] == CLF_LABEL),
            "scenario_id",
        ].unique()
        .tolist()
    )
    if not done_ids:
        raise RuntimeError("Joined file has no CostSensitive x SVM rows.")

    backup = JOINED_PATH + ".bak"
    if not os.path.exists(backup):
        joined.to_csv(backup, index=False)
        print("Backup written:", backup)

    replaced_path = JOINED_PATH + ".replaced_ids.txt"
    already = set()
    if os.path.exists(replaced_path):
        with open(replaced_path) as f:
            already = {int(line.strip()) for line in f if line.strip()}

    full_grid = {s["scenario_id"]: s for s in sim.generate_all_scenarios()}
    todo_ids = [sid for sid in done_ids if sid not in already]
    print(
        f"CostSensitive x SVM rows in join: {len(done_ids)}. "
        f"Already replaced: {len(already)}. Remaining: {len(todo_ids)}."
    )

    t0 = time.time()
    n_this_run = 0
    for i, sid in enumerate(todo_ids, start=1):
        scenario = full_grid[int(sid)]
        scenario_seed = sim.RANDOM_STATE + int(sid)
        it_seed_rng = np.random.default_rng(scenario_seed)
        iteration_seeds = it_seed_rng.integers(
            0, 2**31 - 1, size=sim.N_MC_ITERATIONS
        )

        ckpt = load_ckpt(int(sid))
        if ckpt is not None:
            it_start, acc = ckpt
            print(
                f"[{i}/{len(todo_ids)}] scenario {sid} "
                f"resume from iteration {it_start}/{sim.N_MC_ITERATIONS}"
            )
        else:
            it_start = 0
            acc = fresh_acc(sim)
            print(
                f"[{i}/{len(todo_ids)}] scenario {sid} "
                f"IR={scenario['ir_label']} N={scenario['n_total']} "
                f"k={scenario['k_categorical']}"
            )

        run_iterations(sim, scenario, it_start, iteration_seeds, acc)
        new_row = acc_to_row(sim, scenario, acc)
        joined = replace_row(joined, new_row)
        joined.to_csv(JOINED_PATH, index=False)
        with open(replaced_path, "a") as f:
            f.write(f"{sid}\n")
        if os.path.exists(CHECKPOINT_PATH):
            os.remove(CHECKPOINT_PATH)
        n_this_run += 1
        elapsed = (time.time() - t0) / 60
        print(
            f"  wrote CostSensitive x SVM for scenario {sid} | "
            f"{n_this_run} this run | {elapsed:.1f} min"
        )

    print("CostSensitive x SVM replacement complete ->", JOINED_PATH)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
