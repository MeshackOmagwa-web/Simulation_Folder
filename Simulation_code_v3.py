# ============================================================
# SIMULATION CODE v3
# Full-factorial Monte Carlo study of class-imbalance methods
# for diabetes prediction (BRFSS 2024).
#
# Design factors: IR (8) x N (6) x k categorical predictors (6)
#   = 288 scenarios. Each scenario is repeated N_MC_ITERATIONS
#   times. Within an iteration: one sample, one 5-fold CV split,
#   three imbalance methods, twelve classifiers, six metrics.
#
# Parallelism: two Monte Carlo iteration processes per machine,
#   six BLAS/TF/PyTorch threads each (12 logical processors).
# Set MACHINE_ID to 1-5 before running; each machine writes
#   results_summary_v3_machine{MACHINE_ID}.csv
# ============================================================

# ============================================================
# BIT 0 : MACHINE PROFILE AND THREAD CAPS (before NumPy/TF)
# ============================================================
# Thread environment variables must be set before NumPy, PyTorch,
# and TensorFlow initialise, otherwise each library may take all
# cores and two workers would oversubscribe memory.
# ------------------------------------------------------------
import os
import multiprocessing

# Set this to 1, 2, 3, 4, or 5 on each machine.
MACHINE_ID = 4

# Two iteration workers, six threads each. Fits 12 logical
# processors and 16 GB RAM with CTGAN and Keras loaded.
N_ITER_WORKERS = 2
THREADS_PER_WORKER = 6
MACHINE_CORES = 12
MACHINE_RAM_GB = 16

assert N_ITER_WORKERS * THREADS_PER_WORKER <= MACHINE_CORES, (
    "Thread budget exceeds the machine's cores"
)


def _apply_thread_env(n_threads):
    """Cap BLAS / TF thread pools for this process."""
    n = str(int(n_threads))
    for var in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "TF_NUM_INTRAOP_THREADS",
    ):
        os.environ[var] = n
    os.environ["TF_NUM_INTEROP_THREADS"] = "1"
    os.environ["OMP_WAIT_POLICY"] = "PASSIVE"


_apply_thread_env(THREADS_PER_WORKER)

# ============================================================
# BIT 1 : IMPORTS, REPRODUCIBILITY, AND DATA IMPORT
# ============================================================

import numpy as np
import pandas as pd
import warnings
import joblib
import gc
import psutil

_MEM_PROCESS = psutil.Process(os.getpid())


def _rss_mb():
    """Current process resident memory, in MB - for diagnostic logging only."""
    return _MEM_PROCESS.memory_info().rss / (1024 ** 2)

# Keep sklearn / imbalanced-learn internal Parallel calls on one
# thread so they do not fight the two iteration workers.
joblib.parallel_config(n_jobs=1)
warnings.filterwarnings(
    "ignore", message=".*sklearn.utils.parallel.delayed.*", category=UserWarning
)

# ------------------------------------------------------------
# Global seed: controls ALL randomness in the pipeline
# (resampling, scenario draws, CV splits, model initialisation)
# ------------------------------------------------------------
RANDOM_STATE = 42
rng = np.random.default_rng(RANDOM_STATE)  # master random generator

# ------------------------------------------------------------
# Import the final analytical dataset (imported ONCE;
# every iteration will resample from this object in memory)
# ------------------------------------------------------------
brfss_data = pd.read_csv("brfss_2024_final.csv")

# ------------------------------------------------------------
# Verification: confirm the data matches the methodology
# (291,056 observations x 22 columns; minority = 14.7%)
# ------------------------------------------------------------
print("Shape:", brfss_data.shape)  # expected: (291056, 22)
print("Columns:", list(brfss_data.columns))  # to confirm exact names

# ============================================================
# BIT 2 : DATA VERIFICATION AGAINST THE METHODOLOGY
# ============================================================
# Hard checks: the pipeline must NEVER run on data that does
# not match the documented analytical dataset. assert stops execution with a message
# if any expectation fails.
# ------------------------------------------------------------

TARGET_COL = "diabetes_binary"  # confirmed exact column name

# Expected values from the methodology
EXPECTED_SHAPE = (291_056, 22)
EXPECTED_MINORITY = 42_725  # diabetic cases   (class 1)
EXPECTED_MAJORITY = 248_331  # non-diabetic     (class 0)

# ------------------------------------------------------------
# Check 1: dataset dimensions
# ------------------------------------------------------------
assert (
    brfss_data.shape == EXPECTED_SHAPE
), f"Shape mismatch: got {brfss_data.shape}, expected {EXPECTED_SHAPE}"

# ------------------------------------------------------------
# Check 2: class counts (minority / majority)
# ------------------------------------------------------------
class_counts = brfss_data[TARGET_COL].value_counts()
n_minority = class_counts[1]  # diabetic
n_majority = class_counts[0]  # non-diabetic

assert (
    n_minority == EXPECTED_MINORITY
), f"Minority count mismatch: got {n_minority}, expected {EXPECTED_MINORITY}"
assert (
    n_majority == EXPECTED_MAJORITY
), f"Majority count mismatch: got {n_majority}, expected {EXPECTED_MAJORITY}"

# ------------------------------------------------------------
# Check 3: no missing values (listwise deletion was already
# applied across all 22 variables in preprocessing)
# ------------------------------------------------------------
assert brfss_data.isna().sum().sum() == 0, "Unexpected missing values found"

# ------------------------------------------------------------
# Report the verified distribution
# ------------------------------------------------------------
natural_ir = n_majority / n_minority
print(
    f"Minority (diabetic)     : {n_minority:,} ({100*n_minority/len(brfss_data):.1f}%)"
)
print(
    f"Majority (non-diabetic) : {n_majority:,} ({100*n_majority/len(brfss_data):.1f}%)"
)
print(f"Natural IR              : 1:{natural_ir:.2f}")
print("All verification checks passed.")

# ============================================================
# BIT 3 : PREDICTOR STRUCTURE AND DOMAIN MAPPING
# ============================================================
# Factor 3 (Proportion of categorical predictors) needs two ingredients:
#   1. the FIXED CONTINUOUS CORE - always included in every scenario
#   2. the 18 categorical predictors, organised into 6 domains
#      for STRATIFIED DOMAIN-BASED sampling (spreading k across
#      domains keeps every scenario clinically representative,
#      instead of e.g. drawing only demographic variables)
# ------------------------------------------------------------

# ------------------------------------------------------------
# 3.1 Fixed continuous core (always present; never sampled)
# ------------------------------------------------------------
CONTINUOUS_PREDICTORS = ["_BMI5", "PHYSHLTH", "MENTHLTH"]

# ------------------------------------------------------------
# 3.2 The 18 categorical predictors mapped to their 6 domains
#     (domain sizes are unequal: 3+2+2+2+4+5 = 18)
# ------------------------------------------------------------
CATEGORICAL_DOMAINS = {
    "Lifestyle": ["SMOKE100", "_TOTINDA", "_RFDRHV9"],
    "Cardiovascular": ["CVDSTRK3", "_MICHD"],
    "AccessToCare": ["_HLTHPL2", "MEDCOST1"],
    "HealthStatus": ["GENHLTH", "DIFFWALK"],
    "Comorbidity": ["ADDEPEV3", "HAVARTH4", "CHCKDNY2", "_CASTHM1"],
    "Demographic": ["_SEX", "_AGEG5YR", "EDUCA", "INCOME3", "MARITAL"],
}

# Flat list of all categorical predictors (order preserved)
CATEGORICAL_PREDICTORS = [
    var for domain in CATEGORICAL_DOMAINS.values() for var in domain
]

# ------------------------------------------------------------
# 3.3 Factor 3 levels: number of categorical predictors added
#     on top of the continuous core
#     k in {0, 6, 9, 12, 15, 18} -> P in {0%, 66.7%, ..., 85.7%}
# ------------------------------------------------------------
K_CATEGORICAL_LEVELS = [0, 6, 9, 12, 15, 18]

# ------------------------------------------------------------
# 3.4 Verification: mapping is complete and consistent
# ------------------------------------------------------------
# Exactly 18 categorical predictors, no duplicates
assert len(CATEGORICAL_PREDICTORS) == 18, "Expected 18 categorical predictors"
assert len(set(CATEGORICAL_PREDICTORS)) == 18, "Duplicate variable in domains"

# Continuous core + categoricals + target = all 22 columns, none missed
all_mapped = set(CONTINUOUS_PREDICTORS) | set(CATEGORICAL_PREDICTORS) | {TARGET_COL}
assert all_mapped == set(brfss_data.columns), (
    f"Column mismatch: unmapped = {set(brfss_data.columns) - all_mapped}, "
    f"unknown = {all_mapped - set(brfss_data.columns)}"
)

print("Predictor structure verified:")
print(f"  Continuous core : {CONTINUOUS_PREDICTORS}")
for domain, variables in CATEGORICAL_DOMAINS.items():
    print(f"  {domain:<15}: {variables}")
print("All 22 columns accounted for.")

# ============================================================
# BIT 3b : MEASUREMENT TYPES FOR VARIABLES
# ============================================================
# Used later for encoding decisions and for declaring
# categorical columns to SMOTE-NC and CTGAN.
# ------------------------------------------------------------

BINARY_VARS = [
    "SMOKE100",
    "_TOTINDA",
    "_RFDRHV9",
    "CVDSTRK3",
    "_MICHD",
    "_HLTHPL2",
    "MEDCOST1",
    "DIFFWALK",
    "_SEX",
    "ADDEPEV3",
    "HAVARTH4",
    "CHCKDNY2",
    "_CASTHM1",
]

ORDINAL_VARS = [
    "GENHLTH",  # general health, 1 (excellent) - 5 (poor)
    "_AGEG5YR",  # age group,      1 (18-24)     - 13 (80+)
    "EDUCA",  # education,      1 (no school) - 6 (college)
    "INCOME3",
]  # income,         1 (<$10k)     - 11 ($200k+)

NOMINAL_VARS = ["MARITAL"]  # 1 (married) - 6 (unmarried couple);
# codes have NO order -> must be
# one-hot encoded for distance/linear
# classifiers (LR, SVM, KNN, LDA, MLP)

# Consistency check: types cover exactly the 18 categoricals
assert set(BINARY_VARS + ORDINAL_VARS + NOMINAL_VARS) == set(CATEGORICAL_PREDICTORS)
assert len(BINARY_VARS + ORDINAL_VARS + NOMINAL_VARS) == 18

print("Measurement types recorded: 13 binary, 4 ordinal, 1 nominal.")

# ============================================================
# BIT 4 : PREDEFINED FACTOR LEVELS + STRATIFIED DOMAIN-BASED
#         SELECTION OF CATEGORICAL PREDICTORS
# ============================================================

# ------------------------------------------------------------
# 4.1 Factor 1 - IR: 8 predefined levels
#     Each level -> (minority size, majority size)
#     Milder than natural 1:5.81 -> downsample MAJORITY
#     More severe than natural   -> downsample MINORITY
# ------------------------------------------------------------
IR_LEVELS = {
    "1:2": (42_725, 85_450),
    "1:3": (42_725, 128_175),
    "1:5": (42_725, 213_625),
    "1:8": (31_041, 248_331),
    "1:10": (24_833, 248_331),
    "1:15": (16_555, 248_331),
    "1:20": (12_416, 248_331),
    "1:30": (8_277, 248_331),
}

# ------------------------------------------------------------
# 4.2 Factor 2 - N: 6 predefined levels
# ------------------------------------------------------------
N_LEVELS = [
    500,
    1_000,
    2_000,
    3_000,
    5_000,
    10_000,
]


# ------------------------------------------------------------
# 4.3 Stratified domain-based selection of k categorical
#     predictors
# ------------------------------------------------------------
def select_categorical_predictors(k, rng):
    """
    Select k categorical predictors, spread across the 6 domains
    as evenly as possible (stratified domain-based sampling).

    Allocation: round-robin. In each round, every domain that
    still has unselected variables receives one slot, visiting
    domains in random order; rounds repeat until k slots are
    allocated. This guarantees:
      - domain counts differ by at most 1 (maximal evenness),
      - no domain is asked for more variables than it contains,
      - which domains get the 'extra' slot is random each time.
    Then, within each domain, the allocated number of variables
    is drawn at random without replacement.
    """
    if k == 0:
        return []  # continuous-only scenario

    # --- Step 1: decide how many variables each domain contributes
    domain_names = list(CATEGORICAL_DOMAINS.keys())
    allocation = {d: 0 for d in domain_names}
    remaining = k
    while remaining > 0:
        # domains that can still contribute at least one more variable
        available = [
            d for d in domain_names if allocation[d] < len(CATEGORICAL_DOMAINS[d])
        ]
        rng.shuffle(available)  # random visiting order
        for d in available:
            if remaining == 0:
                break
            allocation[d] += 1
            remaining -= 1

    # --- Step 2: draw the variables within each domain
    selected = []
    for d, n_from_domain in allocation.items():
        if n_from_domain > 0:
            chosen = rng.choice(
                CATEGORICAL_DOMAINS[d], size=n_from_domain, replace=False
            )
            selected.extend(chosen.tolist())
    return selected


# ------------------------------------------------------------
# 4.4 Quick demonstration for every k level (visual check)
# ------------------------------------------------------------
if __name__ == "__main__":
    for k in K_CATEGORICAL_LEVELS:
        sel = select_categorical_predictors(k, rng)
        print(f"k = {k:>2} -> {len(sel):>2} selected : {sel}")

# ============================================================
# BIT 5 : FULL FACTORIAL SCENARIO GRID (IR x N x P)
# ============================================================
# Every (IR, N, k) combination is enumerated once, in a fixed
# order. Categorical predictors for a scenario are chosen here
# (seeded by scenario_id) and then held fixed; Monte Carlo
# repeats only redraw rows, CV splits, and model fits.
# Currently: 8 IR x 6 N x 6 k = 288 scenarios.
# ------------------------------------------------------------
import itertools


def generate_all_scenarios():
    """
    Enumerate the full factorial grid: every (IR, N, k) triple,
    in a fixed, reproducible order.

    Returns a list of scenario dictionaries - one per cell of the
    design (len(IR_LEVELS) x len(N_LEVELS) x len(K_CATEGORICAL_LEVELS)
    total) - each carrying a unique scenario_id and its own concrete
    predictor set.
    """
    grid = list(itertools.product(IR_LEVELS.keys(), N_LEVELS, K_CATEGORICAL_LEVELS))
    expected = len(IR_LEVELS) * len(N_LEVELS) * len(K_CATEGORICAL_LEVELS)
    assert len(grid) == expected, f"Expected {expected} cells, got {len(grid)}"

    scenarios = []
    for scenario_id, (ir_label, n_total, k) in enumerate(grid, start=1):
        n_min, n_maj = IR_LEVELS[ir_label]

        # Deterministic, scenario-specific RNG: WHICH k categorical
        # predictors are selected is fixed once per scenario here,
        # not re-randomised on every later use of this scenario.
        scen_rng = np.random.default_rng(RANDOM_STATE + scenario_id)
        categorical_selected = select_categorical_predictors(k, scen_rng)
        predictors = CONTINUOUS_PREDICTORS + categorical_selected
        p_percent = 100 * k / len(predictors)  # P

        scenarios.append(
            {
                "scenario_id": scenario_id,  # 1 ... len(ALL_SCENARIOS)
                "ir_label": ir_label,  # e.g. "1:10"
                "n_minority_ir": n_min,  # minority size of IR partition
                "n_majority_ir": n_maj,  # majority size of IR partition
                "n_total": n_total,  # e.g. 5000
                "k_categorical": k,  # e.g. 9
                "p_percent": round(p_percent, 1),  # e.g. 75.0
                "predictors": predictors,  # continuous core + selected
            }
        )

    return scenarios


# ------------------------------------------------------------
# Build the grid once; every later Bit reuses ALL_SCENARIOS.
# ------------------------------------------------------------
ALL_SCENARIOS = generate_all_scenarios()

print(
    f"Full factorial grid built: {len(ALL_SCENARIOS)} scenarios "
    f"({len(IR_LEVELS)} IR x {len(N_LEVELS)} N x {len(K_CATEGORICAL_LEVELS)} P levels)."
)
for s in ALL_SCENARIOS[:3]:
    print(
        f"  Scenario {s['scenario_id']:>3}: IR={s['ir_label']:<5} "
        f"N={s['n_total']:<6} k={s['k_categorical']:<2} P={s['p_percent']}%"
    )
    print(f"     predictors: {s['predictors']}")

# ============================================================
# BIT 5b : MULTI-MACHINE SCENARIO SPLIT
# ============================================================
# Consecutive, non-overlapping slices of ALL_SCENARIOS. Counts
# must sum to the full grid (288). MACHINE_ID in Bit 0 selects
# which slice this process runs.
# ------------------------------------------------------------

MACHINE_SCENARIO_COUNTS = [
    69,  # machine 1: scenarios 1-69
    69,  # machine 2: scenarios 70-138
    69,  # machine 3: scenarios 139-207
    69,  # machine 4: scenarios 208-276
    12,  # machine 5: scenarios 277-288
]

assert len(MACHINE_SCENARIO_COUNTS) == 5, "Expected exactly 5 machine counts"
assert 1 <= MACHINE_ID <= 5, "MACHINE_ID must be 1-5"
assert sum(MACHINE_SCENARIO_COUNTS) == len(ALL_SCENARIOS), (
    f"MACHINE_SCENARIO_COUNTS sums to {sum(MACHINE_SCENARIO_COUNTS)}, but there are "
    f"{len(ALL_SCENARIOS)} total scenarios - adjust the counts so they add up."
)

_boundaries = [0] + list(itertools.accumulate(MACHINE_SCENARIO_COUNTS))
_start, _end = _boundaries[MACHINE_ID - 1], _boundaries[MACHINE_ID]
ALL_SCENARIOS = ALL_SCENARIOS[_start:_end]  # this machine's slice only

print(
    f"Machine {MACHINE_ID}/5: assigned scenario_id "
    f"{ALL_SCENARIOS[0]['scenario_id']}-{ALL_SCENARIOS[-1]['scenario_id']} "
    f"({len(ALL_SCENARIOS)} of {sum(MACHINE_SCENARIO_COUNTS)} total scenarios)."
)
print(
    f"Compute profile: {N_ITER_WORKERS} iteration worker(s), "
    f"{THREADS_PER_WORKER} threads/worker "
    f"({MACHINE_CORES} cores, {MACHINE_RAM_GB} GB RAM)."
)

# ============================================================
# BIT 6 : IR PARTITION - BIDIRECTIONAL SUBSAMPLING
# ============================================================


def build_ir_partition(scenario, seed):
    """
    Construct the IR-adjusted dataset for one scenario by
    subsampling the FULL dataset (brfss_data) down to the exact
    class sizes of the scenario's IR level:

      - IR milder than natural (1:2, 1:3, 1:5):
          keep ALL 42,725 minority cases,
          downsample the MAJORITY to the target size
      - IR more severe than natural (1:8 ... 1:30):
          keep ALL 248,331 majority cases,
          downsample the MINORITY to the target size

    Both directions are handled by the same two lines: each class
    is sampled down to its target size, and sampling a class to
    its own full size simply keeps it complete.

    'seed' makes each iteration's partition reproducible on its
    own: re-running iteration i alone yields the identical data
    without replaying the whole pipeline.
    """
    n_min_target = scenario["n_minority_ir"]
    n_maj_target = scenario["n_majority_ir"]

    # Split the full dataset by class (views, cheap)
    minority_full = brfss_data[brfss_data[TARGET_COL] == 1]
    majority_full = brfss_data[brfss_data[TARGET_COL] == 0]

    # Downsample each class to its target size (no replacement:
    # subsampling real observations, never duplicating them)
    minority_part = minority_full.sample(
        n=n_min_target, replace=False, random_state=seed
    )
    majority_part = majority_full.sample(
        n=n_maj_target, replace=False, random_state=seed
    )

    # Combine and shuffle rows so classes are not stored in blocks
    ir_partition = (
        pd.concat([minority_part, majority_part])
        .sample(frac=1, random_state=seed)  # shuffle
        .reset_index(drop=True)
    )

    # --- Safety checks: exact sizes achieved ---------------------
    counts = ir_partition[TARGET_COL].value_counts()
    assert counts[1] == n_min_target, "Minority size mismatch"
    assert counts[0] == n_maj_target, "Majority size mismatch"

    return ir_partition


# ------------------------------------------------------------
# Demonstration: build one partition and verify (visual check)
# ------------------------------------------------------------
if __name__ == "__main__":
    demo_scenario = ALL_SCENARIOS[0]
    demo_partition = build_ir_partition(demo_scenario, seed=RANDOM_STATE)

    c = demo_partition[TARGET_COL].value_counts()
    print(f"IR level      : {demo_scenario['ir_label']}")
    print(f"Minority      : {c[1]:,}")
    print(f"Majority      : {c[0]:,}")
    print(f"Achieved IR   : 1:{c[0]/c[1]:.2f}")
    print(f"Partition size: {len(demo_partition):,}")

# ============================================================
# BIT 7 : STRATIFIED SUBSAMPLING TO SAMPLE SIZE N
# ============================================================


def subsample_to_n(ir_partition, scenario, seed):
    """
    Draw the scenario's sample size N from the IR partition via
    STRATIFIED subsampling: each class is sampled separately in
    proportion to its share of the partition, so the achieved
    class ratio matches the IR level as closely as integer
    counts allow.

    Why stratified (not simple random)? A simple random draw of
    e.g. N=500 from a 1:30 partition would make the minority
    count itself random (could be 10, could be 22). Stratifying
    fixes it deterministically, so IR is controlled EXACTLY and
    does not leak random noise into Factor 1.
    """
    n_total = scenario["n_total"]

    # Class shares in the IR partition
    minority_pool = ir_partition[ir_partition[TARGET_COL] == 1]
    majority_pool = ir_partition[ir_partition[TARGET_COL] == 0]
    minority_frac = len(minority_pool) / len(ir_partition)

    # Integer class targets (rounded; majority takes the remainder
    # so the two always sum exactly to N)
    n_min_sub = int(round(n_total * minority_frac))
    n_min_sub = max(n_min_sub, N_FOLDS)  # safeguard: at least 1 minority
    # case per CV fold (N_FOLDS = 5)
    n_maj_sub = n_total - n_min_sub

    # Stratified draw, no replacement
    sub_min = minority_pool.sample(n=n_min_sub, replace=False, random_state=seed)
    sub_maj = majority_pool.sample(n=n_maj_sub, replace=False, random_state=seed)

    sample_n = (
        pd.concat([sub_min, sub_maj])
        .sample(frac=1, random_state=seed)  # shuffle
        .reset_index(drop=True)
    )

    # --- Safety checks -------------------------------------------
    assert len(sample_n) == n_total, "Sample size mismatch"
    assert sample_n[TARGET_COL].sum() == n_min_sub, "Minority count mismatch"

    return sample_n


N_FOLDS = 5  # stratified 5-fold CV (defined here as Bit 7 uses it)


# ------------------------------------------------------------
# 7.1 Build the dataset for one scenario, given a seed
# ------------------------------------------------------------
# Combines the IR partition (Bit 6) with the stratified subsample
# to N (Bit 7). Called once per Monte Carlo iteration; all 36
# method x classifier cells share that sample.
def build_scenario_dataset(scenario, seed):
    """
    Build the fixed (X, y) dataset for one scenario: IR partition
    (Bit 6) followed by stratified subsampling to N (Bit 7).
    Returns (X, y) using exactly the scenario's predictor columns.
    """
    partition = build_ir_partition(scenario, seed=seed)
    sample_n = subsample_to_n(partition, scenario, seed=seed)
    X = sample_n[scenario["predictors"]]
    y = sample_n[TARGET_COL]
    return X, y


# ------------------------------------------------------------
# Demonstration: full chain scenario -> IR partition -> N sample
# ------------------------------------------------------------
if __name__ == "__main__":
    demo_scenario = ALL_SCENARIOS[0]
    demo_partition = build_ir_partition(demo_scenario, seed=RANDOM_STATE)
    demo_sample = subsample_to_n(demo_partition, demo_scenario, seed=RANDOM_STATE)

    c_part = demo_partition[TARGET_COL].value_counts()
    c_samp = demo_sample[TARGET_COL].value_counts()
    print(
        f"Scenario   : IR={demo_scenario['ir_label']}, N={demo_scenario['n_total']}, "
        f"k={demo_scenario['k_categorical']}"
    )
    print(f"Partition  : {len(demo_partition):,} rows, IR 1:{c_part[0]/c_part[1]:.2f}")
    print(f"N sample   : {len(demo_sample):,} rows, IR 1:{c_samp[0]/c_samp[1]:.2f}")
    print(f"Minority in sample: {c_samp[1]:,}")

# ============================================================
# BIT 8 : PER-FOLD PREPROCESSING - ENCODING AND SCALING
# ============================================================
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ------------------------------------------------------------
# 8.1 Classifier groups (determines preprocessing needs)
# ------------------------------------------------------------
# Tree-based models split on thresholds: they are insensitive to
# feature scale, so no standardisation is applied.
TREE_MODELS = {"RF", "DT", "ET", "GB", "XGB"}
# Distance/linear/gradient models need standardised continuous
# features; ENSEMBLE contains LR, so it is scaled too.
SCALE_MODELS = {"LR", "SVM", "KNN", "MLP", "LDA", "NB", "ENSEMBLE"}


def preprocess_fold(X_train, X_test, predictors, clf_name):
    """
    Fit-transform preprocessing on the TRAINING fold and apply
    it unchanged to the TEST fold (fitting on train only is the
    leakage rule, identical in spirit to resampling inside
    training folds only).

    Steps:
      1. One-hot encode MARITAL (nominal: codes 1-6 have no
         order) - for ALL classifiers, since one-hot is the
         correct representation of a nominal variable.
         handle_unknown='ignore': if a rare category is absent
         from a small training fold but appears in the test
         fold, it is encoded as all-zeros instead of crashing.
      2. Standardise the continuous predictors (mean 0, sd 1) -
         only for scale-sensitive classifiers.
         Binary and ordinal predictors keep their integer codes.
    """
    X_train = X_train.copy()
    X_test = X_test.copy()

    # --- Step 1: one-hot encode MARITAL if it is in this scenario ---
    if "MARITAL" in predictors:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        ohe.fit(X_train[["MARITAL"]])  # fit on TRAIN only
        for part in (X_train, X_test):
            dummies = pd.DataFrame(
                ohe.transform(part[["MARITAL"]]),
                columns=ohe.get_feature_names_out(["MARITAL"]),
                index=part.index,
            )
            part.drop(columns="MARITAL", inplace=True)
            part[dummies.columns] = dummies
        # note: modifying via the loop variable works because
        # DataFrames are mutated in place here
    # re-capture (columns may have changed)
    X_train, X_test = X_train, X_test

    # --- Step 2: standardise continuous predictors if needed --------
    if clf_name in SCALE_MODELS:
        cont_cols = [c for c in CONTINUOUS_PREDICTORS if c in X_train.columns]
        scaler = StandardScaler()
        X_train[cont_cols] = scaler.fit_transform(X_train[cont_cols])  # fit on TRAIN
        X_test[cont_cols] = scaler.transform(X_test[cont_cols])  # apply to TEST

    return X_train, X_test


# ------------------------------------------------------------
# 8.2 Demonstration (visual check)
# ------------------------------------------------------------
if __name__ == "__main__":
    demo_scenario = ALL_SCENARIOS[0]
    demo_partition = build_ir_partition(demo_scenario, seed=RANDOM_STATE)
    demo_sample = subsample_to_n(demo_partition, demo_scenario, seed=RANDOM_STATE)
    demo_X = demo_sample[demo_scenario["predictors"]]
    half = len(demo_X) // 2
    Xtr, Xte = preprocess_fold(
        demo_X.iloc[:half], demo_X.iloc[half:], demo_scenario["predictors"], clf_name="LR"
    )
    print("Columns after preprocessing:", list(Xtr.columns))
    print(
        "_BMI5 train mean/sd :",
        round(Xtr["_BMI5"].mean(), 3),
        "/",
        round(Xtr["_BMI5"].std(), 3),
    )

# ============================================================
# BIT 8b : ENSEMBLE - SOFT VOTING (LR + RF + XGB)
# ============================================================
# Three algorithm families already in the study, combined by
# averaging predicted probabilities.
# ------------------------------------------------------------
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from xgboost import XGBClassifier


def build_ensemble(cost_sensitive, scale_pos_weight, seed):
    """
    Soft-voting ensemble of LR + RF + XGBoost.

    voting='soft': the three predicted probabilities are
    averaged; final class = averaged probability vs threshold.

    cost_sensitive=True  -> each base learner gets its own
                            native class-weighting mechanism
                            (this IS the Cost-Sensitive arm)
    cost_sensitive=False -> plain base learners (used in the
                            SMOTE-NC and CTGAN arms, where the
                            DATA has already been rebalanced)
    """
    cw = "balanced" if cost_sensitive else None
    spw = scale_pos_weight if cost_sensitive else 1.0

    base_learners = [
        ("lr", LogisticRegression(max_iter=1000, class_weight=cw, random_state=seed)),
        (
            "rf",
            RandomForestClassifier(
                n_estimators=100, class_weight=cw, random_state=seed, n_jobs=1
            ),
        ),
        (
            "xgb",
            XGBClassifier(
                n_estimators=100,
                scale_pos_weight=spw,
                random_state=seed,
                n_jobs=1,
                eval_metric="logloss",
            ),
        ),
    ]
    return VotingClassifier(estimators=base_learners, voting="soft", n_jobs=1)


# ============================================================
# BIT 9 : IMBALANCE HANDLING METHODS (TRAINING FOLDS ONLY)
# ============================================================
from imblearn.over_sampling import SMOTENC, SMOTE
from ctgan import CTGAN

CTGAN_EPOCHS = 100


def apply_imbalance_method(method, X_train, y_train, scenario, seed):
    """
    Apply one imbalance handling method to a TRAINING fold.
    Returns (X_train_res, y_train_res).

    Ordering reminder: this runs on the RAW training fold
    (categoricals still single integer-coded columns), BEFORE
    one-hot encoding and scaling (Bit 8) - SMOTE-NC and CTGAN
    need the categorical columns in their original form.

    Balancing target for SMOTE-NC and CTGAN: the minority class
    is oversampled up to the majority size (1:1 in the training
    fold), the standard target in the literature.
    """
    # Categorical columns actually present in this scenario
    cat_cols = [c for c in X_train.columns if c in CATEGORICAL_PREDICTORS]

    # --------------------------------------------------------
    # METHOD 1: SMOTE-NC  (oversampling for mixed data)
    # --------------------------------------------------------
    if method == "SMOTE-NC":
        if len(cat_cols) > 0:
            cat_idx = [X_train.columns.get_loc(c) for c in cat_cols]
            sampler = SMOTENC(
                categorical_features=cat_idx,
                sampling_strategy="auto",  # minority -> majority size
                random_state=seed,
            )
        else:
            # k = 0 scenario: no categorical predictors, so SMOTE-NC
            # is undefined (the 'NC' part has nothing to act on).
            # It reduces to classic SMOTE on the continuous features.
            # Documented in the thesis as the k = 0 special case.
            sampler = SMOTE(sampling_strategy="auto", random_state=seed)
        X_res, y_res = sampler.fit_resample(X_train, y_train)
        return X_res, y_res

    # --------------------------------------------------------
    # METHOD 2: COST-SENSITIVE LEARNING  (no data change)
    # --------------------------------------------------------
    if method == "CostSensitive":
        # Cost-sensitivity acts on the CLASSIFIER, not the data:
        # class weights / priors / sample weights at construction
        # (Bit 10), KNN uses a prevalence threshold, and SVM uses
        # the class-weighted decision function. Training data unchanged.
        return X_train, y_train

    # --------------------------------------------------------
    # METHOD 3: CTGAN  (GAN-based synthetic minority generation)
    # --------------------------------------------------------
    if method == "CTGAN":
        n_needed = (y_train == 0).sum() - (y_train == 1).sum()
        if n_needed <= 0:  # already balanced (never
            return X_train, y_train  # occurs with our IR levels)

        # Train CTGAN on the MINORITY rows of the training fold only,
        # so it learns to generate realistic diabetic cases.
        minority_X = X_train[y_train == 1]
        try:
            ctgan = CTGAN(
                epochs=CTGAN_EPOCHS, verbose=False, random_state=seed
            )
        except TypeError:
            ctgan = CTGAN(epochs=CTGAN_EPOCHS, verbose=False)
        ctgan.fit(minority_X, discrete_columns=cat_cols)

        # Generate exactly enough synthetic minority rows for 1:1
        synthetic_X = ctgan.sample(n_needed)
        synthetic_y = pd.Series(1, index=synthetic_X.index, name=y_train.name)

        X_res = pd.concat([X_train, synthetic_X], ignore_index=True)
        y_res = pd.concat([y_train, synthetic_y], ignore_index=True)

        # Free the GAN after sampling; otherwise RAM grows over
        # folds and iterations.
        del ctgan
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

        return X_res, y_res

    raise ValueError(f"Unknown method: {method}")


# ============================================================
# BIT 10 + 11 : KERAS MLP WRAPPER + CLASSIFIER FACTORY
# ============================================================
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    VotingClassifier,
)
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from xgboost import XGBClassifier
import tensorflow as tf
from tensorflow import keras


def _configure_runtime_threads(n_threads):
    """Apply thread caps after TF/PyTorch have been imported."""
    _apply_thread_env(n_threads)
    joblib.parallel_config(n_jobs=1)
    try:
        import torch

        torch.set_num_threads(int(n_threads))
        if hasattr(torch, "set_num_interop_threads"):
            try:
                torch.set_num_interop_threads(1)
            except RuntimeError:
                pass  # already set in this process (import-time call)
    except ImportError:
        pass
    try:
        tf.config.threading.set_intra_op_parallelism_threads(int(n_threads))
        tf.config.threading.set_inter_op_parallelism_threads(1)
    except RuntimeError:
        pass  # TF already initialized a thread pool in this process


_configure_runtime_threads(THREADS_PER_WORKER)


class KerasMLP:
    """
    Feedforward MLP with an sklearn-like interface
    (fit / predict / predict_proba), so the training loop
    handles it exactly like the other 11 classifiers.

    Why Keras instead of sklearn's MLPClassifier: Keras accepts
    class_weight in fit() - a genuinely class-weighted loss, the
    same cost-sensitive mechanism as the other classifiers.

    Fixed architecture (identical across all method arms):
      Input -> Dense(64, ReLU) -> Dropout(0.2)
            -> Dense(32, ReLU) -> Dropout(0.2)
            -> Dense(1, sigmoid)
    """

    def __init__(self, cost_sensitive, seed, epochs=50, batch_size=256):
        self.cost_sensitive = cost_sensitive
        self.seed = seed
        self.epochs = epochs
        self.batch_size = batch_size
        self.model = None
        self.classes_ = np.array([0, 1])  # sklearn convention

    def _build(self, n_features):
        # Release the previous model's graph/trace state from the
        # TF backend before building a new one. Without this, every
        # fit() call (5 folds x 200 iterations x many scenarios)
        # leaves old graph/trace objects alive in TF's global state
        # -> RAM grows unbounded over the run -> eventual OOM,
        # even though each individual model is small.
        keras.backend.clear_session()

        # Seed TF for reproducible weight initialisation
        tf.random.set_seed(self.seed)
        model = keras.Sequential(
            [
                keras.layers.Input(shape=(n_features,)),
                keras.layers.Dense(64, activation="relu"),
                keras.layers.Dropout(0.2),
                keras.layers.Dense(32, activation="relu"),
                keras.layers.Dropout(0.2),
                keras.layers.Dense(1, activation="sigmoid"),
            ]
        )
        model.compile(optimizer="adam", loss="binary_crossentropy")
        return model

    def fit(self, X, y):
        X = np.asarray(X, dtype="float32")
        y = np.asarray(y, dtype="float32")
        self.model = self._build(X.shape[1])

        # Cost-sensitive arm: class-weighted loss, weights inversely
        # proportional to class frequencies (same formula as
        # sklearn's class_weight='balanced')
        class_weight = None
        if self.cost_sensitive:
            n = len(y)
            n_pos = y.sum()
            n_neg = n - n_pos
            class_weight = {0: n / (2.0 * n_neg), 1: n / (2.0 * n_pos)}

        # EarlyStopping guards against over/underfitting a fixed
        # epoch count across very different N levels
        es = keras.callbacks.EarlyStopping(
            monitor="loss", patience=5, restore_best_weights=True
        )
        self.model.fit(
            X,
            y,
            epochs=self.epochs,
            batch_size=self.batch_size,
            class_weight=class_weight,
            callbacks=[es],
            verbose=0,
        )
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype="float32")
        p1 = self.model.predict(X, verbose=0).ravel()  # P(class 1)
        return np.column_stack([1.0 - p1, p1])  # sklearn format

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def build_classifier(clf_name, cost_sensitive, scale_pos_weight, seed):
    """
    Build one configured classifier (any of the 12).

    Returns a dict:
      model             - the estimator, ready to fit
      fit_sample_weight - True if cost-sensitivity is passed as
                          sample weights at fit time (GB only)
      threshold_adjust  - True if cost-sensitivity is applied via
                          decision-threshold adjustment (KNN only)
      native_predict    - True if hard labels must come from the
                          model's own decision rule (cost-sensitive
                          SVM: class-weighted margin, not a 0.5 cut
                          on Platt probabilities)

    cost_sensitive=False for the SMOTE-NC and CTGAN arms
    (data already rebalanced; classifiers run plain).
    """
    cw = "balanced" if cost_sensitive else None

    fit_sample_weight = False
    threshold_adjust = False
    native_predict = False

    if clf_name == "LR":
        model = LogisticRegression(max_iter=1000, class_weight=cw, random_state=seed)

    elif clf_name == "RF":
        model = RandomForestClassifier(
            n_estimators=100, class_weight=cw, random_state=seed, n_jobs=1
        )

    elif clf_name == "XGB":
        model = XGBClassifier(
            n_estimators=100,
            scale_pos_weight=(scale_pos_weight if cost_sensitive else 1.0),
            random_state=seed,
            n_jobs=1,
            eval_metric="logloss",
        )

    elif clf_name == "GB":
        model = GradientBoostingClassifier(n_estimators=100, random_state=seed)
        fit_sample_weight = cost_sensitive  # weights passed at fit time

    elif clf_name == "SVM":
        # Cost-sensitive SVM: class_weight shifts the margin.
        # Platt probabilities (probability=True) stay near the base
        # rate, so a 0.5 cut labels everyone non-diabetic. Hard labels
        # therefore come from the weighted decision function; AUC uses
        # that same score. SMOTE-NC / CTGAN keep Platt + a 0.5 cut.
        model = SVC(
            kernel="rbf",
            probability=(not cost_sensitive),
            class_weight=cw,
            random_state=seed,
            max_iter=5000,
        )
        native_predict = cost_sensitive

    elif clf_name == "DT":
        model = DecisionTreeClassifier(class_weight=cw, random_state=seed)

    elif clf_name == "KNN":
        model = KNeighborsClassifier(n_neighbors=5, n_jobs=1)
        threshold_adjust = cost_sensitive

    elif clf_name == "NB":
        model = GaussianNB(priors=[0.5, 0.5] if cost_sensitive else None)

    elif clf_name == "ET":
        model = ExtraTreesClassifier(
            n_estimators=100, class_weight=cw, random_state=seed, n_jobs=1
        )

    elif clf_name == "LDA":
        model = LinearDiscriminantAnalysis(
            priors=[0.5, 0.5] if cost_sensitive else None
        )

    elif clf_name == "ENSEMBLE":
        model = build_ensemble(cost_sensitive, scale_pos_weight, seed)  # Bit 8b

    elif clf_name == "MLP":
        model = KerasMLP(cost_sensitive=cost_sensitive, seed=seed)

    else:
        raise ValueError(f"Unknown classifier: {clf_name}")

    return {
        "model": model,
        "fit_sample_weight": fit_sample_weight,
        "threshold_adjust": threshold_adjust,
        "native_predict": native_predict,
    }


# ============================================================
# BIT 12 : PREDICTION (INCL. KNN THRESHOLD ADJUSTMENT) AND
#          THE SIX EVALUATION METRICS
# ============================================================
from sklearn.metrics import roc_auc_score, recall_score, f1_score, matthews_corrcoef


def predict_fold(model, X_test, threshold_adjust, y_train, native_predict=False):
    """
    Produce scores and class predictions for a test fold.

    Default: predict diabetic if P(1) >= 0.5.

    Cost-sensitive SVM (native_predict=True): hard labels from the
    class-weighted decision function (score >= 0). AUC uses that
    ranking score, mapped to (0, 1) by a logistic transform so the
    rest of the pipeline still receives a probability-like vector.

    Cost-sensitive KNN (threshold_adjust=True): threshold = minority
    prevalence of the training fold. KNN has no loss to weight.
    """
    if native_predict:
        scores = np.asarray(model.decision_function(X_test)).ravel()
        proba = 1.0 / (1.0 + np.exp(-np.clip(scores, -50.0, 50.0)))
        y_pred = (scores >= 0.0).astype(int)
        return proba, y_pred

    proba = model.predict_proba(X_test)[:, 1]

    if threshold_adjust:
        threshold = y_train.mean()
    else:
        threshold = 0.5

    y_pred = (proba >= threshold).astype(int)
    return proba, y_pred


def compute_metrics(y_true, y_pred, proba):
    """
    The six metrics of the methodology.
    Computed on one held-out test fold; the fold loop averages
    them across the 5 folds (mean +/- SD).
    """
    recall = recall_score(y_true, y_pred)  # sensitivity
    specificity = recall_score(y_true, y_pred, pos_label=0)  # recall of class 0

    return {
        "AUC_ROC": roc_auc_score(y_true, proba),  # threshold-independent
        "Recall": recall,  # PRIMARY metric
        "F1": f1_score(y_true, y_pred),
        "Specificity": specificity,
        "GMean": np.sqrt(recall * specificity),
        "MCC": matthews_corrcoef(y_true, y_pred),
    }


# ============================================================
# BIT 13 : ONE MONTE CARLO ITERATION
# ============================================================
# Hierarchy:
#   scenario
#     -> iteration: one sample, one 5-fold CV split (shared)
#          -> method: one resample of the training fold (shared
#             by all 12 classifiers under that method)
#               -> classifier: preprocess, fit, predict, metrics
# ------------------------------------------------------------

from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_sample_weight


def build_iteration_folds(scenario, seed):
    """
    ONE Monte Carlo iteration's shared setup:
      1. draw a fresh sample matching the scenario's IR/N/predictors
      2. split it into a fresh stratified 5-fold CV

    Returns (X, y, fold_splits) where fold_splits is a list of
    (train_idx, test_idx) pairs. Every method x classifier cell in
    this iteration uses this SAME (X, y, fold_splits) - only what
    happens downstream (resampling, model) differs by cell.
    """
    X, y = build_scenario_dataset(scenario, seed=seed)
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    fold_splits = list(skf.split(X, y))
    return X, y, fold_splits


def run_single_fit(X_tr_res, y_tr_res, X_te, y_te, predictors, method, clf_name, seed):
    """
    ONE (fold, method, classifier) fit on an ALREADY-RESAMPLED
    training fold (X_tr_res, y_tr_res come from apply_imbalance_method,
    called once per fold per METHOD in Bit 14 - not here, since
    resampling doesn't depend on clf_name and is shared across the
    12 classifiers under a method):
      a. encode + scale (fit on train)     - Bit 8
      b. build and fit the classifier      - Bits 10/11
      c. predict (incl. KNN threshold)     - Bit 12
      d. compute the six metrics           - Bit 12

    Returns one metrics dictionary.
    """
    # (a) encoding + scaling: fit on the (resampled) training
    #     fold, apply unchanged to the untouched test fold
    X_tr_p, X_te_p = preprocess_fold(X_tr_res, X_te, predictors, clf_name)

    # (b) build and fit the classifier
    #     scale_pos_weight (XGBoost cost mechanism) from the
    #     TRAINING fold class counts
    spw = (y_tr_res == 0).sum() / (y_tr_res == 1).sum()
    built = build_classifier(
        clf_name,
        cost_sensitive=(method == "CostSensitive"),
        scale_pos_weight=spw,
        seed=seed,
    )

    if built["fit_sample_weight"]:  # GB cost-sensitive arm
        sw = compute_sample_weight("balanced", y_tr_res)
        built["model"].fit(X_tr_p, y_tr_res, sample_weight=sw)
    else:
        built["model"].fit(X_tr_p, y_tr_res)

    # (c) predict on the held-out test fold
    proba, y_pred = predict_fold(
        built["model"],
        X_te_p,
        built["threshold_adjust"],
        y_tr_res,
        native_predict=built.get("native_predict", False),
    )

    # (d) metrics for this fold
    return compute_metrics(y_te, y_pred, proba)


# ============================================================
# BIT 13b : EXPERIMENTAL LISTS (methods, classifiers, metrics)
# ============================================================

# The 3 imbalance handling methods - names must match exactly
# the strings dispatched in apply_imbalance_method() (Bit 9)
METHODS = ["SMOTE-NC", "CostSensitive", "CTGAN"]

# The 12 classifiers - names must match exactly the branches
# of build_classifier() (Bits 10+11)
CLASSIFIERS = [
    "LR",
    "RF",
    "XGB",
    "GB",
    "MLP",
    "SVM",
    "DT",
    "KNN",
    "NB",
    "ET",
    "LDA",
    "ENSEMBLE",
]

# Display labels for the output CSV - internal dispatch keys
# (used in build_classifier()) stay unchanged; only the label
# written to the results file is more descriptive where useful.
CLASSIFIER_LABELS = {
    "ENSEMBLE": "SoftVoting(LR+RF+XGB)",
}


def display_name(clf_name):
    """Returns the CSV-friendly label for a classifier, defaulting
    to its internal name if no override is defined."""
    return CLASSIFIER_LABELS.get(clf_name, clf_name)


# The 6 metric column names - must match exactly the keys
# returned by compute_metrics() (Bit 12); used for structural
# checks and later for the Stage A aggregation
METRICS = ["AUC_ROC", "Recall", "F1", "Specificity", "GMean", "MCC"]

# Consistency guard: every name dispatches without error
assert len(METHODS) == 3 and len(CLASSIFIERS) == 12

# ============================================================
# BIT 14 : MAIN LOOP - FULL FACTORIAL MONTE CARLO
#          Every scenario in ALL_SCENARIOS, each independently
#          resampled N_MC_ITERATIONS times. EXPLICIT HIERARCHY:
#
#            scenario
#              -> Monte Carlo iteration (1..N_MC_ITERATIONS)
#                   -> ONE fresh sample (N, IR, P)      - Bit 7.1
#                   -> ONE stratified 5-fold CV split   - Bit 13
#                   -> method (3)
#                        -> ONE imbalance-handling resample
#                           per fold, shared by every classifier
#                           under this method              - Bit 9
#                        -> classifier (12)
#                             -> preprocess/encode         - Bit 8
#                             -> train classifier      - Bits 10/11
#                             -> predict on test fold      - Bit 12
#                             -> compute metrics            - Bit 12
#
#          After the iterations for a scenario complete, the
#          per-iteration metric values for each of the 36 method x
#          classifier cells are summarised (mean, SD) - aggregation
#          is a summary of the simulation output, not part of the
#          simulation loop itself.
# ============================================================
# All 36 cells within one iteration share the SAME sample and the
# SAME CV split (paired/blocked design: iteration = block, method
# x classifier = treatment). All 12 classifiers under one method,
# within one fold, share the SAME resampled training data (resampling
# does not depend on clf_name) - this also cuts imbalance-handling
# calls (incl. CTGAN) by 12x versus resampling separately per cell.
# ------------------------------------------------------------
import time
import json
from concurrent.futures import ProcessPoolExecutor, as_completed

N_MC_ITERATIONS = 200  # Monte Carlo iterations per scenario
RESULTS_PATH = f"results_summary_v3_machine{MACHINE_ID}.csv"
CHECKPOINT_PATH = f"checkpoint_v3_machine{MACHINE_ID}.json"
CHECKPOINT_EVERY = 25  # write a checkpoint every N finished iterations
RESULTS_COLUMNS = [
    "scenario_id",
    "ir_label",
    "n_total",
    "k_cat",
    "p_percent",
    "method",
    "classifier",
    "n_mc_iterations",
] + [f"{metric}_{stat}" for metric in METRICS for stat in ("mean", "sd")]
print(
    f"Results file: {RESULTS_PATH} | checkpoint: {CHECKPOINT_PATH}"
)

combinations = [(m, c) for m in METHODS for c in CLASSIFIERS]  # 36 cells
assert len(combinations) == 36

TOTAL_CELLS = len(ALL_SCENARIOS) * len(combinations)  # e.g. scenarios x 36 cells
print(
    f"Full design: {len(ALL_SCENARIOS)} scenarios, each independently "
    f"resampled {N_MC_ITERATIONS} times, x {len(combinations)} "
    f"method-classifier cells per iteration "
    f"= {TOTAL_CELLS * N_MC_ITERATIONS:,} total (cell x iteration) observations."
)


# ------------------------------------------------------------
# 14.0 Checkpoint helpers - ONE in-progress SCENARIO at a time
# ------------------------------------------------------------
# Scenarios are processed strictly sequentially, so at most one
# scenario can ever be partially done when a crash hits. The
# checkpoint holds that scenario's iteration count and all 36
# cells' Welford accumulators together, since every iteration now
# advances all 36 cells at once.
def save_checkpoint(sid, it_count, accumulators):
    payload = {
        "scenario_id": sid,
        "it_count": it_count,
        # JSON needs string keys - encode (method, clf) as "method||clf"
        "accumulators": {f"{m}||{c}": acc for (m, c), acc in accumulators.items()},
    }
    tmp_path = CHECKPOINT_PATH + ".tmp"
    with open(tmp_path, "w") as f:
        json.dump(payload, f)
    os.replace(tmp_path, CHECKPOINT_PATH)  # atomic - never a half-written file


def load_checkpoint(sid):
    """Returns (it_count, accumulators) if a matching checkpoint exists, else None."""
    if not os.path.exists(CHECKPOINT_PATH):
        return None
    try:
        with open(CHECKPOINT_PATH) as f:
            ckpt = json.load(f)
    except (json.JSONDecodeError, OSError):
        return None  # corrupted/partial write from a mid-write crash - ignore, restart scenario
    if ckpt.get("scenario_id") != sid:
        return None  # checkpoint belongs to a different (already-finished) scenario
    accumulators = {
        tuple(key.split("||")): acc for key, acc in ckpt["accumulators"].items()
    }
    return ckpt["it_count"], accumulators


def clear_checkpoint():
    if os.path.exists(CHECKPOINT_PATH):
        os.remove(CHECKPOINT_PATH)


def fresh_accumulators():
    """One Welford accumulator (counts, means, m2) per method x classifier cell."""
    return {
        combo: {
            "counts": 0,
            "means": {m: 0.0 for m in METRICS},
            "m2": {m: 0.0 for m in METRICS},
        }
        for combo in combinations
    }


def update_accumulator(acc, metric_values):
    """One Welford update for one cell, given this iteration's per-metric values."""
    acc["counts"] += 1
    n = acc["counts"]
    for metric in METRICS:
        x_val = metric_values[metric]
        delta = x_val - acc["means"][metric]
        acc["means"][metric] += delta / n
        delta2 = x_val - acc["means"][metric]
        acc["m2"][metric] += delta * delta2


def run_one_iteration(scenario, seed, sid=None, it_display=None):
    """
    ONE Monte Carlo iteration: shared sample, shared 5-fold CV,
    one resample per method, 12 classifiers per method.

    Returns a dict: (method, clf_name) -> {metric: float}, each
    value the mean of that cell's 5 fold scores.
    """
    X, y, fold_splits = build_iteration_folds(scenario, seed=seed)

    if sid is not None and it_display is not None:
        print(
            f"    [MEM] scenario {sid} iter {it_display}: "
            f"after build_iteration_folds -> {_rss_mb():.0f} MB"
        )

    cell_fold_metrics = {combo: [] for combo in combinations}

    for fold_idx, (X_train_idx, test_idx) in enumerate(fold_splits):
        X_tr_raw, X_te = X.iloc[X_train_idx], X.iloc[test_idx]
        y_tr_raw, y_te = y.iloc[X_train_idx], y.iloc[test_idx]

        for method in METHODS:
            X_tr_res, y_tr_res = apply_imbalance_method(
                method, X_tr_raw, y_tr_raw, scenario, seed
            )

            if fold_idx == 0 and sid is not None and it_display is not None:
                print(
                    f"    [MEM] scenario {sid} iter {it_display}: "
                    f"after {method} (fold 0) -> {_rss_mb():.0f} MB"
                )

            for clf_name in CLASSIFIERS:
                m = run_single_fit(
                    X_tr_res,
                    y_tr_res,
                    X_te,
                    y_te,
                    scenario["predictors"],
                    method,
                    clf_name,
                    seed,
                )
                cell_fold_metrics[(method, clf_name)].append(m)

    metric_values_by_combo = {}
    for combo, fold_list in cell_fold_metrics.items():
        metric_values_by_combo[combo] = {
            metric: float(np.mean([f[metric] for f in fold_list]))
            for metric in METRICS
        }
    return metric_values_by_combo


def _init_iteration_worker(n_threads):
    """Re-cap threads in a spawned worker (Windows spawn re-imports)."""
    _configure_runtime_threads(n_threads)


def _iteration_task(payload):
    """Picklable worker: (scenario, seed, sid, it) -> (it, metrics)."""
    scenario, seed, sid, it = payload
    metrics = run_one_iteration(scenario, seed, sid=sid, it_display=it + 1)
    return it, metrics


def _apply_ready_in_order(pending, completed_upto, accumulators, sid):
    """
    Apply finished iterations to Welford accumulators in iteration
    order so mean/SD match a serial run (Welford is order-sensitive
    in floating point). Checkpoints only advance on a contiguous prefix.
    """
    while completed_upto in pending:
        metric_values_by_combo = pending.pop(completed_upto)
        for combo, metric_values in metric_values_by_combo.items():
            update_accumulator(accumulators[combo], metric_values)
        completed_upto += 1
        if completed_upto % CHECKPOINT_EVERY == 0:
            save_checkpoint(sid, completed_upto, accumulators)
            gc.collect()
            print(
                f"[MEM] scenario {sid} checkpoint at iter {completed_upto}: "
                f"{_rss_mb():.0f} MB (after gc.collect)"
            )
    return completed_upto


def run_iterations_for_scenario(scenario, sid, it_start, iteration_seeds, accumulators):
    """
    Run remaining Monte Carlo iterations for one scenario.
    Uses N_ITER_WORKERS processes, or the main process if only
    one worker or one iteration is needed.
    """
    todo = list(range(it_start, N_MC_ITERATIONS))
    completed_upto = it_start
    pending = {}

    try:
        if N_ITER_WORKERS <= 1 or len(todo) <= 1:
            for it in todo:
                seed = int(iteration_seeds[it])
                pending[it] = run_one_iteration(
                    scenario, seed, sid=sid, it_display=it + 1
                )
                completed_upto = _apply_ready_in_order(
                    pending, completed_upto, accumulators, sid
                )
        else:
            ctx = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(
                max_workers=N_ITER_WORKERS,
                mp_context=ctx,
                initializer=_init_iteration_worker,
                initargs=(THREADS_PER_WORKER,),
            ) as pool:
                futures = [
                    pool.submit(
                        _iteration_task,
                        (scenario, int(iteration_seeds[it]), sid, it),
                    )
                    for it in todo
                ]
                for fut in as_completed(futures):
                    it, metric_values_by_combo = fut.result()
                    pending[it] = metric_values_by_combo
                    completed_upto = _apply_ready_in_order(
                        pending, completed_upto, accumulators, sid
                    )
    except Exception:
        save_checkpoint(sid, completed_upto, accumulators)
        raise

    return completed_upto


# RUN_FULL_SIMULATION must stay inside `if __name__ == "__main__"`
# (via _run_cli_entrypoints). Windows spawn workers re-import this
# file; without that guard they would start another full run.
# ------------------------------------------------------------
RUN_FULL_SIMULATION = True
RUN_SMOKE_TEST = False
RUN_AGGREGATION = True  # check the summary file after a complete run
RUN_DEMO = False


def _run_cli_entrypoints():
    if RUN_FULL_SIMULATION:

        # --------------------------------------------------------
        # 14.1 Resume: skip SCENARIOS already fully summarised (all
        #      36 cells present) in a previous run.
        # --------------------------------------------------------
        if os.path.exists(RESULTS_PATH):
            done_df = pd.read_csv(RESULTS_PATH, usecols=["scenario_id"])
            cells_per_scenario = done_df["scenario_id"].value_counts()
            done_scenarios = set(cells_per_scenario[cells_per_scenario == 36].index)
            print(f"Resuming: {len(done_scenarios)} scenarios already completed.")
        else:
            done_scenarios = set()

        # --------------------------------------------------------
        # 14.2 Scenario loop: N_MC_ITERATIONS x 36 cells
        # --------------------------------------------------------
        t_start = time.time()
        scenarios_done_this_run = 0

        for scenario in ALL_SCENARIOS:
            sid = scenario["scenario_id"]
            if sid in done_scenarios:
                continue  # already summarised in a previous run

            # Deterministic per-scenario iteration seeds - one seed per
            # iteration, shared by all 36 cells that iteration. Fixed
            # regardless of how many times the job is interrupted and
            # resumed (depends only on sid, not on run/skip order).
            scenario_seed = RANDOM_STATE + sid
            it_seed_rng = np.random.default_rng(scenario_seed)
            iteration_seeds = it_seed_rng.integers(0, 2**31 - 1, size=N_MC_ITERATIONS)

            # Resume mid-scenario if a matching checkpoint exists;
            # otherwise start this scenario's 36 accumulators fresh.
            ckpt = load_checkpoint(sid)
            if ckpt is not None:
                it_start, accumulators = ckpt
                print(
                    f"  -> resuming scenario {sid} from iteration {it_start}/{N_MC_ITERATIONS}"
                )
            else:
                it_start = 0
                accumulators = fresh_accumulators()

            try:
                run_iterations_for_scenario(
                    scenario, sid, it_start, iteration_seeds, accumulators
                )
            except Exception as e:
                print(f"[FAIL] scenario {sid} during iterations: {e}")
                continue

            # --------------------------------------------------------
            # 14.3 Scenario complete: write mean and sample SD
            #      (ddof=1) for each of the 36 cells.
            # --------------------------------------------------------
            summary_rows = []
            for (method, clf_name), acc in accumulators.items():
                n = acc["counts"]
                row = {
                    "scenario_id": sid,
                    "ir_label": scenario["ir_label"],
                    "n_total": scenario["n_total"],
                    "k_cat": scenario["k_categorical"],
                    "p_percent": scenario["p_percent"],
                    "method": method,
                    "classifier": display_name(clf_name),
                    "n_mc_iterations": n,
                }
                for metric in METRICS:
                    variance = acc["m2"][metric] / (n - 1) if n > 1 else 0.0
                    row[f"{metric}_mean"] = acc["means"][metric]
                    row[f"{metric}_sd"] = variance**0.5
                summary_rows.append(row)

            # Incremental save: append this scenario's 36 summary rows
            # to disk IMMEDIATELY, so a crash never loses a completed
            # scenario. Header written only when the file is first created.
            pd.DataFrame(summary_rows, columns=RESULTS_COLUMNS).to_csv(
                RESULTS_PATH, mode="a", index=False, header=not os.path.exists(RESULTS_PATH)
            )
            clear_checkpoint()  # scenario is fully done - no partial state to resume

            scenarios_done_this_run += 1
            elapsed = (time.time() - t_start) / 60
            print(
                f"[scenario {sid:>4}/{len(ALL_SCENARIOS)}] IR={scenario['ir_label']:<5} "
                f"N={scenario['n_total']:<6} k={scenario['k_categorical']:<2} | "
                f"{scenarios_done_this_run} scenarios this run | {elapsed:7.1f} min elapsed"
            )

        print("Full factorial Monte Carlo simulation complete.")

    # ============================================================
    # BIT 15 : SMOKE TEST
    # ============================================================
    # Short run on one scenario to confirm the pipeline executes.
    # Set RUN_SMOKE_TEST = True, then set it back to False.
    # CTGAN and SVM are omitted because they are slow.

    if RUN_SMOKE_TEST:

        SMOKE_PATH = "smoke_test_results_n4.csv"  # separate from real results
        if os.path.exists(SMOKE_PATH):
            os.remove(SMOKE_PATH)  # fresh test every run

        SMOKE_MC_ITERATIONS = 5  # tiny iteration count - just verifies the chain runs

        # Handpicked cells covering every special mechanism:
        # class_weight, scale_pos_weight, sample weights (GB),
        # threshold adjustment (KNN), priors (NB), voting (ENSEMBLE),
        # and the Keras class-weighted loss (MLP).
        smoke_cells = [
            ("SMOTE-NC", "LR"),
            ("SMOTE-NC", "RF"),
            ("CostSensitive", "XGB"),
            ("CostSensitive", "GB"),
            ("CostSensitive", "KNN"),
            ("CostSensitive", "NB"),
            ("SMOTE-NC", "ENSEMBLE"),
            ("CostSensitive", "MLP"),
        ]
        smoke_cells_by_method = {}
        for m, c in smoke_cells:
            smoke_cells_by_method.setdefault(m, []).append(c)

        print("=" * 60)
        print("SMOKE TEST:", len(smoke_cells), "cells on scenario 1")
        print("=" * 60)

        smoke_scenario = ALL_SCENARIOS[0]
        smoke_seed_rng = np.random.default_rng(RANDOM_STATE)

        all_smoke_rows = []
        for it in range(1, SMOKE_MC_ITERATIONS + 1):
            seed = int(smoke_seed_rng.integers(0, 2**31 - 1))

            # ONE sample + ONE CV split this iteration, shared by every
            # cell below - same hierarchy as the real main loop.
            X, y, fold_splits = build_iteration_folds(smoke_scenario, seed=seed)

            cell_fold_metrics = {combo: [] for combo in smoke_cells}
            for train_idx, test_idx in fold_splits:
                X_tr_raw, X_te = X.iloc[train_idx], X.iloc[test_idx]
                y_tr_raw, y_te = y.iloc[train_idx], y.iloc[test_idx]

                for method, clf_list in smoke_cells_by_method.items():
                    # ONE resample per method, shared by its classifiers
                    X_tr_res, y_tr_res = apply_imbalance_method(
                        method, X_tr_raw, y_tr_raw, smoke_scenario, seed
                    )
                    for clf_name in clf_list:
                        m = run_single_fit(
                            X_tr_res,
                            y_tr_res,
                            X_te,
                            y_te,
                            smoke_scenario["predictors"],
                            method,
                            clf_name,
                            seed,
                        )
                        cell_fold_metrics[(method, clf_name)].append(m)

            for (method, clf_name), fold_list in cell_fold_metrics.items():
                row = {
                    "scenario_id": smoke_scenario["scenario_id"],
                    "iteration": it,
                    "method": method,
                    "classifier": display_name(clf_name),
                }
                for metric in METRICS:
                    row[metric] = float(np.mean([f[metric] for f in fold_list]))
                all_smoke_rows.append(row)

        smoke_df = pd.DataFrame(all_smoke_rows)
        smoke_df.to_csv(SMOKE_PATH, index=False)

        for j, (method, clf_name) in enumerate(smoke_cells, start=1):
            cell_df = smoke_df[
                (smoke_df["method"] == method)
                & (smoke_df["classifier"] == display_name(clf_name))
            ]
            print(
                f"[{j}/{len(smoke_cells)}] {method:<13} x {clf_name:<8} "
                f"Recall={cell_df['Recall'].mean():.3f} "
                f"AUC={cell_df['AUC_ROC'].mean():.3f}"
            )

        # Structural checks: one row per (iteration, cell), no missing
        # metric values anywhere.
        expected_rows = SMOKE_MC_ITERATIONS * len(smoke_cells)
        assert len(smoke_df) == expected_rows, f"Expected {expected_rows} rows"
        assert smoke_df[METRICS].notna().all().all(), "NaN metric found"
        print("\nAll structural checks passed.")

    # ============================================================
    # POST-RUN CHECK
    # ============================================================
    # Confirm every cell for this machine is present in RESULTS_PATH.
    # ------------------------------------------------------------
    if RUN_FULL_SIMULATION or RUN_AGGREGATION:
        assert os.path.exists(RESULTS_PATH), (
            f"{RESULTS_PATH} does not exist - no cells were saved. "
            f"Check the job log for errors on the very first cell(s)."
        )
        summary = pd.read_csv(RESULTS_PATH)
        print("Cells completed :", len(summary))
        print("Expected cells  :", TOTAL_CELLS)
        print(summary.head(10))

        metric_cols = [f"{m}_{s}" for m in METRICS for s in ("mean", "sd")]
        assert summary[metric_cols].notna().all().all(), "Missing mean/SD value found"
        assert not summary.duplicated(
            subset=["scenario_id", "method", "classifier"]
        ).any(), "Duplicate cell found in summary"

        n_done = len(summary)
        assert n_done == TOTAL_CELLS, (
            f"Only {n_done}/{TOTAL_CELLS} cells present - "
            f"inspect the job log for [FAIL] lines, or re-run to resume "
            f"the missing cells."
        )
        print(f"All {TOTAL_CELLS} cells present - table is complete.")

    # ============================================================
    # BIT 17 : DEMONSTRATION RUN
    # ============================================================
    # Small illustrative run only. Analysis uses the full factorial.
    # ------------------------------------------------------------

    if RUN_DEMO:

        DEMO_PATH = "demo_results_n4.csv"
        if os.path.exists(DEMO_PATH):
            os.remove(DEMO_PATH)  # fresh demo every run

        DEMO_MC_ITERATIONS = 20
        DEMO_SEED = 20260710

        # Cheap classifiers only (SVM and MLP excluded for speed)
        demo_classifiers = ["LR", "RF", "DT", "NB"]
        demo_cells = [(m, c) for m in METHODS for c in demo_classifiers]  # 3 x 4 = 12

        demo_scenario = ALL_SCENARIOS[0]
        print(
            f"Demo scenario: IR={demo_scenario['ir_label']}, "
            f"N={demo_scenario['n_total']}, k={demo_scenario['k_categorical']} "
            f"(P={demo_scenario['p_percent']}%)"
        )
        demo_seed_rng = np.random.default_rng(DEMO_SEED)

        demo_rows_all = []
        for it in range(1, DEMO_MC_ITERATIONS + 1):
            seed = int(demo_seed_rng.integers(0, 2**31 - 1))

            # ONE sample + ONE CV split this iteration, shared by all
            # 12 demo cells - same hierarchy as the real main loop.
            X, y, fold_splits = build_iteration_folds(demo_scenario, seed=seed)

            cell_fold_metrics = {combo: [] for combo in demo_cells}
            for train_idx, test_idx in fold_splits:
                X_tr_raw, X_te = X.iloc[train_idx], X.iloc[test_idx]
                y_tr_raw, y_te = y.iloc[train_idx], y.iloc[test_idx]

                for method in METHODS:
                    # ONE resample per method, shared by demo_classifiers
                    X_tr_res, y_tr_res = apply_imbalance_method(
                        method, X_tr_raw, y_tr_raw, demo_scenario, seed
                    )
                    for clf_name in demo_classifiers:
                        m = run_single_fit(
                            X_tr_res,
                            y_tr_res,
                            X_te,
                            y_te,
                            demo_scenario["predictors"],
                            method,
                            clf_name,
                            seed,
                        )
                        cell_fold_metrics[(method, clf_name)].append(m)

            for (method, clf_name), fold_list in cell_fold_metrics.items():
                row = {
                    "scenario_id": demo_scenario["scenario_id"],
                    "iteration": it,
                    "method": method,
                    "classifier": display_name(clf_name),
                }
                for metric in METRICS:
                    row[metric] = float(np.mean([f[metric] for f in fold_list]))
                demo_rows_all.append(row)

            if it % 5 == 0 or it == DEMO_MC_ITERATIONS:
                print(
                    f"[iteration {it:>2}/{DEMO_MC_ITERATIONS}] {len(demo_cells)} cells updated"
                )

        pd.DataFrame(demo_rows_all).to_csv(DEMO_PATH, index=False)
        print("Demo run complete ->", DEMO_PATH)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    _configure_runtime_threads(THREADS_PER_WORKER)
    _run_cli_entrypoints()
