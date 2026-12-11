# autoresearch — Well Total Net Pay Equation Discovery

This is an autonomous research loop run by **Antigravity** to discover the best set of grouped mathematical equations predicting **Total Net Pay (`total_pay_m`, in meters)** for not-yet-drilled wells from pre-drill geological and engineering attributes in `well_attributes.db`.

---

## Setup

To start a new research run, work with the user (or follow their kick-off prompt) to:

1. **Agree on a run tag**: propose a short tag based on today's date (e.g. `dec11`). The branch `autoresearch/<tag>` must not already exist — this is a fresh run.
2. **Create the branch**: `git checkout -b autoresearch/<tag>` from the current branch.
3. **Read the in-scope files**:
   - `prepare.py` — **read-only**. Fixed constants, stratified 80/20 train/val split, SQL helpers, `EquationRule` interface, and ground-truth evaluation harness (`evaluate_rules`).
   - `train.py` — **the only file you modify**. Queries `v_train_wells` and returns an ordered list of `EquationRule` objects.
4. **Verify the database & splits exist**: confirm `well_attributes.db` exists and contains `v_train_wells` / `v_val_wells`. If not, run:
   ```bash
   python3 build_database.py && python3 prepare.py
   ```
5. **Initialize `results.tsv`**: create `results.tsv` (untracked by git) with just the header row:
   ```
   commit	val_score	val_sae	val_mae	num_eq	status	description
   ```
6. **Run the baseline**: execute `python3 train.py > run.log 2>&1` as-is to record the baseline score before making any edits.

---

## Rules & Constraints

**What you CAN do:**
- Edit `train.py` freely — change the SQL discovery queries, how wells are grouped (`where_sql`), the number of equations (`1` to `50`), the mathematical form of each equation (`predict_sql` or `predict_fn`), and any pure-Python fitting/optimization logic (e.g., L1/LAD regression, coordinate descent, IRLS, greedy tree/rule partitioning, pruning, merging) that fits parameters on `v_train_wells`.
- Run ad-hoc read-only SQL queries against `v_train_wells` and `column_metadata` during your own analysis to inspect distributions, correlations, residuals, and group error breakdowns.

**What you CANNOT do:**
- **Never modify `prepare.py` or `build_database.py`**. They are read-only ground truth.
- **Never peek at validation data**. Do NOT query `v_val_wells`, `well_splits`, `v_wells_modeling`, or raw `wells` to inspect validation targets or tune parameters on validation wells. All exploration and fitting must use `v_train_wells` exclusively. Only `evaluate_rules()` in `prepare.py` touches `v_val_wells`.
- **Never install new packages**. Use Python standard library + SQLite (`SQRT`, `POW`, `LN`, `EXP`, `LOG10`, `ABS`, `COALESCE`, `CASE`, etc. are natively supported in SQLite).
- **Never exceed `MAX_EQUATIONS = 50`** (hard cap enforced by `prepare.py`).

---

## Objective & Evaluation

Each experiment runs on CPU via:

```bash
python3 train.py > run.log 2>&1
```

- **Time budget**: **5 minutes max** (`TIME_BUDGET = 300` seconds) per experiment. Most runs will finish in milliseconds to a few seconds; if any run exceeds 5 minutes, kill it, log `crash` (timeout), and revert.
- **Primary metric to MINIMIZE**: `val_score`
  $$\text{val\_score} = \text{val\_sae} \times \bigl(1 + 0.002 \times (\text{num\_equations} - 1)\bigr)$$
  where $\text{val\_sae} = \sum_{i \in \text{val}} |\hat{y}_i - y_i|$ (Sum of Absolute Errors in meters).
- **Parsimony bias**: Each extra equation beyond 1 adds a `+0.2%` penalty to `val_sae` (e.g. 5 equations = `1.008x`, 10 equations = `1.018x`, 20 equations = `1.038x`, 50 equations = `1.098x`). Fewer, stronger, more generalizable equations are rewarded.
- **Prefer transparent SQL equations (`predict_sql`)**: Express equations as clean SQL mathematical expressions over `FEATURE_COLUMNS` whenever possible so geologists can directly read, audit, and apply each equation to a not-yet-drilled well.
- **Per-equation 1:1 diagnostic plots**: Keep `save_equation_plots(result)` in `train.py` so every proposed equation automatically outputs a 1:1 scatter plot (`Predicted Total Net Pay (m)` on Y vs `Actual Total Net Pay (m)` on X, with the dashed `y = x` line and train/val color coding) in `plots/<idx>_<name>.svg` plus the combined gallery `plots/index.html`.
- **Simplicity criterion**: All else being equal, simpler is better. A tiny `val_score` gain from brittle over-parameterized rules is not worth keeping; simplifying equations or reducing `num_equations` for equal or better `val_score` is always a win.

---

## Output Format

`train.py` prints a per-equation breakdown followed by a standardized summary block:

```
---
val_score:        24886.7361
val_sae:          24886.7361
val_mae:          20.5167
val_r2:           -0.056387
train_sae:        101443.2100
train_mae:        20.8688
total_sae:        126329.9461
num_equations:    1
active_equations: 1
penalty_mult:     1.0000
n_train:          4861
n_val:            1213
elapsed_seconds:  0.01
```

Extract key metrics from `run.log` with:

```bash
grep "^val_score:\|^val_sae:\|^val_mae:\|^num_equations:\|^elapsed_seconds:" run.log
```

---

## Logging Results

Record every experiment in `results.tsv` (tab-separated; do NOT use commas in descriptions and do NOT commit `results.tsv`):

```
commit	val_score	val_sae	val_mae	num_eq	status	description
a1b2c3d	24886.7361	24886.7361	20.5167	1	keep	baseline: global training median
b2c3d4e	21840.1200	21666.7857	17.8621	5	keep	5 fairway-tier groups with linear phase + width equations
c3d4e5f	21910.5000	21523.0845	17.7437	10	discard	split into 10 groups (penalty outweighed SAE gain)
d4e5f6g	0.0000	0.0000	0.0000	0	crash	SQL syntax error in where_sql
```

Columns:
1. `commit` — short 7-char git hash
2. `val_score` — penalized validation SAE (`0.0000` on crash)
3. `val_sae` — raw validation SAE in meters (`0.0000` on crash)
4. `val_mae` — validation MAE in meters/well (`0.0000` on crash)
5. `num_eq` — `num_equations` (`0` on crash)
6. `status` — `keep`, `discard`, or `crash`
7. `description` — concise summary of the hypothesis tested

---

## Research Ideas & Strategy

Use SQL on `v_train_wells` to guide every hypothesis rather than guessing blindly:
- **Inspect high-error groups**: The per-equation table in `run.log` shows `tr_MAE`, `va_MAE`, and `va_SAE` for every rule. Focus splits and better equations on groups contributing the largest `va_SAE` (and watch for `tr_MAE << va_MAE` overfitting!).
- **Optimize for L1 (MAE/SAE), not just L2 (MSE)**: Because the metric is absolute error, medians outperform means for constants, and L1/LAD regression (via IRLS or coordinate descent in pure Python) outperforms ordinary least squares for equation coefficients.
- **Exploit all pre-drill attributes**:
  - High-signal categoricals: `geological_fairway`, `platform`, `trap_type`, `structural_trend`, `key_horizon`, `well_type`, `infill_type`, `position`, `ob_ob1`, `well_design`, `contact`, `fault_dipping`.
  - Numeric/ordinal features: `phase`, `fault_block_width_mid_m`, `well_spacing_mid_m`, `formation_dip_ord`, `is_optimized`.
  - Nonlinear & interaction terms in SQL: `LN(1 + phase)`, `SQRT(fault_block_width_mid_m)`, ratios (`fault_block_width_mid_m / well_spacing_mid_m`), `CASE` indicators for key categoricals inside a shared equation (often much better than creating separate equations and paying the per-equation penalty!).
- **Regularize & prune**: Avoid tiny groups (`n_tr < 30`) that overfit validation. Periodically try merging similar groups or folding a split into an in-equation indicator term to reduce `num_equations` while keeping or lowering `val_sae`.

---

## The Experiment Loop

Run on your dedicated `autoresearch/<tag>` branch.

LOOP:
1. Inspect current state (`git status`, `results.tsv`, and the per-equation breakdown from the latest `run.log`).
2. Form a clear hypothesis (e.g., query `v_train_wells` to find the highest-leverage grouping or equation term).
3. Edit `train.py` to implement the hypothesis.
4. `git add train.py && git commit -m "<short description>"`
5. Run the experiment (5-minute timeout):
   ```bash
   python3 train.py > run.log 2>&1
   ```
6. Read metrics:
   ```bash
   grep "^val_score:\|^val_sae:\|^val_mae:\|^num_equations:\|^elapsed_seconds:" run.log
   ```
7. If grep is empty, the run crashed: inspect `tail -n 40 run.log`. If it's a trivial syntax/SQL bug, fix and re-run; if fundamentally broken, log `crash` to `results.tsv` and `git reset --hard HEAD~1`.
8. Log the result to `results.tsv`.
9. **Keep or discard**:
   - If `val_score` **strictly improved** (lower) — or tied with fewer equations / simpler code — **keep** the commit and advance the branch.
   - If `val_score` is **equal or worse** — **discard** and revert with `git reset --hard HEAD~1`.
10. Repeat continuously until interrupted by the user (or until a user-specified time/iteration cap is reached). Do not pause to ask "should I continue?" during an active autonomous run.
