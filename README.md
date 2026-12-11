# autoresearch — Well Total Net Pay Equation Discovery

An autonomous AI research workflow (inspired by Karpathy's `autoresearch`, adapted for **Antigravity** on CPU + SQLite) to discover a compact, human-interpretable set of grouped mathematical equations that predict **Total Net Pay (`total_pay_m`, in meters)** for not-yet-drilled wells from pre-drill geological and engineering attributes.

## Overview

Conventionally, geologists use heuristics to select promising attribute combinations and estimate net pay thickness before drilling. This project turns that into an automated, SQL-backed research loop:

1. **Database ([build_database.py](build_database.py))** — Loads the master well attributes CSV (`6,205` wells; `6,074` with non-null `total_pay_m`) into a clean, indexed SQLite database (`well_attributes.db`) with derived numeric bounds/midpoints for interval attributes (`fault_block_width`, `well_spacing`) and ordinal encodings (`formation_dip_ord`, `is_optimized`).
2. **Read-Only Evaluation Harness ([prepare.py](prepare.py))** — Materializes a fixed, deterministic **80/20 stratified train/validation split** (`v_train_wells`: `4,861` wells, `v_val_wells`: `1,213` wells) inside `well_attributes.db`, provides fast read-only SQL helpers, and evaluates ordered SQL-routed `EquationRule` lists with structural leakage protection.
3. **Agent-Editable Modeling Script ([train.py](train.py))** — The single file Antigravity edits on each iteration to query `v_train_wells`, choose how wells are grouped (`where_sql`), choose how many equations to use (`1` to `50`), and fit mathematical equations (`predict_sql` or `predict_fn`).
4. **Autonomous Research Protocol ([program.md](program.md))** — Instructions for Antigravity to iterate on `train.py` in a git-tracked keep/discard loop (`results.tsv`), capped at 5 minutes per experiment.

## Project Files

| File | Role | Editable during autoresearch? |
| --- | --- | --- |
| `Well Attributes Analogy Database_Master(Sheet1).csv` | Raw master well dataset | No |
| `build_database.py` | Builds `well_attributes.db` from CSV | No |
| `well_attributes.db` | SQLite database (`wells`, `well_numeric_features`, `column_metadata`, `well_splits`, views) | Generated |
| `prepare.py` | Fixed train/val split, SQL query helpers, `EquationRule`, `evaluate_rules()` | **No (read-only)** |
| `train.py` | Discovery queries, grouping rules, and fitted equations | **Yes** |
| `program.md` | Autonomous agent loop instructions & research guidelines | Human-edited |
| `results.tsv` | Untracked experiment log (`commit`, `val_score`, `val_sae`, `val_mae`, `num_eq`, `status`, `description`) | Auto-logged |
| `plots/` | Auto-generated 1:1 scatter plots (`Predicted (m)` on Y vs `Actual (m)` on X) for every proposed equation (`plots/<idx>_<name>.svg` + `plots/index.html`) | Auto-generated |

## Objective & Evaluation Metric

Each experiment outputs an ordered list of `1..50` `EquationRule(name, where_sql, predict_sql | predict_fn)` objects evaluated via first-match SQL `CASE WHEN` routing over pre-drill `FEATURE_COLUMNS` (strictly excluding `total_pay_m`, `well_name`, `well_number`, and `id`).

- **Validation Sum of Absolute Errors (`val_sae`)**:
  $$\text{val\_sae} = \sum_{i \in \text{val}} \bigl|\hat{y}_i - y_i\bigr| \quad (\text{meters})$$
- **Primary Metric to Minimize (`val_score`)**:
  $$\text{val\_score} = \text{val\_sae} \times \bigl(1 + 0.002 \times (\text{num\_equations} - 1)\bigr)$$
  This adds a `+0.2%` parsimony penalty per extra equation beyond 1 (with a hard cap of `MAX_EQUATIONS = 50`), biasing discovery toward fewer, stronger, generalizable equations.

### Baseline
The minimal 1-equation global training median baseline (`32.3088 m`) in `train.py` achieves:
- `val_score`: `24,886.74 m` (`val_sae`: `24,886.74 m`, `val_mae`: `20.52 m/well`, `total_sae`: `126,329.95 m`)

## Quickstart

Requires **Python 3.10+** (pure standard library + SQLite — no external packages or GPU needed).

```bash
# 1. Build the SQLite database from the master CSV
python3 build_database.py

# 2. Materialize the fixed 80/20 stratified train/val split views
python3 prepare.py

# 3. Run the baseline experiment
python3 train.py
```

## Running Autoresearch with Antigravity

Point Antigravity at `program.md` to start an autonomous research run, for example:

> Follow `program.md` to start a new autoresearch run with tag `dec11`.
