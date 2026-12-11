#!/usr/bin/env python3
"""Read-only data preparation, SQL helpers, and evaluation harness for well-pay autoresearch.

DO NOT MODIFY THIS FILE during autonomous experimentation.

Usage (one-time setup):
    python3 prepare.py

What this module provides:
  1. Deterministic, stratified 80/20 train/validation split materialized inside
     `well_attributes.db` (`well_splits` table + `v_train_wells` / `v_val_wells` views).
  2. Fast, read-only SQL query helpers over `v_train_wells`.
  3. `EquationRule`: a SQL-first specification mapping a subset of well attributes
     (`where_sql`) to a mathematical prediction (`predict_sql` or `predict_fn`).
  4. `evaluate_rules(rules)`: the ground-truth evaluation harness.
     - Assigns every well to the first matching rule (ordered `CASE WHEN` routing).
     - Structurally blocks target/ID leakage (rules only see `FEATURE_COLUMNS`).
     - Enforces `1 <= len(rules) <= MAX_EQUATIONS` (50).
     - Computes exact validation Sum of Absolute Errors (`val_sae`) and
       parsimony-penalized `val_score` (biasing toward fewer, stronger equations).
"""

from __future__ import annotations

import html
import math
import random
import re
import sqlite3
import statistics
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

# ---------------------------------------------------------------------------
# Fixed Constants (do not modify during autoresearch)
# ---------------------------------------------------------------------------

DB_PATH = Path(__file__).resolve().parent / "well_attributes.db"
PLOTS_DIR = Path(__file__).resolve().parent / "plots"

VAL_FRACTION = 0.20           # 80% train / 20% validation
SPLIT_SEED = 42               # deterministic stratified split seed
TIME_BUDGET = 300             # soft wall-clock budget per experiment (seconds)

MAX_EQUATIONS = 50            # stretched upper bound on number of equations
EQUATION_PENALTY_RATE = 0.002 # +0.2% SAE penalty per additional equation beyond 1

TARGET_COLUMN = "total_pay_m"

# Pre-drill attributes permitted as inputs to equations and grouping predicates.
# Excludes identifiers (`id`, `well_name`, `well_number`) and the target (`total_pay_m`).
FEATURE_COLUMNS: tuple[str, ...] = (
    "contact",
    "platform",
    "well_type",
    "phase",
    "infill_type",
    "well_optimization",
    "well_design",
    "geological_fairway",
    "structural_trend",
    "key_horizon",
    "trap_type",
    "fault_name",
    "fault_dipping",
    "position",
    "fault_block_width",
    "formation_dip",
    "well_spacing",
    "ob_ob1",
    "fault_block_width_min_m",
    "fault_block_width_max_m",
    "fault_block_width_mid_m",
    "well_spacing_min_m",
    "well_spacing_max_m",
    "well_spacing_mid_m",
    "formation_dip_ord",
    "is_optimized",
)

# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EquationRule:
    """A single group-to-equation mapping evaluated via SQL routing.

    Attributes:
        name: Unique human-readable identifier for this equation/group.
        where_sql: SQL boolean predicate over `FEATURE_COLUMNS` selecting which
            wells belong to this group (e.g., `"geological_fairway = 'Plamuk'"`
            or `"1=1"` for a catch-all fallback rule).
        predict_sql: SQL numeric expression over `FEATURE_COLUMNS` predicting
            `total_pay_m` (e.g., `"35.0 + 0.01 * COALESCE(fault_block_width_mid_m, 650)"`).
            Mutually exclusive with `predict_fn`.
        predict_fn: Optional Python callable `(row: dict[str, Any]) -> float`
            receiving only `FEATURE_COLUMNS`. Mutually exclusive with `predict_sql`.
        description: Optional short note explaining the geological rationale or formula.
    """

    name: str
    where_sql: str
    predict_sql: str | None = None
    predict_fn: Callable[[dict[str, Any]], float] | None = None
    description: str = ""

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("EquationRule.name must be a non-empty string.")
        if not self.where_sql or not self.where_sql.strip():
            raise ValueError(f"EquationRule {self.name!r} must have a non-empty where_sql.")
        has_sql = self.predict_sql is not None and self.predict_sql.strip() != ""
        has_fn = self.predict_fn is not None
        if has_sql == has_fn:
            raise ValueError(
                f"EquationRule {self.name!r} must provide exactly one of `predict_sql` or `predict_fn`."
            )


@dataclass(frozen=True)
class RuleEvalStats:
    name: str
    where_sql: str
    formula: str
    train_count: int
    val_count: int
    train_sae: float
    train_mae: float | None
    val_sae: float
    val_mae: float | None
    train_points: tuple[tuple[float, float], ...] = ()  # (actual_m, pred_m)
    val_points: tuple[tuple[float, float], ...] = ()    # (actual_m, pred_m)


@dataclass(frozen=True)
class EvalResult:
    val_score: float          # Primary metric to MINIMIZE: penalized val_sae
    val_sae: float            # Raw validation Sum of Absolute Errors (m)
    val_mae: float            # Validation Mean Absolute Error (m/well)
    val_r2: float             # Validation R^2
    train_sae: float          # Training Sum of Absolute Errors (m)
    train_mae: float          # Training Mean Absolute Error (m/well)
    total_sae: float          # train_sae + val_sae across all modeled wells (m)
    num_equations: int        # Total rules registered (1..MAX_EQUATIONS)
    active_equations: int     # Rules that matched >= 1 validation well
    penalty_multiplier: float # 1.0 + EQUATION_PENALTY_RATE * (num_equations - 1)
    n_train: int
    n_val: int
    per_rule: tuple[RuleEvalStats, ...]


# ---------------------------------------------------------------------------
# Database Connection & Read-Only Query Helpers
# ---------------------------------------------------------------------------


def get_connection(read_only: bool = True, db_path: Path = DB_PATH) -> sqlite3.Connection:
    """Open a SQLite connection to `well_attributes.db`."""
    if not db_path.exists():
        raise FileNotFoundError(
            f"Database not found at {db_path}. Run `python3 build_database.py` first."
        )
    if read_only:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    else:
        conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def _assert_prepared(conn: sqlite3.Connection) -> None:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='view' AND name='v_train_wells'"
    ).fetchone()
    if row is None:
        raise RuntimeError(
            "Train/val split views not found in database. Run `python3 prepare.py` first."
        )


def query_train_sql(
    sql: str,
    params: tuple[Any, ...] = (),
    db_path: Path = DB_PATH,
) -> list[dict[str, Any]]:
    """Run a fast read-only SQL query against `well_attributes.db`.

    Intended for querying `v_train_wells` and `column_metadata` during model
    discovery. Refuses queries that reference `v_val_wells` or `well_splits`
    to prevent accidental validation leakage.
    """
    lowered = sql.lower()
    if "v_val_wells" in lowered or "well_splits" in lowered:
        raise ValueError(
            "Direct queries to `v_val_wells` or `well_splits` are disallowed in `query_train_sql`. "
            "Query `v_train_wells` for training/discovery and use `evaluate_rules()` for validation."
        )
    conn = get_connection(read_only=True, db_path=db_path)
    try:
        _assert_prepared(conn)
        rows = conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def load_train_rows(db_path: Path = DB_PATH) -> list[dict[str, Any]]:
    """Load all training wells (`FEATURE_COLUMNS` + `total_pay_m`) as dicts."""
    cols = ", ".join((*FEATURE_COLUMNS, TARGET_COLUMN))
    return query_train_sql(f"SELECT {cols} FROM v_train_wells ORDER BY id", db_path=db_path)


def get_column_metadata(db_path: Path = DB_PATH) -> list[dict[str, Any]]:
    """Return schema metadata and summary counts from `column_metadata`."""
    return query_train_sql("SELECT * FROM column_metadata ORDER BY rowid", db_path=db_path)


# ---------------------------------------------------------------------------
# One-Time Data Preparation (Deterministic Stratified Split)
# ---------------------------------------------------------------------------


def prepare_splits(db_path: Path = DB_PATH) -> tuple[int, int]:
    """Materialize the fixed stratified 80/20 train/val split inside the SQLite DB."""
    conn = get_connection(read_only=False, db_path=db_path)
    try:
        rows = conn.execute(
            """
            SELECT id, well_name, COALESCE(geological_fairway, '__NULL__') AS stratum
            FROM v_wells_modeling
            ORDER BY well_name
            """
        ).fetchall()

        if not rows:
            raise RuntimeError("`v_wells_modeling` has 0 rows.")

        by_stratum: dict[str, list[int]] = defaultdict(list)
        for r in rows:
            by_stratum[r["stratum"]].append(int(r["id"]))

        rng = random.Random(SPLIT_SEED)
        split_assignments: list[tuple[int, str]] = []

        for stratum in sorted(by_stratum.keys()):
            ids = by_stratum[stratum]
            rng.shuffle(ids)
            if len(ids) == 1:
                n_val = 0
            else:
                n_val = max(1, int(round(len(ids) * VAL_FRACTION)))
                n_val = min(n_val, len(ids) - 1)
            for well_id in ids[:n_val]:
                split_assignments.append((well_id, "val"))
            for well_id in ids[n_val:]:
                split_assignments.append((well_id, "train"))

        conn.executescript(
            """
            DROP VIEW IF EXISTS v_train_wells;
            DROP VIEW IF EXISTS v_val_wells;
            DROP TABLE IF EXISTS well_splits;

            CREATE TABLE well_splits (
                well_id INTEGER PRIMARY KEY REFERENCES wells(id) ON DELETE CASCADE,
                split   TEXT NOT NULL CHECK(split IN ('train', 'val'))
            );

            CREATE INDEX idx_well_splits_split ON well_splits(split);
            """
        )
        conn.executemany(
            "INSERT INTO well_splits (well_id, split) VALUES (?, ?)",
            split_assignments,
        )
        conn.executescript(
            """
            CREATE VIEW v_train_wells AS
            SELECT m.*
            FROM v_wells_modeling m
            JOIN well_splits s ON s.well_id = m.id
            WHERE s.split = 'train';

            CREATE VIEW v_val_wells AS
            SELECT m.*
            FROM v_wells_modeling m
            JOIN well_splits s ON s.well_id = m.id
            WHERE s.split = 'val';
            """
        )
        conn.execute("ANALYZE")
        conn.commit()

        n_train = conn.execute("SELECT COUNT(*) FROM v_train_wells").fetchone()[0]
        n_val = conn.execute("SELECT COUNT(*) FROM v_val_wells").fetchone()[0]
        return int(n_train), int(n_val)
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Ground-Truth Evaluation Harness
# ---------------------------------------------------------------------------


def _evaluate_split(
    conn: sqlite3.Connection,
    view_name: str,
    rules: list[EquationRule],
) -> tuple[int, float, float, float, dict[int, list[float]], dict[int, list[tuple[float, float]]]]:
    """Evaluate ordered `rules` on `view_name` (`v_train_wells` or `v_val_wells`).

    Returns:
        (n_rows, sae, sse, mean_y, per_rule_abs_errors, per_rule_points)
    """
    feat_cols_sql = ", ".join(FEATURE_COLUMNS)

    # First-match rule routing executed in SQL over ONLY `FEATURE_COLUMNS`
    # so `where_sql` cannot reference `total_pay_m`, `well_name`, or `well_number`.
    when_clauses = "\n".join(
        f"WHEN ({rule.where_sql}) THEN {idx}" for idx, rule in enumerate(rules)
    )
    route_case = f"CASE {when_clauses} ELSE -1 END"

    all_sql_predictions = all(rule.predict_sql is not None for rule in rules)

    if all_sql_predictions:
        pred_when = "\n".join(
            f"WHEN ({rule.where_sql}) THEN CAST(({rule.predict_sql}) AS REAL)"
            for rule in rules
        )
        pred_case = f"CASE {pred_when} ELSE NULL END"
        sql = f"""
            WITH features AS (
                SELECT id AS __eval_id, {feat_cols_sql}
                FROM {view_name}
            ),
            scored AS (
                SELECT
                    __eval_id,
                    ({route_case}) AS __rule_idx,
                    ({pred_case})  AS __pred
                FROM features
            )
            SELECT
                s.__rule_idx,
                s.__pred,
                v.{TARGET_COLUMN} AS __actual
            FROM scored s
            JOIN {view_name} v ON v.id = s.__eval_id
        """
        try:
            rows = conn.execute(sql).fetchall()
        except sqlite3.OperationalError as exc:
            raise ValueError(f"SQL error while evaluating rules on {view_name}: {exc}") from exc

        n_rows = len(rows)
        unmatched = 0
        sae = 0.0
        sse = 0.0
        sum_y = 0.0
        per_rule_errors: dict[int, list[float]] = {i: [] for i in range(len(rules))}
        per_rule_points: dict[int, list[tuple[float, float]]] = {i: [] for i in range(len(rules))}

        for r in rows:
            rule_idx = int(r["__rule_idx"])
            if rule_idx < 0:
                unmatched += 1
                continue
            pred = r["__pred"]
            actual = float(r["__actual"])
            if pred is None or not math.isfinite(float(pred)):
                raise ValueError(
                    f"Rule {rules[rule_idx].name!r} produced invalid prediction {pred!r} on {view_name}."
                )
            pred_f = float(pred)
            err = abs(pred_f - actual)
            sae += err
            sse += err * err
            sum_y += actual
            per_rule_errors[rule_idx].append(err)
            per_rule_points[rule_idx].append((actual, pred_f))

        if unmatched > 0:
            raise ValueError(
                f"{unmatched} of {n_rows} wells in {view_name} did not match any EquationRule. "
                f"Add a catch-all rule (e.g., where_sql='1=1') as the last rule."
            )
        return n_rows, sae, sse, (sum_y / n_rows), per_rule_errors, per_rule_points

    # Mixed or Python `predict_fn` path: still route in SQL over restricted features,
    # then evaluate each matched rule's SQL expression or Python callable.
    sql = f"""
        WITH features AS (
            SELECT id AS __eval_id, {feat_cols_sql}
            FROM {view_name}
        ),
        routed AS (
            SELECT
                __eval_id,
                ({route_case}) AS __rule_idx,
                {feat_cols_sql}
            FROM features
        )
        SELECT r.*, v.{TARGET_COLUMN} AS __actual
        FROM routed r
        JOIN {view_name} v ON v.id = r.__eval_id
    """
    try:
        rows = conn.execute(sql).fetchall()
    except sqlite3.OperationalError as exc:
        raise ValueError(f"SQL error while routing rules on {view_name}: {exc}") from exc

    # Pre-evaluate any rules that DO use `predict_sql` via a single SQL query
    sql_preds_by_id: dict[int, float | None] = {}
    sql_rule_indices = [i for i, r in enumerate(rules) if r.predict_sql is not None]
    if sql_rule_indices:
        pred_when = "\n".join(
            f"WHEN ({rules[i].where_sql}) THEN CAST(({rules[i].predict_sql}) AS REAL)"
            for i in sql_rule_indices
        )
        pred_sql = f"""
            WITH features AS (
                SELECT id AS __eval_id, {feat_cols_sql}
                FROM {view_name}
            )
            SELECT __eval_id, CASE {pred_when} ELSE NULL END AS __pred
            FROM features
        """
        for pr in conn.execute(pred_sql).fetchall():
            sql_preds_by_id[int(pr["__eval_id"])] = pr["__pred"]

    n_rows = len(rows)
    unmatched = 0
    sae = 0.0
    sse = 0.0
    sum_y = 0.0
    per_rule_errors = {i: [] for i in range(len(rules))}
    per_rule_points = {i: [] for i in range(len(rules))}

    for r in rows:
        rule_idx = int(r["__rule_idx"])
        if rule_idx < 0:
            unmatched += 1
            continue
        rule = rules[rule_idx]
        actual = float(r["__actual"])
        if rule.predict_sql is not None:
            pred = sql_preds_by_id.get(int(r["__eval_id"]))
        else:
            feat_dict = {col: r[col] for col in FEATURE_COLUMNS}
            pred = rule.predict_fn(feat_dict)  # type: ignore[misc]

        if pred is None or not math.isfinite(float(pred)):
            raise ValueError(
                f"Rule {rule.name!r} produced invalid prediction {pred!r} on {view_name}."
            )
        pred_f = float(pred)
        err = abs(pred_f - actual)
        sae += err
        sse += err * err
        sum_y += actual
        per_rule_errors[rule_idx].append(err)
        per_rule_points[rule_idx].append((actual, pred_f))

    if unmatched > 0:
        raise ValueError(
            f"{unmatched} of {n_rows} wells in {view_name} did not match any EquationRule. "
            f"Add a catch-all rule (e.g., where_sql='1=1') as the last rule."
        )
    return n_rows, sae, sse, (sum_y / n_rows), per_rule_errors, per_rule_points


def evaluate_rules(rules: list[EquationRule], db_path: Path = DB_PATH) -> EvalResult:
    """Ground-truth evaluation of a list of ordered `EquationRule`s.

    Validation rules enforced:
      - `1 <= len(rules) <= MAX_EQUATIONS` (50)
      - Unique rule names
      - 100% coverage of all training and validation wells
      - Finite numeric predictions
      - Structural isolation from `total_pay_m`, `well_name`, `well_number`
    """
    if not isinstance(rules, list) or len(rules) == 0:
        raise ValueError("`rules` must be a non-empty list of EquationRule objects.")
    if len(rules) > MAX_EQUATIONS:
        raise ValueError(
            f"Too many equations: {len(rules)} exceeds MAX_EQUATIONS={MAX_EQUATIONS}."
        )
    names = [r.name for r in rules]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate EquationRule names found; every rule name must be unique.")

    conn = get_connection(read_only=True, db_path=db_path)
    try:
        _assert_prepared(conn)
        n_train, train_sae, _, _, train_rule_errs, train_rule_pts = _evaluate_split(
            conn, "v_train_wells", rules
        )
        n_val, val_sae, val_sse, val_mean_y, val_rule_errs, val_rule_pts = _evaluate_split(
            conn, "v_val_wells", rules
        )

        val_sst = conn.execute(
            f"SELECT SUM(( {TARGET_COLUMN} - ? ) * ( {TARGET_COLUMN} - ? )) FROM v_val_wells",
            (val_mean_y, val_mean_y),
        ).fetchone()[0]
    finally:
        conn.close()

    num_eq = len(rules)
    penalty_mult = 1.0 + EQUATION_PENALTY_RATE * max(0, num_eq - 1)
    val_score = val_sae * penalty_mult
    val_mae = val_sae / n_val
    train_mae = train_sae / n_train
    val_r2 = 1.0 - (val_sse / val_sst) if val_sst and val_sst > 0 else 0.0

    per_rule: list[RuleEvalStats] = []
    active_eq = 0
    for idx, rule in enumerate(rules):
        tr_errs = train_rule_errs[idx]
        va_errs = val_rule_errs[idx]
        if len(va_errs) > 0:
            active_eq += 1
        tr_sae = sum(tr_errs)
        va_sae = sum(va_errs)
        formula = rule.predict_sql if rule.predict_sql is not None else (rule.description or "<python predict_fn>")
        per_rule.append(
            RuleEvalStats(
                name=rule.name,
                where_sql=rule.where_sql,
                formula=formula,
                train_count=len(tr_errs),
                val_count=len(va_errs),
                train_sae=tr_sae,
                train_mae=(tr_sae / len(tr_errs)) if tr_errs else None,
                val_sae=va_sae,
                val_mae=(va_sae / len(va_errs)) if va_errs else None,
                train_points=tuple(train_rule_pts[idx]),
                val_points=tuple(val_rule_pts[idx]),
            )
        )

    return EvalResult(
        val_score=val_score,
        val_sae=val_sae,
        val_mae=val_mae,
        val_r2=val_r2,
        train_sae=train_sae,
        train_mae=train_mae,
        total_sae=train_sae + val_sae,
        num_equations=num_eq,
        active_equations=active_eq,
        penalty_multiplier=penalty_mult,
        n_train=n_train,
        n_val=n_val,
        per_rule=tuple(per_rule),
    )


def print_eval_summary(
    result: EvalResult,
    elapsed_seconds: float | None = None,
    show_rules: bool = True,
) -> None:
    """Print a standardized, grep-friendly evaluation summary."""
    if show_rules:
        print("Per-equation breakdown:")
        print(f"  {'#':>2s}  {'Name':<28s} {'n_tr':>5s} {'n_va':>5s} {'tr_MAE':>7s} {'va_MAE':>7s} {'va_SAE':>9s}")
        for idx, s in enumerate(result.per_rule, start=1):
            tr_m = f"{s.train_mae:7.2f}" if s.train_mae is not None else "    n/a"
            va_m = f"{s.val_mae:7.2f}" if s.val_mae is not None else "    n/a"
            print(
                f"  {idx:2d}  {s.name[:28]:<28s} {s.train_count:5d} {s.val_count:5d} "
                f"{tr_m} {va_m} {s.val_sae:9.2f}"
            )
        print()

    print("---")
    print(f"val_score:        {result.val_score:.4f}")
    print(f"val_sae:          {result.val_sae:.4f}")
    print(f"val_mae:          {result.val_mae:.4f}")
    print(f"val_r2:           {result.val_r2:.6f}")
    print(f"train_sae:        {result.train_sae:.4f}")
    print(f"train_mae:        {result.train_mae:.4f}")
    print(f"total_sae:        {result.total_sae:.4f}")
    print(f"num_equations:    {result.num_equations}")
    print(f"active_equations: {result.active_equations}")
    print(f"penalty_mult:     {result.penalty_multiplier:.4f}")
    print(f"n_train:          {result.n_train}")
    print(f"n_val:            {result.n_val}")
    if elapsed_seconds is not None:
        print(f"elapsed_seconds:  {elapsed_seconds:.2f}")


# ---------------------------------------------------------------------------
# Per-Equation 1:1 Plots (Predicted vs Actual Total Net Pay, Pure SVG)
# ---------------------------------------------------------------------------


def _nice_axis_bounds(points: list[tuple[float, float]]) -> tuple[float, float, float]:
    """Return (axis_min, axis_max, tick_step) with equal square scaling for a 1:1 plot."""
    if not points:
        return (0.0, 100.0, 20.0)
    all_vals = [v for pair in points for v in pair]
    lo = min(0.0, min(all_vals))
    hi = max(10.0, max(all_vals))
    span = hi - lo
    raw_step = span / 5.0
    mag = 10.0 ** math.floor(math.log10(max(raw_step, 1e-6)))
    norm = raw_step / mag
    if norm <= 1.0:
        step = 1.0 * mag
    elif norm <= 2.0:
        step = 2.0 * mag
    elif norm <= 5.0:
        step = 5.0 * mag
    else:
        step = 10.0 * mag
    axis_min = math.floor(lo / step) * step
    axis_max = math.ceil((hi * 1.03) / step) * step
    if axis_max <= axis_min:
        axis_max = axis_min + step
    return (axis_min, axis_max, step)


def _render_rule_svg(idx: int, stat: RuleEvalStats) -> str:
    """Render a standalone 1:1 SVG scatter plot (Predicted Y vs Actual X) for one equation."""
    width, height = 560, 560
    left, top, plot_size = 76, 68, 420
    right = left + plot_size
    bottom = top + plot_size

    all_pts = list(stat.train_points) + list(stat.val_points)
    amin, amax, step = _nice_axis_bounds(all_pts)
    span = amax - amin

    def sx(x: float) -> float:
        return left + ((x - amin) / span) * plot_size

    def sy(y: float) -> float:
        return bottom - ((y - amin) / span) * plot_size

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" style="background:#ffffff;font-family:-apple-system,BlinkMacSystemFont,Segoe UI,sans-serif;">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>',
        # Plot frame
        f'<rect x="{left}" y="{top}" width="{plot_size}" height="{plot_size}" '
        f'fill="#fafafa" stroke="#d1d5db" stroke-width="1"/>',
    ]

    # Gridlines & ticks
    tick = amin
    while tick <= amax + 1e-6:
        px = sx(tick)
        py = sy(tick)
        label = f"{tick:.0f}" if step >= 1.0 else f"{tick:.1f}"
        parts.append(
            f'<line x1="{px:.1f}" y1="{top}" x2="{px:.1f}" y2="{bottom}" '
            f'stroke="#e5e7eb" stroke-width="1"/>'
        )
        parts.append(
            f'<line x1="{left}" y1="{py:.1f}" x2="{right}" y2="{py:.1f}" '
            f'stroke="#e5e7eb" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{px:.1f}" y="{bottom + 18}" text-anchor="middle" '
            f'font-size="11" fill="#4b5563">{label}</text>'
        )
        parts.append(
            f'<text x="{left - 8}" y="{py + 4:.1f}" text-anchor="end" '
            f'font-size="11" fill="#4b5563">{label}</text>'
        )
        tick += step

    # 1:1 ideal diagonal line (y = x)
    parts.append(
        f'<line x1="{sx(amin):.1f}" y1="{sy(amin):.1f}" x2="{sx(amax):.1f}" y2="{sy(amax):.1f}" '
        f'stroke="#111827" stroke-width="1.5" stroke-dasharray="6,4"/>'
    )
    parts.append(
        f'<text x="{right - 6}" y="{top + 16}" text-anchor="end" '
        f'font-size="11" font-weight="600" fill="#111827">1:1 line (y = x)</text>'
    )

    # Scatter points: train (blue) underneath, val (red/orange) on top
    if stat.train_points:
        parts.append('<g fill="#2563eb" fill-opacity="0.30">')
        for actual, pred in stat.train_points:
            parts.append(f'<circle cx="{sx(actual):.1f}" cy="{sy(pred):.1f}" r="2.4"/>')
        parts.append("</g>")

    if stat.val_points:
        parts.append('<g fill="#dc2626" fill-opacity="0.75">')
        for actual, pred in stat.val_points:
            parts.append(f'<circle cx="{sx(actual):.1f}" cy="{sy(pred):.1f}" r="3.0"/>')
        parts.append("</g>")

    # Axes border
    parts.append(
        f'<rect x="{left}" y="{top}" width="{plot_size}" height="{plot_size}" '
        f'fill="none" stroke="#6b7280" stroke-width="1.2"/>'
    )

    # Title & metrics subtitle
    title = html.escape(f"Eq #{idx}: {stat.name}")
    tr_mae_s = f"{stat.train_mae:.2f}m" if stat.train_mae is not None else "n/a"
    va_mae_s = f"{stat.val_mae:.2f}m" if stat.val_mae is not None else "n/a"
    subtitle = html.escape(
        f"Train n={stat.train_count} (MAE {tr_mae_s}) | "
        f"Val n={stat.val_count} (MAE {va_mae_s}, SAE {stat.val_sae:.1f}m)"
    )
    parts.append(
        f'<text x="{left}" y="26" font-size="15" font-weight="700" fill="#111827">{title}</text>'
    )
    parts.append(
        f'<text x="{left}" y="46" font-size="11.5" fill="#374151">{subtitle}</text>'
    )

    # Legend (top-left inside plot)
    lx, ly = left + 10, top + 12
    parts.append(
        f'<rect x="{lx}" y="{ly}" width="118" height="38" rx="4" '
        f'fill="#ffffff" fill-opacity="0.88" stroke="#d1d5db" stroke-width="0.8"/>'
    )
    parts.append(f'<circle cx="{lx + 12}" cy="{ly + 13}" r="3.2" fill="#2563eb" fill-opacity="0.65"/>')
    parts.append(f'<text x="{lx + 22}" y="{ly + 17}" font-size="11" fill="#1f2937">Train wells</text>')
    parts.append(f'<circle cx="{lx + 12}" cy="{ly + 28}" r="3.2" fill="#dc2626" fill-opacity="0.85"/>')
    parts.append(f'<text x="{lx + 22}" y="{ly + 32}" font-size="11" fill="#1f2937">Val wells</text>')

    # Axis labels
    parts.append(
        f'<text x="{left + plot_size / 2:.1f}" y="{bottom + 46}" text-anchor="middle" '
        f'font-size="13" font-weight="600" fill="#111827">Actual Total Net Pay (m)</text>'
    )
    parts.append(
        f'<text x="22" y="{top + plot_size / 2:.1f}" text-anchor="middle" '
        f'font-size="13" font-weight="600" fill="#111827" '
        f'transform="rotate(-90 22 {top + plot_size / 2:.1f})">Predicted Total Net Pay (m)</text>'
    )

    parts.append("</svg>")
    return "\n".join(parts)


def save_equation_plots(result: EvalResult, output_dir: Path = PLOTS_DIR) -> list[Path]:
    """Save one 1:1 Predicted-vs-Actual SVG plot per equation plus an `index.html` gallery."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for old_svg in output_dir.glob("*.svg"):
        old_svg.unlink()

    saved_paths: list[Path] = []
    cards_html: list[str] = []

    for idx, stat in enumerate(result.per_rule, start=1):
        safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", stat.name).strip("_") or f"eq_{idx}"
        filename = f"{idx:02d}_{safe_name}.svg"
        svg_path = output_dir / filename
        svg_path.write_text(_render_rule_svg(idx, stat), encoding="utf-8")
        saved_paths.append(svg_path)

        cards_html.append(
            f"""
            <div class="card">
              <img src="{html.escape(filename)}" alt="{html.escape(stat.name)}" />
              <div class="meta">
                <div><strong>WHERE:</strong> <code>{html.escape(stat.where_sql)}</code></div>
                <div><strong>EQ:</strong> <code>{html.escape(stat.formula)}</code></div>
              </div>
            </div>
            """
        )

    index_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Well Pay Equations — 1:1 Predicted vs Actual Plots</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 24px; background: #f3f4f6; color: #111827; }}
  h1 {{ margin: 0 0 6px 0; font-size: 22px; }}
  .summary {{ margin-bottom: 20px; font-size: 14px; color: #374151; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(520px, 1fr)); gap: 18px; }}
  .card {{ background: #ffffff; border: 1px solid #e5e7eb; border-radius: 8px; padding: 12px; box-shadow: 0 1px 2px rgba(0,0,0,0.04); }}
  .card img {{ width: 100%; height: auto; display: block; }}
  .meta {{ margin-top: 8px; font-size: 12px; color: #374151; word-break: break-word; line-height: 1.5; }}
  code {{ background: #f3f4f6; padding: 1px 4px; border-radius: 3px; }}
</style>
</head>
<body>
  <h1>Predicted vs Actual Total Net Pay (1:1 Plots)</h1>
  <div class="summary">
    <strong>val_score:</strong> {result.val_score:.2f} &nbsp;|&nbsp;
    <strong>val_sae:</strong> {result.val_sae:.2f} m &nbsp;|&nbsp;
    <strong>val_mae:</strong> {result.val_mae:.2f} m/well &nbsp;|&nbsp;
    <strong>val_r2:</strong> {result.val_r2:.4f} &nbsp;|&nbsp;
    <strong>equations:</strong> {result.num_equations} (active: {result.active_equations})
  </div>
  <div class="grid">
    {''.join(cards_html)}
  </div>
</body>
</html>
"""
    (output_dir / "index.html").write_text(index_html, encoding="utf-8")
    return saved_paths


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def main() -> None:
    print(f"Preparing train/val splits in: {DB_PATH}")
    n_train, n_val = prepare_splits(DB_PATH)
    print(f"Split complete: {n_train:,} train wells ({n_train / (n_train + n_val):.1%}), "
          f"{n_val:,} val wells ({n_val / (n_train + n_val):.1%}) [seed={SPLIT_SEED}, stratified by geological_fairway].")

    # Compute trivial 1-equation global-median baseline as a reference sanity check
    train_rows = load_train_rows(DB_PATH)
    median_pay = statistics.median(float(r[TARGET_COLUMN]) for r in train_rows)
    baseline_rules = [
        EquationRule(
            name="global_median",
            where_sql="1=1",
            predict_sql=f"{median_pay:.6f}",
            description="Trivial 1-equation constant baseline (training median total_pay_m)",
        )
    ]
    print(f"\nSanity check — 1-equation global median baseline ({median_pay:.4f} m):")
    res = evaluate_rules(baseline_rules, DB_PATH)
    print_eval_summary(res, show_rules=False)
    print("\nDone! `prepare.py` is ready and should now be treated as read-only.")


if __name__ == "__main__":
    main()
