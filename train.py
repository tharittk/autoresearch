#!/usr/bin/env python3
"""Autonomous research script for discovering grouped total-pay equations.

THIS IS THE ONLY FILE THE AI AGENT EDITS during autoresearch.

Goal:
    Minimize `val_score` (parsimony-penalized validation Sum of Absolute Errors)
    by returning an ordered list of 1..50 `EquationRule` objects that partition
    wells by SQL predicates (`where_sql`) and predict `total_pay_m` via
    mathematical expressions (`predict_sql` or `predict_fn`).

Run:
    python3 train.py
"""

from __future__ import annotations

import time

from prepare import (
    EquationRule,
    evaluate_rules,
    print_eval_summary,
    query_train_sql,
    save_equation_plots,
)


def build_rules() -> list[EquationRule]:
    """Query `v_train_wells` and return ordered EquationRule objects.

    Replace/expand this function with your own SQL discovery, grouping logic,
    and fitted mathematical equations. Rules are evaluated in order (first
    matching `where_sql` wins), and the last rule should typically be a
    catch-all (`where_sql="1=1"`).
    """
    # Baseline: compute the training median of total_pay_m via SQL
    row = query_train_sql(
        """
        SELECT total_pay_m AS median_pay
        FROM v_train_wells
        ORDER BY total_pay_m
        LIMIT 1 OFFSET (SELECT COUNT(*) / 2 FROM v_train_wells)
        """
    )[0]
    median_pay = float(row["median_pay"])

    return [
        EquationRule(
            name="global_median",
            where_sql="1=1",
            predict_sql=f"{median_pay:.6f}",
            description="Minimal 1-equation baseline: constant training median",
        ),
    ]


def main() -> None:
    t0 = time.perf_counter()
    rules = build_rules()
    result = evaluate_rules(rules)
    save_equation_plots(result)
    elapsed = time.perf_counter() - t0
    print_eval_summary(result, elapsed_seconds=elapsed, show_rules=True)


if __name__ == "__main__":
    main()
