#!/usr/bin/env python3
"""Build a SQLite database from the Well Attributes Analogy Master CSV.

Creates:
  - `wells`: Cleaned, typed, indexed 1:1 table of all CSV rows.
  - `well_numeric_features`: Parsed numeric bounds/midpoints and ordinal
    encodings derived from interval/categorical attributes (e.g. fault block
    width, well spacing, formation dip) for quantitative modeling.
  - `column_metadata`: Schema dictionary describing each column, its source
    CSV header, SQL type, non-null count, and distinct count.
  - `v_wells_modeling`: Ready-to-query view joining `wells` and
    `well_numeric_features` for all rows with a non-null `total_pay_m`.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import sqlite3
import tempfile
from collections import Counter
from pathlib import Path

DEFAULT_CSV = Path(__file__).resolve().parent / "Well Attributes Analogy Database_Master(Sheet1).csv"
DEFAULT_DB = Path(__file__).resolve().parent / "well_attributes.db"

# Mapping of (CSV header, SQL column name, SQL type, description)
COLUMN_SPECS: list[tuple[str, str, str, str]] = [
    ("Well Name", "well_name", "TEXT", "Unique well identifier"),
    ("Contact", "contact", "TEXT", "Concession / contract block code (e.g., C1, C2, C3, G1/61)"),
    ("Total Pay m", "total_pay_m", "REAL", "Target variable: total net pay thickness in meters"),
    ("Platform", "platform", "TEXT", "Offshore platform name/code"),
    ("Well Number", "well_number", "TEXT", "Well slot or sequence number on the platform"),
    ("Well Type", "well_type", "TEXT", "Well category: Primary, Infill, or Exp/Delineation"),
    ("Phase", "phase", "INTEGER", "Development/infill drilling phase (0 = initial/primary, 1-7 = infill phases)"),
    ("Infill Type", "infill_type", "TEXT", "Infill classification (New Fault Block, In-Between, Step-Out, Tighter Spacing, Twin)"),
    ("Well Optimization", "well_optimization", "TEXT", "Whether the well trajectory/target was Optimized or Non-optimized"),
    ("Well Design", "well_design", "TEXT", "Wellbore architecture (e.g., 3S Well, 3S Well Cat1, Horizontal Well, Vertical)"),
    ("Geological Fairway", "geological_fairway", "TEXT", "Field or geological fairway name"),
    ("Structural Trend", "structural_trend", "TEXT", "Structural domain (e.g., West Terrace, East Terrace, Graben, Horst)"),
    ("Key Horizon", "key_horizon", "TEXT", "Primary target stratigraphic horizon (e.g., Near D, Near F, Near B60)"),
    ("Trap Type", "trap_type", "TEXT", "Structural/stratigraphic trap style (e.g., Closing Ramp, 3-Way Closure, Proximal)"),
    ("Fault Name", "fault_name", "TEXT", "Bounding or associated fault identifier"),
    ("Fault Dipping", "fault_dipping", "TEXT", "Fault dip direction (East or West)"),
    ("Position", "position", "TEXT", "Fault-block position (Up-Thrown, Down-Thrown, Multiple Fault Blocks)"),
    ("Fault block width", "fault_block_width", "TEXT", "Categorical/interval fault block width in meters"),
    ("Formation Dip", "formation_dip", "TEXT", "Formation dip class (Flat, Gentle, Steep)"),
    ("well spacing", "well_spacing", "TEXT", "Categorical/interval well spacing in meters"),
    ("OB OB1", "ob_ob1", "TEXT", "In-block vs out-of-block classification (IB, OB, OB1)"),
]

# Known typo / casing normalizations applied when cleaning is enabled
VALUE_NORMALIZATIONS: dict[str, dict[str, str]] = {
    "infill_type": {
        "New fault block": "New Fault Block",
    },
    "well_optimization": {
        "optimized": "Optimized",
    },
    "structural_trend": {
        "East Terece": "East Terrace",
    },
    "fault_dipping": {
        "west": "West",
    },
    "fault_block_width": {
        "wide (>1000)": "Wide (>1000)",
    },
    "well_spacing": {
        "<300": "< 300",
        "400-500": "400 - 500",
    },
}

_RANGE_RE = re.compile(r"(\d[\d,]*)\s*-\s*(\d[\d,]*)")
_LT_RE = re.compile(r"<\s*(\d[\d,]*)")
_GT_RE = re.compile(r">\s*(\d[\d,]*)")


def _to_float(num_str: str) -> float:
    return float(num_str.replace(",", ""))


def parse_interval(value: str | None) -> tuple[float | None, float | None, float | None]:
    """Parse an interval string into (min_m, max_m, mid_m).

    For open-ended intervals:
      - `< X` -> (0.0, X, X / 2.0)
      - `> X` -> (X, None, X * 1.25)  # conservative open-ended midpoint estimate
    For closed intervals `A - B`:
      - (A, B, (A + B) / 2.0)
    """
    if not value:
        return (None, None, None)

    m = _RANGE_RE.search(value)
    if m:
        lo, hi = _to_float(m.group(1)), _to_float(m.group(2))
        return (lo, hi, (lo + hi) / 2.0)

    m = _LT_RE.search(value)
    if m:
        hi = _to_float(m.group(1))
        return (0.0, hi, hi / 2.0)

    m = _GT_RE.search(value)
    if m:
        lo = _to_float(m.group(1))
        return (lo, None, lo * 1.25)

    return (None, None, None)


def parse_formation_dip_ord(value: str | None) -> int | None:
    if value == "Flat":
        return 0
    if value == "Gentle":
        return 1
    if value == "Steep":
        return 2
    return None


def parse_is_optimized(value: str | None) -> int | None:
    if value == "Optimized":
        return 1
    if value == "Non-optimized":
        return 0
    return None


def clean_cell(
    col_name: str,
    raw_value: str | None,
    clean: bool,
    norm_counts: Counter[str],
) -> str | int | float | None:
    if raw_value is None:
        return None
    val = raw_value.strip()
    if val == "":
        return None

    if col_name == "total_pay_m":
        return float(val)
    if col_name == "phase":
        return int(val)

    if clean and col_name in VALUE_NORMALIZATIONS:
        mapped = VALUE_NORMALIZATIONS[col_name].get(val)
        if mapped is not None:
            norm_counts[f"{col_name}: {val!r} -> {mapped!r}"] += 1
            return mapped

    return val


def create_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        PRAGMA journal_mode = WAL;
        PRAGMA foreign_keys = ON;

        CREATE TABLE wells (
            id                  INTEGER PRIMARY KEY AUTOINCREMENT,
            well_name           TEXT NOT NULL UNIQUE,
            contact             TEXT,
            total_pay_m         REAL,
            platform            TEXT,
            well_number         TEXT,
            well_type           TEXT,
            phase               INTEGER,
            infill_type         TEXT,
            well_optimization   TEXT,
            well_design         TEXT,
            geological_fairway  TEXT,
            structural_trend    TEXT,
            key_horizon         TEXT,
            trap_type           TEXT,
            fault_name          TEXT,
            fault_dipping       TEXT,
            position            TEXT,
            fault_block_width   TEXT,
            formation_dip       TEXT,
            well_spacing        TEXT,
            ob_ob1              TEXT
        );

        CREATE TABLE well_numeric_features (
            well_id                  INTEGER PRIMARY KEY REFERENCES wells(id) ON DELETE CASCADE,
            fault_block_width_min_m  REAL,
            fault_block_width_max_m  REAL,
            fault_block_width_mid_m  REAL,
            well_spacing_min_m       REAL,
            well_spacing_max_m       REAL,
            well_spacing_mid_m       REAL,
            formation_dip_ord        INTEGER,
            is_optimized             INTEGER,
            position_clean           TEXT,
            formation_dip_clean      TEXT
        );

        CREATE TABLE column_metadata (
            column_name     TEXT PRIMARY KEY,
            csv_header      TEXT NOT NULL,
            sql_type        TEXT NOT NULL,
            description     TEXT NOT NULL,
            non_null_count  INTEGER NOT NULL,
            null_count      INTEGER NOT NULL,
            distinct_count  INTEGER NOT NULL
        );

        CREATE INDEX idx_wells_total_pay       ON wells(total_pay_m);
        CREATE INDEX idx_wells_fairway         ON wells(geological_fairway);
        CREATE INDEX idx_wells_structural      ON wells(structural_trend);
        CREATE INDEX idx_wells_horizon         ON wells(key_horizon);
        CREATE INDEX idx_wells_trap_type       ON wells(trap_type);
        CREATE INDEX idx_wells_well_type       ON wells(well_type);
        CREATE INDEX idx_wells_phase           ON wells(phase);
        CREATE INDEX idx_wells_infill_type     ON wells(infill_type);
        CREATE INDEX idx_wells_platform        ON wells(platform);
        CREATE INDEX idx_wells_contact         ON wells(contact);
        CREATE INDEX idx_wells_ob_ob1          ON wells(ob_ob1);
        CREATE INDEX idx_wells_position        ON wells(position);
        CREATE INDEX idx_wells_fb_width        ON wells(fault_block_width);
        CREATE INDEX idx_wells_spacing         ON wells(well_spacing);

        CREATE VIEW v_wells_modeling AS
        SELECT
            w.id,
            w.well_name,
            w.total_pay_m,
            w.contact,
            w.platform,
            w.well_number,
            w.well_type,
            w.phase,
            w.infill_type,
            w.well_optimization,
            w.well_design,
            w.geological_fairway,
            w.structural_trend,
            w.key_horizon,
            w.trap_type,
            w.fault_name,
            w.fault_dipping,
            f.position_clean AS position,
            w.fault_block_width,
            f.formation_dip_clean AS formation_dip,
            w.well_spacing,
            w.ob_ob1,
            f.fault_block_width_min_m,
            f.fault_block_width_max_m,
            f.fault_block_width_mid_m,
            f.well_spacing_min_m,
            f.well_spacing_max_m,
            f.well_spacing_mid_m,
            f.formation_dip_ord,
            f.is_optimized
        FROM wells w
        JOIN well_numeric_features f ON f.well_id = w.id
        WHERE w.total_pay_m IS NOT NULL;
        """
    )


def build_database(csv_path: Path, db_path: Path, clean: bool = True) -> None:
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    db_path.parent.mkdir(parents=True, exist_ok=True)

    # Build atomically into a temp file in the target directory, then replace.
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_well_db_", suffix=".db", dir=db_path.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)

    norm_counts: Counter[str] = Counter()
    col_names = [spec[1] for spec in COLUMN_SPECS]
    csv_headers = [spec[0] for spec in COLUMN_SPECS]

    try:
        conn = sqlite3.connect(tmp_path)
        try:
            create_schema(conn)

            placeholders = ", ".join("?" for _ in col_names)
            insert_well_sql = f"INSERT INTO wells ({', '.join(col_names)}) VALUES ({placeholders})"
            insert_feat_sql = """
                INSERT INTO well_numeric_features (
                    well_id,
                    fault_block_width_min_m,
                    fault_block_width_max_m,
                    fault_block_width_mid_m,
                    well_spacing_min_m,
                    well_spacing_max_m,
                    well_spacing_mid_m,
                    formation_dip_ord,
                    is_optimized,
                    position_clean,
                    formation_dip_clean
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """

            with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
                reader = csv.DictReader(f)
                missing_headers = [h for h in csv_headers if h not in (reader.fieldnames or [])]
                if missing_headers:
                    raise ValueError(f"CSV is missing expected columns: {missing_headers}")

                cur = conn.cursor()
                for row in reader:
                    cleaned = {
                        sql_col: clean_cell(sql_col, row[csv_col], clean, norm_counts)
                        for csv_col, sql_col, _, _ in COLUMN_SPECS
                    }
                    cur.execute(insert_well_sql, [cleaned[c] for c in col_names])
                    well_id = cur.lastrowid

                    fb_min, fb_max, fb_mid = parse_interval(cleaned["fault_block_width"])
                    sp_min, sp_max, sp_mid = parse_interval(cleaned["well_spacing"])

                    pos_raw = cleaned["position"]
                    pos_clean = None if pos_raw in (None, "0") else pos_raw

                    dip_raw = cleaned["formation_dip"]
                    dip_clean = dip_raw if dip_raw in ("Flat", "Gentle", "Steep") else None

                    cur.execute(
                        insert_feat_sql,
                        (
                            well_id,
                            fb_min,
                            fb_max,
                            fb_mid,
                            sp_min,
                            sp_max,
                            sp_mid,
                            parse_formation_dip_ord(dip_clean),
                            parse_is_optimized(cleaned["well_optimization"]),
                            pos_clean,
                            dip_clean,
                        ),
                    )

            # Populate column_metadata with live stats
            total_rows = conn.execute("SELECT COUNT(*) FROM wells").fetchone()[0]
            for csv_col, sql_col, sql_type, desc in COLUMN_SPECS:
                non_null, distinct = conn.execute(
                    f"SELECT COUNT({sql_col}), COUNT(DISTINCT {sql_col}) FROM wells"
                ).fetchone()
                conn.execute(
                    """
                    INSERT INTO column_metadata (
                        column_name, csv_header, sql_type, description,
                        non_null_count, null_count, distinct_count
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (sql_col, csv_col, sql_type, desc, non_null, total_rows - non_null, distinct),
                )

            conn.execute("ANALYZE")
            conn.commit()

            # Switch back to DELETE journal mode before moving the single .db file
            conn.execute("PRAGMA journal_mode = DELETE")
        finally:
            conn.close()

        os.replace(tmp_path, db_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    print_summary(db_path, norm_counts)


def print_summary(db_path: Path, norm_counts: Counter[str]) -> None:
    conn = sqlite3.connect(db_path)
    try:
        total_rows = conn.execute("SELECT COUNT(*) FROM wells").fetchone()[0]
        modeling_rows = conn.execute("SELECT COUNT(*) FROM v_wells_modeling").fetchone()[0]
        min_pay, avg_pay, max_pay = conn.execute(
            "SELECT MIN(total_pay_m), AVG(total_pay_m), MAX(total_pay_m) FROM v_wells_modeling"
        ).fetchone()
        median_pay = conn.execute(
            """
            SELECT total_pay_m
            FROM v_wells_modeling
            ORDER BY total_pay_m
            LIMIT 1 OFFSET (SELECT COUNT(*) / 2 FROM v_wells_modeling)
            """
        ).fetchone()[0]
        objects = conn.execute(
            "SELECT type, name FROM sqlite_master WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%' ORDER BY type, name"
        ).fetchall()
    finally:
        conn.close()

    print(f"Database created: {db_path}")
    print(f"  Total rows in `wells`:          {total_rows:,}")
    print(f"  Rows in `v_wells_modeling`:     {modeling_rows:,} (non-null total_pay_m)")
    print(
        f"  total_pay_m stats (m):          min={min_pay:.4f}, median={median_pay:.4f}, "
        f"mean={avg_pay:.4f}, max={max_pay:.4f}"
    )
    print("  Schema objects:")
    for obj_type, name in objects:
        print(f"    - {obj_type:5s} {name}")
    if norm_counts:
        print("  Normalizations applied:")
        for desc, cnt in norm_counts.most_common():
            print(f"    - {desc} ({cnt} rows)")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the Well Attributes Analogy SQLite database from CSV."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=DEFAULT_CSV,
        help=f"Path to source CSV file (default: {DEFAULT_CSV.name})",
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=DEFAULT_DB,
        help=f"Output SQLite database path (default: {DEFAULT_DB.name})",
    )
    parser.add_argument(
        "--no-clean",
        action="store_true",
        help="Skip categorical typo/casing normalizations (still trims whitespace and parses numbers).",
    )
    args = parser.parse_args()
    build_database(args.csv, args.db, clean=not args.no_clean)


if __name__ == "__main__":
    main()
