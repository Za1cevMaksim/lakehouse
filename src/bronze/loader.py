import polars as pl
from deltalake import DeltaTable, write_deltalake
import pyarrow as pa
from pathlib import Path
import logging

from src.config import (
    DATA_RAW,
    DELTA_BRONZE,
    BATCH_DAY_COLUMN,
    DELTA_SCHEMA_MODE,
    DELTA_MODE,
)

logger = logging.getLogger(__name__)


def fix_schema_for_delta(df: pl.DataFrame) -> pl.DataFrame:
    cols_to_fix = [
        col for col, dtype in df.schema.items() if dtype in (pl.Null, pl.Object)
    ]
    if cols_to_fix:
        logger.info(f"Fixing types for columns: {cols_to_fix}")
        df = df.with_columns(
            [pl.col(c).cast(pl.String).fill_null("") for c in cols_to_fix]
        )
    return df


def load_bronze_batch(
    source_path: Path, target_path: Path, day: int, mode: str = "append"
) -> int:
    df = pl.read_csv(
        source_path,
        try_parse_dates=True,
        infer_schema_length=10000,
    ).filter(pl.col(BATCH_DAY_COLUMN) == day)

    if df.height == 0:
        logger.warning(f"No data found for day {day}")
        return 0

    df = fix_schema_for_delta(df)

    arrow_table = df.to_arrow()

    if not target_path.exists():
        mode = "overwrite"

    write_deltalake(
        table_or_uri=str(target_path),
        data=arrow_table,
        mode=mode,
        schema_mode=DELTA_SCHEMA_MODE if mode == "append" else "overwrite",
    )

    logger.info(f"Loaded {df.height:,} rows for day {day} to {target_path}")
    return df.height


def load_bronze_full(
    source_path: Path, target_path: Path, days: list[int] | None = None
) -> dict[int, int]:
    existing_days = set()
    if target_path.exists():
        try:
            existing_df = (
                pl.scan_delta(str(target_path))
                .select(pl.col(BATCH_DAY_COLUMN).unique())
                .collect()
            )
            existing_days = set(existing_df[BATCH_DAY_COLUMN].to_list())
            logger.info(f"Existing days in Bronze: {sorted(existing_days)}")
        except Exception as e:
            logger.warning(f"Could not read existing Delta table: {e}")

    if days is None:
        days = (
            pl.read_csv(source_path, columns=[BATCH_DAY_COLUMN], n_rows=100000)[
                BATCH_DAY_COLUMN
            ]
            .unique()
            .to_list()
        )

    results = {}
    for day in sorted(days):
        if day in existing_days:
            logger.info(f"Day {day} already exists, skipping")
            continue

        rows = load_bronze_batch(source_path, target_path, day, mode=DELTA_MODE)
        if rows > 0:
            results[day] = rows

    return results


def scan_bronze(table_path: Path) -> pl.LazyFrame:
    return pl.scan_delta(str(table_path))


def get_bronze_versions(table_path: Path) -> list[int]:
    dt = DeltaTable(str(table_path))
    return list(range(dt.version() + 1))


def read_bronze_version(table_path: Path, version: int) -> pl.DataFrame:
    dt = DeltaTable(str(table_path))
    return pl.read_delta(str(table_path), version=version)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    results = load_bronze_full(DATA_RAW, DELTA_BRONZE, days=[1, 2, 3, 4, 5])
    print(f"Loaded: {results}")

    df = scan_bronze(DELTA_BRONZE).head(5).collect()
    print(df)
