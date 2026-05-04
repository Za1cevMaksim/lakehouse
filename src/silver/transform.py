import polars as pl
from deltalake import DeltaTable, write_deltalake
from pathlib import Path
import logging

from src.config import DELTA_BRONZE, DELTA_SILVER, SILVER_PARTITION_BY

logger = logging.getLogger(__name__)


def is_valid_delta_table(path: Path) -> bool:
    if not path.exists():
        return False
    try:
        DeltaTable(str(path))
        return True
    except Exception:
        return False


def create_derived_features(df: pl.LazyFrame) -> pl.LazyFrame:
    return df.with_columns(
        [
            (pl.col("CRSDepTime") // 100).alias("hour"),
            pl.when(pl.col("Month").is_in([12, 1, 2]))
            .then(pl.lit("Winter"))
            .when(pl.col("Month").is_in([3, 4, 5]))
            .then(pl.lit("Spring"))
            .when(pl.col("Month").is_in([6, 7, 8]))
            .then(pl.lit("Summer"))
            .otherwise(pl.lit("Autumn"))
            .alias("season"),
            (pl.col("Origin") + pl.lit("-") + pl.col("Dest")).alias("route"),
            pl.col("FlightDate").dt.weekday().alias("day_of_week"),
        ]
    )


def clean_and_transform(lf: pl.LazyFrame) -> pl.LazyFrame:
    return (
        lf.filter((pl.col("Cancelled") == 0) & (pl.col("Diverted") == 0))
        .filter(pl.col("ArrDelay").is_not_null())
        .filter(pl.col("ArrDelay").abs() < 1440)
        .pipe(create_derived_features)
        .select(
            [
                "Year",
                "Month",
                "DayofMonth",
                "DayOfWeek",
                "FlightDate",
                "Origin",
                "Dest",
                "IATA_Code_Marketing_Airline",
                "CRSDepTime",
                "CRSArrTime",
                "Distance",
                "DepDelay",
                "ArrDelay",
                "hour",
                "season",
                "route",
                "day_of_week",
            ]
        )
        .with_columns(
            [
                pl.col(
                    "Year", "Month", "DayofMonth", "DayOfWeek", "hour", "day_of_week"
                ).cast(pl.Int64),
                pl.col("FlightDate").cast(pl.Date),
                pl.col(
                    "Origin", "Dest", "IATA_Code_Marketing_Airline", "season", "route"
                ).cast(pl.String),
                pl.col("CRSDepTime", "CRSArrTime").cast(pl.Int64),
                pl.col("Distance", "DepDelay", "ArrDelay").cast(pl.Float64),
            ]
        )
        .sort(["Year", "Month", "DayofMonth", "Origin", "Dest"])
    )


def write_silver_merge(source_path: Path, target_path: Path) -> int:
    lf = pl.scan_delta(str(source_path))
    lf_silver = clean_and_transform(lf)
    df_silver = lf_silver.collect()

    if df_silver.height == 0:
        logger.warning("Нет данных для записи после фильтрации.")
        return 0

    arrow_table = df_silver.to_arrow()

    if not is_valid_delta_table(target_path):
        logger.info(
            f"Таблица {target_path} не найдена или повреждена. Создаём новую..."
        )
        write_deltalake(
            table_or_uri=str(target_path),
            data=arrow_table,
            mode="overwrite",
            partition_by=SILVER_PARTITION_BY,
        )
        logger.info(f"Создана Silver таблица: {df_silver.height:,} строк.")
        return df_silver.height

    dt = DeltaTable(str(target_path))
    merge_predicate = (
        "s.Year = t.Year AND s.Month = t.Month AND s.DayofMonth = t.DayofMonth "
        "AND s.Origin = t.Origin AND s.Dest = t.Dest "
        "AND s.CRSDepTime = t.CRSDepTime AND s.IATA_Code_Marketing_Airline = t.IATA_Code_Marketing_Airline"
    )

    (
        dt.merge(
            source=arrow_table,
            predicate=merge_predicate,
            source_alias="s",
            target_alias="t",
        )
        .when_matched_update_all()
        .when_not_matched_insert_all()
        .execute()
    )
    logger.info(f"Обновлено/Добавлено {df_silver.height:,} строк в Silver")
    return df_silver.height


def scan_silver(table_path: Path) -> pl.LazyFrame:
    return pl.scan_delta(str(table_path))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    rows = write_silver_merge(DELTA_BRONZE, DELTA_SILVER)
    print(f"\n Silver слой обработан: {rows} строк")
    print("\n Пример данных:")
    print(scan_silver(DELTA_SILVER).head(3).collect())
