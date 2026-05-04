import polars as pl
from deltalake import DeltaTable, write_deltalake
from pathlib import Path
import logging

from src.config import (
    DELTA_SILVER,
    DELTA_GOLD_AGGREGATES,
    DELTA_GOLD_FEATURES,
    ML_FEATURES,
)

logger = logging.getLogger(__name__)


def create_aggregates_v1(silver_path: Path, target_path: Path) -> int:
    logger.info("Создание витрины Агрегатов...")
    lf = pl.scan_delta(str(silver_path))

    df_agg = (
        lf.group_by(["Origin", "IATA_Code_Marketing_Airline"])
        .agg(
            [
                pl.col("ArrDelay").mean().alias("avg_arr_delay"),
                pl.col("ArrDelay").std().alias("std_arr_delay"),
                pl.col("ArrDelay").count().alias("total_flights"),
                (pl.col("ArrDelay") > 15).sum().alias("delayed_over_15m"),
            ]
        )
        .sort("total_flights", descending=True)
        .collect()
    )

    write_deltalake(str(target_path), df_agg.to_arrow(), mode="overwrite")
    logger.info(f"Сохранено агрегатов: {df_agg.height} строк.")
    return df_agg.height


def create_ml_features(silver_path: Path, target_path: Path) -> int:
    lf = pl.scan_delta(str(silver_path))

    df_ml = (
        lf.select(ML_FEATURES)
        .with_columns(
            [
                pl.col(c).cast(pl.Categorical).to_physical().alias(f"{c}_encoded")
                for c in ["Origin", "Dest", "IATA_Code_Marketing_Airline"]
            ]
        )
        .drop(["Origin", "Dest", "IATA_Code_Marketing_Airline"])
        .collect()
    )

    write_deltalake(str(target_path), df_ml.to_arrow(), mode="overwrite")
    logger.info(f"Сохранено фич для ML: {df_ml.height} строк.")
    return df_ml.height


def optimize_and_vacuum(table_path: Path, z_order_columns: list = None):
    logger.info(f"Оптимизация таблицы {table_path.name}")
    try:
        dt = DeltaTable(str(table_path))

        if z_order_columns:
            schema_cols = [f.name for f in dt.schema().fields]
            valid_z_cols = [c for c in z_order_columns if c in schema_cols]

            if valid_z_cols:
                logger.info(f"Выполняем Z-ORDER по колонкам: {valid_z_cols}")
                dt.optimize.compact()
                dt.optimize.z_order(valid_z_cols)
            else:
                logger.warning(
                    f"Z-ORDER колонки {z_order_columns} не найдены в схеме. Пропускаем."
                )
                dt.optimize.compact()
        else:
            dt.optimize.compact()

        logger.info("Запуск VACUUM (очистка старых версий)")
        deleted_files = dt.vacuum(retention_hours=24, enforce_retention_duration=False)
        logger.info(f"Удалено старых файлов: {len(deleted_files)}")

    except Exception as e:
        logger.error(f"Ошибка при оптимизации: {e}")


def main():
    create_aggregates_v1(DELTA_SILVER, DELTA_GOLD_AGGREGATES)
    create_ml_features(DELTA_SILVER, DELTA_GOLD_FEATURES)
    optimize_and_vacuum(DELTA_GOLD_AGGREGATES, z_order_columns=["Origin"])
    optimize_and_vacuum(
        DELTA_GOLD_FEATURES, z_order_columns=["Origin_encoded", "Dest_encoded"]
    )

    print("Gold Layer processing completed")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    main()
