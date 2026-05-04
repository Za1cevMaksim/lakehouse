import polars as pl
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    accuracy_score,
    f1_score,
    roc_auc_score,
)
from deltalake import DeltaTable
from pathlib import Path
import logging
from joblib import dump
import os
import joblib
import os
from src.config import (
    DELTA_GOLD_FEATURES,
    MLFLOW_TRACKING_URI,
    MLFLOW_EXPERIMENT_NAME,
    DELAY_THRESHOLD,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def get_gold_version() -> int:
    try:
        return DeltaTable(str(DELTA_GOLD_FEATURES)).version()
    except Exception as e:
        logger.warning(f"Не удалось прочитать версию Gold таблицы: {e}")
        return -1


def prepare_data(df: pl.DataFrame):
    numeric_cols = df.select(pl.selectors.numeric()).columns
    target_col = "ArrDelay"

    feature_cols = [c for c in numeric_cols if c != target_col]

    X = df.select(feature_cols).to_pandas()
    y_reg = df.select(target_col).to_series().to_pandas()
    y_cls = (y_reg > DELAY_THRESHOLD).astype(int)

    return train_test_split(X, y_reg, y_cls, test_size=0.2, random_state=42)


def run_ml_pipeline():
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    gold_version = get_gold_version()
    logger.info(f"Загрузка данных из Gold layer (версия {gold_version})")
    df = pl.scan_delta(str(DELTA_GOLD_FEATURES)).collect()

    X_train, X_test, y_reg_train, y_reg_test, y_cls_train, y_cls_test = prepare_data(df)

    models_reg = {
        "LinearRegression": LinearRegression(),
        "RandomForestRegressor": RandomForestRegressor(
            n_estimators=100, max_depth=10, random_state=42
        ),
    }

    for name, model in models_reg.items():
        with mlflow.start_run(run_name=f"Regression_{name}"):
            model.fit(X_train, y_reg_train)
            preds = model.predict(X_test)

            mse = mean_squared_error(y_reg_test, preds)
            rmse = np.sqrt(mse)
            mae = mean_absolute_error(y_reg_test, preds)
            r2 = r2_score(y_reg_test, preds)

            mlflow.log_params({"model": name, "gold_table_version": gold_version})
            mlflow.log_metrics({"rmse": rmse, "mae": mae, "r2": r2, "mse": mse})
            model_path = "model.joblib"
            dump(model, model_path)

            mlflow.log_artifact(model_path, artifact_path="models")
            os.remove(model_path)
            logger.info(
                f"[Reg] {name} | RMSE: {rmse:.2f}, MAE: {mae:.2f}, R²: {r2:.3f}"
            )

            if hasattr(model, "feature_importances_"):
                imp = pd.Series(
                    model.feature_importances_, index=X_train.columns
                ).sort_values(ascending=False)
                imp_df = pd.DataFrame({"feature": imp.index, "importance": imp.values})
                imp_df.to_csv("feature_importance.csv", index=False)
                mlflow.log_artifact("feature_importance.csv")
                logger.info(f"Top Features ({name}):\n{imp.head()}")

    models_cls = {
        "LogisticRegression": LogisticRegression(max_iter=1000, n_jobs=-1),
        "RandomForestClassifier": RandomForestClassifier(
            n_estimators=100, max_depth=10, random_state=42, n_jobs=-1
        ),
    }

    for name, model in models_cls.items():
        with mlflow.start_run(run_name=f"Classification_{name}"):
            model.fit(X_train, y_cls_train)
            preds = model.predict(X_test)
            probs = model.predict_proba(X_test)[:, 1]

            acc = accuracy_score(y_cls_test, preds)
            f1 = f1_score(y_cls_test, preds)
            auc = roc_auc_score(y_cls_test, probs)

            mlflow.log_params(
                {
                    "model": name,
                    "gold_table_version": gold_version,
                    "threshold": DELAY_THRESHOLD,
                }
            )
            mlflow.log_metrics({"accuracy": acc, "f1_score": f1, "roc_auc": auc})
            model_filename = f"{name.replace(' ', '_')}.joblib"
            joblib.dump(model, model_filename)

            mlflow.log_artifact(model_filename, artifact_path="models")

            if os.path.exists(model_filename):
                os.remove(model_filename)
    logger.info(f"[Cls] {name} | Acc: {acc:.3f}, F1: {f1:.3f}, AUC: {auc:.3f}")


if __name__ == "__main__":
    run_ml_pipeline()
