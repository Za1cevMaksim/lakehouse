# Запуск всего пайплайна одной командой

## 1. Запустить все сервисы
docker-compose up --build


# Вывод .explain()

QUERY PLAN (.explain())
SORT BY [descending: [true]] [col("flight_count")]
  FILTER [(col("flight_count")) >= (100)]
  FROM
    AGGREGATE[maintain_order: false]
      [col("ArrDelay").mean().alias("avg_delay"), col("ArrDelay").count().alias("flight_count")] BY [col("Origin"), col("IATA_Code_Marketing_Airline")]
      FROM
      SELECT [col("Origin"), col("IATA_Code_Marketing_Airline"), col("ArrDelay")]
        FILTER col("ArrDelay").is_not_null()
        FROM
          PythonDataset SCAN [PL_PY_DSET]
          PROJECT */17 COLUMNS


# Сравнение моделей и важность признаков (Feature Importance)

### Регрессия: Прогноз задержки (минуты)
| Модель | RMSE ↓ | MAE ↓ | R² ↑ |
|--------|--------|-------|------|
| Linear Regression | 66.43 | 31.75 | 0.006 |
| **RandomForestRegressor** | **63.49** | **29.09** | **0.092** |

**Лучшая модель**: `RandomForestRegressor`  

### Классификация: Задержка > 15 минут
| Модель | Accuracy ↑ | F1-Score ↑ | ROC-AUC ↑ |
|--------|-----------|------------|-----------|
| Logistic Regression | 0.775 | 0.165 | 0.715 |
| **RandomForestClassifier** | **0.779** | **0.172** | **0.727** |

**Лучшая модель**: `RandomForestClassifier`  

### Важность признаков (Feature Importance)
На основе анализа `RandomForestRegressor`:

| Ранг | Признак | Вклад (%) | 
|------|---------|-----------|
| 1 | `DayofMonth` | 30.2% |
| 2 | `Origin_encoded` | 17.9% | 
| 3 | `DayOfWeek` | 13.2% |
| 4 | `hour` | 11.1% |
| 5 | `Distance` | 11.0% | 

 **Вывод**: Топ-5 признаков объясняют ~83% важности модели. 