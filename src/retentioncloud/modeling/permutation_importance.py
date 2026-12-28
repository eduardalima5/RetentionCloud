
from pathlib import Path

import duckdb
import pandas as pd

from lightgbm import LGBMClassifier

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
)


BASE_DIR = Path(__file__).resolve().parents[3]

TRAIN_PATH = (
    BASE_DIR / "data" / "processed"
    / "splits" / "train.parquet"
)

OUTPUT_PATH = (
    BASE_DIR / "reports"
    / "permutation_importance.csv"
)

# Utilizaremos somente o conjunto de treinamento.
df = duckdb.read_parquet(str(TRAIN_PATH)).df()

EXCLUDED = {
    "customer_id",
    "churn",
    "gender",
    "customer_age",
    "avg_transaction_ticket",
    "monthly_transaction_frequency",
    "contacts_per_100_transactions",
    "inactive_months_share",
}

features = [
    col for col in df.columns
    if col not in EXCLUDED
]

assert len(features) == 17

X = df[features]
y = df["churn"]

# Criar um fold de avaliacao dentro do treino.
# Nao usaremos validation.parquet nem test.parquet.
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42,
)

train_idx, holdout_idx = next(cv.split(X, y))

X_fit = X.iloc[train_idx]
y_fit = y.iloc[train_idx]

X_holdout = X.iloc[holdout_idx]
y_holdout = y.iloc[holdout_idx]


# Preprocessamento
numeric_cols = X.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_cols = [
    col for col in features
    if col not in numeric_cols
]

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(
        strategy="most_frequent"
    )),
    ("encoder", OneHotEncoder(
        handle_unknown="ignore"
    )),
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_cols),
    ("categorical", categorical_pipeline, categorical_cols),
])

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LGBMClassifier(
        objective="binary",
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=15,
        min_child_samples=40,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=1,
        verbosity=-1,
    )),
])

print("=== TREINAMENTO ===")

model.fit(X_fit, y_fit)

# Desempenho antes de embaralhar as variaveis
probabilities = model.predict_proba(
    X_holdout
)[:, 1]

baseline_ap = average_precision_score(
    y_holdout,
    probabilities
)

print(f"Average Precision do fold: {baseline_ap:.4f}")


print("\n=== CALCULANDO IMPORTANCIAS ===")

importance = permutation_importance(
    model,
    X_holdout,
    y_holdout,
    scoring="average_precision",
    n_repeats=5,
    random_state=42,
    n_jobs=1,
)

results = pd.DataFrame({
    "feature": features,
    "importance_mean": importance.importances_mean,
    "importance_std": importance.importances_std,
})

results = results.sort_values(
    "importance_mean",
    ascending=False
)

print("\n=== PERMUTATION IMPORTANCE ===")

print(
    results.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

results.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\nArquivo gerado:")
print(OUTPUT_PATH)

print("\nValidacao e teste nao utilizados.")
