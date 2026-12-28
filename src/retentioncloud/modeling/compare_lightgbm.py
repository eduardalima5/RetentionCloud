
from pathlib import Path

import duckdb
import pandas as pd

from lightgbm import LGBMClassifier

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    brier_score_loss,
    log_loss,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
)


BASE_DIR = Path(__file__).resolve().parents[3]

SPLIT_DIR = BASE_DIR / "data" / "processed" / "splits"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# 1. Carregar somente treino e validacao
train = duckdb.read_parquet(
    str(SPLIT_DIR / "train.parquet")
).df()

val = duckdb.read_parquet(
    str(SPLIT_DIR / "validation.parquet")
).df()


# 2. Manter as mesmas features do baseline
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
    col for col in train.columns
    if col not in EXCLUDED
]

assert len(features) == 17

X_train = train[features]
y_train = train["churn"]

X_val = val[features]
y_val = val["churn"]


# 3. Identificar tipos de colunas
numeric_cols = X_train.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_cols = [
    col for col in features
    if col not in numeric_cols
]


# 4. Criar preprocessamento
def create_preprocessor():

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

    return ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_cols),
        ("categorical", categorical_pipeline, categorical_cols),
    ])


# 5. Definir modelos
models = {
    "Logistic Regression": Pipeline([
        ("preprocessor", create_preprocessor()),
        ("classifier", LogisticRegression(
            max_iter=2000,
            random_state=42,
        )),
    ]),

    "LightGBM": Pipeline([
        ("preprocessor", create_preprocessor()),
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
    ]),
}


# 6. Treinar e avaliar
results = []
scores = val[["customer_id", "churn"]].copy()

for name, model in models.items():

    print(f"\nTreinando: {name}")

    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_val)[:, 1]

    results.append({
        "model": name,
        "average_precision": average_precision_score(
            y_val, probabilities
        ),
        "roc_auc": roc_auc_score(
            y_val, probabilities
        ),
        "brier": brier_score_loss(
            y_val, probabilities
        ),
        "log_loss": log_loss(
            y_val, probabilities
        ),
    })

    score_name = (
        "probability_logistic"
        if name == "Logistic Regression"
        else "probability_lightgbm"
    )

    scores[score_name] = probabilities


# 7. Comparacao
results_df = pd.DataFrame(results)

print("\n=== COMPARACAO DE MODELOS ===")
print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# 8. Exportar resultados
results_df.to_csv(
    REPORT_DIR / "model_comparison.csv",
    index=False
)

scores.to_csv(
    REPORT_DIR / "validation_model_scores.csv",
    index=False
)

print("\n=== ARQUIVOS GERADOS ===")
print(REPORT_DIR / "model_comparison.csv")
print(REPORT_DIR / "validation_model_scores.csv")

print("\nConjunto de teste nao utilizado.")
