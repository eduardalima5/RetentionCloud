
from pathlib import Path

import duckdb
import pandas as pd

from lightgbm import LGBMClassifier

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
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

# Somente treinamento e validacao
train = duckdb.read_parquet(
    str(SPLIT_DIR / "train.parquet")
).df()

val = duckdb.read_parquet(
    str(SPLIT_DIR / "validation.parquet")
).df()

# Mesmas 17 features do experimento anterior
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

full_features = [
    col for col in train.columns
    if col not in EXCLUDED
]

# Variaveis com risco de conter comportamento
# observado durante ou depois do cancelamento
BEHAVIOR_FEATURES = {
    "months_inactive_12_mon",
    "contacts_count_12_mon",
    "total_amt_chng_q4_q1",
    "total_trans_amt",
    "total_trans_ct",
    "total_ct_chng_q4_q1",
}

without_behavior = [
    col for col in full_features
    if col not in BEHAVIOR_FEATURES
]

# Perfil cadastral + limite de credito
conservative_features = [
    "dependent_count",
    "months_on_book",
    "credit_limit",
    "education_level",
    "marital_status",
    "income_category",
    "card_category",
]

experiments = {
    "Completo": full_features,
    "Sem atividade recente": without_behavior,
    "Perfil conservador": conservative_features,
}

assert len(full_features) == 17
assert len(without_behavior) == 11
assert len(conservative_features) == 7

y_train = train["churn"]
y_val = val["churn"]


def build_model(feature_columns):

    X = train[feature_columns]

    numeric_cols = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_cols = [
        col for col in feature_columns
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

    return Pipeline([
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


results = []

print("=== ABLATION STUDY ===")

for name, feature_columns in experiments.items():

    print(f"\nTreinando: {name}")
    print("Quantidade de features:", len(feature_columns))

    X_train = train[feature_columns]
    X_val = val[feature_columns]

    model = build_model(feature_columns)

    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_val)[:, 1]

    results.append({
        "experiment": name,
        "features": len(feature_columns),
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


results_df = pd.DataFrame(results)

print("\n=== RESULTADOS DA ABLATION STUDY ===")

print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

output_path = (
    REPORT_DIR / "leakage_ablation_results.csv"
)

results_df.to_csv(
    output_path,
    index=False
)

print("\nArquivo gerado:")
print(output_path)

print("\nConjunto de teste permanece intocado.")
