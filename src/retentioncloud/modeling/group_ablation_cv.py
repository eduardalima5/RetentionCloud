
from pathlib import Path

import duckdb
import pandas as pd

from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
)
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
    / "group_ablation_cv.csv"
)

train = duckdb.read_parquet(
    str(TRAIN_PATH)
).df()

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

TRANSACTION_FEATURES = {
    "total_trans_amt",
    "total_trans_ct",
    "total_amt_chng_q4_q1",
    "total_ct_chng_q4_q1",
}

RELATIONSHIP_FEATURES = {
    "months_inactive_12_mon",
    "contacts_count_12_mon",
}

experiments = {
    "Completo": full_features,

    "Sem transacoes": [
        c for c in full_features
        if c not in TRANSACTION_FEATURES
    ],

    "Sem inatividade e contatos": [
        c for c in full_features
        if c not in RELATIONSHIP_FEATURES
    ],

    "Sem ambos os grupos": [
        c for c in full_features
        if c not in (
            TRANSACTION_FEATURES
            | RELATIONSHIP_FEATURES
        )
    ],
}

assert len(full_features) == 17


def build_model(features):

    X = train[features]

    numeric_cols = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_cols = [
        c for c in features
        if c not in numeric_cols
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

    preprocessing = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_cols),
        ("categorical", categorical_pipeline, categorical_cols),
    ])

    return Pipeline([
        ("preprocessor", preprocessing),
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


cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42,
)

results = []

print("=== ABLATION POR GRUPOS: 5-FOLD CV ===")

for name, features in experiments.items():

    print(f"\nAvaliando: {name}")
    print("Features:", len(features))

    model = build_model(features)

    scores = cross_validate(
        model,
        train[features],
        train["churn"],
        cv=cv,
        scoring={
            "ap": "average_precision",
            "roc_auc": "roc_auc",
            "brier": "neg_brier_score",
        },
        n_jobs=1,
        error_score="raise",
    )

    results.append({
        "experiment": name,
        "features": len(features),
        "ap_mean": scores["test_ap"].mean(),
        "ap_std": scores["test_ap"].std(),
        "roc_auc_mean": scores["test_roc_auc"].mean(),
        "brier_mean": -scores["test_brier"].mean(),
    })

result_df = pd.DataFrame(results)

print("\n=== RESULTADOS CV ===")

print(
    result_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

result_df.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\nArquivo gerado:")
print(OUTPUT_PATH)
print("\nValidacao e teste nao utilizados.")
