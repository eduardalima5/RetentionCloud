
from pathlib import Path
import json

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[3]

METADATA_PATH = (
    BASE_DIR / "models"
    / "lightgbm_full_v1_metadata.json"
)

OUTPUT_PATH = (
    BASE_DIR / "app" / "assets"
    / "demo_customers_synthetic.csv"
)


def main():
    rng = np.random.default_rng(42)
    n = 100

    # Tres perfis de atividade: baixa, media e alta
    activity = rng.choice(
        [0, 1, 2],
        size=n,
        p=[0.30, 0.45, 0.25],
    )

    transaction_count = np.select(
        [activity == 0, activity == 1],
        [
            rng.integers(10, 35, n),
            rng.integers(35, 75, n),
        ],
        default=rng.integers(75, 135, n),
    )

    transaction_amount = np.select(
        [activity == 0, activity == 1],
        [
            rng.uniform(700, 2200, n),
            rng.uniform(2200, 6500, n),
        ],
        default=rng.uniform(6500, 16000, n),
    )

    credit_limit = np.round(
        rng.uniform(1500, 30000, n), 2
    )

    revolving_balance = np.minimum(
        np.round(rng.uniform(0, 2400, n), 2),
        credit_limit,
    )

    demo = pd.DataFrame({
        "dependent_count": rng.integers(0, 6, n),
        "education_level": rng.choice(
            ["High School", "College", "Graduate",
             "Post-Graduate", "Doctorate", "Unknown"],
            n,
        ),
        "marital_status": rng.choice(
            ["Single", "Married", "Divorced", "Unknown"],
            n,
        ),
        "income_category": rng.choice(
            ["Less than $40K", "$40K - $60K",
             "$60K - $80K", "$80K - $120K",
             "$120K +", "Unknown"],
            n,
        ),
        "card_category": rng.choice(
            ["Blue", "Silver", "Gold", "Platinum"],
            n,
            p=[0.85, 0.10, 0.04, 0.01],
        ),
        "months_on_book": rng.integers(13, 57, n),
        "total_relationship_count": rng.integers(1, 7, n),
        "months_inactive_12_mon": rng.integers(0, 7, n),
        "contacts_count_12_mon": rng.integers(0, 7, n),
        "credit_limit": credit_limit,
        "total_revolving_bal": revolving_balance,
        "avg_open_to_buy": (
            credit_limit - revolving_balance
        ),
        "total_amt_chng_q4_q1": np.round(
            rng.uniform(0.3, 1.6, n), 3
        ),
        "total_trans_amt": np.round(
            transaction_amount, 2
        ),
        "total_trans_ct": transaction_count,
        "total_ct_chng_q4_q1": np.round(
            rng.uniform(0.3, 1.4, n), 3
        ),
        "avg_utilization_ratio": (
            revolving_balance / credit_limit
        ),
    })

    # Garantir compatibilidade com as 17 features
    metadata = json.loads(
        METADATA_PATH.read_text(encoding="utf-8")
    )

    features = metadata["features"]

    assert set(demo.columns) == set(features)

    demo = demo[features]

    assert not demo.isna().any().any()
    assert "customer_id" not in demo.columns
    assert "churn" not in demo.columns

    OUTPUT_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    demo.to_csv(OUTPUT_PATH, index=False)

    print("Arquivo:", OUTPUT_PATH)
    print("Clientes ficticios:", len(demo))
    print("Features:", len(demo.columns))


if __name__ == "__main__":
    main()
