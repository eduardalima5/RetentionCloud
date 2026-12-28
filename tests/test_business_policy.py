
import pandas as pd
import pytest

from retentioncloud.business.policy import (
    select_campaign,
)


@pytest.fixture
def customers():
    return pd.DataFrame({
        "customer_id": [101, 102, 103, 104],
        "churn_probability": [0.90, 0.70, 0.34, 0.10],
        "churn": [1, 0, 1, 0],
    })


def test_respects_capacity(customers):
    selected, summary = select_campaign(
        customers,
        margin=600,
        contact_cost=30,
        effectiveness=0.15,
        max_contacts=2,
    )

    assert summary["contacts"] == 2
    assert selected["customer_id"].tolist() == [101, 102]


def test_expected_financial_result(customers):
    selected, summary = select_campaign(
        customers,
        margin=600,
        contact_cost=30,
        effectiveness=0.15,
        max_contacts=2,
    )

    # Cliente 101: 0.90 * 0.15 * 600 - 30 = 51
    # Cliente 102: 0.70 * 0.15 * 600 - 30 = 33
    # Resultado total: R$ 84

    assert summary["total_cost"] == 60
    assert summary["expected_net"] == pytest.approx(84)
    assert summary["expected_roi_pct"] == pytest.approx(140)


def test_rejects_unprofitable_campaign(customers):
    selected, summary = select_campaign(
        customers,
        margin=600,
        contact_cost=50,
        effectiveness=0.05,
        max_contacts=300,
    )

    assert selected.empty
    assert summary["contacts"] == 0
    assert summary["expected_net"] == 0
    assert summary["expected_roi_pct"] is None


def test_does_not_use_actual_churn(customers):
    selected_a, _ = select_campaign(
        customers,
        margin=600,
        contact_cost=30,
        effectiveness=0.15,
        max_contacts=2,
    )

    modified = customers.copy()

    # Alterar os resultados historicos.
    modified["churn"] = 1 - modified["churn"]

    selected_b, _ = select_campaign(
        modified,
        margin=600,
        contact_cost=30,
        effectiveness=0.15,
        max_contacts=2,
    )

    assert (
        selected_a["customer_id"].tolist()
        == selected_b["customer_id"].tolist()
    )


def test_rejects_invalid_probabilities(customers):
    invalid = customers.copy()
    invalid.loc[0, "churn_probability"] = 1.5

    with pytest.raises(ValueError):
        select_campaign(
            invalid,
            margin=600,
            contact_cost=30,
            effectiveness=0.15,
            max_contacts=2,
        )
