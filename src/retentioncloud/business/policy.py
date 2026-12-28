
import numpy as np
import pandas as pd


def select_campaign(
    customers,
    margin,
    contact_cost,
    effectiveness,
    max_contacts,
):
    """
    Seleciona clientes por beneficio financeiro esperado.

    Os parametros financeiros sao hipoteticos.
    Nao estima o efeito causal real da campanha.
    """

    required = {"customer_id", "churn_probability"}

    if not required.issubset(customers.columns):
        raise ValueError("Colunas obrigatorias ausentes.")

    if customers["customer_id"].isna().any():
        raise ValueError("Identificadores nulos.")

    if not customers["customer_id"].is_unique:
        raise ValueError("Identificadores duplicados.")

    probabilities = customers["churn_probability"]

    if (
        probabilities.isna().any()
        or not np.isfinite(probabilities).all()
        or not probabilities.between(0, 1).all()
    ):
        raise ValueError("Probabilidades invalidas.")

    if (
        not np.isfinite([margin, contact_cost, effectiveness]).all()
        or margin < 0
        or contact_cost < 0
        or not 0 <= effectiveness <= 1
    ):
        raise ValueError("Premissas financeiras invalidas.")

    if (
        not isinstance(max_contacts, int)
        or isinstance(max_contacts, bool)
        or max_contacts < 0
    ):
        raise ValueError("Capacidade invalida.")

    # Copiar somente as colunas usadas na decisao.
    # A coluna real de churn NAO participa da selecao.
    selected = customers[
        ["customer_id", "churn_probability"]
    ].copy()

    selected["expected_net_individual"] = (
        selected["churn_probability"]
        * effectiveness
        * margin
        - contact_cost
    )

    # Selecionar somente contatos com ganho positivo.
    selected = (
        selected[selected["expected_net_individual"] > 0]
        .sort_values(
            ["expected_net_individual", "customer_id"],
            ascending=[False, True],
        )
        .head(max_contacts)
        .reset_index(drop=True)
    )

    contacts = len(selected)
    total_cost = contacts * contact_cost

    expected_churn = float(
        selected["churn_probability"].sum()
    )

    expected_benefit = (
        expected_churn * effectiveness * margin
    )

    expected_net = expected_benefit - total_cost

    roi = (
        expected_net / total_cost * 100
        if total_cost > 0
        else None
    )

    summary = {
        "contacts": contacts,
        "expected_churn": expected_churn,
        "total_cost": total_cost,
        "expected_net": expected_net,
        "expected_roi_pct": roi,
    }

    return selected, summary
