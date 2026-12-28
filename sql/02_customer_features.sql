
-- RetentionCloud
-- Feature Engineering
-- Fonte: customers_clean.parquet

SELECT
    c.*,

    -- Ticket medio por transacao
    ROUND(
        total_trans_amt * 1.0
        / NULLIF(total_trans_ct, 0),
        2
    ) AS avg_transaction_ticket,

    -- Quantidade media mensal de transacoes
    ROUND(
        total_trans_ct / 12.0,
        2
    ) AS monthly_transaction_frequency,

    -- Intensidade dos contatos por 100 transacoes
    ROUND(
        contacts_count_12_mon * 100.0
        / NULLIF(total_trans_ct, 0),
        2
    ) AS contacts_per_100_transactions,

    -- Proporcao de meses inativos no ultimo ano
    ROUND(
        months_inactive_12_mon / 12.0,
        4
    ) AS inactive_months_share

FROM customers_clean AS c;
