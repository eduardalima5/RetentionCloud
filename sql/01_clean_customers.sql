
-- RetentionCloud
-- Camada CLEAN: padronizacao de dados bancarios
-- Fonte: BankChurners.csv

SELECT
    -- Identificador de cliente
    CLIENTNUM AS customer_id,

    -- Variavel-alvo
    CASE
        WHEN Attrition_Flag = 'Attrited Customer'
            THEN 1
        WHEN Attrition_Flag = 'Existing Customer'
            THEN 0
        ELSE NULL
    END AS churn,

    -- Dados cadastrais
    Customer_Age AS customer_age,
    TRIM(Gender) AS gender,
    Dependent_count AS dependent_count,
    TRIM(Education_Level) AS education_level,
    TRIM(Marital_Status) AS marital_status,
    TRIM(Income_Category) AS income_category,

    -- Relacionamento com o banco
    TRIM(Card_Category) AS card_category,
    Months_on_book AS months_on_book,
    Total_Relationship_Count AS total_relationship_count,
    Months_Inactive_12_mon AS months_inactive_12_mon,
    Contacts_Count_12_mon AS contacts_count_12_mon,

    -- Informacoes financeiras
    Credit_Limit AS credit_limit,
    Total_Revolving_Bal AS total_revolving_bal,
    Avg_Open_To_Buy AS avg_open_to_buy,
    Total_Amt_Chng_Q4_Q1 AS total_amt_chng_q4_q1,
    Total_Trans_Amt AS total_trans_amt,
    Total_Trans_Ct AS total_trans_ct,
    Total_Ct_Chng_Q4_Q1 AS total_ct_chng_q4_q1,
    Avg_Utilization_Ratio AS avg_utilization_ratio

FROM raw_customers;
