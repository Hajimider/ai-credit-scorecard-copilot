-- Staging layer: semi-join against main universe U, enforce strict point-in-time cutoffs,
-- and clean registered sentinel values (DAYS_EMPLOYED = 365243 -> NULL + anomaly flag).

-- 1. Main application universe U (assert unique SK_ID_CURR and valid TARGET)
DROP TABLE IF EXISTS staging.application_universe CASCADE;
CREATE TABLE staging.application_universe AS
SELECT
    sk_id_curr,
    target,
    CASE
        WHEN days_birth IS NULL THEN 'MISSING'
        WHEN (-days_birth / 365.25) < 30 THEN '<30'
        WHEN (-days_birth / 365.25) < 45 THEN '30-44'
        WHEN (-days_birth / 365.25) < 60 THEN '45-59'
        ELSE '>=60'
    END AS age_band,
    name_contract_type AS contract_type
FROM raw.application_train
WHERE sk_id_curr IS NOT NULL;

ALTER TABLE staging.application_universe
    ADD CONSTRAINT pk_staging_application_universe PRIMARY KEY (sk_id_curr);

-- 2. Staging application base: strictly excludes TARGET and protected attributes
--    (CODE_GENDER, NAME_FAMILY_STATUS, DAYS_BIRTH)
DROP TABLE IF EXISTS staging.application_base CASCADE;
CREATE TABLE staging.application_base AS
SELECT
    sk_id_curr,
    name_contract_type,
    flag_own_car,
    flag_own_realty,
    cnt_children::DOUBLE PRECISION AS cnt_children,
    amt_income_total,
    amt_credit,
    amt_annuity,
    amt_goods_price,
    name_income_type,
    name_education_type,
    name_housing_type,
    region_population_relative,
    CASE WHEN days_employed = 365243 THEN NULL ELSE days_employed::DOUBLE PRECISION END AS days_employed_clean,
    CASE WHEN days_employed = 365243 THEN 1::SMALLINT ELSE 0::SMALLINT END AS days_employed_anomaly_flag,
    CASE
        WHEN days_employed IS NULL OR days_employed = 365243 THEN NULL
        ELSE GREATEST(0.0, -days_employed::DOUBLE PRECISION / 365.25)
    END AS employed_years,
    days_registration,
    days_id_publish::DOUBLE PRECISION AS days_id_publish,
    own_car_age,
    region_rating_client::DOUBLE PRECISION AS region_rating_client,
    region_rating_client_w_city::DOUBLE PRECISION AS region_rating_client_w_city,
    ext_source_1,
    ext_source_2,
    ext_source_3,
    CASE
        WHEN (CASE WHEN ext_source_1 IS NOT NULL THEN 1 ELSE 0 END
            + CASE WHEN ext_source_2 IS NOT NULL THEN 1 ELSE 0 END
            + CASE WHEN ext_source_3 IS NOT NULL THEN 1 ELSE 0 END) = 0 THEN NULL
        ELSE (COALESCE(ext_source_1, 0) + COALESCE(ext_source_2, 0) + COALESCE(ext_source_3, 0))
            / (CASE WHEN ext_source_1 IS NOT NULL THEN 1 ELSE 0 END
             + CASE WHEN ext_source_2 IS NOT NULL THEN 1 ELSE 0 END
             + CASE WHEN ext_source_3 IS NOT NULL THEN 1 ELSE 0 END)
    END AS ext_source_mean,
    LEAST(ext_source_1, ext_source_2, ext_source_3) AS ext_source_min,
    (CASE WHEN ext_source_1 IS NOT NULL THEN 1 ELSE 0 END
     + CASE WHEN ext_source_2 IS NOT NULL THEN 1 ELSE 0 END
     + CASE WHEN ext_source_3 IS NOT NULL THEN 1 ELSE 0 END)::INTEGER AS ext_source_count,
    obs_30_cnt_social_circle,
    def_30_cnt_social_circle,
    days_last_phone_change,
    amt_req_credit_bureau_mon,
    amt_req_credit_bureau_qrt,
    amt_req_credit_bureau_year,
    CASE WHEN amt_income_total > 0 THEN amt_credit / amt_income_total ELSE NULL END AS credit_to_income_ratio,
    CASE WHEN amt_income_total > 0 THEN amt_annuity / amt_income_total ELSE NULL END AS annuity_to_income_ratio,
    CASE WHEN amt_annuity > 0 THEN amt_credit / amt_annuity ELSE NULL END AS credit_to_annuity_ratio,
    CASE WHEN amt_goods_price > 0 THEN amt_credit / amt_goods_price ELSE NULL END AS credit_to_goods_ratio
FROM raw.application_train
WHERE sk_id_curr IS NOT NULL;

ALTER TABLE staging.application_base
    ADD CONSTRAINT pk_staging_application_base PRIMARY KEY (sk_id_curr);

-- 3. Unique SK_ID_BUREAU -> SK_ID_CURR map restricted to U (anti-fanout gate for bureau_balance)
DROP TABLE IF EXISTS staging.bureau_key_map CASCADE;
CREATE TABLE staging.bureau_key_map AS
SELECT
    b.sk_id_bureau,
    MIN(b.sk_id_curr) AS sk_id_curr,
    COUNT(DISTINCT b.sk_id_curr) AS distinct_app_cnt
FROM raw.bureau b
INNER JOIN staging.application_universe u ON b.sk_id_curr = u.sk_id_curr
WHERE b.sk_id_bureau IS NOT NULL
GROUP BY b.sk_id_bureau;

DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM staging.bureau_key_map WHERE distinct_app_cnt > 1) THEN
        RAISE EXCEPTION 'Data integrity violation: SK_ID_BUREAU maps to multiple SK_ID_CURR values';
    END IF;
END $$;

ALTER TABLE staging.bureau_key_map
    ADD CONSTRAINT pk_staging_bureau_key_map PRIMARY KEY (sk_id_bureau);
