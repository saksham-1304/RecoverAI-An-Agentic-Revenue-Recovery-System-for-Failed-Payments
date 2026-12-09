from app.data_generator import generate


def test_generator_is_reproducible_and_customer_attributes_repeat():
    first = generate(40, seed=7)
    second = generate(40, seed=7)

    assert first.equals(second)
    assert {
        "gateway", "transaction_hour", "day_of_week", "merchant_category",
        "customer_historical_failure_rate", "gateway_failure_rate",
        "time_since_last_failed_attempt",
    }.issubset(first.columns)
    assert first.groupby("customer_id")["customer_historical_failure_rate"].nunique().max() == 1
    assert first.groupby("customer_id")["merchant_category"].nunique().max() == 1


def test_generator_rejects_invalid_sensitivity_parameters():
    try:
        generate(10, label_noise=-1)
    except ValueError as error:
        assert "non-negative" in str(error)
    else:
        raise AssertionError("Expected invalid label noise to be rejected")


def test_gateway_health_is_correlated_with_transient_failure_mix():
    frame = generate(5000, seed=82)
    transient = frame["failure_code"].isin(("BANK_TIMEOUT", "NETWORK_ERROR")).astype(float)
    correlation = frame["gateway_failure_rate"].corr(transient)

    assert correlation > 0
