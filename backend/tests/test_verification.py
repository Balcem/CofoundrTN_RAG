from cofoundr.agents.verification import parse_number, verify_answer


def test_parse_number_formats():
    assert parse_number("452 279") == 452279
    assert parse_number("452,279.5") == 452279.5
    assert parse_number("10,3") == 10.3
    assert parse_number("12.5") == 12.5


def test_detects_unsupported_numbers_and_citations():
    tools = [{"runway_months": 10.3, "cash_balance": 452278.56}]
    ok = verify_answer("Runway is 10.3 months with 452 279 TND [1].", tools, [{"text": "x"}])
    assert ok["verified"] and ok["numerical_accuracy"] == 1.0
    bad = verify_answer("Runway is 17.8 months [3].", tools, [{"text": "x"}])
    assert not bad["verified"]
    assert "17.8" in bad["unsupported_numbers"]
    assert bad["invalid_citations"] == [3]
