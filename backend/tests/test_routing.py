from backend.agents._routing import decide_route, primary_intent


def test_route_alert_when_C():
    assert decide_route(["C1"]) == "alert"
    assert decide_route(["A1", "C2"]) == "alert"  # risk wins


def test_route_managed_when_only_D():
    assert decide_route(["D1"]) == "managed"
    assert decide_route(["D1", "D3"]) == "managed"


def test_route_human_when_AB():
    assert decide_route(["A1"]) == "human"
    assert decide_route(["B2"]) == "human"
    assert decide_route([]) == "human"


def test_primary_intent_priority():
    assert primary_intent(["A1", "C1", "D1"]) == "C1"
    assert primary_intent(["A1", "B2"]) == "B2"
    assert primary_intent([]) is None
