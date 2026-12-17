import pytest
from fastapi.testclient import TestClient

from cofoundr.api.main import app

client = TestClient(app)
pytestmark = pytest.mark.integration


def test_core_endpoints():
    for path in ["/api/health", "/api/dashboard", "/api/customers/churn?top_n=3", "/api/documents", "/api/reports/monthly", "/api/mlops", "/api/tools"]:
        assert client.get(path).status_code == 200, path


def test_copilot_endpoint():
    r = client.post("/api/copilot", json={"question": "Quel est le délai de paiement des factures ?"})
    assert r.status_code == 200
    body = r.json()
    assert body["sources"] and body["answer"]


def test_drift_detects_injected_shift():
    r = client.post("/api/mlops/drift").json()
    assert r["drift_detected"]
