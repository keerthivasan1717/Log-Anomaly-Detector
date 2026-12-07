"""Tests for the FastAPI live dashboard endpoints."""

from fastapi.testclient import TestClient

from src.dashboard import app, state


def test_dashboard_routes_return_valid_state():
    # Test routes directly without spawning the live journalctl background thread
    client = TestClient(app)
    resp_html = client.get("/")
    assert resp_html.status_code == 200
    assert "Linux Log Anomaly Detector" in resp_html.text

    resp_health = client.get("/health")
    assert resp_health.status_code == 200
    assert resp_health.json()["status"] == "ok"

    resp_state = client.get("/api/state")
    assert resp_state.status_code == 200
    payload = resp_state.json()
    assert set(payload.keys()) == {"status", "total_logs", "num_clusters", "threshold", "windows", "alerts"}
    assert isinstance(state.snapshot()["windows"], list)

