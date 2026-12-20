import json
from hashlib import sha256
from uuid import UUID

import pytest
import skops.io
from fastapi.testclient import TestClient

from triage.api import app
from triage.monitoring import WINDOW
from triage.training import LABELS, candidates

VERSION = "m-" + "a" * 32


@pytest.fixture(scope="module")
def payload():
    model = candidates()["character"].fit(LABELS, LABELS)
    return skops.io.dumps(model)


@pytest.fixture
def bundle(tmp_path, monkeypatch, payload):
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "model"
    folder.mkdir()
    (folder / f"{VERSION}.skops").write_bytes(payload)
    metadata = {
        "name": "character",
        "version": VERSION,
        "domain": "complaints-pt-br",
        "macro_f1": 0.5,
        "sha256": sha256(payload).hexdigest(),
    }
    (folder / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    return folder


@pytest.fixture
def client(bundle):
    with TestClient(app) as http:
        yield http


def test_prediction_contract(client, bundle):
    assert client.get("/health").json() == {"status": "ok", "model_ready": True}
    info = client.get("/model/info").json()
    assert set(info) == {"name", "version", "domain", "macro_f1"}
    (bundle / f"{VERSION}.skops").unlink()
    ids = set()
    for text in ["  billing  ", "x" * 5000, "abc"]:
        response = client.post("/predict", json={"text": text})
        assert response.status_code == 200
        body = response.json()
        if "billing" in text:
            assert body["label"] == "billing"
        assert 0 <= body["confidence"] <= 1
        assert body["model_version"] == info["version"]
        ids.add(UUID(body["request_id"]))
    assert len(ids) == 3


@pytest.mark.parametrize(
    "data",
    [
        {},
        {"text": None},
        {"text": "   "},
        {"text": " a "},
        {"text": 123},
        {"text": "x" * 5001},
        {"text": "example", "extra": "private"},
    ],
)
def test_validation(client, data, caplog):
    response = client.post("/predict", json=data)
    assert response.status_code == 422
    assert response.json()["code"] == "invalid_input"
    assert "private" not in response.text + caplog.text
    UUID(response.json()["request_id"])


@pytest.mark.parametrize("missing", [True, False])
def test_unavailable_model(bundle, missing):
    path = bundle / f"{VERSION}.skops"
    if missing:
        path.unlink()
    else:
        path.write_bytes(b"corrupted")
    with TestClient(app) as http:
        responses = [
            http.get("/health"),
            http.get("/model/info"),
            http.post("/predict", json={"text": "example"}),
        ]
        assert responses[0].json()["model_ready"] is False
        for response in responses:
            assert response.status_code == 503
            assert response.json()["code"] == "model_unavailable"
            UUID(response.json()["request_id"])


def test_inference_error_redacts_text(client, monkeypatch, caplog):
    def fail(batch):
        raise RuntimeError(batch[0])

    monkeypatch.setattr(app.state.model, "predict_proba", fail)
    response = client.post("/predict", json={"text": "private text"})
    assert response.status_code == 500
    assert response.json()["request_id"] in caplog.text
    assert response.json()["code"] == "internal_error"
    assert "private" not in response.text + caplog.text


def test_invalid_metadata(bundle):
    (bundle / "metadata.json").write_text("{}", encoding="utf-8")
    with TestClient(app) as http:
        assert http.get("/health").status_code == 503


def test_protocol_errors(client):
    assert client.get("/missing").status_code == 404
    assert client.get("/predict").status_code == 405
    assert client.post("/predict", content=b"a" * 65537).status_code == 413
    assert client.post("/predict", content=iter([b"{}"])).status_code == 411


def test_metrics_count_only_predictions_without_retaining_inputs(client):
    assert client.get("/metrics").json()["requests"] == 0
    result = client.post("/predict", json={"text": "synthetic-privacy-marker"}).json()
    client.post("/predict", json={"text": "a"})
    client.post("/predict", content=b"a" * 65537)
    response = client.get("/metrics")
    metrics = response.json()
    assert metrics["model_version"] == VERSION
    assert metrics["requests"] == 3
    assert metrics["http_status"] == {"200": 1, "422": 1, "413": 1}
    assert metrics["mean_latency_ms"] >= 0
    assert metrics["drift"]["pending"] == 1
    assert "synthetic-privacy-marker" not in response.text
    assert result["request_id"] not in response.text


def test_drift_uses_complete_windows_and_resets_on_restart(client):
    def send(text):
        for _ in range(WINDOW):
            assert client.post("/predict", json={"text": text}).status_code == 200
        return client.get("/metrics").json()["drift"]

    assert send("billing")["status"] == "collecting"
    assert send("billing")["status"] == "stable"
    shifted = send("delivery " * 20)
    assert shifted["status"] == "alert"
    assert shifted["length_distance"] == shifted["label_distance"] == 1
    assert shifted["completed_windows"] == 3
    assert send("billing")["status"] == "stable"
    with TestClient(app) as fresh:
        assert fresh.get("/metrics").json()["requests"] == 0
