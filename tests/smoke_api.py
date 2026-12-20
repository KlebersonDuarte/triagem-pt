"""Exercise the running local API without Postman or the final holdout."""

import json
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter
from uuid import UUID

import httpx


def check_examples(client):
    path = (
        Path(__file__).resolve().parents[1]
        / "postman/TriagemPT.postman_collection.json"
    )
    collection = json.loads(path.read_text(encoding="utf-8"))
    examples = []
    for item in collection["item"]:
        for case in item.get("item", [item]):
            request = case["request"]
            route = "/" + "/".join(request["url"]["path"])
            if request["method"] == "GET":
                client.get(route).raise_for_status()
                continue
            body = json.loads(request["body"]["raw"])
            response = client.post(route, json=body)
            if item["name"] == "Invalid requests":
                assert response.status_code == 422
            else:
                response.raise_for_status()
                if item["name"] == "Examples":
                    examples.append((body["text"], case["name"].lower()))
    assert {label for _, label in examples} == {
        "billing",
        "delivery",
        "defect",
        "access",
        "cancellation",
    }
    return examples


def main():
    with httpx.Client(base_url="http://127.0.0.1:8000", trust_env=False) as client:
        assert client.get("/health").raise_for_status().json()["model_ready"]
        info = client.get("/model/info").raise_for_status().json()
        print("Ready", info["name"], info["version"])
        examples = check_examples(client)
        ids = set()
        timings = []
        for i in range(110):
            text, expected = examples[i % len(examples)]
            start = perf_counter()
            response = client.post("/predict", json={"text": text})
            elapsed = (perf_counter() - start) * 1000
            result = response.raise_for_status().json()
            assert result["label"] == expected, result["label"]
            assert 0 <= result["confidence"] <= 1
            assert result["model_version"] == info["version"]
            ids.add(UUID(result["request_id"]))
            if i < len(examples):
                print(expected, round(result["confidence"], 4))
            if i >= 10:
                timings.append(elapsed)
        assert len(ids) == 110
        marker = "synthetic-privacy-check"
        for body, status in [({"text": marker}, 200), ({"extra": marker}, 422)]:
            response = client.post("/predict", json=body)
            assert response.status_code == status and marker not in response.text
        response = client.get("/metrics").raise_for_status()
        assert marker not in response.text
        metrics = response.json()
        assert metrics["model_version"] == info["version"]
        assert metrics["http_status"]["200"] >= 111
        assert metrics["http_status"]["422"] >= 1
        assert metrics["drift"]["completed_windows"] >= 2
        print("Drift", metrics["drift"]["status"])
        p95 = quantiles(timings, n=100, method="inclusive")[94]
        print(f"100 requests, median {median(timings):.2f} ms, p95 {p95:.2f} ms")


if __name__ == "__main__":
    main()
