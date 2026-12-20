import json
from hashlib import sha256

import mlflow
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from mlflow import MlflowClient

from triage.api import app, load_model
from triage.data import DATASET_CHECKSUM, OUTPUT, SOURCE, build, prepare
from triage.export import export_model, rollback
from triage.train import EXPERIMENT, RunResult, compare, select_run, write_metrics
from triage.training import LABELS, candidates, evaluate, load_splits, select_candidate


@pytest.fixture
def data_dir(tmp_path):
    folder = tmp_path / OUTPUT
    build(prepare(SOURCE), folder)
    (folder / "test.parquet").unlink()
    return folder


def test_metrics_include_missing_predictions():
    metrics, matrix = evaluate(LABELS, ["access"] * 5)
    assert metrics["accuracy"] == pytest.approx(0.2)
    assert metrics["f1_macro"] == pytest.approx(1 / 15)
    assert metrics["f1_billing"] == 0
    assert matrix[:, LABELS.index("access")].tolist() == [1] * 5


def test_rejects_modified_training_data(data_dir):
    (data_dir / "train.parquet").write_bytes(b"")
    with pytest.raises(ValueError, match="Hash"):
        load_splits(data_dir)


def test_rejects_unknown_dataset(data_dir):
    path = data_dir / "manifest.json"
    info = json.loads(path.read_text(encoding="utf-8"))
    info["checksum"] = "0" * 64
    path.write_text(json.dumps(info), encoding="utf-8")
    with pytest.raises(ValueError, match="checksum"):
        load_splits(data_dir)


@pytest.mark.parametrize(
    "column", ["family_id", "text_hash", "label", "split", "dataset_id", "text"]
)
def test_rejects_invalid_validation_partition(data_dir, column):
    path = data_dir / "validation.parquet"
    frame = pd.read_parquet(path)
    train = pd.read_parquet(data_dir / "train.parquet")
    if column in ("family_id", "text_hash"):
        frame.loc[0, column] = train.loc[0, column]
        if column == "text_hash":
            frame.loc[0, "text"] = train.loc[0, "text"]
    else:
        frame.loc[0, column] = ""
    frame.to_parquet(path, index=False)
    manifest = data_dir / "manifest.json"
    info = json.loads(manifest.read_text(encoding="utf-8"))
    info["files"][path.name]["sha256"] = sha256(path.read_bytes()).hexdigest()
    manifest.write_text(json.dumps(info), encoding="utf-8")
    with pytest.raises(ValueError, match="Overlap|Invalid split|Text is empty"):
        load_splits(data_dir)


def test_selection_requires_improvement_and_breaks_ties_by_simplicity():
    scores = {"majority": 0.4, "character": 0.4, "word": 0.4}
    assert select_candidate(scores) is None
    assert select_candidate({**scores, "majority": 0.2}) == "word"
    assert select_candidate({**scores, "character": 0.6}) == "character"


def test_quality_gate_requires_baseline_improvement_and_minimum_f1():
    results = {
        "majority": RunResult("baseline", 0.1, 0.1),
        "word": RunResult("first", 0.7, 0.6),
        "character": RunResult("second", 0.8, 0.65),
    }
    assert select_run(results, 0.8) == "character"
    with pytest.raises(SystemExit, match="below"):
        select_run(results, 0.81)
    results["majority"] = RunResult("baseline", 0.8, 0.8)
    with pytest.raises(SystemExit, match="baseline"):
        select_run(results, 0.8)


def test_metrics_are_stable_across_run_ids_and_order(tmp_path):
    path = tmp_path / "metrics.json"
    word = RunResult("first", 0.68961234, 0.6099)
    character = RunResult("second", 0.9329, 0.6858)
    write_metrics(path, {"word": word, "character": character})
    original = path.read_bytes()
    other = RunResult("third", word.f1_macro, word.cv_f1_mean)
    write_metrics(path, {"character": character, "word": other})
    assert original == path.read_bytes()
    assert b"\r" not in original
    assert json.loads(original)["word"] == {
        "validation_f1_macro": 0.689612,
        "cv_f1_mean": 0.6099,
    }


def test_vocabulary_only_learns_training_text():
    model = candidates()["word"]
    model.fit(["cobrança duplicada", "senha bloqueada"], ["billing", "access"])
    model.predict(["palavraexclusiva"])
    assert "palavraexclusiva" not in model.named_steps["tfidf"].vocabulary_


def test_local_comparison_without_holdout(tmp_path, data_dir, monkeypatch):
    monkeypatch.chdir(tmp_path)
    previous = mlflow.get_tracking_uri()
    try:
        mlflow.set_tracking_uri(f"sqlite:///{tmp_path.as_posix()}/mlflow.db")
        results = compare(tmp_path, "test", dirty=False)
        client = MlflowClient()
        experiment = client.get_experiment_by_name(EXPERIMENT)
        runs = client.search_runs([experiment.experiment_id])
        assert len(runs) == 3
        assert len({run.data.tags["comparison_id"] for run in runs}) == 1
        best = select_run(results, 0.80)
        for run in runs:
            result = results[run.info.run_name]
            assert result.run_id == run.info.run_id
            assert result.cv_f1_mean == pytest.approx(run.data.metrics["cv_f1_mean"])
            if run.info.run_name == best:
                export_model(tmp_path, result.run_id)
                _, metadata = load_model(tmp_path / "model")
                assert metadata.name == best
                assert metadata.macro_f1 == result.f1_macro
            elif run.info.run_name == "majority":
                with pytest.raises(ValueError, match="verified"):
                    export_model(tmp_path, run.info.run_id)
            assert run.info.status == "FINISHED"
            assert run.data.tags["reload"] == "verified"
            assert run.data.tags["pyfunc_reload"] == "verified"
            assert run.data.tags["dataset_checksum"] == DATASET_CHECKSUM
            assert run.data.tags["evaluation_split"] == "validation"
            assert run.data.metrics["f1_macro"] == result.f1_macro
            assert run.data.params["features"] == "text"
            assert run.data.tags["git_commit"] == "test"
            assert run.data.tags["git_dirty"] == "false"
            folds = client.get_metric_history(run.info.run_id, "fold_f1_macro")
            assert {fold.step for fold in folds} == set(range(1, 6))
            assert run.data.metrics["cv_f1_mean"] == pytest.approx(
                sum(fold.value for fold in folds) / 5
            )
            assert {"confusion_matrix.png", "confusion_matrix.json"} <= {
                item.path for item in client.list_artifacts(run.info.run_id)
            }
        folder = tmp_path / "model"
        original = load_model(folder)[1]
        with pytest.raises(ValueError, match="No previous"):
            rollback(tmp_path, original.version)
        other = "word" if best == "character" else "character"
        export_model(tmp_path, results[other].run_id)
        current = load_model(folder)[1]
        assert current.name == other
        with TestClient(app) as before:
            assert before.get("/model/info").json()["version"] == current.version
        export_model(tmp_path, results[other].run_id)
        with pytest.raises(ValueError, match="changed"):
            rollback(tmp_path, original.version)
        artifact = folder / f"{original.version}.skops"
        saved = artifact.read_bytes()
        artifact.write_bytes(b"damaged")
        with pytest.raises(ValueError, match="checksum"):
            rollback(tmp_path, current.version)
        assert load_model(folder)[1] == current
        artifact.write_bytes(saved)
        assert rollback(tmp_path, current.version) == original.version
        assert load_model(folder)[1] == original
        assert not (folder / "previous.json").exists()
        with TestClient(app) as after:
            assert after.get("/health").json()["model_ready"]
            prediction = after.post("/predict", json={"text": "O pedido não chegou"})
            assert prediction.json()["model_version"] == original.version
            assert after.get("/metrics").json()["requests"] == 1
    finally:
        mlflow.set_tracking_uri(previous)
