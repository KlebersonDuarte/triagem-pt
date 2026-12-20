"""Measure single-text CPU inference on the same validation inputs."""

import argparse
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import mlflow
import numpy as np
import skops.io
import torch
from mlflow import MlflowClient
from transformers import BertForSequenceClassification, BertTokenizerFast

from triage.bert_source import checkpoint_digest, prediction_digest
from triage.bertimbau import LIMIT, predict
from triage.data import OUTPUT
from triage.train import EXPERIMENT, log_matrix
from triage.training import candidates, evaluate, load_splits


def measure(classify, texts):
    for text in texts[:10]:
        classify(text)
    times = []
    predictions = []
    for text in texts * 6:
        start = perf_counter()
        predictions.append(classify(text))
        times.append((perf_counter() - start) * 1000)
    if predictions != predictions[: len(texts)] * 6:
        raise RuntimeError("Inconsistent single-text predictions.")
    return predictions[: len(texts)], {
        "cpu_p50_ms": float(np.percentile(times, 50)),
        "cpu_p95_ms": float(np.percentile(times, 95)),
    }


def benchmark(run_id):
    if not re.fullmatch("[0-9a-f]{32}", run_id):
        raise ValueError("Invalid local run ID.")
    mlflow.set_tracking_uri(f"sqlite:///{Path.cwd().as_posix()}/mlflow.db")
    client = MlflowClient()
    run = client.get_run(run_id)
    train, validation, info = load_splits(OUTPUT)
    tags = run.data.tags
    if (
        run.info.status != "FINISHED"
        or run.info.run_name != "bertimbau"
        or tags.get("dataset_checksum") != info["checksum"]
        or tags.get("reload") != "verified"
        or not re.fullmatch("[0-9a-f]{32}", tags.get("comparison_id", ""))
    ):
        raise ValueError("Expected a verified BERTimbau run on this dataset.")
    mlflow.set_experiment(EXPERIMENT)
    matches = client.search_runs(
        [run.info.experiment_id],
        f"tags.comparison_id = '{tags['comparison_id']}' "
        "AND tags.mlflow.runName = 'character'",
    )
    if len(matches) != 1:
        raise ValueError("Expected one matching character model.")
    baseline = matches[0]
    torch.set_num_threads(2)
    texts = validation["text"].tolist()
    expected = validation["label"]
    folder = Path("checkpoints") / run_id
    if tags.get("checkpoint") != folder.as_posix() or tags.get(
        "checkpoint_sha256"
    ) != checkpoint_digest(folder):
        raise ValueError("Unexpected checkpoint contents.")
    tokenizer = BertTokenizerFast.from_pretrained(folder, local_files_only=True)
    character = candidates()["character"].fit(train["text"], train["label"])
    labels, stats = measure(lambda text: character.predict([text])[0], texts)
    if prediction_digest(labels) != baseline.data.tags.get("prediction_sha256"):
        raise RuntimeError("Baseline does not match the reference.")
    stats["weights_mib"] = len(skops.io.dumps(character)) / 2**20
    print("character", stats, flush=True)
    for key, value in stats.items():
        client.log_metric(baseline.info.run_id, key, value)

    model = BertForSequenceClassification.from_pretrained(
        folder, local_files_only=True, use_safetensors=True
    ).eval()

    def classify(text):
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=LIMIT)
        return predict(model, inputs)[0]

    full, stats = measure(classify, texts)
    if prediction_digest(full) != tags.get("prediction_sha256"):
        raise RuntimeError("CPU predictions differ from training.")
    stats["weights_mib"] = (folder / "model.safetensors").stat().st_size / 2**20
    print("bertimbau", stats, flush=True)
    for key, value in stats.items():
        client.log_metric(run_id, key, value)

    model = torch.ao.quantization.quantize_dynamic(
        model, {torch.nn.Linear}, dtype=torch.qint8, inplace=True
    )
    quantized, stats = measure(classify, texts)
    metrics, matrix = evaluate(expected, quantized)
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "weights.pt"
        torch.save(model.state_dict(), path)
        stats["weights_mib"] = path.stat().st_size / 2**20
    stats["agreement_fp32"] = float(np.mean(np.asarray(full) == np.asarray(quantized)))
    keys = [
        "dataset_id",
        "dataset_checksum",
        "comparison_id",
        "stage",
        "evaluation_split",
        "git_commit",
        "git_dirty",
    ]
    with mlflow.start_run(
        run_name="bertimbau-int8", tags={key: tags[key] for key in keys}
    ) as result:
        mlflow.log_params(
            {
                "source_run": run_id,
                "backend": torch.backends.quantized.engine,
                "cpu_threads": 2,
                "precision": "dynamic-int8",
            }
        )
        mlflow.log_metrics({**metrics, **stats})
        log_matrix(matrix)
        print("bertimbau-int8", result.info.run_id, metrics, stats, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    benchmark(parser.parse_args().run_id)
