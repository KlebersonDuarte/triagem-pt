"""Fine-tune a fresh BERTimbau per family split and track it locally."""

import gc
import subprocess
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import mlflow
import numpy as np
import torch
from sklearn.model_selection import StratifiedGroupKFold
from transformers import (
    BertConfig,
    BertForSequenceClassification,
    BertTokenizerFast,
    get_linear_schedule_with_warmup,
)

from triage.bert_source import (
    BASE,
    MODEL,
    REVISION,
    checkpoint_digest,
    prediction_digest,
    prepare,
)
from triage.data import OUTPUT, SEED
from triage.train import EXPERIMENT, log_matrix, train_one
from triage.training import LABELS, candidates, evaluate, load_splits

EPOCHS = 6
BATCH = 16
LIMIT = 128
RATE = 2e-5


def encode(tokenizer, frame, device):
    encoded = tokenizer(
        frame["text"].tolist(),
        padding=True,
        truncation=True,
        max_length=LIMIT,
        return_tensors="pt",
    )
    return {key: value.to(device) for key, value in encoded.items()}


def fit(model, inputs, labels, *, epochs=EPOCHS, on_epoch=None):
    device = next(model.parameters()).device
    targets = torch.tensor([LABELS.index(label) for label in labels], device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=RATE, weight_decay=0.01)
    steps = epochs * ((len(labels) + BATCH - 1) // BATCH)
    scheduler = get_linear_schedule_with_warmup(optimizer, steps // 10, steps)
    model.train()
    for epoch in range(1, epochs + 1):
        loss_sum = 0.0
        for ids in torch.randperm(len(labels), device=device).split(BATCH):
            batch = {key: value[ids] for key, value in inputs.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                "cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"
            ):
                loss = model(**batch, labels=targets[ids]).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
            scheduler.step()
            loss_sum += loss.item() * len(ids)
        if on_epoch:
            on_epoch(epoch, loss_sum / len(labels))
    optimizer.zero_grad(set_to_none=True)
    return model.eval()


def fresh_model(device):
    torch.manual_seed(SEED)
    config = BertConfig.from_json_file(str(BASE / "config.json"))
    config.id2label = dict(enumerate(LABELS))
    config.label2id = {label: i for i, label in enumerate(LABELS)}
    config.classifier_dropout = 0.2
    return BertForSequenceClassification.from_pretrained(
        BASE,
        config=config,
        local_files_only=True,
        use_safetensors=False,
        weights_only=True,
    ).to(device)


@torch.inference_mode()
def predict(model, inputs):
    indices = model(**inputs).logits.argmax(dim=-1).tolist()
    return [LABELS[i] for i in indices]


def grouped_scores(tokenizer, train, device):
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    scores = []
    for fold, (fit_ids, hold_ids) in enumerate(
        folds.split(train, train["label"], train["family_id"]), start=1
    ):
        subset, hold = train.iloc[fit_ids], train.iloc[hold_ids]
        model = fit(
            fresh_model(device), encode(tokenizer, subset, device), subset["label"]
        )
        predicted = predict(model, encode(tokenizer, hold, device))
        metrics, _ = evaluate(hold["label"], predicted)
        scores.append(metrics["f1_macro"])
        mlflow.log_metric("fold_f1_macro", scores[-1], step=fold)
        print(f"Fold {fold} macro F1 {scores[-1]:.4f}", flush=True)
        del model
        gc.collect()
    return np.asarray(scores)


def log_epoch(epoch, loss):
    mlflow.log_metric("train_loss", loss, step=epoch)
    print(f"Epoch {epoch} train loss {loss:.4f}", flush=True)


def load_tokenizer(folder: Path):
    return BertTokenizerFast(vocab=str(folder / "vocab.txt"), do_lower_case=False)


def train_bert(train, validation, tags, device):
    tokenizer = load_tokenizer(BASE)
    with mlflow.start_run(run_name="bertimbau", tags=tags) as run:
        print("BERTimbau run", run.info.run_id, flush=True)
        mlflow.log_params(
            dict(
                model=MODEL,
                revision=REVISION,
                seed=SEED,
                epochs=EPOCHS,
                learning_rate=RATE,
                batch_size=BATCH,
                max_length=LIMIT,
                dropout=0.2,
                weight_decay=0.01,
                train_rows=len(train),
                validation_rows=len(validation),
                features="text",
                device=torch.cuda.get_device_name(),
                precision="bf16",
                torch=str(torch.__version__),
            )
        )
        scores = grouped_scores(tokenizer, train, device)
        mlflow.log_metrics(
            {"cv_f1_mean": float(scores.mean()), "cv_f1_std": float(scores.std())}
        )
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        model = fit(
            fresh_model(device),
            encode(tokenizer, train, device),
            train["label"],
            on_epoch=log_epoch,
        )
        elapsed = perf_counter() - start
        inputs = encode(tokenizer, validation, device)
        predicted = predict(model, inputs)
        metrics, matrix = evaluate(validation["label"], predicted)
        mlflow.log_metrics(
            {
                **metrics,
                "fit_seconds": elapsed,
                "peak_gpu_mib": torch.cuda.max_memory_allocated() / 2**20,
            }
        )
        log_matrix(matrix)
        folder = Path("checkpoints") / run.info.run_id
        model.save_pretrained(folder, safe_serialization=True)
        tokenizer.save_pretrained(folder)
        del model
        restored = BertForSequenceClassification.from_pretrained(
            folder, local_files_only=True, use_safetensors=True
        ).to(device)
        if predict(restored, inputs) != predicted:
            raise RuntimeError("Checkpoint reload changed predictions.")
        mlflow.set_tags(
            {
                "reload": "verified",
                "checkpoint": folder.as_posix(),
                "checkpoint_sha256": checkpoint_digest(folder),
                "prediction_sha256": prediction_digest(predicted),
            }
        )
        print(
            f"BERTimbau macro F1 {metrics['f1_macro']:.4f}, "
            f"grouped CV {scores.mean():.4f}",
            flush=True,
        )
        return run.info.run_id


def main():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("This training recipe requires a BF16-capable CUDA device.")
    prepare(BASE)
    root = Path.cwd()
    train, validation, info = load_splits(root / OUTPUT)
    mlflow.set_tracking_uri(f"sqlite:///{root.as_posix()}/mlflow.db")
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(
            EXPERIMENT, artifact_location=(root / "mlruns" / EXPERIMENT).as_uri()
        )
    mlflow.set_experiment(EXPERIMENT)
    tags = {
        "comparison_id": uuid4().hex,
        "dataset_id": info["dataset_id"],
        "dataset_checksum": info["checksum"],
        "evaluation_split": "validation",
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "git_dirty": str(
            bool(subprocess.check_output(["git", "status", "--porcelain"]))
        ).lower(),
        "stage": "bertimbau",
    }
    print("Comparison", tags["comparison_id"], flush=True)
    for name, model in candidates().items():
        run = train_one(name, model, train, validation, tags)
        mlflow.MlflowClient().set_tag(
            run.run_id,
            "prediction_sha256",
            prediction_digest(model.predict(validation["text"])),
        )
    train_bert(train, validation, tags, torch.device("cuda"))


if __name__ == "__main__":
    main()
