"""Comparação de classificadores na validação, sem consumir o teste final."""

import json
from hashlib import sha256
from pathlib import Path

import pandas as pd
from numpy import ndarray
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, make_scorer
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.pipeline import Pipeline

from triage.data import DATASET_CHECKSUM, SEED, VERSION, text_hash
from triage.labels import ComplaintLabel

LABELS = [label.value for label in ComplaintLabel]


def load_splits(folder: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    info = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if (
        info.get("checksum") != DATASET_CHECKSUM
        or info.get("dataset_id") != f"complaints-pt-br-v{VERSION}"
    ):
        raise ValueError("Versão ou checksum inesperado no manifesto.")
    frames = []
    for split in ("train", "validation"):
        path = folder / f"{split}.parquet"
        if sha256(path.read_bytes()).hexdigest() != info["files"][path.name]["sha256"]:
            raise ValueError(f"Hash divergente em {path.name}.")
        frame = pd.read_parquet(path)
        if (
            frame.isna().any().any()
            or not frame["split"].eq(split).all()
            or not frame["dataset_id"].eq(info["dataset_id"]).all()
            or set(frame["label"]) != set(LABELS)
            or not frame["text"].map(text_hash).eq(frame["text_hash"]).all()
            or not frame["text_hash"].is_unique
        ):
            raise ValueError(f"Partição inválida em {path.name}.")
        frames.append(frame)
    train, validation = frames
    for column in ("family_id", "text_hash"):
        if set(train[column]).intersection(validation[column]):
            raise ValueError(f"Sobreposição de {column} entre treino e validação.")
    return train, validation, info


def candidates() -> dict:
    models = {"majority": DummyClassifier(strategy="most_frequent")}
    for name, analyzer, sizes in [
        ("word", "word", (1, 2)),
        ("character", "char_wb", (3, 5)),
    ]:
        models[name] = Pipeline(
            [
                ("tfidf", TfidfVectorizer(analyzer=analyzer, ngram_range=sizes)),
                (
                    "classifier",
                    LogisticRegression(
                        class_weight="balanced", max_iter=1000, random_state=SEED
                    ),
                ),
            ]
        )
    return models


def cross_validate_families(model, train):
    scores = cross_val_score(
        model,
        train["text"],
        train["label"],
        groups=train["family_id"],
        scoring=make_scorer(f1_score, labels=LABELS, average="macro", zero_division=0),
        cv=StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED),
        error_score="raise",
    )
    return scores


def select_candidate(scores):
    best = "word" if scores["word"] >= scores["character"] else "character"
    return best if scores[best] > scores["majority"] else None


def evaluate(expected, predicted) -> tuple[dict, ndarray]:
    scores = f1_score(expected, predicted, labels=LABELS, average=None, zero_division=0)
    metrics = {
        "f1_macro": float(scores.mean()),
        "accuracy": float(accuracy_score(expected, predicted)),
        **{
            f"f1_{label}": float(score)
            for label, score in zip(LABELS, scores, strict=True)
        },
    }
    matrix = confusion_matrix(expected, predicted, labels=LABELS)
    return metrics, matrix
