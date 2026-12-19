"""Treina e compara modelos locais no experimento TriagemPT."""

import subprocess
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import mlflow
import mlflow.sklearn
import numpy as np
from matplotlib.figure import Figure
from sklearn.metrics import ConfusionMatrixDisplay

from triage.data import OUTPUT
from triage.training import (
    LABELS,
    candidates,
    cross_validate_families,
    evaluate,
    load_splits,
    select_candidate,
)

EXPERIMENT = "TriagemPT"


def log_matrix(matrix) -> None:
    fig = Figure(figsize=(8, 6), layout="constrained")
    ax = fig.subplots()
    ConfusionMatrixDisplay(matrix, display_labels=LABELS).plot(
        ax=ax, cmap="Blues", colorbar=False, values_format="d", xticks_rotation=25
    )
    ax.set(title="Validação por assunto", xlabel="Previsão", ylabel="Categoria real")
    mlflow.log_figure(fig, "confusion_matrix.png")
    mlflow.log_dict(
        {"labels": LABELS, "rows": matrix.tolist()}, "confusion_matrix.json"
    )


def train_one(name, model, train, validation, tags):
    with mlflow.start_run(run_name=name, tags=tags) as run:
        params = {
            "train_rows": len(train),
            "validation_rows": len(validation),
            "features": "text",
        }
        if name == "majority":
            params["strategy"] = model.strategy
        else:
            vectorizer = model.named_steps["tfidf"]
            classifier = model.named_steps["classifier"]
            params.update(
                analyzer=vectorizer.analyzer,
                ngram_range=vectorizer.ngram_range,
                class_weight=classifier.class_weight,
                C=classifier.C,
                seed=classifier.random_state,
                max_iter=classifier.max_iter,
            )
        mlflow.log_params(params)
        scores = cross_validate_families(model, train)
        for fold, score in enumerate(scores, start=1):
            mlflow.log_metric("fold_f1_macro", float(score), step=fold)
        mlflow.log_metrics(
            {"cv_f1_mean": float(scores.mean()), "cv_f1_std": float(scores.std())}
        )
        start = perf_counter()
        model.fit(train["text"], train["label"])
        elapsed = perf_counter() - start
        predicted = model.predict(validation["text"])
        metrics, matrix = evaluate(validation["label"], predicted)
        mlflow.log_metrics({**metrics, "fit_seconds": elapsed})
        log_matrix(matrix)
        saved = mlflow.sklearn.log_model(
            model,
            name=name,
            # O TF-IDF exige um vetor de textos. Uma assinatura tabular gera colunas.
            signature=mlflow.models.infer_signature(
                train["text"].to_numpy(dtype=str), train["label"].to_numpy(dtype=str)
            ),
            serialization_format="skops",
            pip_requirements=mlflow.sklearn.get_default_pip_requirements(
                include_cloudpickle=False, include_skops=True
            ),
        )
        restored = mlflow.sklearn.load_model(saved.model_uri)
        generic = mlflow.pyfunc.load_model(saved.model_uri)
        batch = validation["text"].to_numpy(dtype=str)
        if (
            not np.array_equal(restored.predict(validation["text"]), predicted)
            or not np.array_equal(generic.predict(batch), predicted)
            or not np.array_equal(model.classes_, restored.classes_)
            or not np.allclose(
                model.predict_proba(validation["text"]),
                restored.predict_proba(validation["text"]),
            )
        ):
            raise RuntimeError("As previsões mudaram após recarregar o modelo.")
        mlflow.set_tags(
            {
                "reload": "verified",
                "pyfunc_reload": "verified",
                "model_uri": saved.model_uri,
            }
        )
        print(
            f"{name} | F1 macro {metrics['f1_macro']:.4f} | "
            f"acurácia {metrics['accuracy']:.4f} | {run.info.run_id}",
            flush=True,
        )
        return metrics["f1_macro"]


def compare(root: Path, commit: str, *, dirty: bool) -> dict[str, float]:
    train, validation, info = load_splits(root / OUTPUT)
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        artifacts = (root / "mlruns" / EXPERIMENT).as_uri()
        mlflow.create_experiment(EXPERIMENT, artifact_location=artifacts)
    mlflow.set_experiment(EXPERIMENT)
    tags = {
        "comparison_id": uuid4().hex,
        "dataset_id": info["dataset_id"],
        "dataset_checksum": info["checksum"],
        "git_commit": commit,
        "git_dirty": str(dirty).lower(),
        "evaluation_split": "validation",
    }
    return {
        name: train_one(name, model, train, validation, tags)
        for name, model in candidates().items()
    }


def main() -> None:
    root = Path(
        subprocess.check_output(
            ["git", "rev-parse", "--show-toplevel"], text=True
        ).strip()
    )
    mlflow.set_tracking_uri(f"sqlite:///{root.as_posix()}/mlflow.db")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"]))
    scores = compare(root, commit, dirty=dirty)
    best = select_candidate(scores)
    if best is None:
        raise SystemExit("Nenhum candidato superou a referência.")
    print(f"Melhor candidato na validação: {best}. Sem promoção automática.")


if __name__ == "__main__":
    main()
