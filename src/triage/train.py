"""Train and compare local classifiers in the TriagemPT experiment."""

import argparse
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import mlflow
import mlflow.sklearn
import numpy as np
from matplotlib.figure import Figure
from sklearn.metrics import ConfusionMatrixDisplay

from triage.data import OUTPUT
from triage.export import export_model
from triage.training import (
    LABELS,
    candidates,
    cross_validate_families,
    evaluate,
    load_splits,
    select_candidate,
)

EXPERIMENT = "TriagemPT"


@dataclass(frozen=True)
class RunResult:
    run_id: str
    f1_macro: float
    cv_f1_mean: float


def log_matrix(matrix) -> None:
    fig = Figure(figsize=(8, 6), layout="constrained")
    ax = fig.subplots()
    ConfusionMatrixDisplay(matrix, display_labels=LABELS).plot(
        ax=ax, cmap="Blues", colorbar=False, values_format="d", xticks_rotation=25
    )
    ax.set(title="Validation by topic", xlabel="Prediction", ylabel="Actual category")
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
            # TF-IDF expects a 1D string array instead of a table.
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
            raise RuntimeError("Predictions changed after reloading the model.")
        mlflow.set_tags(
            {
                "reload": "verified",
                "pyfunc_reload": "verified",
                "model_uri": saved.model_uri,
            }
        )
        print(
            f"{name} | F1 macro {metrics['f1_macro']:.4f} | "
            f"accuracy {metrics['accuracy']:.4f} | {run.info.run_id}",
            flush=True,
        )
        return RunResult(run.info.run_id, metrics["f1_macro"], float(scores.mean()))


def compare(root: Path, commit: str, *, dirty: bool) -> dict[str, RunResult]:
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


def select_run(results: dict[str, RunResult], minimum: float) -> str:
    best = select_candidate({name: run.f1_macro for name, run in results.items()})
    if best is None:
        raise SystemExit("No candidate beat the baseline.")
    score = results[best].f1_macro
    if not score >= minimum:
        raise SystemExit(f"Validation F1 {score:.4f} is below {minimum:.4f}.")
    return best


def write_metrics(path: Path, results: dict[str, RunResult]) -> None:
    scores = {
        name: {
            "validation_f1_macro": round(run.f1_macro, 6),
            "cv_f1_mean": round(run.cv_f1_mean, 6),
        }
        for name, run in results.items()
    }
    payload = json.dumps(scores, indent=2, sort_keys=True, allow_nan=False)
    path.write_text(payload + "\n", encoding="utf-8", newline="\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--export-selected",
        action="store_true",
        help="Export the winning run to the local model directory.",
    )
    parser.add_argument(
        "--min-f1",
        type=float,
        default=0.0,
        help="Minimum validation macro F1 required for selection.",
    )
    parser.add_argument("--report", type=Path, help="Append a Markdown score table.")
    parser.add_argument("--metrics", type=Path, help="Write reproducible DVC metrics.")
    args = parser.parse_args()
    if not 0 <= args.min_f1 <= 1:
        parser.error("--min-f1 must be between 0 and 1")

    root = Path(
        subprocess.check_output(
            ["git", "rev-parse", "--show-toplevel"], text=True
        ).strip()
    )
    mlflow.set_tracking_uri(f"sqlite:///{root.as_posix()}/mlflow.db")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"]))
    results = compare(root, commit, dirty=dirty)
    if args.report:
        with args.report.open("a", encoding="utf-8") as report:
            print("## Synthetic validation\n", file=report)
            print("| Model | Macro F1 | Mean grouped CV F1 |", file=report)
            print("| --- | ---: | ---: |", file=report)
            for name, run in results.items():
                print(
                    f"| {name} | {run.f1_macro:.4f} | {run.cv_f1_mean:.4f} |",
                    file=report,
                )
            print(
                f"\nRequired macro F1 ≥ {args.min_f1:.2f} and above baseline.",
                file=report,
            )
    best = select_run(results, args.min_f1)
    if args.metrics:
        write_metrics(args.metrics, results)
    print(f"Best validation candidate: {best}. No automatic promotion.")
    if args.export_selected:
        export_model(root, results[best].run_id)


if __name__ == "__main__":
    main()
