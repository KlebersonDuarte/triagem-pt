"""Export a verified local MLflow run for inference."""

import argparse
import json
import re
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from mlflow import MlflowClient

from triage.api import Metadata, load_model
from triage.data import DATASET_CHECKSUM


def export_model(root: Path, run_id: str) -> None:
    client = MlflowClient(tracking_uri=f"sqlite:///{root.as_posix()}/mlflow.db")
    run = client.get_run(run_id)
    tags = run.data.tags
    uri = tags.get("model_uri", "")
    if (
        run.info.status != "FINISHED"
        or run.info.run_name not in {"word", "character"}
        or tags.get("reload") != "verified"
        or tags.get("pyfunc_reload") != "verified"
        or tags.get("dataset_checksum") != DATASET_CHECKSUM
        or tags.get("evaluation_split") != "validation"
        or not re.fullmatch(r"models:/m-[0-9a-f]{32}", uri)
    ):
        raise ValueError("Select a verified TriagemPT classifier run.")
    model_id = uri.removeprefix("models:/")
    if client.get_logged_model(model_id).source_run_id != run_id:
        raise ValueError("Model does not belong to the selected run.")
    source = root / "mlruns" / "TriagemPT" / "models" / model_id / "artifacts"
    payload = (source / "model.skops").read_bytes()
    metadata = {
        "name": run.info.run_name,
        "version": model_id,
        "domain": "complaints-pt-br",
        "macro_f1": run.data.metrics["f1_macro"],
        "sha256": sha256(payload).hexdigest(),
    }
    target = root / "model"
    target.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=target) as directory:
        stage = Path(directory)
        artifact = stage / f"{model_id}.skops"
        artifact.write_bytes(payload)
        pointer = stage / "metadata.json"
        pointer.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        load_model(stage)
        active = target / "metadata.json"
        if active.exists():
            _, current = load_model(target)
            if current.version == model_id:
                return
            previous = stage / "previous.json"
            previous.write_text(current.model_dump_json(), encoding="utf-8")
            previous.replace(target / "previous.json")
        artifact.replace(target / artifact.name)
        pointer.replace(active)
    print(f"Model exported to {target} ({model_id}).")


def rollback(root: Path, expected_version: str) -> str:
    folder = root / "model"
    active = folder / "metadata.json"
    current = Metadata.model_validate_json(active.read_bytes())
    if current.version != expected_version:
        raise ValueError(
            "Active version changed. Check the deployment before retrying."
        )
    previous = folder / "previous.json"
    if not previous.is_file():
        raise ValueError("No previous verified export is available.")
    _, restored = load_model(folder, pointer=previous.name)
    if restored.version == current.version:
        raise ValueError("Previous version is already active.")
    previous.replace(active)
    return restored.version


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("run_id", nargs="?", help="Local MLflow run ID")
    action.add_argument(
        "--rollback-from", metavar="VERSION", help="Expected active version"
    )
    args = parser.parse_args()
    if args.rollback_from is not None:
        try:
            version = rollback(Path.cwd(), args.rollback_from)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        print(f"Restored {version}. Restart the API and check readiness.")
    else:
        export_model(Path.cwd(), args.run_id)
