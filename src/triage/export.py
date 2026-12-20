"""Export a verified local MLflow run for inference."""

import argparse
import json
import re
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from mlflow import MlflowClient

from triage.api import load_model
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
        # Readers keep using the previous version until the pointer is replaced.
        artifact.replace(target / artifact.name)
        pointer.replace(target / pointer.name)
    print(f"Model exported to {target} ({model_id}).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id", help="Local MLflow run ID")
    export_model(Path.cwd(), parser.parse_args().run_id)
