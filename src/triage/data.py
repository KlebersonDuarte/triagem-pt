"""Preparação reproduzível da base sintética de reclamações."""

import argparse
import json
import re
import unicodedata
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import pyarrow
import sklearn
from sklearn.model_selection import train_test_split

from triage.labels import ComplaintLabel

SEED = 42
VERSION = 1
DATASET_CHECKSUM = "d80a9e0fa90fa9ca81fb0cae8c8c8600fc6d643829b4858ba07250da80037d2d"
SPLITS = ("train", "validation", "test")
SOURCE = Path("data/families.csv")
OUTPUT = Path("data/processed")


def text_hash(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text).casefold()
    normalized = "".join(c for c in normalized if not unicodedata.combining(c))
    words = re.findall(r"[^\W_]+", normalized)
    if len("".join(words)) < 3 or len(text.strip()) > 5000:
        raise ValueError("Texto vazio ou fora do tamanho permitido.")
    return sha256(" ".join(words).encode()).hexdigest()


def prepare(source: Path) -> pd.DataFrame:
    families = pd.read_csv(source, dtype=str, keep_default_na=False)
    if list(families) != ["family_id", "label", "text_a", "text_b"]:
        raise ValueError("Colunas inválidas na fonte.")
    ids = families["family_id"]
    if not ids.is_unique or not ids.str.fullmatch(r"[a-z]+-[0-9]{2}").all():
        raise ValueError("Identificador de família inválido ou duplicado.")
    if families["label"].value_counts().to_dict() != dict.fromkeys(ComplaintLabel, 20):
        raise ValueError("A versão 1 exige 20 famílias por categoria.")
    if not ids.str.rsplit("-", n=1).str[0].eq(families["label"]).all():
        raise ValueError("Categoria incompatível com o identificador de família.")

    # Sorteie as famílias inteiras antes de transformar cada paráfrase em uma linha.
    families = families.sort_values("family_id")
    train, reserved = train_test_split(
        families, test_size=0.30, stratify=families["label"], random_state=SEED
    )
    validation, test = train_test_split(
        reserved, test_size=0.50, stratify=reserved["label"], random_state=SEED
    )
    for split, group in zip(SPLITS, (train, validation, test), strict=True):
        families.loc[group.index, "split"] = split

    families["family_id"] = ids.map(lambda key: sha256(key.encode()).hexdigest()[:16])
    samples = families.melt(
        id_vars=["family_id", "label", "split"], var_name="variant", value_name="text"
    )
    samples["text"] = samples["text"].str.strip()
    samples["text_hash"] = samples["text"].map(text_hash)
    if not samples["text_hash"].is_unique:
        raise ValueError("Há textos duplicados após normalização.")
    samples["sample_id"] = samples["family_id"] + "-" + samples.pop("variant").str[-1]
    samples["dataset_id"] = f"complaints-pt-br-v{VERSION}"
    return samples.sort_values("sample_id").reset_index(drop=True).astype("str")


def manifest(samples: pd.DataFrame, output: Path, source: Path = SOURCE) -> dict:
    canonical = samples.to_csv(index=False, lineterminator="\n").encode()
    files = {}
    for split, group in samples.groupby("split"):
        path = output / f"{split}.parquet"
        files[path.name] = {
            "sha256": sha256(path.read_bytes()).hexdigest(),
            "rows": len(group),
            "fraction": len(group) / len(samples),
            "families": group["family_id"].nunique(),
            "labels": group["label"].value_counts().to_dict(),
        }
    return {
        "dataset_id": samples["dataset_id"].iat[0],
        "domain": "complaints-pt-br",
        "version": VERSION,
        "created_at": "2026-12-19",
        "source": "TriagemPT synthetic families",
        "source_sha256": sha256(
            source.read_text(encoding="utf-8").encode()
        ).hexdigest(),
        "libraries": {
            "pandas": pd.__version__,
            "pyarrow": pyarrow.__version__,
            "scikit-learn": sklearn.__version__,
        },
        "license": "NOASSERTION",
        "seed": SEED,
        "checksum": sha256(canonical).hexdigest(),
        "files": files,
    }


def verify(samples: pd.DataFrame, output: Path, source: Path = SOURCE) -> None:
    stored = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    if stored != manifest(samples, output, source):
        raise ValueError("Manifesto ou arquivos divergentes da base esperada.")
    if {p.name for p in output.glob("*.parquet")} != set(stored["files"]):
        raise ValueError("Partições Parquet inesperadas.")
    for split in SPLITS:
        actual = pd.read_parquet(output / f"{split}.parquet", engine="pyarrow")
        expected = samples.loc[samples["split"] == split].reset_index(drop=True)
        if not actual.equals(expected):
            raise ValueError(f"Dados divergentes na partição {split}.")


def build(samples: pd.DataFrame, output: Path, source: Path = SOURCE) -> None:
    output.mkdir(parents=True, exist_ok=True)
    if any(p.stem not in SPLITS for p in output.glob("*.parquet")):
        raise ValueError("Partições Parquet inesperadas.")
    with TemporaryDirectory(dir=output) as directory:
        stage = Path(directory)
        for split, group in samples.groupby("split"):
            group.to_parquet(stage / f"{split}.parquet", engine="pyarrow", index=False)
        payload = json.dumps(manifest(samples, stage, source), indent=2, sort_keys=True)
        (stage / "manifest.json").write_text(
            payload + "\n", encoding="utf-8", newline="\n"
        )
        verify(samples, stage, source)
        # Publicar o manifesto por último permite detectar uma cópia interrompida.
        for split in SPLITS:
            path = stage / f"{split}.parquet"
            path.replace(output / path.name)
        (stage / "manifest.json").replace(output / "manifest.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verificar sem regravar")
    parser.add_argument("--source", type=Path, default=SOURCE, help="CSV de famílias")
    parser.add_argument("--output", type=Path, default=OUTPUT, help="Pasta de saída")
    args = parser.parse_args()
    try:
        samples = prepare(args.source)
        if args.check:
            verify(samples, args.output, args.source)
        else:
            build(samples, args.output, args.source)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Falha na preparação dos dados: {error}\n")
    print("Dados verificados em", args.output)
    print(pd.crosstab(samples["label"], samples["split"])[list(SPLITS)])


if __name__ == "__main__":
    main()
