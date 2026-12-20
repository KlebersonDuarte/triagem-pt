import json
import sys

import pandas as pd
import pytest

from triage.data import SOURCE, build, main, manifest, prepare, text_hash, verify
from triage.labels import ComplaintLabel


@pytest.fixture
def samples():
    return prepare(SOURCE)


@pytest.fixture
def families():
    return pd.read_csv(SOURCE, dtype=str, keep_default_na=False)


def test_split_contract(samples):
    assert len(samples) == 200
    assert samples["sample_id"].is_unique
    assert samples["text_hash"].is_unique
    assert samples["family_id"].str.fullmatch("[a-f0-9]{16}").all()
    assert samples.groupby("family_id").size().eq(2).all()
    assert samples.groupby("family_id")["split"].nunique().eq(1).all()
    for label in ComplaintLabel:
        counts = samples.loc[samples["label"] == label, "split"].value_counts()
        assert counts.to_dict() == {"train": 28, "validation": 6, "test": 6}


def test_order_independent_split(tmp_path, samples, families):
    source = tmp_path / "reordered.csv"
    families.iloc[::-1].to_csv(source, index=False)
    pd.testing.assert_frame_equal(prepare(source), samples)


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("family_id", "billing-02", "duplicado"),
        ("family_id", "billing-1", "inválido"),
        ("family_id", "access-99", "incompatível"),
        ("label", "other", "categoria"),
        ("text_a", "  ", "vazio"),
        ("text_a", "...", "vazio"),
        ("text_a", "..a", "vazio"),
        ("text_b", "x" * 5001, "tamanho"),
    ],
)
def test_invalid_family(tmp_path, families, column, value, message):
    families.loc[families["family_id"] == "billing-01", column] = value
    source = tmp_path / "invalid.csv"
    families.to_csv(source, index=False)
    with pytest.raises(ValueError, match=message):
        prepare(source)


@pytest.mark.parametrize("other", ["billing-01", "delivery-01"])
def test_normalized_duplicates(tmp_path, families, other):
    assert text_hash("Não chegou.") == text_hash("  NÃO    CHEGOU!!! ")
    families.loc[families["family_id"] == "billing-01", "text_b"] = "Não chegou."
    families.loc[families["family_id"] == other, "text_a"] = "NAO  chegou!"
    source = tmp_path / "duplicates.csv"
    families.to_csv(source, index=False)
    with pytest.raises(ValueError, match="duplicados"):
        prepare(source)


def test_incomplete_source(tmp_path, families):
    source = tmp_path / "invalid.csv"
    families.drop(columns="text_a").to_csv(source, index=False)
    with pytest.raises(ValueError, match="Colunas"):
        prepare(source)
    families.iloc[:-1].to_csv(source, index=False)
    with pytest.raises(ValueError, match="20 famílias"):
        prepare(source)


def test_repeatable_parquet_and_manifest(tmp_path, samples):
    build(samples, tmp_path)
    original = (tmp_path / "manifest.json").read_bytes()
    build(prepare(SOURCE), tmp_path / "second")
    assert (tmp_path / "second" / "manifest.json").read_bytes() == original
    info = json.loads(original)
    # Uma mudança nas amostras ou na divisão exige nova versão da base.
    assert info["checksum"] == (
        "d80a9e0fa90fa9ca81fb0cae8c8c8600fc6d643829b4858ba07250da80037d2d"
    )
    assert info["version"] == 1
    assert info["seed"] == 42
    assert info["files"]["train.parquet"]["families"] == 70
    assert info["files"]["validation.parquet"]["rows"] == 30
    assert info["files"]["test.parquet"]["labels"] == dict.fromkeys(ComplaintLabel, 6)


@pytest.mark.parametrize("filename", ["manifest.json", "train.parquet"])
def test_detects_modified_file(tmp_path, samples, filename):
    build(samples, tmp_path)
    (tmp_path / filename).write_bytes(b"{}")
    with pytest.raises(ValueError, match="Manifesto"):
        verify(samples, tmp_path)


def test_detects_wrong_partition_even_with_updated_checksum(tmp_path, samples):
    build(samples, tmp_path)
    train = tmp_path / "train.parquet"
    train.write_bytes((tmp_path / "validation.parquet").read_bytes())
    (tmp_path / "manifest.json").write_text(
        json.dumps(manifest(samples, tmp_path)), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="partição train"):
        verify(samples, tmp_path)


def test_check_cli(tmp_path, monkeypatch, capsys):
    args = ["triage.data", "--source", str(SOURCE.resolve()), "--output", str(tmp_path)]
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", args + ["--check"])
    with pytest.raises(SystemExit) as missing:
        main()
    assert missing.value.code == 1
    assert not list(tmp_path.iterdir())
    monkeypatch.setattr(sys, "argv", args)
    main()
    monkeypatch.setattr(sys, "argv", args + ["--check"])
    main()
    assert "Dados verificados" in capsys.readouterr().out
    (tmp_path / "extra.parquet").touch()
    with pytest.raises(SystemExit) as extra:
        main()
    assert extra.value.code == 1
    assert "inesperadas" in capsys.readouterr().err


def test_failed_write_preserves_previous_files(tmp_path, samples, monkeypatch):
    build(samples, tmp_path)
    original = pd.DataFrame.to_parquet

    def fail_on_validation(frame, path, **kwargs):
        if path.name == "validation.parquet":
            raise OSError("Falha simulada")
        original(frame, path, **kwargs)

    monkeypatch.setattr(pd.DataFrame, "to_parquet", fail_on_validation)
    with pytest.raises(OSError, match="simulada"):
        build(samples.iloc[::-1], tmp_path)
    verify(samples, tmp_path)
    assert len(list(tmp_path.iterdir())) == 4
