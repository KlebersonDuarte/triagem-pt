from hashlib import sha256

import httpx
import pytest

from triage import bert_source


def test_checkpoint_digest_covers_tokenizer_and_weights(tmp_path):
    path = tmp_path / "model.safetensors"
    path.write_bytes(b"one")
    original = bert_source.checkpoint_digest(tmp_path)
    (tmp_path / "vocab.txt").write_bytes(b"tokens")
    updated = bert_source.checkpoint_digest(tmp_path)
    assert original != updated
    path.write_bytes(b"two")
    assert bert_source.checkpoint_digest(tmp_path) != updated


def test_prediction_digest_detects_changed_order():
    assert bert_source.prediction_digest(["access", "billing"]) != (
        bert_source.prediction_digest(["billing", "access"])
    )


def test_offline_missing_or_altered_weights_fail_closed(tmp_path, monkeypatch):
    monkeypatch.setattr(
        bert_source, "FILES", {"weights.bin": sha256(b"ok").hexdigest()}
    )
    with pytest.raises(FileNotFoundError):
        bert_source.prepare(tmp_path)
    path = tmp_path / "weights.bin"
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        bert_source.prepare(tmp_path, download=True)
    assert path.read_bytes() == b"changed"


def test_unverified_download_is_never_installed(tmp_path, monkeypatch):
    monkeypatch.setattr(
        bert_source, "FILES", {"weights.bin": sha256(b"ok").hexdigest()}
    )
    with httpx.Client(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, content=b"corrupt")
        )
    ) as client:
        monkeypatch.setattr(bert_source.httpx, "stream", client.stream)
        with pytest.raises(ValueError, match="checksum"):
            bert_source.prepare(tmp_path, download=True)
    assert not list(tmp_path.iterdir())


def test_verified_local_input_needs_no_network(tmp_path, monkeypatch):
    monkeypatch.setattr(
        bert_source, "FILES", {"weights.bin": sha256(b"ok").hexdigest()}
    )
    (tmp_path / "weights.bin").write_bytes(b"ok")
    bert_source.prepare(tmp_path)
