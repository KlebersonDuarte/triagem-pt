import pytest


def test_tokenizer_preserves_local_vocabulary_and_case(tmp_path):
    pytest.importorskip("torch")
    from triage.bertimbau import load_tokenizer

    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "Entrega", "atrasada"]
    (tmp_path / "vocab.txt").write_text("\n".join(vocab), encoding="utf-8")
    tokenizer = load_tokenizer(tmp_path)
    assert tokenizer("Entrega atrasada")["input_ids"] == [2, 5, 6, 3]
    assert tokenizer("entrega")["input_ids"] == [2, 1, 3]


def test_benchmark_rejects_invalid_run_id():
    pytest.importorskip("torch")
    from triage.bert_benchmark import benchmark

    with pytest.raises(ValueError, match="Invalid local run"):
        benchmark("../other")


def test_tiny_bert_updates_weights_and_reloads(tmp_path):
    torch = pytest.importorskip("torch")
    from transformers import BertConfig, BertForSequenceClassification

    from triage.bertimbau import fit, predict
    from triage.training import LABELS

    config = BertConfig(
        vocab_size=32,
        hidden_size=12,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=16,
        num_labels=len(LABELS),
    )
    torch.manual_seed(42)
    model = BertForSequenceClassification(config)
    original = model.bert.embeddings.word_embeddings.weight.detach().clone()
    ids = torch.randint(1, 32, (5, 6))
    inputs = {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
    losses = []
    fit(model, inputs, LABELS, epochs=2, on_epoch=lambda _, loss: losses.append(loss))
    assert len(losses) == 2 and all(loss > 0 for loss in losses)
    assert not torch.equal(original, model.bert.embeddings.word_embeddings.weight)
    assert not model.training
    model.save_pretrained(tmp_path, safe_serialization=True)
    restored = BertForSequenceClassification.from_pretrained(
        tmp_path, local_files_only=True, use_safetensors=True
    )
    assert predict(restored, inputs) == predict(model, inputs)
