import pytest

from triage.labels import ComplaintLabel


def test_label_contract():
    assert [str(label) for label in ComplaintLabel] == [
        "billing",
        "delivery",
        "defect",
        "access",
        "cancellation",
    ]


@pytest.mark.parametrize(
    "value", ["", "support", "billing,delivery", "BILLING", " billing "]
)
def test_rejects_invalid_labels(value):
    with pytest.raises(ValueError):
        ComplaintLabel(value)
