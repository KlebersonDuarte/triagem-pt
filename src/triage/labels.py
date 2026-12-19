from enum import StrEnum, unique


@unique
class ComplaintLabel(StrEnum):
    BILLING = "billing"
    DELIVERY = "delivery"
    DEFECT = "defect"
    ACCESS = "access"
    CANCELLATION = "cancellation"
