# Annotation guide

Version 1 contains original synthetic examples in Brazilian Portuguese for demonstrating this project. No customer messages are included. Only the reviewed synthetic CSV and this guide belong in Git. Keep real records outside the checkout. The dataset has the same Apache License 2.0 as the code.

## Choose the primary request

| Label | Include | Boundary |
| --- | --- | --- |
| billing | Charges, invoices, payments, refunds | A request to close a contract goes to cancellation |
| delivery | Delays, tracking, missing or incorrect items | A damaged item belongs to defect |
| defect | Physical damage or product malfunction | Account login issues belong to access |
| access | Login, passwords, verification, permissions | Excludes physical device failures |
| cancellation | End a purchase, subscription or renewal | A disputed charge after cancellation belongs to billing |

Follow the requested action. “Quero cancelar por causa do aumento” requests cancellation. “Corrijam o valor da mensalidade” disputes a charge. Exclude ambiguous complaints, multiple independent actions, fraud reports and personal data. Keep exclusions out of both training and evaluation.

## Maintain the source

Each row in `families.csv` contains a family ID, a label and two paraphrases of the same situation. Preserve the ID and keep both variants together. Never include real names, phone numbers, addresses, identity documents or credentials. Review semantics manually. Automated checks detect malformed data and duplicates after normalization.

Each label has 20 families in version 1. Changing the data requires a new version, release date and reviewed logical checksum in `src/triage/data.py`. Keep the seed independent of evaluation scores. Inspect training examples only after splitting. Reserve the test Parquet for final evaluation. This separation is procedural. The sample size, artificial balance and limited language variety constrain conclusions about real-world performance.
