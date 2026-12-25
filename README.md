# TriagemPT

Classify a Brazilian Portuguese complaint into one of five topics with a local scikit-learn classifier. The API suggests a label for human review. It always selects a class, even when the request is ambiguous or outside the training domain.

Use synthetic inputs only. Review the [security policy](SECURITY.md) before running the data pipeline or sharing artifacts.

| Label | Meaning |
| --- | --- |
| billing | Charges, invoices, payments and refunds |
| delivery | Shipping, tracking and missing or incorrect items |
| defect | Damage or malfunction |
| access | Login, passwords and permissions |
| cancellation | Ending a service or order |

## Run locally

Use PowerShell in the repository root. Install Docker Desktop with Linux containers and uv 0.14.0. With Python installed, run `python -m pip install --user uv==0.14.0` if needed.

If a model is already exported, start Docker Desktop and run `docker compose up -d --build --wait`. Check [health](http://127.0.0.1:8000/health) and [model metadata](http://127.0.0.1:8000/model/info). If you just cloned the project, prepare and export a model first.

```powershell
python -m uv sync --locked --group api
.\.venv\Scripts\python.exe -m triage.data
.\.venv\Scripts\python.exe -m triage.data --check
.\.venv\Scripts\python.exe -m triage.train
```

Copy the run ID printed next to the best validation candidate. Only export a local, verified classifier from this project. Model files and the database stay outside Git.

```powershell
$runId = Read-Host 'Verified MLflow run ID'
.\.venv\Scripts\python.exe -m triage.export $runId
docker compose up -d --build --wait
```

After switching an existing deployment to a new export, run `docker compose restart api`. The server loads the model only at startup. The container runs as a non-root user, with a read-only model directory and port 8000 bound to the local machine. The current configuration is intended for one local user.

## Test your own complaint

**Postman**

1. Choose **Import → Files** and select `postman/TriagemPT.postman_collection.json`. The collection already defines `baseUrl`. No environment, API key or account token is required by the API.
2. Open **TriagemPT → My complaint → Body → raw → JSON**.
3. Replace the example with a short Brazilian Portuguese complaint. Keep the JSON keys and quotes.
4. Click **Send** and look for **200 OK**. Try **Examples** for one case per topic or **Invalid requests** for validation failures.

```json
{"text":"O pedido ainda não chegou"}
```

The current model returns `delivery` with a score around 0.346 for this example. The score is the largest of five estimates. It is uncalibrated and does not guarantee correctness. The response also includes `model_version` and a unique `request_id`. Use synthetic or anonymized examples. The API does not retain complaint text. Your HTTP client can keep a history.

**Swagger UI**

Open [interactive documentation](http://127.0.0.1:8000/docs), expand **POST /predict**, click **Try it out**, edit the request body, then choose **Execute**. Read **Server response → Response body**. FastAPI supplies this interface. The separate MLflow dashboard tracks training.

**PowerShell**

```powershell
$body = @{ text = 'Quero cancelar a assinatura' } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict -ContentType 'application/json; charset=utf-8' -Body ([Text.Encoding]::UTF8.GetBytes($body))
```

The API accepts one string of 3 to 5000 characters after trimming. Send a regular JSON body with Content-Length up to 64 KiB. Errors include `code`, `message` and `request_id`. A 422 indicates invalid fields or text. A 503 indicates the model failed to load.

## Reproduce the checks

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\ruff.exe check .
.\.venv\Scripts\ruff.exe format --check .
.\.venv\Scripts\python.exe tests/smoke_api.py
```

The first three checks run independently of Docker. The last one sends the collection examples directly over HTTP to the running API, checks all five labels and validation failures, and measures 100 sequential requests after ten warmups. These examples are regression checks for the selected classifier. They are separate from the reserved evaluation data.

## Monitor predictions and roll back a local export

Use [GET /metrics](http://127.0.0.1:8000/metrics) or import the current Postman collection and open **Examples → Traffic and drift → Send**. In Swagger UI expand **GET /metrics → Try it out → Execute**. The endpoint reports the loaded version, request count, HTTP status totals and mean processing time for POST /predict. It keeps no text, request IDs or network identifiers. HTTP clients may retain request history.

The first 50 successful predictions after startup form the reference. Each subsequent non-overlapping window of 50 is compared to it by total variation distance for predicted labels and trimmed input lengths (up to 50, 51–150, above 150 characters). A distance of at least 0.30 in either distribution triggers `alert`. This is a demo threshold. `collecting` means fewer than two complete windows. `stable` and `alert` describe the last complete comparison. Errors count toward traffic only. A single worker keeps aggregates in memory. Restarting resets them.

Inspect an alert for traffic changes, validation failures and model changes. An alert alone cannot establish accuracy loss. Never roll back automatically on this signal. To reproduce the alert and recovery without touching the running service, use the isolated test below.

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_api.py -k drift
.\.venv\Scripts\python.exe -m pytest -q tests/test_training.py -k local_comparison
```

The second test trains models in a temporary folder, changes the active export, rejects a stale version and a corrupt previous file, then restores the original and verifies a prediction after restart.

### Manual rollback

Use the full checkout and a single operator. Each distinct verified export retains the old model and a single `model/previous.json` pointer. There is no rollback target after a first export. A repeated export of the same version preserves the previous pointer. Run the following only when you intend to undo an export. Check that the version on disk is the one you intend to replace. The running API reads it only at startup.

```powershell
$active = Get-Content model/metadata.json -Raw | ConvertFrom-Json
$previous = Get-Content model/previous.json -Raw -ErrorAction Stop | ConvertFrom-Json
$active.version
$previous.version
```

```powershell
.\.venv\Scripts\python.exe -m triage.export --rollback-from $active.version
if ($LASTEXITCODE -ne 0) { throw 'Rollback refused' }
docker compose restart api
docker compose up -d --wait
if ($LASTEXITCODE -ne 0) { throw 'Readiness failed' }
$loaded = Invoke-RestMethod http://127.0.0.1:8000/model/info
if ($loaded.version -ne $previous.version) { throw 'Unexpected model version' }
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict -ContentType 'application/json' -Body '{"text":"Quero cancelar a assinatura"}'
```

The command validates the previous bundle before atomically replacing the active pointer. A successful rollback consumes the previous pointer. The restored version must match the response. Keep local MLflow artifacts for recovery if a trusted model needs to be exported again. No model management endpoint is exposed.

## Follow GitHub Actions

1. Open [Actions](https://github.com/KlebersonDuarte/triagem-pt/actions) and choose **TriagemPT CI/CD**. Select the run matching your branch and commit.
2. Click **Validate, train and package**. Expand a step to see its live output. If it fails, open the first red step and read the last error before looking at skipped steps.
3. Open **Summary** to compare validation macro F1 with the mean over five training folds. The winner must beat the frequency baseline and achieve at least 0.80 validation macro F1 on the synthetic dataset. This is a regression check. Production performance remains unknown.
4. On a successful branch push or manual run, download **triagem-pt-api.zip** under **Artifacts** within three days. Pull requests run checks only. For a retry on the same commit use **Re-run jobs**. Manual dispatch requires the workflow to be present on the default branch.

The [workflow](.github/workflows/ci.yml) uses a temporary Linux runner. It verifies the source, trains from the synthetic sample, reloads and exports the winning model, builds the Docker image and sends requests to the running container. The final test partition is never scored. The job does not contact your local MLflow server, deploy to production or change your running API.

The ZIP contains just the API source, Docker configuration, dependency lock, Postman collection and this guide. To run it, extract into a new folder, copy the trusted `model/` directory exported from a full checkout of the same commit, then run `docker compose up -d --build --wait` with port 8000 available. Training and tests require the full checkout. The ZIP excludes the model, training data and MLflow database.

With GitHub CLI authenticated, list the latest executions and follow one in PowerShell.

```powershell
gh run list --limit 5
$runId = Read-Host 'GitHub Actions run ID'
gh run watch $runId --exit-status
gh run view $runId --log-failed
```

To reproduce the training gate locally, run the following after dataset preparation. Omit `--export-selected` to keep the existing local export unchanged. Use a fresh clone for a fully isolated run.

```powershell
.\.venv\Scripts\python.exe -m triage.train --min-f1 0.80 --export-selected
```

## Version data with DVC

Git stores the reviewed synthetic CSV, code, [pipeline](dvc.yaml), [lockfile](dvc.lock) and [aggregate scores](metrics.json). DVC stores three Parquet files and their manifest. MLflow keeps the full experiments locally. The test partition is prepared and verified but excluded from training and scoring.

From a full checkout with the API development environment installed, open PowerShell in the project root. Install DVC once as a separate uv tool. Set the session path each time so pipeline commands use the project interpreter.

```powershell
python -m uv tool install --python 3.11.18 --constraints dvc-requirements.txt dvc==3.67.1
$env:Path = "$PWD\.venv\Scripts;$(python -m uv tool dir --bin);$env:Path"
$env:DVC_NO_ANALYTICS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
dvc dag
dvc repro
python -m triage.data --check
dvc status
dvc metrics show
```

Expect `prepare` followed by `train`. Unchanged stages are skipped. Scores are rounded to six decimals for comparison. To create fresh MLflow runs even when scores already exist, use `dvc repro --force`. It rebuilds the generated files and logs three new runs without changing the model served by Docker. Review pipeline commands before running any unfamiliar revision.

### Keep a local copy outside Git

Check `dvc remote list` first. On a new checkout, configure a local folder once. Only use a directory under your control. The path is saved in ignored `.dvc/config.local`. This copy shares the disk with your checkout and cannot protect against disk loss.

```powershell
dvc remote add --local -d workstation "$HOME\Desktop\Projs\.dvc-storage\triagem-pt"
dvc push
dvc status -c
```

To restore a version, open its Git revision in a separate clean clone, configure the same local remote and run `dvc pull`, then `python -m triage.data --check`. Use `dvc checkout` if the revision is already cached. Avoid overwriting uncommitted changes. With no remote, run `dvc repro` from the reviewed synthetic CSV. The verified DVC copy contains no model files, databases or secrets.

For a new dataset version, follow the [annotation guide](data/README.md) on a new task branch. Update the reviewed version and checksum, then run `dvc repro`, verify the data and inspect `dvc metrics diff` and `git diff`. Push the four outputs to your configured local remote. Commit the source, code, lockfile and metrics together. CI rebuilds the data without your local remote, trains directly to export a temporary model for API checks and fails on unexpected changes to the lockfile or metrics.

## Data and training

See the [annotation guide](data/README.md). The source has 100 distinct situations with two paraphrases each. The preparation step keeps each family together, checks normalized text hashes and writes a manifest with checksums, library versions and split distributions. The seed is 42. Use `--source` and `--output` for experiments on separate copies. Only the verified version is accepted for training.

| Split | Families | Rows | Rows per label |
| --- | ---: | ---: | ---: |
| train | 70 | 140 | 28 |
| validation | 15 | 30 | 6 |
| test | 15 | 30 | 6 |

Only text is a model feature. The label is the target. A frequency baseline competes with balanced logistic regression on word or character TF-IDF features. The pipeline relearns vocabulary in each of five group-aware training folds. The candidate with higher validation macro F1 must beat the baseline. Ties favor words. The final test split stays reserved.

The character model scored 28/30 on synthetic validation, with macro F1 of 0.933 and mean cross-validation F1 of 0.686. A larger, more diverse dataset is needed to estimate real-world quality.

## Monitor training

Run the following in a separate terminal from the project root.

```powershell
.\.venv\Scripts\mlflow.exe server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000 --workers 1
```

Open [MLflow](http://127.0.0.1:5000/) and select **Model training → Experiments → TriagemPT → Runs**. Select the three runs with the same `comparison_id` and click **Compare**. Compare `f1_macro` against `cv_f1_mean`. Each `fold_f1_macro` step represents a different split. Open **Artifacts → confusion_matrix.png** for per-class errors. Rows are actual categories and columns are predictions.

Preserve both `mlflow.db` and `mlruns/TriagemPT/` in place. The API uses only the exported bundle in `model/` and does not need the MLflow server.

## Compare BERTimbau with the baselines

Fine-tune [BERTimbau Base](https://huggingface.co/neuralmind/bert-base-portuguese-cased) locally with PyTorch and Transformers. This optional experiment leaves the DVC pipeline and the API export unchanged. CI tests a tiny randomly initialized BERT on CPU without downloading pretrained weights.

### Windows setup

Use PowerShell in a full checkout with verified data. The GPU recipe targets Windows x64, Python 3.11.18 and an NVIDIA GPU with BF16 and CUDA 13 support. The dedicated environment keeps CUDA out of the API image. The first download requires network access. Review the pinned revision and SHA-256 hashes in [bert_source.py](src/triage/bert_source.py).

```powershell
$env:UV_PROJECT_ENVIRONMENT = '.venv-bert'
python -m uv sync --locked --group api
Remove-Item Env:UV_PROJECT_ENVIRONMENT
python -m uv pip install --python .venv-bert/Scripts/python.exe -r bert-requirements.txt
.\.venv-bert\Scripts\python.exe -m triage.bert_source
.\.venv-bert\Scripts\python.exe -m triage.data --check
```

The download checks all three files. If verification fails, inspect the files and upstream revision before retrying. Training reads local weights only. On a new checkout, first prepare the synthetic dataset with DVC.

### Train and inspect

Start the local MLflow dashboard as described above. Run these commands from the repository root.

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:MLFLOW_ENABLE_TELEMETRY = 'false'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '2'
.\.venv-bert\Scripts\python.exe -m pytest -q
.\.venv-bert\Scripts\python.exe -u -m triage.bertimbau
$runId = Read-Host 'Paste the BERTimbau run ID'
.\.venv-bert\Scripts\python.exe -u -m triage.bert_benchmark $runId
```

Open **Experiments → TriagemPT**. Filter with `tags.comparison_id = 'ID'` using the comparison ID printed at startup. The run ID is a separate identifier for the fine-tuned checkpoint. Select the matching runs and click **Compare**. Compare `cv_f1_mean`, `cv_f1_std`, `f1_macro`, `accuracy` and per-label F1. In the BERTimbau run, `fold_f1_macro` shows the five folds and `train_loss` shows the six final epochs. See **Artifacts → confusion_matrix.png** for mistakes. Keep the weights and tokenizer under `checkpoints/<run_id>/` to repeat the benchmark.

### Results and interpretation

Start from the same pretrained encoder and a new classification head for each grouped fold and the final fit. Use seed 42, six epochs, AdamW at 2e-5 with weight decay 0.01, 10% warmup, linear decay, gradient clipping at 1, dropout 0.2, BF16 autocast, batch size 16 and a 128-token cap. Only the 140 training rows enter fitting and cross-validation. Evaluate on the 30 validation rows. The test partition remains reserved.

| Model | Validation macro F1 | Mean grouped CV F1 | CPU p95 | Serialized size |
| --- | ---: | ---: | ---: | ---: |
| Majority | 0.0667 | 0.0500 | — | — |
| Word TF-IDF | 0.6896 | 0.6099 | — | — |
| Character TF-IDF | 0.9329 | 0.6858 | 0.96 ms | 3.16 MiB |
| BERTimbau | 0.9314 | 0.8222 | 41.84 ms | 415.55 MiB |
| Dynamic INT8 | 0.8446 | — | 51.08 ms | 170.96 MiB |

The local CPU benchmark verifies checkpoint contents and individual predictions. It measures one text at a time including tokenization on an i7-8700K with two PyTorch threads, ten warmups and six passes over all 30 validation texts. Timings exclude HTTP and process startup. Sizes use skops for TF-IDF, safetensors for BERT and a temporary state dictionary for INT8. They describe storage, not RAM usage. The dynamic INT8 variant quantizes linear layers only and has no separate grouped CV or deployed checkpoint. PyTorch marks this quantization API as deprecated. Revalidate it before upgrading.

Keep the character model in the API. BERTimbau improved grouped CV, but both models classified 28 of 30 validation examples correctly. This small synthetic sample cannot establish production quality.

## License

The code is available under the [Apache License 2.0](LICENSE). You may use, change and share it, as long as you keep the license and the [credit to the author](NOTICE). The license also covers the synthetic dataset in [`data/`](data/README.md). BERTimbau is not part of this repository and keeps its own license.
