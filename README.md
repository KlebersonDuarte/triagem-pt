# TriagemPT

Classify a Brazilian Portuguese complaint into one of five topics with a local scikit-learn classifier. The API suggests a label for human review. It always selects a class, even when the request is ambiguous or outside the training domain.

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
