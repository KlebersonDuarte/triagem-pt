# Security policy

TriagemPT is a local demonstration for synthetic inputs. Keep FastAPI and MLflow bound to loopback. Neither service is configured for untrusted networks. Publishing the source does not require exposing either service.

## Protect data

- Keep credentials in a secret store or local ignored configuration. Never send real complaints, tokens or customer records to the demo, issue tracker or CI.
- Review staged files and generated artifacts before pushing. Ignore rules do not protect files already tracked by Git. Only the reviewed synthetic sample belongs in the repository.
- Use the pinned dependencies and verified model sources. Do not load checkpoints, DVC caches or MLflow artifacts from untrusted sources. A checksum cannot authenticate a file if an untrusted party also supplies its expected hash.
- Keep DVC restricted to the reviewed local dataset. Check new dependency advisories before updating the toolchain or working with external datasets.

## DVC dependency advisory

The isolated DVC toolchain uses [orjson 3.13.0](https://pypi.org/pypi/orjson/3.13.0/json). At review time, PYSEC-2026-4403 through PYSEC-2026-4406 had no published fix. The API environment excludes this dependency. Use only the checked-in synthetic data and trusted local cache. Review changes to pipeline definitions, inputs and dependencies before running DVC on a contributor branch.

Recheck with `pip-audit --no-deps --disable-pip -r dvc-requirements.txt`. Update the constraints when a compatible fix is available and verify the DVC lock and metrics before merging.

## Report a vulnerability

Use GitHub private vulnerability reporting under **Security** when available. Otherwise request a private contact channel from the maintainer without posting exploit details or sensitive information. Include the affected revision and a minimal synthetic reproduction in the private report.
