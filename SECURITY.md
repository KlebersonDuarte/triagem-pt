# Security policy

TriagemPT is a local demonstration for synthetic inputs. Keep FastAPI and MLflow bound to loopback. Neither service is configured for untrusted networks. Publishing the source does not require exposing either service.

## Protect data

- Keep credentials in a secret store or local ignored configuration. Never send real complaints, tokens or customer records to the demo, issue tracker or CI.
- Review staged files and generated artifacts before pushing. Ignore rules do not protect files already tracked by Git. Only the reviewed synthetic sample belongs in the repository.
- Use the pinned dependencies and verified model sources. Do not load checkpoints, DVC caches or MLflow artifacts from untrusted sources. A checksum cannot authenticate a file if an untrusted party also supplies its expected hash.
- Keep DVC restricted to the reviewed local dataset. Check new dependency advisories before updating the toolchain or working with external datasets.

## Dependency advisories

The isolated DVC toolchain no longer installs orjson, whose releases through 3.13.0 are affected by PYSEC-2026-4403 through PYSEC-2026-4406. Since dvc-data 3.18.5 and sqltrie 0.13.0, DVC uses [meteorjson](https://github.com/trailofbits/meteorjson), a temporary fork maintained by Trail of Bits until May 31, 2027. Follow the DVC releases for a replacement before that date. The API environment excludes both packages.

Matplotlib requires Pillow, and releases through 13.0.0 are affected by [GHSA-rr9w-vmjp-9cg9](https://github.com/advisories/GHSA-rr9w-vmjp-9cg9). At review time no fixed release was available. The flaw needs an `ImageMath` operation on a crafted image. This project never calls `ImageMath` or opens images, and the API environment excludes Pillow. Update `uv.lock` when a fixed release is available, then run `dvc repro` to refresh `dvc.lock`.

Use only the checked-in synthetic data and trusted local cache. Review changes to pipeline definitions, inputs and dependencies before running DVC on a contributor branch. Recheck the DVC toolchain with `pip-audit --no-deps --disable-pip -r dvc-requirements.txt`, and verify the DVC lock and metrics before merging an update.

## Report a vulnerability

Use GitHub private vulnerability reporting under **Security** when available. Otherwise request a private contact channel from the maintainer without posting exploit details or sensitive information. Include the affected revision and a minimal synthetic reproduction in the private report.
