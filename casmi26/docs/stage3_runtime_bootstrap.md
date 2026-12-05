# Remote Python 3.13 CPU runtime bootstrap

`prepare_stage3_runtime.py` installs a separate portable interpreter and the already audited CPU wheel closure under `/root/autodl-tmp/casmi26/release/python313/`. It never copies the controller's glibc 2.41 interpreter, writes system Python, installs CUDA packages, or changes the active training environment. Artifact caches and temporary files stay under `/root/autodl-tmp/.cache/casmi26-python313/`; child environments retain the configured HTTP proxies and bypass them for the temporary loopback archive server.

The concrete specification prepared for this run is `/workspace/stage3-offline-runtime/remote_runtime_spec.json`, SHA-256 `b64b6980bbded993791fb30066224818e6e6ed9165ff6ad7a2b44ebd1457c412`. It binds 18 wheels (451,856,560 bytes) to `reports/stage3-20261204-continuation/offline_runtime.json`, rechecks their exact filenames, byte counts and hashes against PyPI JSON or the official CPU Torch index, and pins these portable bootstrap artifacts:

- uv 0.13.9 manylinux 2.17 x86_64 wheel: 17,606,939 bytes; SHA-256 `d7f459fe4fd247d830351c75686d3996ace3c6f3f728eb0e85a30b7ada0cef19`.
- CPython 3.13.5, python-build-standalone release 20250723, Linux x86_64 GNU `install_only_stripped` archive: 35,452,245 bytes; SHA-256 `f7ac16748be2674ec14df532a3e48d0c6f215017b537f14ca3feb837dbe86292` from the official GitHub release asset digest.

Upload only the small script and specification to the existing remote checkout/release directory. The controller can queue acquisition independently of training:

```sh
python /root/autodl-tmp/casmi26/repo/casmi26/scripts/prepare_stage3_runtime.py \
  --spec /root/autodl-tmp/casmi26/release/remote_runtime_spec.json \
  --root /root/autodl-tmp/casmi26 \
  --acquire-only --allow-missing --artifact-timeout-seconds 180
```

The exact checkout prefix can be adjusted to the current checkout. A missing or blocked download produces `release/python313/upload_requests.json`, listing only the public archives/wheels still needed, their exact SHA-256 values, byte counts and persistent destination paths. `--allow-missing` is restricted to acquisition mode so this diagnostic phase can finish without aborting unrelated training. It does not claim that the runtime exists. Reuse the local 18 verified wheels for these fallback uploads; acquire the two small verified uv/CPython archives if they alone are missing. Never upload the controller interpreter or its virtual environment.

After all assets are available, queue the same command without acquisition flags; `--offline` can then prohibit further public downloads:

```sh
python /root/autodl-tmp/casmi26/repo/casmi26/scripts/prepare_stage3_runtime.py \
  --spec /root/autodl-tmp/casmi26/release/remote_runtime_spec.json \
  --root /root/autodl-tmp/casmi26 --offline
```

The script extracts only the verified uv executable, confirms uv selects the exact pinned Python archive, and supplies that previously hashed archive through a short-lived loopback-only mirror to `uv python install --no-bin --install-dir ...`. It explicitly selects this managed interpreter for the private venv. Wheel installation uses `--offline --no-index --only-binary :all: --require-hashes`, the complete exact pins, and the private venv interpreter. Existing venvs with another base are rejected without clearing them. A quick fresh Python 3.13 worker checks native imports, package versions and origins, CPU-only Torch, RDKit 2026.03.3, Numba numerical JIT, and in-memory Arrow/Parquet operations with Python socket creation blocked. No neural training or full test inference is performed by bootstrap.

Success writes `release/python313/runtime_report.json` with `PYTHON313_CPU_RUNTIME_READY`, the actual interpreter, base prefix, host libc, installed versions and source digests. Use `release/python313/venv/bin/python` for the later 400-molecule inference rehearsal and `release/python313/wheels` as the bundle wheelhouse. Actual test inference remains false until that later run; external/container network isolation remains unverified by this bootstrap.
