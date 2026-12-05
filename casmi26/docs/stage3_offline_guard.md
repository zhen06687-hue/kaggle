# Process-level OS network denial for the actual offline rehearsal

`scripts/run_stage3_offline_guard.py` is an optional standalone launcher for the final fresh Python 3.13 GPU ensemble rehearsal. It uses a disposable child and leaves the parent, Jupyter service, host interfaces and namespaces unchanged. No elevated privileges or network namespace setup is required. Missing libseccomp or unsupported kernel verification fails clearly; the launcher does not downgrade to a Python-only claim.

Probe the selected interpreter first, without running inference:

```sh
/root/autodl-tmp/casmi26/release/python313/venv/bin/python \
  scripts/run_stage3_offline_guard.py \
  --proof /root/autodl-tmp/casmi26/release/stage3_offline_guard_probe.json \
  --probe --smoke-import-science --smoke-cuda
```

The child must have exactly one OS thread, no preloaded scientific modules, and no inherited socket descriptors, including AF_UNIX. It installs a native libseccomp default-ALLOW filter returning EPERM for socket/socketpair/connect/bind/listen/accept, send/receive variants and socket operations. It also denies io_uring setup/submission/registration and pidfd_getfd, and rejects unexpected syscall ABIs. Future threads and children inherit the filter. Before any scientific imports or application audit hook, direct **libc** socket calls for AF_INET, AF_INET6 and AF_UNIX, plus connect/socketpair probes, must return EPERM. `/proc/self/status` must show NoNewPrivs=1, Seccomp=2 and an increased Seccomp_filters count. The same native tests run again after execution.

Probe success is `GUARD_SMOKE_PASSED` with `actual_400_assertions_passed: false`. Importing NumPy/Torch afterward and allocating CUDA tensors/GEMM with `--smoke-cuda` verifies compatibility without pretending to execute the competition test. A probe never receives `whole_fresh_process_wall_seconds` or an actual-inference success status.

Run the **actual** prepared bundle with the final production models and current test file:

```sh
/root/autodl-tmp/casmi26/release/python313/venv/bin/python \
  scripts/run_stage3_offline_guard.py \
  --proof /root/autodl-tmp/casmi26/release/stage3_offline_guard_proof.json \
  --bundle-root /root/autodl-tmp/casmi26/release/stage3_bundle \
  --dependency-root /root/autodl-tmp/casmi26/release/python313/venv/lib/python3.13/site-packages \
  --test-path /root/autodl-tmp/casmi26/raw/test.parquet \
  --output-path /root/autodl-tmp/casmi26/release/submission.csv
```

The parent launches a fresh isolated interpreter (`-I`), supplies only pipe/DEVNULL standard streams, and closes other inherited descriptors. The guard helper is loaded without importing the repository `src` package, so its package path cannot bypass the bundle's source snapshot. After filter verification, the child executes the bundle's own `src/inference/stage3_bundle.py` main through `runpy`, using the exact actual paths and `--expected-molecules 400`.

Success requires the newly written application report to confirm Python 3.13, preserved system CUDA Torch, actual `cuda` inference, five-fold ensemble scope, verified system/override module origins, verified bundle hashes, exactly 400 actual test molecules and all ten submission checks. The guarded child independently reads **only the actual test `molecule_id` column**, rereads the produced CSV, repeats the existing ten submission assertions against those IDs, and verifies the native OS filter again. Input test, entrypoint, bundle manifest, application report, and submission hashes bind the proof to this run.

Only then can the separate proof have `status: ACTUAL_400_OS_OFFLINE_INFERENCE_VERIFIED`, `external_guard_verified: true`, `actual_test_inference_executed: true`, and `actual_400_assertions_passed: true`. After the successful child exits, its parent records `whole_fresh_process_wall_seconds`, including interpreter startup, imports, bundle verification, inference, independent CSV replay and child shutdown. Failed or stale runs cannot reuse an old proof or receive this timing field. The observed child PID must equal the verified process PID, with exit code zero.

The application's existing `stage3_offline_inference_report.json` continues to state `network_isolation_verified: false`: it did not establish OS isolation itself. The separately archived `stage3_offline_guard_proof.json` provides the independently measured OS evidence. This implementation and its smoke tests do not themselves constitute a real 400-molecule run, Kaggle submission, or a complete Stage 3 result.
