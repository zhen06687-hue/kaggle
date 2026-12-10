"""Measure device activity in the unchanged 30-molecule production pipeline."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import tempfile

DEVICE_ACTIVITY = frozenset({
    "kernel", "gpu_memcpy", "gpu_memset", "cuda_runtime", "cuda_driver",
})


def duration_by_union(events):
    intervals = []
    for event in events:
        if event.get("cat") not in DEVICE_ACTIVITY or event.get("ph") != "X":
            continue
        start, duration = float(event["ts"]), float(event["dur"])
        if not math.isfinite(start) or not math.isfinite(duration) or duration < 0:
            raise ValueError("Invalid CUDA activity timing")
        if duration:
            intervals.append((start, start + duration))
    intervals.sort()
    elapsed = 0.
    boundary = -math.inf
    for start, end in intervals:
        elapsed += max(0., end - max(start, boundary))
        boundary = max(boundary, end)
    return elapsed / 1_000_000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--test-parquet", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--timing-receipt", type=Path, required=True)
    args = parser.parse_args()

    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from clean_pipeline import load_pipeline, read_groups

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA device is required for activity profiling")
    pipeline = load_pipeline(args.config)
    original_predict = pipeline.predict
    activity_seconds = []
    activity_events = 0

    with tempfile.TemporaryDirectory(prefix="casmi26_cuda_activity_") as directory:
        trace = Path(directory) / "current_query.json"

        def predict_with_activity(*arguments, **keywords):
            nonlocal activity_events
            torch.cuda.synchronize()
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as profile:
                prediction = original_predict(*arguments, **keywords)
                torch.cuda.synchronize()
            profile.export_chrome_trace(str(trace))
            events = json.loads(trace.read_text(encoding="utf-8"))["traceEvents"]
            activity_seconds.append(duration_by_union(events))
            activity_events += sum(event.get("cat") == "kernel" for event in events)
            return prediction

        pipeline.predict = predict_with_activity
        pipeline.run(read_groups(args.test_parquet), args.output_dir, max_molecules=30)

    if len(activity_seconds) < 30 or not activity_events or sum(activity_seconds) <= 0:
        raise RuntimeError("CUDA profiling did not capture complete inference work")
    report = {
        "method": "CUPTI CUDA kernel, transfer and driver/runtime interval union within each query",
        "profiled_query_calls": len(activity_seconds),
        "recorded_kernel_events": activity_events,
        "activity_seconds_by_query_call": activity_seconds,
        "cuda_activity_seconds": sum(activity_seconds),
    }
    with args.timing_receipt.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
