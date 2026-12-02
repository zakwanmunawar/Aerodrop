
import json
import time
from pathlib import Path
from collections import Counter

import numpy as np
import onnxruntime as ort

model = Path(__file__).parent / "best.onnx"

assert model.exists(), f"Missing model: {model}"

ort.preload_dlls(directory="")

options = ort.SessionOptions()
options.enable_profiling = True

session = ort.InferenceSession(
    str(model),
    sess_options=options,
    providers=[
        ("CUDAExecutionProvider", {"device_id": 0}),
        "CPUExecutionProvider"
    ]
)

# Prevent automatic retry on CPU if a provider fails.
session.disable_fallback()

inp = session.get_inputs()[0]
print("Input:", inp.name, inp.shape)
print("Session providers:", session.get_providers())

shape = [
    dim if isinstance(dim, int) and dim > 0
    else (3 if i == 1 else 640 if i > 1 else 1)
    for i, dim in enumerate(inp.shape)
]

x = np.random.rand(*shape).astype(np.float32)

# Warm-up
for _ in range(10):
    session.run(None, {inp.name: x})

# Benchmark
latencies = []

for _ in range(50):
    start = time.perf_counter()
    session.run(None, {inp.name: x})
    latencies.append((time.perf_counter() - start) * 1000)

print("\n--- BENCHMARK ---")
print(f"Mean: {np.mean(latencies):.2f} ms")
print(f"Median: {np.median(latencies):.2f} ms")
print(f"P95: {np.percentile(latencies, 95):.2f} ms")
print(f"FPS: {1000 / np.mean(latencies):.2f}")

# Inspect actual execution
profile = session.end_profiling()

with open(profile, encoding="utf-8") as f:
    events = json.load(f)

counts = Counter(
    e.get("args", {}).get("provider")
    for e in events
    if e.get("cat") == "Node"
    and e.get("args", {}).get("provider")
)

print("\n--- EXECUTION PROFILE ---")
print(dict(counts))
print("CUDA nodes:", counts["CUDAExecutionProvider"])
print("CPU nodes:", counts["CPUExecutionProvider"])

if counts["CUDAExecutionProvider"] > 0:
    print("\nCUDA EXECUTION VERIFIED")
else:
    print("\nCUDA EXECUTION NOT VERIFIED")
