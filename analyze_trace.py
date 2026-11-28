import torch
from torch.profiler import profile, ProfilerActivity

trace_file = "baseline_trace.json"

print("Analyzing GPU Trace...")
print("Trace file:", trace_file)

print("\nOpen this trace in Perfetto:")
print("https://ui.perfetto.dev/")

print("\nTrace analysis file is ready.")
