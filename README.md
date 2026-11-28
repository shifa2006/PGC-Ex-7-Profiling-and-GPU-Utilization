# Experiment 7: Profiling and GPU Utilization

## KLE Technological University

### Aim
To profile a GPU workload, identify performance bottlenecks, and study GPU utilization using PyTorch and CUDA.

## Hardware Requirements
- NVIDIA GeForce RTX 5060 Ti 16GB
- GPU-enabled computer

## Software Requirements
- Python 3.12.10
- PyTorch
- CUDA
- NumPy
- NVIDIA GPU Driver
- Perfetto UI

## Project Structure

```text
Experiment-7-Profiling-and-GPU-Utilization/
│
├── exp8/
│   ├── gpu_workload.py
│   ├── analyze_trace.py
│   ├── baseline_trace.json
│   └── optimized_trace.json
│
├── screenshots/
│   ├── SS1_GPU_Info.png
│   ├── SS2_Python_Version.png
│   ├── SS3_CUDA_Check.png
│   ├── SS4_NumPy_Check.png
│   ├── SS5_GPU_Workload_Code.png
│   ├── SS6_Baseline_Workload_Execution.png
│   ├── SS7_Baseline_Trace_File.png
│   ├── SS8_Baseline_Perfetto_Timeline.png
│   ├── SS9_Trace_Analysis_Code.png
│   ├── SS10_Trace_Analysis_Output.png
│   ├── SS11_Optimized_Workload_Execution.png
│   ├── SS12_Baseline_Optimized_Trace_Files.png
│   └── SS13_Trace_File_Comparison.png
│
└── README.md
```

## Implementation

1. Checked NVIDIA GPU availability using `nvidia-smi`.
2. Verified Python and PyTorch installation.
3. Checked CUDA availability.
4. Executed the baseline GPU workload.
5. Generated the baseline profiler trace.
6. Executed the optimized GPU workload.
7. Generated the optimized profiler trace.
8. Compared the generated trace files.

## Execution Commands

### Baseline

```bash
python gpu_workload.py --mode baseline
```

### Optimized

```bash
python gpu_workload.py --mode optimized
```

### Trace Analysis

```bash
python analyze_trace.py
```

## Output Files

- `baseline_trace.json`
- `optimized_trace.json`

## Results

Both baseline and optimized workload executions were completed, and profiler trace JSON files were generated successfully.

Detailed GPU utilization improvement, idle-gap reduction, and copy-compute overlap have not yet been verified against the complete lab procedure.

## Conclusion

The experiment provided practical experience with GPU workload execution, CUDA availability checking, and profiler trace generation using PyTorch.

## Tools Used

- Python
- PyTorch
- CUDA
- NVIDIA GPU
- Perfetto UI

## University

KLE Technological University
