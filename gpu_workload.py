import argparse
import torch
from torch.profiler import profile, record_function, ProfilerActivity
from torch.utils.data import DataLoader, TensorDataset

def run_workload(mode="baseline", batches=200, rows=16384, cols=1024):
    device = "cuda"
    print(f"Mode: {mode}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")

    x = torch.randn(rows, cols)
    y = torch.randn(cols, 1)
    dataset = TensorDataset(x)

    if mode == "optimized":
        loader = DataLoader(
            dataset, batch_size=1, pin_memory=True
        )
    else:
        loader = DataLoader(dataset, batch_size=1)

    y = y.to(device)
    torch.cuda.synchronize()

    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        record_shapes=True,
        profile_memory=True
    ) as prof:
        for i, (batch,) in enumerate(loader):
            if i >= batches:
                break

            batch = batch.to(device, non_blocking=(mode == "optimized"))

            with record_function("GPU_Matrix_Multiplication"):
                result = torch.matmul(batch, y)

            if mode == "baseline":
                torch.cuda.synchronize()

    torch.cuda.synchronize()
    print(prof.key_averages().table(
        sort_by="cuda_time_total", row_limit=10
    ))
    prof.export_chrome_trace(f"{mode}_trace.json")
    print(f"{mode}_trace.json saved successfully")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="baseline")
    parser.add_argument("--batches", type=int, default=200)
    args = parser.parse_args()
    run_workload(mode=args.mode, batches=args.batches)
