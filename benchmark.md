# 🚀 PyTorch CPU vs GPU Matrix Multiplication Benchmark

This script compares the time taken for matrix multiplication on CPU vs GPU (using Apple's Metal Performance Shaders (MPS) if available).

```python
import torch
import time

# Check if MPS (Apple GPU) is available
print(torch.mps.is_available())

# Set device
device = "mps" if torch.cuda.is_available() else "cpu"

# Input matrix dimensions from user
d1 = int(input("Enter dimension 1: "))
d2 = int(input("Enter dimension 2: "))

# Generate random matrices on CPU
cpu_mat_1 = torch.rand(size=(d1, d2))
cpu_mat_2 = torch.rand(size=(d2, d1))

# CPU matrix multiplication timing
start_time = time.time()
result_cpu = torch.matmul(cpu_mat_1, cpu_mat_2)
cpu_time = time.time() - start_time
print(f"CPU matrix multiplication time: {cpu_time:.4f} seconds")

# Move matrices to GPU (if available)
gpu_mat_1 = cpu_mat_1.to(device)
gpu_mat_2 = cpu_mat_2.to(device)

# GPU matrix multiplication timing
start_time = time.time()
result_gpu = torch.matmul(gpu_mat_1, gpu_mat_2)
gpu_time = time.time() - start_time
print(f"GPU matrix multiplication time: {gpu_time:.4f} seconds")

# Speedup comparison
print("\nSpeedup (CPU time / GPU time):", cpu_time / gpu_time)

## 🖨️ Sample Output

```
True
Enter dimension 1: 
Enter dimension 2: 3000
CPU matrix multiplication time: 0.1782 seconds
GPU matrix multiplication time: 0.0415 seconds

Speedup (CPU time / GPU time): 4.29
```

---

> **Note**: Actual speedup may vary based on:
> - Matrix dimensions
> - Hardware (CPU vs Apple M1/M2 GPU or CUDA)
> - PyTorch version and backend
```
