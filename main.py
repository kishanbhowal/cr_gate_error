
import torch

print(torch.mps.is_available())
device = "mps" if torch.cuda.is_available() else "cpu"

import time 

d1 = int(input("Enter dimension 1: "))
d2 = int(input("Enter dimension 2: "))

cpu_mat_1 = torch.rand(size=(d1,d2))
cpu_mat_2 = torch.rand(size=(d2,d1))

start_time = time.time()
result_cpu = torch.matmul(cpu_mat_1, cpu_mat_2)
cpu_time = time.time()- start_time

print(f"CPU matrix multiplication time: {cpu_time: 4f} seconds")

gpu_mat_1 = cpu_mat_1.to(device)
gpu_mat_2 = cpu_mat_2.to(device)

start_time = time.time()
result_gpu = torch.matmul(gpu_mat_1, gpu_mat_2)
gpu_time = time.time()- start_time

print(f"GPU matrix multiplication time: {gpu_time: 4f} seconds")

#Compare results

print("\n Speedup cpu_time vs gpu_time :", cpu_time/gpu_time)
