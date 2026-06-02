import qutip as qt
import numpy as np
import torch
import time
import sesolve_gpu
from rk45a import sesolve_gpu  # <- your GPU version

import qutip as qt
import numpy as np
import time
from rk45a import sesolve_gpu  
import matplotlib.pyplot as plt
# Parameters
qutip_data = [0]
gpu_data = [0]
for i in range(1,13,1):
            dim = 2**i  # Size of the Hilbert space
            tlist = np.linspace(0, 1, 10)
            np.random.seed(42)
            A = np.random.randn(dim, dim) + 1j * np.random.randn(dim, dim)
            H_mat = (A + A.conj().T) / 2
            H = qt.Qobj(H_mat)
            psi0_vec = np.random.randn(dim) + 1j * np.random.randn(dim)
            psi0_vec /= np.linalg.norm(psi0_vec)
            psi0 = qt.Qobj(psi0_vec.reshape((dim, 1)))
            e_ops = [qt.qeye(dim)]
            print("For dimension ", 2**i)
            print("Running qutip.sesolve...")
            start_qutip = time.time()
            res_qutip = qt.sesolve(H, psi0, tlist, e_ops=e_ops, options={"store_final_state": True})
            end_qutip = time.time()
            qutip_time = end_qutip - start_qutip
            qutip_data.append(qutip_time)
            print(f"qutip.sesolve time: {end_qutip - start_qutip:.2f} s")
            print("Running sesolve_gpu...")
            start_gpu = time.time()
            res_gpu = sesolve_gpu(H, psi0, tlist, e_ops=e_ops, options={"store_final_state": True})
            end_gpu = time.time()
            gpu_time = end_gpu - start_gpu
            gpu_data.append(gpu_time)
            print(f"sesolve_gpu time: {end_gpu - start_gpu:.2f} s")

qutip_data = np.array(qutip_data)
gpu_data = np.array(gpu_data)

plt.plot(qutip_data, label="QUTIP")
plt.plot(gpu_data, label="GPU")

plt.ylabel("Time")
plt.xlabel("Dimension")
plt.legend()
plt.grid()
plt.show()


# # start_gpu = time.time()
# tlist = np.linspace(0, 10, 10)  # Time evolution steps
# # end_gpu = time.time()
# # print(f"tlist time: {end_gpu - start_gpu:.2f} s")

# # Generate a random Hermitian Hamiltonian
# # start_gpu = time.time()
# np.random.seed(42)
# # end_gpu = time.time()
# # print(f"seed time: {end_gpu - start_gpu:.2f} s")

# # start_gpu = time.time()
# A = np.random.randn(dim, dim) + 1j * np.random.randn(dim, dim)
# # end_gpu = time.time()
# # print(f"random time: {end_gpu - start_gpu:.2f} s")

# # start_gpu = time.time()
# H_mat = (A + A.conj().T) / 2
# # end_gpu = time.time()
# # print(f"H_mat time: {end_gpu - start_gpu:.2f} s")

# # start_gpu = time.time()
# H = qt.Qobj(H_mat)
# # end_gpu = time.time()
# # print(f"H time: {end_gpu - start_gpu:.2f} s")

# # Random initial state
# psi0_vec = np.random.randn(dim) + 1j * np.random.randn(dim)
# psi0_vec /= np.linalg.norm(psi0_vec)
# psi0 = qt.Qobj(psi0_vec.reshape((dim, 1)))

# # Observable (just use identity to avoid expensive expectations)
# e_ops = [qt.qeye(dim)]

# print("Running qutip.sesolve...")
# start_qutip = time.time()
# res_qutip = qt.sesolve(H, psi0, tlist, e_ops=e_ops, options={"store_final_state": True})
# end_qutip = time.time()
# print(f"qutip.sesolve time: {end_qutip - start_qutip:.2f} s")

# print("Running sesolve_gpu...")
# start_gpu = time.time()
# res_gpu = sesolve_gpu(H, psi0, tlist, e_ops=e_ops, options={"store_final_state": True})
# end_gpu = time.time()
# print(f"sesolve_gpu time: {end_gpu - start_gpu:.2f} s")

# Check fidelity
if res_qutip.final_state == res_gpu.final_state :
    print("nice")
fidelity = qt.metrics.fidelity(res_qutip.final_state, res_gpu.final_state)
print(f"Fidelity: {fidelity:.6f}")
