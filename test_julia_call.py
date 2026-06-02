# import numpy as np
# import qutip as qt
# import time as t
# from new_solver import sesolve_gpu  # adjust filename if needed

# # Define Pauli operators
# sx = qt.sigmax()
# sz = qt.sigmaz()

# # Hamiltonian: spin in magnetic field along x
# H = 0.5 * sx

# # Initial state: spin up along z-axis
# psi0 = qt.basis(2, 0)

# # Time list: simulate from t=0 to t=10 with 100 steps
# tlist = np.linspace(0, 10, 100)

# # Observable: Expectation of sz
# e_ops = [sz]

# # Run the GPU-enhanced Julia RK4 solver
# start_time = t.time()
# result = qt.sesolve(H, psi0, tlist, e_ops=e_ops, options={"store_states": True})
# end_time = t.time() - start_time
# print("qutip time:",end_time)
# # Run the Qutip solver
# start_gpu = t.time()
# result_gpu = sesolve_gpu(H, psi0, tlist, e_ops=e_ops, options={"store_states": True})
# end_gpu = t.time() - start_gpu
# print("gpu time:",end_gpu)
# # Print summary
# print(result_gpu)

# # Print expectation values
# print("Expectation values <sz> over time:")
# print(result_gpu.expect[0])

# # Print final state
# print("\nFinal state from sesolve_gpu:")
# print(result_gpu.final_state)

import qutip as qt
import numpy as np
from new_solver import sesolve_gpu
import time

# System parameters
num_qudits = 6
dim_per_qudit = 4
hilbert_dim = dim_per_qudit ** num_qudits
tlist = np.linspace(0, 1, 100)  # 100 time steps

# Create random initial state
psi0 = qt.rand_ket(hilbert_dim)

# Create a random Hermitian Hamiltonian
np.random.seed(42)
H_matrix = np.random.randn(hilbert_dim, hilbert_dim) + 1j * np.random.randn(hilbert_dim, hilbert_dim)
H_matrix = (H_matrix + H_matrix.conj().T) / 2  # Make it Hermitian
H_qobj = qt.Qobj(H_matrix)

# Time the qutip.sesolve evolution
print("Solving Schrodinger equation with qutip.sesolve...")
start_time = time.time()
result = qt.sesolve(H_qobj, psi0, tlist)
end_time = time.time()
time_qutip = end_time - start_time

# Time the sesolve_gpu evolution
print("Solving Schrodinger equation with sesolve_gpu...")
start_time_gpu = time.time()
result_gpu = sesolve_gpu(H_qobj, psi0, tlist)
end_time_gpu = time.time()
time_gpu = end_time_gpu - start_time_gpu

# Report timing
print(f"Simulation complete. Time taken: {end_time - start_time:.2f} seconds")
print(f"Simulation complete. Time taken: {end_time_gpu - start_time_gpu:.2f} seconds")

print(result)
print(result_gpu)