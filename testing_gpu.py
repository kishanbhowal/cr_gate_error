import numpy as np
import qutip as qt
import matplotlib.pyplot as plt
import time

# import new 
# from new import *
# import trying_mps
# from trying_mps import *
import sesolve_gpu_odeint as ssg
from sesolve_gpu_odeint import *
# import trying_odeint as ssg
# from trying_odeint import *
import types
# Parameters
omega = 1.0  # Hamiltonian strength
H = omega * qt.sigmax()  # H = ω * σx
#print("This is H", H)

# Initial state |0⟩
psi0 = qt.basis(2, 1)
#print(psi0)

# Time points
tlist = np.linspace(0, 10, 20)
#print("time wala list", tlist)

# Observable: Pauli Z (measures population in |0⟩ vs |1⟩)
e_op = [qt.sigmaz()]
#print(e_op)


# Solve the time-dependent Schrödinger equation
# result_qutip = qt.sesolve(H, psi0, tlist, e_op, options={"store_states" : True})
# print("this works")
# result_gpu = sesolve_gpu(H, psi0, tlist, e_op, options={"store_states" : True})
# print("this works too")




# Configuration
n_qubits = 5        # Number of qubits (increase for larger systems)
n_levels = 3        # Levels per qubit (qudits)
dim = n_levels ** n_qubits
tlist = np.linspace(0, 5, 200)

print(f"Total Hilbert space dimension: {dim}")

# Define basis and identity
basis0 = qt.basis(n_levels, 0)
basis1 = qt.basis(n_levels, 1)
identity = qt.qeye(n_levels)

# Initial state: tensor product of all 0s
psi0 = qt.tensor([basis0] * n_qubits)

# Build a dummy Hamiltonian: sum of Z-type operators
def create_operator(op, target, N):
    """Places single-qudit operator at position target in N-body system"""
    op_list = [identity] * N
    op_list[target] = op
    return qt.tensor(op_list)

# Use qutrit Pauli-Z generalization (diag elements)
Z = qt.Qobj(np.diag([1, 0, -1]), dims=[[n_levels], [n_levels]])
H = sum(create_operator(Z, i, n_qubits) for i in range(n_qubits))

# Start timing
start_time = time.time()

#Solve the Schrödinger equation
result = sesolve_gpu(H, psi0, tlist)
# result = 
# End timing
end_time = time.time()
elapsed = end_time - start_time
print(f"\n Time taken by qutip.sesolve: {elapsed:.3f} seconds")

# Plot populations of first 5 basis states
probs = [np.abs(result.expect[0][t])**2 if result.expect else np.abs(state.full()[0][0])**2 for t, state in enumerate(result.states)]
plt.plot(tlist, [np.abs(state.overlap(psi0))**2 for state in result.states], label="|000...0⟩")
plt.xlabel("Time")
plt.ylabel("Population")
plt.title("Population of initial state over time")
plt.legend()
plt.grid(True)
plt.show()
