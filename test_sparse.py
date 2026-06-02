import qutip as qt
import numpy as np
from rk9f_gpu import sesolve_gpu as ssg
from rk9f_sgpu import sesolve_gpu as sssg
def make_sparse_chain(N_qubits):
    """
    Build a sparse Hamiltonian for a 1D spin chain:
      H = sum Z_i + sum X_i X_{i+1}
    """
    sz = qt.sigmaz()
    sx = qt.sigmax()
    si = qt.qeye(2)

    H = 0
    for i in range(N_qubits):
        op_list = [si] * N_qubits
        op_list[i] = sz
        H += qt.tensor(op_list)

    for i in range(N_qubits - 1):
        op_list = [si] * N_qubits
        op_list[i] = sx
        op_list[i+1] = sx
        H += qt.tensor(op_list)

    return H

# === Test parameters ===
N = 6    # qubits
psi0 = qt.basis(2**N, 0)
tlist = np.linspace(0, 1, 50)

# === Create sparse Hamiltonian ===
H_sparse = make_sparse_chain(N)
print(f"Is sparse: {H_sparse.isherm}")

# === Run sesolve_gpu ===
result= ssg(H_sparse, psi0, tlist)

result_sparse = sssg(H_sparse, psi0, tlist)


print(result)
print(result_sparse)
