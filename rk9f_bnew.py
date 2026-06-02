import torch
import numpy as np
from typing import Callable, Union, List, Dict
import qutip as qt
import time
from concurrent.futures import ThreadPoolExecutor

try:
    from torchdiffeq import odeint
    _TORCHDIFFEQ_AVAILABLE = True
except ImportError:
    _TORCHDIFFEQ_AVAILABLE = False

# Select device
if torch.cuda.is_available():
    device = torch.device("cuda")
    float_dtype = torch.float64
else:
    device = torch.device("cpu")
    float_dtype = torch.float64

print(f'Using:{device} . Torch diff is available:{_TORCHDIFFEQ_AVAILABLE}')

class Result:
    def __init__(self, states=None, expect=None, final_state=None, times=None):
        self.states = states if states is not None else []
        self.expect = expect if expect is not None else []
        self.final_state = final_state
        self.times = list(times) if times is not None else []

    def __repr__(self):
        # Determine if the results are from a batch operation
        num_states = 0
        if self.states and isinstance(self.states[0], list):
             num_states = len(self.states[0])
        elif self.final_state and isinstance(self.final_state, list):
             num_states = len(self.final_state)


        representation = (
            f"<Result\n"
            f"  Solver: sesolve_gpu\n"
            f"  Solver stats:\n"
            f"    method: 'dopri8' or 'rk9 fixed step'\n"
            f"    solver: 'Schrodinger Evolution'\n"
            f"  Time interval: [{self.times[0]}, {self.times[-1]}] ({len(self.times)} steps)\n"
        )
        if num_states > 0:
            representation += f"  Number of initial states (batch size): {num_states}\n"
        representation += (
            f"  Number of e_ops: {len(self.expect)}\n"
            f"  States saved: {'Yes' if self.states else 'No'}\n"
            f">"
        )
        return representation


def qobj_to_tensor(q: qt.Qobj) -> torch.Tensor:
    return torch.tensor(q.full(), dtype=torch.complex128, device=device)

def tensor_to_qobj(t: torch.Tensor, dims=None) -> qt.Qobj:
    arr = t.detach().cpu().numpy()
    return qt.Qobj(arr, dims=dims)

def complex_to_real(x: torch.Tensor) -> torch.Tensor:
    return torch.view_as_real(x)

def real_to_complex(x: torch.Tensor) -> torch.Tensor:
    return torch.view_as_complex(x)

def wrap_complex_ode(func: Callable) -> Callable:
    def wrapped(t, y_real):
        y = real_to_complex(y_real)
        dydt = func(t, y)
        return complex_to_real(dydt)
    return wrapped


def rk9_step_torch(f, y, t, h):
    # Full 13-stage RK9 method from Dormand and Prince (1981)
    a = [
        0.0, 1/18, 1/12, 1/8, 5/16, 3/8, 59/400, 93/200,
        5490023248/9719169821, 13/20, 1201146811/1299019798,
        1.0, 1.0
    ]
    b = [
        [], [1/18], [1/48, 1/16], [1/32, 0, 3/32], [5/16, 0, -75/64, 75/64],
        [3/80, 0, 0, 3/16, 3/20],
        [29443841/614563906, 0, 0, 77736538/692538347, -28693883/1125000000, 23124283/1800000000],
        [16016141/946692911, 0, 0, 61564180/158732637, 22789713/633445777, 545815736/2771057229, -180193667/1043307555],
        [39632708/573591083, 0, 0, -433636366/683701615, -421739975/2616292301, 100302831/723423059, 790204164/839813087, 800635310/3783071287],
        [246121993/1340847787, 0, 0, -37695042795/15268766246, -309121744/1061227803, -12992083/490766935, 6005943493/2108947869, 393006217/1396673457, 123872331/1001029789],
        [-1028468189/846180014, 0, 0, 8478235783/508512852, 1311729495/1432422823, -10304129995/1701304382, -48777925059/3047939560, 15336726248/1032824649, -45442868181/3398467696, 3065993473/597172653],
        [185892177/718116043, 0, 0, -3185094517/667107341, -477755414/1098053517, -703635378/230739211, 5731566787/1027545527, 5232866602/850066563, -4093664535/808688257, 3962137247/1805957418, 65686358/487910083],
        [403863854/491063109, 0, 0, -5068492393/434740067, -411421997/543043805, 652783627/914296604, 11173962825/925320556, -13158990841/6184727034, 3936647629/1978049680, -160528059/685178525, 248638103/1413531060, 0]
    ]
    c = [
        14005451/335480064, 0, 0, 0, 0, -59238493/1068277825, 181606767/758867731,
        561292985/797845732, -1041891430/1371343529, 760417239/1151165299,
        118820643/751138087, -528747749/2220607170, 1/4
    ]

    k = []
    for i in range(len(a)):
        yi = y.clone()
        for j in range(i):
            if len(b[i]) > j and b[i][j] != 0:
                yi += h * b[i][j] * k[j]
        ti = t + a[i] * h
        k.append(f(ti, yi))

    y_next = y.clone()
    for cj, kj in zip(c, k):
        if cj != 0:
            y_next += h * cj * kj
    return y_next

def fixed_rk9_torch(f, y0, tlist, h, device=device):
    dtype = torch.complex128
    tlist = torch.tensor(tlist, device=device, dtype=torch.float64)
    y = y0.to(device=device, dtype=dtype)
    # The output shape will be (num_times, num_states_in_batch, state_dim)
    y_vals = torch.empty((len(tlist), *y.shape), dtype=dtype, device=device)
    y_vals[0] = y

    for i in range(1, len(tlist)):
        t = tlist[i-1]
        y = rk9_step_torch(f, y, t, h)
        y_vals[i] = y

    return y_vals

def sesolve_gpu(H, psi0, tlist, e_ops=None, args=None, options=None) -> Result:
    # ## **Handle Batch and Single State Input**
    if isinstance(psi0, list):
        # This is a batch of initial states
        batch = True
        dims = psi0[0].dims
        psi0_tensor = torch.stack([qobj_to_tensor(p).flatten() for p in psi0], dim=1)
    else:
        # This is a single initial state
        batch = False
        dims = psi0.dims
        psi0_tensor = qobj_to_tensor(psi0).flatten()
        # Add a batch dimension for consistent processing
        psi0_tensor = psi0_tensor.unsqueeze(1)


    # ## **Define the Hamiltonian Function**
    if isinstance(H, list):
        H_static = qobj_to_tensor(H[0])
        H_td = []
        for term in H[1:]:
            H_op, H_coeff = term
            H_op = qobj_to_tensor(H_op)
            H_td.append((H_op, H_coeff))

        def H_func(t, psi):
            H_total = H_static.clone()
            for H_op, coeff in H_td:
                coeff_val = coeff(t.item(), args) if callable(coeff) else coeff
                H_total += coeff_val * H_op
            # Batched matrix-vector multiplication
            return -1j * torch.matmul(H_total, psi)

    elif isinstance(H, qt.Qobj):
        H_tensor = qobj_to_tensor(H)
        def H_func(t, psi):
            # Batched matrix-vector multiplication
            return -1j * torch.matmul(H_tensor, psi)

    elif callable(H):
        def H_func(t, psi):
            H_t = H(t.item())
            H_t_tensor = qobj_to_tensor(H_t)
            # Batched matrix-vector multiplication
            return -1j * torch.matmul(H_t_tensor, psi)
    else:
        raise TypeError("H must be a Qobj, callable, or list")

    t_tensor = torch.tensor(tlist, dtype=torch.float64, device=device)
    rtol = options.get("rtol", 1e-7) if options else 1e-7
    atol = options.get("atol", 1e-8) if options else 1e-8
    dt = options.get("dt", (t_tensor[1] - t_tensor[0]).item()) if options else (t_tensor[1] - t_tensor[0]).item()
    store_states = options.get("store_states", True) if options else True


    # ## **Solve the ODE**
    if _TORCHDIFFEQ_AVAILABLE:
        psi0_real = complex_to_real(psi0_tensor)
        H_func_wrapped = wrap_complex_ode(H_func)
        # The output `solution_real` will have the shape (time, state_dim*2, num_batch)
        solution_real = odeint(H_func_wrapped, psi0_real, t_tensor, method='dopri8', rtol=rtol, atol=atol)
        # Reshape to (time, num_batch, state_dim*2)
        solution_real = solution_real.permute(0, 2, 1)
        solution = real_to_complex(solution_real) # Shape: (time, num_batch, state_dim)
    else:
        start = time.time()
        # The custom solver now directly supports batching
        solution = fixed_rk9_torch(H_func, psi0_tensor, t_tensor, h=dt) # Shape: (time, state_dim, num_batch)
        # Transpose to (time, num_batch, state_dim) for consistency
        solution = solution.permute(0, 2, 1)
        end = time.time() - start
        print(f"RK9 integration time: {end:.3f} s")

    # ## **Process Results**
    if not batch:
        # If not a batch, remove the batch dimension for single state output
        solution = solution.squeeze(1)
        final_state = tensor_to_qobj(solution[-1], dims=dims)
        states_qobj = [tensor_to_qobj(s, dims=dims) for s in solution] if store_states else None
    else:
        # For a batch, return lists of Qobjs
        final_state = [tensor_to_qobj(s, dims=dims) for s in solution[-1]]
        if store_states:
            states_qobj = [[tensor_to_qobj(s, dims=dims) for s in sol_t] for sol_t in solution]
        else:
            states_qobj = None


    expect_qobj = []
    if e_ops is not None:
        e_ops_tensor = [qobj_to_tensor(op) for op in e_ops]

        # Prepare for expectation value calculation
        # solution shape: (time, num_batch, state_dim) or (time, state_dim) if not batch
        if not batch:
            solution = solution.unsqueeze(1) # Add batch dim for uniform processing

        expectations = []
        for op in e_ops_tensor:
            # op shape: (state_dim, state_dim)
            # solution shape: (time, num_batch, state_dim)
            # We want to compute <psi|O|psi> = (psi.conj().T @ O @ psi)
            # Using einsum for efficient batch computation:
            # 'tbi,ij,tbj->tb' means for each time t and batch b,
            # contract state i with matrix ij and state j.
            exp_val = torch.einsum('tbi,ij,tbj->tb', solution.conj(), op, solution).real
            if not batch:
                exp_val = exp_val.squeeze(1) # Remove batch dim if original was not a batch
            expectations.append(exp_val.cpu().numpy())
        expect_qobj = expectations

    return Result(
        states=states_qobj,
        expect=expect_qobj,
        final_state=final_state,
        times=tlist
    )