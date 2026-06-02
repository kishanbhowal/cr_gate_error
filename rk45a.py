import torch
import numpy as np
from typing import Callable, Union, List, Dict
import qutip as qt
import time
from concurrent.futures import ThreadPoolExecutor

try:
    from torchdiffeq import odeint
    _TORCHDIFFEQ_AVAILABLE = False
except ImportError:
    _TORCHDIFFEQ_AVAILABLE = False

# Select device
if torch.backends.mps.is_available():
    device = torch.device("mps")
    float_dtype = torch.float32
elif torch.cuda.is_available():
    device = torch.device("cuda")
    float_dtype = torch.float32
else:
    device = torch.device("cpu")
    float_dtype = torch.float32

# --- Result container ---
class Result:
    def __init__(self, states=None, expect=None, final_state=None, times=None):
        self.states = states if states is not None else []
        self.expect = expect if expect is not None else []
        self.final_state = final_state
        self.times = list(times) if times is not None else []

    def __repr__(self):
        return (
            f"<Result\n"
            f"  Solver: sesolve\n"
            f"  Solver stats:\n"
            f"    method: 'adaptive dopri5'\n"
            f"    init time: N/A\n"
            f"    preparation time: N/A\n"
            f"    run time: N/A\n"
            f"    solver: 'Schrodinger Evolution'\n"
            f"  Time interval: [{self.times[0]}, {self.times[-1]}] ({len(self.times)} steps)\n"
            f"  Number of e_ops: {len(self.expect)}\n"
            f"  States saved.\n"
            f">"
        )

# --- Utility conversions ---
def qobj_to_tensor(q: qt.Qobj) -> torch.Tensor:
    return torch.tensor(q.full(), dtype=torch.complex64, device=device)

def tensor_to_qobj(t: torch.Tensor, dims=None) -> qt.Qobj:
    arr = t.detach().cpu().numpy()
    return qt.Qobj(arr, dims=dims)

# --- Adaptive RK4 implementation ---

def rk45_step(func, y, t, dt, device, dtype):
    k1 = func(t, y)
    k2 = func(t + dt / 4, y + dt * k1 / 4)
    k3 = func(t + 3 * dt / 8, y + dt * (3*k1 + 9*k2) / 32)
    k4 = func(t + 12 * dt / 13, y + dt * (1932*k1 - 7200*k2 + 7296*k3) / 2197)
    k5 = func(t + dt, y + dt * (439*k1/216 - 8*k2 + 3680*k3/513 - 845*k4/4104))
    k6 = func(t + dt / 2, y + dt * (-8*k1/27 + 2*k2 - 3544*k3/2565 + 1859*k4/4104 - 11*k5/40))

    y4 = y + dt * (25*k1/216 + 1408*k3/2565 + 2197*k4/4104 - k5/5)
    y5 = y + dt * (16*k1/135 + 6656*k3/12825 + 28561*k4/56430 - 9*k5/50 + 2*k6/55)

    return y4.to(device), y5.to(device)

def adaptive_rk45(func, y0, tlist, dt_init=0.01, tol=1e-6, max_steps=100000):
    """
    Adaptive RK45 solver using tlist[0] and tlist[-1] as start and end time.
    Ignores intermediate values in tlist.
    """
    device = y0.device
    dtype = y0.dtype

    t_start = float(tlist[0])
    t_end = float(tlist[-1])

    t = torch.tensor(t_start, device=device, dtype=torch.float32)
    dt = torch.tensor(dt_init, device=device, dtype=torch.float32)
    y = y0.clone()

    safety = 0.9
    min_factor, max_factor = 0.1, 5.0

    t_list = [t.item()]
    y_list = [y.detach().clone()]

    for _ in range(max_steps):
        if t.item() >= t_end:
            break
        if t + dt > t_end:
            dt = t_end - t

        y4, y5 = rk45_step(func, y, t, dt, device, dtype)
        error = torch.sqrt(torch.sum(torch.real((y5 - y4).conj() * (y5 - y4))))

        if error < tol or error == 0:
            y = y5
            t += dt
            t_list.append(t.item())
            y_list.append(y.detach().clone())

        if error != 0:
            dt *= torch.clamp(safety * (tol / error)**0.2, min=min_factor, max=max_factor)

    return torch.tensor(t_list), torch.stack(y_list)


# --- GPU-compatible sesolve ---
def sesolve_gpu(H, psi0, tlist, e_ops=None, args=None, options=None, propagator=False) -> Result:
    if isinstance(psi0, list):
        psi0 = [qobj_to_tensor(p).flatten() if isinstance(p, qt.Qobj) else p.to(device) for p in psi0]
        batch = True
    else:
        if isinstance(psi0, qt.Qobj):
            dims = psi0.dims
            psi0_tensor = qobj_to_tensor(psi0).flatten()
        else:
            dims = None
            psi0_tensor = psi0.to(device).flatten()
        batch = False

    if isinstance(H, list):
        H_static = qobj_to_tensor(H[0]) if isinstance(H[0], qt.Qobj) else H[0].to(device)
        H_td = []
        for term in H[1:]:
            H_op, H_coeff = term
            H_op = qobj_to_tensor(H_op) if isinstance(H_op, qt.Qobj) else H_op.to(device)
            H_td.append((H_op, H_coeff))

        def H_func(t, psi):
            H_total = H_static.clone()
            for H_op, coeff in H_td:
                coeff_val = coeff(t.item(), args) if callable(coeff) and args else coeff(t.item()) if callable(coeff) else coeff
                H_total += coeff_val * H_op
            return -1j * torch.matmul(H_total, psi)

    elif isinstance(H, qt.Qobj):
        H = qobj_to_tensor(H)
        def H_func(t, psi):
            return -1j * torch.matmul(H, psi.to(dtype=torch.complex64))

    elif callable(H):
        def H_func(t, psi):
            H_t = H(t.item())
            H_t = qobj_to_tensor(H_t) if isinstance(H_t, qt.Qobj) else H_t.to(device)
            return -1j * torch.matmul(H_t, psi)

    else:
        raise TypeError("H must be a Qobj, callable, or list")

    t_tensor = torch.tensor(tlist, dtype=torch.float32, device=device)

    rtol = float(options.get("rtol", 1e-6)) if options else 1e-6
    atol = float(options.get("atol", 1e-8)) if options else 1e-8
    normalize_output = options.get("normalize_output", True) if options else True
    store_states = options.get("store_states", True) if options else True

    if _TORCHDIFFEQ_AVAILABLE:
        try:
            solution = odeint(H_func, psi0_tensor.to(dtype=torch.complex64), t_tensor.to(dtype=torch.float32), method='dopri5', rtol=rtol, atol=atol)
            states = [solution[i] for i in range(len(t_tensor))] if store_states else []
            final_state = tensor_to_qobj(solution[-1], dims=dims) if dims else None
        except Exception as e:
            raise RuntimeError(f"ODE integration failed: {e}")
    else:
        start = time.time()
        states = adaptive_rk45(H_func, psi0_tensor, t_tensor)
        end = time.time() - start
        print(end)
        state = states[-1]
        final_state = tensor_to_qobj(state, dims=dims) if dims else None

    states_qobj = [tensor_to_qobj(s, dims=dims) for s in states] if store_states else None

    expect_qobj = []
    if e_ops is not None:
        if isinstance(e_ops, qt.Qobj):
            e_ops = qobj_to_tensor(e_ops)
        elif isinstance(e_ops, list):
            e_ops = [qobj_to_tensor(op) if isinstance(op, qt.Qobj) else op.to(device) for op in e_ops]
        #print(e_ops)
        def compute_expectation(state):
            if isinstance(e_ops, torch.Tensor):
                val = torch.matmul(state.conj(), torch.matmul(e_ops, state))
                return val.real.item()
            elif isinstance(e_ops, list):
                for op in e_ops:
                    x =torch.matmul(state.conj(), torch.matmul(op, state)).real.item()
                return(x)
        #print(state)
        with ThreadPoolExecutor() as executor:
            expectations = list(executor.map(compute_expectation, states))

        #print(expectations)
        expect_qobj = [np.array(expectations)]

    return Result(
        states=states_qobj,
        expect=expect_qobj,
        final_state=final_state,
        times=list(tlist)
    )
