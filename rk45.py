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
            f"    method: 'adaptive rk45'\n"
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

# --- Custom Adaptive RK45 ---
def rk45_step(f, y, t, h):
    a = [0, 1/5, 3/10, 4/5, 8/9, 1.0, 1.0]
    b = [
        [],
        [1/5],
        [3/40, 9/40],
        [44/45, -56/15, 32/9],
        [19372/6561, -25360/2187, 64448/6561, -212/729],
        [9017/3168, -355/33, 46732/5247, 49/176, -5103/18656],
        [35/384, 0, 500/1113, 125/192, -2187/6784, 11/84]
    ]
    c = [35/384, 0, 500/1113, 125/192, -2187/6784, 11/84, 0]
    c_star = [5179/57600, 0, 7571/16695, 393/640, -92097/339200, 187/2100, 1/40]

    k = []
    for i in range(len(a)):
        yi = y.clone()
        for j in range(i):
            yi += h * b[i][j] * k[j]
        ti = t + a[i] * h
        k.append(f(ti, yi))

    y_next = y + h * sum(ci * ki for ci, ki in zip(c, k))
    y_err = h * sum((ci - ci_star) * ki for ci, ci_star, ki in zip(c, c_star, k))
    return y_next, y_err

def adaptive_rk45_torch(f, y0, tlist, h0=0.1, tol=1e-4, device=device):
    dtype = torch.complex64
    tlist = torch.tensor(tlist, device=device, dtype=torch.float32)
    y = y0.to(device=device, dtype=dtype)
    h = torch.tensor(h0, device=device, dtype=torch.float32)

    y_vals = [y.clone()]

    for i in range(1, len(tlist)):
        t = tlist[i-1]
        t_target = tlist[i]

        while t.item() < t_target.item():
            if t + h > t_target:
                h = t_target - t

            y_next, y_err = rk45_step(f, y, t, h)
            err = torch.sqrt(torch.sum(torch.abs(y_err)**2))

            if err < tol:
                t += h
                y = y_next
                s = 0.9 * (tol / err.item())**0.25 if err.item() > 0 else 2.0
                h = h * min(max(s, 0.1), 4.0)
            else:
                s = 0.9 * (tol / err.item())**0.25
                h = h * max(min(s, 0.5), 0.1)

        y_vals.append(y.clone())

    return torch.stack(y_vals)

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

    rtol = float(options.get("rtol", 1e-3)) if options else 1e-3
    atol = float(options.get("atol", 1e-5)) if options else 1e-5
    normalize_output = options.get("normalize_output", True) if options else True
    store_states = options.get("store_states", True) if options else True

    if _TORCHDIFFEQ_AVAILABLE:
        try:
            solution = odeint(H_func, psi0_tensor.to(dtype=torch.complex64), t_tensor.to(dtype=torch.float32), method='dopri5', rtol=rtol, atol=atol)
            states = [solution[i] for i in range(len(t_tensor))] if store_states else []
            final_state = tensor_to_qobj(solution[-1], dims=dims) if dims else None
        except Exception as e:
            print("ODEINT failed, using fallback RK45")
            states = adaptive_rk45_torch(H_func, psi0_tensor, t_tensor)
            final_state = tensor_to_qobj(states[-1], dims=dims) if dims else None
    else:
        print("TORCHDIFFEQ not available, using fallback RK45")
        states = adaptive_rk45_torch(H_func, psi0_tensor, t_tensor)
        final_state = tensor_to_qobj(states[-1], dims=dims) if dims else None

    states_qobj = [tensor_to_qobj(s, dims=dims) for s in states] if store_states else None

    expect_qobj = []
    if e_ops is not None:
        if isinstance(e_ops, qt.Qobj):
            e_ops = qobj_to_tensor(e_ops)
        elif isinstance(e_ops, list):
            e_ops = [qobj_to_tensor(op) if isinstance(op, qt.Qobj) else op.to(device) for op in e_ops]

        def compute_expectation(state):
            if isinstance(e_ops, torch.Tensor):
                val = torch.matmul(state.conj(), torch.matmul(e_ops, state))
                return val.real.item()
            elif isinstance(e_ops, list):
                for op in e_ops:
                    x = torch.matmul(state.conj(), torch.matmul(op, state)).real.item()
                return x

        with ThreadPoolExecutor() as executor:
            expectations = list(executor.map(compute_expectation, states))

        expect_qobj = [np.array(expectations)]

    return Result(
        states=states_qobj,
        expect=expect_qobj,
        final_state=final_state,
        times=list(tlist)
    )