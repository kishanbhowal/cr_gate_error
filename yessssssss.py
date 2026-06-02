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
def rk_step(f, y, t, h, a, b, c):
    k = []
    for i in range(len(a)):
        yi = y.clone()
        for j in range(i):
            if len(b[i]) > j:
                yi = yi + h * b[i][j] * k[j]
        ti = t + a[i] * h
        k.append(f(ti, yi))
    y_next = y + h * sum(cj * kj for cj, kj in zip(c, k))
    return y_next


def rk9_step_torch(f, y, t, h):
    # Full 13-stage RK9 method from Dormand and Prince (1981)
    a = [
        0.0,
        1/18, 1/12, 1/8, 5/16, 3/8, 59/400, 93/200,
        5490023248/9719169821, 13/20, 1201146811/1299019798,
        1.0, 1.0
    ]

    b = [
        [],
        [1/18],
        [1/48, 1/16],
        [1/32, 0, 3/32],
        [5/16, 0, -75/64, 75/64],
        [3/80, 0, 0, 3/16, 3/20],
        [29443841/614563906, 0, 0, 77736538/692538347,
         -28693883/1125000000, 23124283/1800000000],
        [16016141/946692911, 0, 0, 61564180/158732637,
         22789713/633445777, 545815736/2771057229,
         -180193667/1043307555],
        [39632708/573591083, 0, 0, -433636366/683701615,
         -421739975/2616292301, 100302831/723423059,
         790204164/839813087, 800635310/3783071287],
        [246121993/1340847787, 0, 0, -37695042795/15268766246,
         -309121744/1061227803, -12992083/490766935,
         6005943493/2108947869, 393006217/1396673457,
         123872331/1001029789],
        [-1028468189/846180014, 0, 0, 8478235783/508512852,
         1311729495/1432422823, -10304129995/1701304382,
         -48777925059/3047939560, 15336726248/1032824649,
         -45442868181/3398467696, 3065993473/597172653],
        [185892177/718116043, 0, 0, -3185094517/667107341,
         -477755414/1098053517, -703635378/230739211,
         5731566787/1027545527, 5232866602/850066563,
         -4093664535/808688257, 3962137247/1805957418,
         65686358/487910083],
        [403863854/491063109, 0, 0, -5068492393/434740067,
         -411421997/543043805, 652783627/914296604,
         11173962825/925320556, -13158990841/6184727034,
         3936647629/1978049680, -160528059/685178525,
         248638103/1413531060, 0]
    ]

    c = [
        14005451/335480064, 0, 0, 0, 0,
        -59238493/1068277825, 181606767/758867731,
        561292985/797845732, -1041891430/1371343529,
        760417239/1151165299, 118820643/751138087,
        -528747749/2220607170, 1/4
    ]

    return rk_step(f, y, t, h, a, b, c)

def rk8_step_torch(f, y, t, h):
    a = [
        0, 1/18, 1/12, 1/8, 5/16, 3/8, 59/400, 93/200,
        5490023248/9719169821, 13/20, 1201146811/1299019798,
        1, 1
    ]

    b = [
        [],
        [1/18],
        [1/48, 1/16],
        [1/32, 0, 3/32],
        [5/16, 0, -75/64, 75/64],
        [3/80, 0, 0, 3/16, 3/20],
        [29443841/614563906, 0, 0, 77736538/692538347,
         -28693883/1125000000, 23124283/1800000000],
        [16016141/946692911, 0, 0, 61564180/158732637,
         22789713/633445777, 545815736/2771057229,
         -180193667/1043307555],
        [39632708/573591083, 0, 0, -433636366/683701615,
         -421739975/2616292301, 100302831/723423059,
         790204164/839813087, 800635310/3783071287],
        [246121993/1340847787, 0, 0, -37695042795/15268766246,
         -309121744/1061227803, -12992083/490766935,
         6005943493/2108947869, 393006217/1396673457,
         123872331/1001029789],
        [-1028468189/846180014, 0, 0, 8478235783/508512852,
         1311729495/1432422823, -10304129995/1701304382,
         -48777925059/3047939560, 15336726248/1032824649,
         -45442868181/3398467696, 3065993473/597172653],
        [185892177/718116043, 0, 0, -3185094517/667107341,
         -477755414/1098053517, -703635378/230739211,
         5731566787/1027545527, 5232866602/850066563,
         -4093664535/808688257, 3962137247/1805957418, 65686358/487910083],
        [403863854/491063109, 0, 0, -5068492393/434740067,
         -411421997/543043805, 652783627/914296604,
         11173962825/925320556, -13158990841/6184727034,
         3936647629/1978049680, -160528059/685178525,
         248638103/1413531060, 0]
    ]

    c = [
        14005451/335480064, 0, 0, 0, 0,
        -59238493/1068277825, 181606767/758867731,
        561292985/797845732, -1041891430/1371343529,
        760417239/1151165299, 118820643/751138087,
        -528747749/2220607170, 1/4
    ]

    return rk_step(f, y, t, h, a, b, c)



def rk8_step_torch(f, y, t, h):
    return rk9_step_torch(f, y, t, h)  # reuse for embedded error

def adaptive_rk89(f: Callable, y0: torch.Tensor, tlist: np.ndarray, h0=0.1, tol=1e-6, device=None):
    device = device or y0.device
    dtype = torch.complex64
    tlist = torch.tensor(tlist, device=device, dtype=torch.float32)
    y = y0.to(device=device, dtype=dtype)
    h = torch.tensor(h0, device=device, dtype=torch.float32)

    t_vals = [tlist[0].clone()]
    y_vals = [y.clone()]
    t = tlist[0].clone()
    t_end = tlist[-1]
    eps = 1e-12
    min_dt = torch.min(tlist[1:] - tlist[:-1]).min()

    while t.item() < t_end.item():
        h = torch.min(h, min_dt / 2)  # cap h to ensure interpolation accuracy
        if t + h > t_end:
            h = t_end - t

        y_rk9 = rk9_step_torch(f, y, t, h)
        y_rk8 = rk8_step_torch(f, y, t, h)

        inner_prod = torch.sum(y_rk9.conj() * y_rk8).real
        norm1 = torch.sum(y_rk9.conj() * y_rk9).real
        norm2 = torch.sum(y_rk8.conj() * y_rk8).real
        fidelity = (inner_prod ** 2) / (norm1 * norm2 + eps)
        err = torch.sqrt(1 - fidelity.clamp(min=0, max=1))

        if err < tol:
            t += h
            y = y_rk9
            t_vals.append(t.clone())
            y_vals.append(y.clone())
            s = 0.9 * (tol / err.item()) ** (1 / 10) if err.item() > 0 else 2.0
            h *= min(max(s, 0.1), 5.0)
        else:
            s = 0.9 * (tol / err.item()) ** (1 / 10)
            h *= max(min(s, 0.5), 0.1)

    # Interpolate at user-requested tlist using piecewise linear interpolation
    def linear_interpolate(t_vals, y_vals, tlist):
        interpolated = []
        i = 0
        for t in tlist:
            while i < len(t_vals) - 2 and t > t_vals[i+1]:
                i += 1
            t0, t1 = t_vals[i], t_vals[i+1]
            y0, y1 = y_vals[i], y_vals[i+1]
            alpha = (t - t0) / (t1 - t0 + eps)
            y_t = (1 - alpha) * y0 + alpha * y1
            interpolated.append(y_t)
        return torch.stack(interpolated)

    return linear_interpolate(t_vals, y_vals, tlist)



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
            print("ODEINT failed, using fallback RK45")
            states = adaptive_rk89(H_func, psi0_tensor, t_tensor)
            final_state = tensor_to_qobj(states[-1], dims=dims) if dims else None
    else:
        print("TORCHDIFFEQ not available, using fallback RK45")
        states = adaptive_rk89(H_func, psi0_tensor, t_tensor)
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