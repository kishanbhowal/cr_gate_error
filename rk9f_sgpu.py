import torch
import numpy as np
import qutip as qt
from typing import Callable, Union, List, Dict

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# === Helpers ===
def qobj_to_tensor(q: qt.Qobj) -> torch.Tensor:
    return torch.tensor(q.full(), dtype=torch.complex128, device=device)

def tensor_to_qobj(t: torch.Tensor, dims=None) -> qt.Qobj:
    arr = t.detach().cpu().numpy()
    return qt.Qobj(arr, dims=dims)

# === RK9 (batch) ===
def rk9_step(f, y, t, h):
    a = [
        0.0, 1/18, 1/12, 1/8, 5/16, 3/8, 59/400, 93/200,
        5490023248/9719169821, 13/20, 1201146811/1299019798,
        1.0, 1.0
    ]
    b = [
        [], [1/18], [1/48, 1/16], [1/32, 0, 3/32], [5/16, 0, -75/64, 75/64],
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

def fixed_rk9(f, y0, tlist, h):
    tlist = torch.tensor(tlist, dtype=torch.float64, device=device)
    y = y0
    ys = [y.clone()]
    for i in range(1, len(tlist)):
        t = tlist[i-1]
        y = rk9_step(f, y, t, h)
        ys.append(y.clone())
    return torch.stack(ys)  # [T, B, D]

# === Main ===
class Result:
    def __init__(self, states=None, expect=None, final_state=None, times=None):
        self.states = states if states is not None else []
        self.expect = expect if expect is not None else []
        self.final_state = final_state
        self.times = list(times) if times is not None else []

def sesolve_gpu(H, psi0, tlist, e_ops=None, args=None, options=None, propagator=False):
    # === psi0 ===
    if isinstance(psi0, list):
        psi0_list = [qobj_to_tensor(p).flatten() for p in psi0]
        psi0_tensor = torch.stack(psi0_list)  # [B, D]
        dims = psi0[0].dims
    else:
        psi0_tensor = qobj_to_tensor(psi0).flatten().unsqueeze(0)  # [1, D]
        dims = psi0.dims

    B, D = psi0_tensor.shape
    t_tensor = torch.tensor(tlist, dtype=torch.float64, device=device)
    dt = float(options.get("dt", (t_tensor[1] - t_tensor[0]).item())) if options else (t_tensor[1] - t_tensor[0]).item()

    # === Hamiltonian ===
    if isinstance(H, list):
        H_static = qobj_to_tensor(H[0])
        H_td = []
        for term in H[1:]:
            op, f = term
            op = qobj_to_tensor(op)
            H_td.append((op, f))
        def H_func(t, psi):
            Ht = H_static.clone()
            for op, f in H_td:
                coeff = f(t.item(), args) if args else f(t.item())
                Ht += coeff * op
            return -1j * torch.matmul(psi, Ht.T)
    elif isinstance(H, qt.Qobj):
        H_mat = qobj_to_tensor(H)
        def H_func(t, psi):
            return -1j * torch.matmul(psi, H_mat.T)
    elif callable(H):
        def H_func(t, psi):
            Ht = H(t)
            Ht = qobj_to_tensor(Ht) if isinstance(Ht, qt.Qobj) else Ht
            return -1j * torch.matmul(psi, Ht.T)
    else:
        raise TypeError("Unsupported H type")

    # === Integrate ===
    states = fixed_rk9(H_func, psi0_tensor, tlist, dt)  # [T, B, D]

    # === Expectation ===
    expect = []
    if e_ops is not None:
        if isinstance(e_ops, qt.Qobj):
            e_ops = [e_ops]
        e_ops_t = [qobj_to_tensor(op) for op in e_ops]
        for op in e_ops_t:
            exps = torch.einsum("tbd,de,tbe->tb", states.conj(), op, states).real
            exps = exps.cpu().numpy()  # (T, B)
            if B == 1:
                exps = exps[:, 0]  # (T,)
            expect.append(exps)

    # === States as Qobj ===
    states_qobj = []
    for b in range(B):
        batch_states = [tensor_to_qobj(states[t, b], dims=dims) for t in range(len(tlist))]
        states_qobj.append(batch_states)
    if B == 1:
        states_qobj = states_qobj[0]

    final_state = [tensor_to_qobj(states[-1, b], dims=dims) for b in range(B)]
    if B == 1:
        final_state = final_state[0]

    return Result(
        states=states_qobj,
        expect=expect,
        final_state=final_state,
        times=tlist
    )
