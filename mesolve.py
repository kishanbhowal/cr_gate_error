import torch
import numpy as np
from typing import Callable, List, Union, Dict, Any
import qutip as qt

# --- Helper Functions ---
def commutator(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    return A @ B - B @ A

def lindblad_term(c: torch.Tensor, rho: torch.Tensor) -> torch.Tensor:
    c_dag = c.conj().T
    return c @ rho @ c_dag - 0.5 * (c_dag @ c @ rho + rho @ c_dag @ c)

def liouvillian(H: Union[torch.Tensor, Callable[[float], torch.Tensor]],
                c_ops: List[Union[torch.Tensor, Callable[[float], torch.Tensor]]],
                t: float) -> Callable[[torch.Tensor], torch.Tensor]:
    def L(rho: torch.Tensor) -> torch.Tensor:
        H_t = H(t) if callable(H) else H
        L_rho = -1j * commutator(H_t, rho)
        for c in c_ops:
            c_t = c(t) if callable(c) else c
            L_rho += lindblad_term(c_t, rho)
        return L_rho
    return L

# --- RK4 Integrator ---
def rk4_step(func: Callable[[torch.Tensor], torch.Tensor], y: torch.Tensor, dt: float) -> torch.Tensor:
    k1 = func(y)
    k2 = func(y + 0.5 * dt * k1)
    k3 = func(y + 0.5 * dt * k2)
    k4 = func(y + dt * k3)
    return y + (dt / 6) * (k1 + 2*k2 + 2*k3 + k4)

# --- Result class (mimic QuTiP) ---
class Result:
    def __init__(self):
        self.states = []
        self.expect = []
        self.times = []

# --- Conversion functions ---
def qobj_to_tensor(qobj: qt.Qobj, device="cuda") -> torch.Tensor:
    return torch.tensor(qobj.full(), dtype=torch.complex128, device=device)

def tensor_to_qobj(tensor: torch.Tensor, dims) -> qt.Qobj:
    return qt.Qobj(tensor.detach().cpu().numpy(), dims=dims)

# --- Main Solver ---
def mesolve_torch(H: Union[qt.Qobj, List, Callable[[float], qt.Qobj]],
                  rho0: qt.Qobj,
                  tlist: Union[np.ndarray, List[float]],
                  c_ops: Union[None, qt.Qobj, List[Union[qt.Qobj, List]]] = None,
                  e_ops: Union[None, qt.Qobj, List[qt.Qobj], Dict[Any, qt.Qobj], Callable] = None,
                  args: dict = None,
                  options: dict = None,
                  *,
                  progress_bar: str = "") -> Result:

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tlist = torch.tensor(tlist, dtype=torch.float64, device=device)
    rho = qobj_to_tensor(rho0, device=device)
    dims = rho0.dims

    def convert_op(op):
        if isinstance(op, qt.Qobj):
            return lambda t: qobj_to_tensor(op, device=device)
        elif isinstance(op, list):
            base, coeff = op
            if callable(coeff):
                return lambda t: qobj_to_tensor(base, device=device) * coeff(t, args)
            else:
                return lambda t: qobj_to_tensor(base, device=device) * coeff
        elif callable(op):
            return lambda t: qobj_to_tensor(op(t, args), device=device)
        else:
            raise TypeError("Invalid operator format")

    H_td = convert_op(H) if not isinstance(H, Callable) else lambda t: qobj_to_tensor(H(t, args), device=device)

    if c_ops is None:
        c_ops = []
    elif isinstance(c_ops, (qt.Qobj, list)):
        c_ops = [c_ops]
    c_ops_td = [convert_op(c) for c in c_ops]

    result = Result()
    result.states.append(tensor_to_qobj(rho.clone(), dims))
    result.times = tlist.cpu().numpy().tolist()

    dt = tlist[1] - tlist[0]

    callable_e_ops = []
    tensor_e_ops = []
    if isinstance(e_ops, dict):
        e_ops_list = list(e_ops.values())
    elif isinstance(e_ops, qt.Qobj):
        e_ops_list = [e_ops]
    elif callable(e_ops):
        callable_e_ops = [e_ops]
        e_ops_list = []
    elif e_ops is not None:
        e_ops_list = e_ops
    else:
        e_ops_list = []

    for e in e_ops_list:
        if callable(e):
            callable_e_ops.append(e)
        else:
            tensor_e_ops.append(qobj_to_tensor(e, device=device))

    if tensor_e_ops:
        result.expect = [[] for _ in tensor_e_ops]

    for i in range(1, len(tlist)):
        t = tlist[i - 1].item()
        L = liouvillian(H_td, c_ops_td, t)
        rho = rk4_step(L, rho, dt)
        rho = 0.5 * (rho + rho.conj().T)
        q_rho = tensor_to_qobj(rho.clone(), dims)
        result.states.append(q_rho)

        for j, op in enumerate(tensor_e_ops):
            exp_val = torch.real(torch.trace(rho @ op))
            result.expect[j].append(exp_val.item())

        for cb in callable_e_ops:
            cb(t, q_rho)

    return result
