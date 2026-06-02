import torch
import numpy as np
from typing import Callable, Union, List, Dict
import qutip as qt

try:
    from torchdiffeq import odeint
    _TORCHDIFFEQ_AVAILABLE = False
except ImportError:
    _TORCHDIFFEQ_AVAILABLE = False

from julia.api import Julia
jl = Julia(compiled_modules=False)
from julia import Main
Main.include("rk4_solver.jl")

# Use Metal GPU backend if available
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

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
            f"    method: 'Julia RK4'\n"
            f"    init time: N/A\n"
            f"    preparation time: N/A\n"
            f"    run time: N/A\n"
            f"    solver: 'Schrodinger Evolution'\n"
            f"  Time interval: [{self.times[0]}, {self.times[-1]}] ({len(self.times)} steps)\n"
            f"  Number of e_ops: {len(self.expect)}\n"
            f"  States saved.\n"
            f">"
        )

def qobj_to_tensor(q: qt.Qobj) -> torch.Tensor:
    return torch.tensor(q.full(), dtype=torch.complex64, device=device)

def tensor_to_qobj(t: torch.Tensor, dims=None) -> qt.Qobj:
    arr = t.detach().cpu().numpy()
    return qt.Qobj(arr, dims=dims)

def sesolve_gpu(
    H: Union[qt.Qobj, Callable[[float], qt.Qobj], torch.Tensor, Callable[[float], torch.Tensor], List],
    psi0: Union[qt.Qobj, torch.Tensor, List[Union[qt.Qobj, torch.Tensor]]],
    tlist: Union[List[float], np.ndarray],
    e_ops: Union[None, qt.Qobj, torch.Tensor, List, Dict, Callable[[float, Union[qt.Qobj, torch.Tensor]], torch.Tensor]] = None,
    args: dict = None,
    options: dict = None,
    propagator: bool = False
) -> Result:
    if isinstance(psi0, qt.Qobj):
        dims = psi0.dims
        psi0_np = psi0.full().flatten().astype(np.complex128)
    else:
        raise TypeError("psi0 must be a Qobj for Julia backend")

    if isinstance(H, qt.Qobj):
        H_np = H.full().astype(np.complex128)
    else:
        raise TypeError("H must be a Qobj for Julia backend")

    tlist = np.array(tlist, dtype=np.float64)
    tspan = (tlist[0], tlist[-1])

    Main.H = H_np
    Main.psi0 = psi0_np
    Main.tspan = tspan
    Main.tlist = tlist

    states_julia = Main.solve_rk4(Main.H, Main.psi0, Main.tspan, Main.tlist)
    states_qobj = [qt.Qobj(np.array(s).reshape(H.shape[0], 1), dims=dims) for s in states_julia]
    final_state = states_qobj[-1]

    expect_qobj = []
    if e_ops is not None:
        if isinstance(e_ops, qt.Qobj):
            e_ops = [e_ops]

        expectations = []
        for state in states_qobj:
            exp_list = []
            for op in e_ops:
                val = (state.dag() * op * state).real
                exp_list.append(val.real)
            expectations.append(exp_list)

        stacked = torch.tensor(expectations, dtype=torch.float32).flatten().unsqueeze(1).numpy()
        expect_qobj = [qt.Qobj(stacked, dims=[[len(expectations)], [1]])]

    return Result(
        states=states_qobj,
        expect=expect_qobj,
        final_state=final_state,
        times=list(tlist)
    )
