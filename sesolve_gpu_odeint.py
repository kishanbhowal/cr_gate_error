import torch
import numpy as np
from typing import Callable, Union, List, Dict
import qutip as qt

try:
    from torchdiffeq import odeint
    _TORCHDIFFEQ_AVAILABLE = False
except ImportError:
    _TORCHDIFFEQ_AVAILABLE = False
    print("Warning: torchdiffeq not found. Falling back to RK4 integrator.")

# # Use Metal GPU backend if available
# if torch.backends.mps.is_available():
#     device = torch.device("mps")  # Apple Silicon GPU via Metal (macOS)
#     print("using Apple metal")
# elif torch.cuda.is_available():
#     device = torch.device("cuda")  # NVIDIA GPU via CUDA
#     print("Using Cuda")
# else:
#     device = torch.device("cpu")  # CPU if no GPU available
#     print("Using CPU because no GPU found")

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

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
            f"    method: '{'adaptive torchdiffeq' if _TORCHDIFFEQ_AVAILABLE else 'rk4'}'\n"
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

def rk4_step(rhs, t, y, dt):
    k1 = rhs(t, y)
    k2 = rhs(t + dt / 2, y + dt * k1 / 2)
    k3 = rhs(t + dt / 2, y + dt * k2 / 2)
    k4 = rhs(t + dt, y + dt * k3)
    return y + (dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4)

def sesolve_gpu(
    H: Union[qt.Qobj, Callable[[float], qt.Qobj], torch.Tensor, Callable[[float], torch.Tensor]],
    psi0: Union[qt.Qobj, torch.Tensor, List[Union[qt.Qobj, torch.Tensor]]],
    tlist: Union[List[float], np.ndarray],
    e_ops: Union[None, qt.Qobj, torch.Tensor, List, Dict, Callable[[float, Union[qt.Qobj, torch.Tensor]], torch.Tensor]] = None,
    args: dict = None,
    options: dict = None,
    propagator: bool = False
) -> Result:
    if isinstance(psi0, qt.Qobj):
        dims = psi0.dims
        psi0_tensor = qobj_to_tensor(psi0).flatten()
    else:
        dims = None
        psi0_tensor = psi0.to(device).flatten()

    if isinstance(H, qt.Qobj):
        H_tensor = qobj_to_tensor(H)
        def H_func(t, state):
            return -1j * torch.matmul(H_tensor, state)
    elif callable(H):
        def H_func(t, state):
            h_t = H(t)
            h_tensor = qobj_to_tensor(h_t) if isinstance(h_t, qt.Qobj) else h_t.to(device)
            return -1j * torch.matmul(h_tensor, state)
    else:
        raise TypeError("H must be either a Qobj or a callable")

    t_tensor = torch.tensor(tlist, dtype=torch.float32, device=device)

    if _TORCHDIFFEQ_AVAILABLE:
        solution = odeint(H_func, psi0_tensor, t_tensor, method='dopri5')
    else:
        dt = t_tensor[1] - t_tensor[0]
        state = psi0_tensor
        solution = [state]
        for t in t_tensor[:-1]:
            state = rk4_step(H_func, t, state, dt)
            solution.append(state)
        solution = torch.stack(solution)

    states_qobj = [tensor_to_qobj(state, dims=dims) for state in solution]

    expectations = []
    if e_ops is not None:
        if isinstance(e_ops, qt.Qobj):
            e_ops = [qobj_to_tensor(e_ops)]
        elif isinstance(e_ops, list):
            e_ops = [qobj_to_tensor(op) if isinstance(op, qt.Qobj) else op.to(device) for op in e_ops]
        elif isinstance(e_ops, dict):
            e_ops = list(e_ops.values())
            e_ops = [qobj_to_tensor(op) if isinstance(op, qt.Qobj) else op.to(device) for op in e_ops]

        for state in solution:
            for op in e_ops:
              expectations.append(
                torch.real(torch.matmul(state.conj(), torch.matmul(op, state))).item()
            )

    expect_qobj = []
    #print(expectations)
    if expectations:
        stacked = torch.tensor(expectations, device=device).cpu().numpy()
        #print(stacked)
        # except_qobj =  np.array(stacked)
        # print(except_qobj)
        # expect_qobj =  except_qobj.reshape(1, -1)
        # print(except_qobj)
        #expect_qobj = [qt.Qobj(stacked[:, i].reshape(-1, 1)) for i in range(stacked.shape[1])]

    return Result(
        states=states_qobj,
        expect=[np.array(stacked)],
        final_state=states_qobj[-1] if states_qobj else None,
        times=tlist
    )
