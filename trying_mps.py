import torch
import numpy as np
from typing import Callable, Union, List, Dict
import qutip as qt

# Use Metal GPU backend if available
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
            f"    method: 'rk4'\n"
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
    if isinstance(psi0, list):
        psi0 = [qobj_to_tensor(p).flatten() if isinstance(p, qt.Qobj) else p.to(device) for p in psi0]
        batch = True
    else:
        if isinstance(psi0, qt.Qobj):
            dims = psi0.dims
            psi0 = qobj_to_tensor(psi0).flatten()
        else:
            dims = None
            psi0 = psi0.to(device)
        batch = False

    if isinstance(H, qt.Qobj):
        H = qobj_to_tensor(H)
    elif callable(H):
        user_H = H
        def H(t):
            h = user_H(t)
            return qobj_to_tensor(h) if isinstance(h, qt.Qobj) else h.to(device)

    if isinstance(e_ops, qt.Qobj):
        e_ops = qobj_to_tensor(e_ops)
    elif isinstance(e_ops, list):
        e_ops = [qobj_to_tensor(op) if isinstance(op, qt.Qobj) else op.to(device) for op in e_ops]
    elif isinstance(e_ops, dict):
        e_ops = {k: qobj_to_tensor(v) if isinstance(v, qt.Qobj) else v.to(device) for k, v in e_ops.items()}

    dtlist = torch.tensor(tlist, dtype=torch.float32, device=device)
    dt = dtlist[1] - dtlist[0]
    normalize_output = options.get("normalize_output", True) if options else True
    store_states = options.get("store_states", True) if options else True

    if batch:
        psi_stack = torch.stack(psi0, dim=1)
        state = psi_stack.clone().to(device)
    else:
        state = psi0.clone().to(device)

    states = []
    expectations = []

    def rhs(t, state):
        H_t = H(t) if callable(H) else H
        return -1j * torch.matmul(H_t, state)

    for t in dtlist:
        if store_states:
            states.append(state.clone())

        if e_ops is not None:
            if callable(e_ops):
                e_ops(t.item(), state)
            elif isinstance(e_ops, torch.Tensor):
                if batch:
                    expectations.append(torch.tensor([
                        torch.dot(state[:, i].conj(), torch.matmul(e_ops, state[:, i])).real.item()
                        for i in range(state.shape[1])
                    ], device=device))
                else:
                    expectations.append(torch.dot(state.conj(), torch.matmul(e_ops, state)).real.item())
            elif isinstance(e_ops, list):
                if batch:
                    expectations.append(torch.tensor([
                        [torch.dot(state[:, i].conj(), torch.matmul(op, state[:, i])).real.item() for op in e_ops]
                        for i in range(state.shape[1])
                    ], device=device))
                else:
                    expectations.append(torch.tensor([
                        torch.dot(state.conj(), torch.matmul(op, state)).real.item() for op in e_ops
                    ], device=device))
            elif isinstance(e_ops, dict):
                if batch:
                    expectations.append(torch.tensor([
                        [torch.dot(state[:, i].conj(), torch.matmul(op, state[:, i])).real.item() for op in e_ops.values()]
                        for i in range(state.shape[1])
                    ], device=device))
                else:
                    expectations.append(torch.tensor([
                        torch.dot(state.conj(), torch.matmul(op, state)).real.item() for op in e_ops.values()
                    ], device=device))

        state = rk4_step(rhs, t, state, dt)

        if normalize_output:
            if batch:
                norm = torch.linalg.norm(state.abs(), dim=0, keepdim=True)
                state = state / norm
            else:
                norm = torch.linalg.norm(state.abs())
                state = state / norm

    if batch:
        final_state = [tensor_to_qobj(state[:, i]) for i in range(state.shape[1])]
        states_qobj = [
            [tensor_to_qobj(states[j][:, i]) for j in range(len(states))]
            for i in range(state.shape[1])
        ] if store_states else None
    else:
        final_state = tensor_to_qobj(state, dims=dims) if dims else None
        states_qobj = [tensor_to_qobj(s, dims=dims) for s in states] if store_states else None

    expect_qobj = []
    if expectations:
        stacked = torch.tensor(expectations, dtype=torch.float32).flatten().unsqueeze(1).cpu().numpy()
        expect_qobj = [qt.Qobj(stacked)]

    return Result(
        states=states_qobj,
        expect=expect_qobj,
        final_state=final_state,
        times=list(tlist)
    )

