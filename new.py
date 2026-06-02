import torch
import numpy as np
from typing import Callable, Union, List, Dict
import qutip as qt
from qutip import Qobj


class Result:
    def __init__(self, states=None, expect=None, final_state=None, times=None):
        self.states = states or []
        self.expect = expect or []
        self.final_state = final_state
        self.times =[] if times is None else times

#ArrayLike: TypeAlias = _Buffer | _DualArrayLike[dtype[Any], complex | bytes | str]
def expect(L : List) :#-> list[ArrayLike]:
        return [np.array(e_op) for e_op in L.e_data.values()]



def qobj_to_tensor(q: qt.Qobj) -> torch.Tensor:
    return torch.tensor(q.full(), dtype=torch.complex128)

def tensor_to_qobj(t: torch.Tensor, dims) -> qt.Qobj:
     print("enters tensor to qobj")
     arr = t.cpu().tolist()
     print("required list:", arr)
     #return arr
     return qt.Qobj(arr, dims=dims)




def batch_rhs(H: torch.Tensor, states: torch.Tensor) -> torch.Tensor:
    return -1j * torch.matmul(H, states)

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
    e_op: Union[None, qt.Qobj, torch.Tensor, List, Dict, Callable[[float, Union[qt.Qobj, torch.Tensor]], torch.Tensor]] = None,
    args: dict = None,
    options: dict = None,
    propagator: bool = False,
    device: torch.device = torch.device("mps" if torch.cuda.is_available() else "cpu")
) -> Result:
    
    if isinstance(psi0, list):
        print("enters is instance")
        dims = psi0[0].dims if isinstance(psi0[0], qt.Qobj) else None
        psi0 = [qobj_to_tensor(p).flatten().to(device) if isinstance(p, qt.Qobj) else p for p in psi0]
        batch = True
    else:
        if isinstance(psi0, qt.Qobj):
            print("batch is false works")
            dims = psi0.dims
            psi0 = qobj_to_tensor(psi0).flatten().to(device)
            #print(psi0)
        else:
            dims = None
        batch = False

    if isinstance(H, qt.Qobj):
        H = qobj_to_tensor(H).to(device)
        #print(H)
    elif callable(H):
        user_H = H
        def H(t):
            h = user_H(t)
            return qobj_to_tensor(h).to(device) if isinstance(h, qt.Qobj) else h

    if isinstance(e_op, qt.Qobj):
        e_op = qobj_to_tensor(e_op).to(device)
        #print(e_op,"first wala")
    elif isinstance(e_op, list):
        e_op = [qobj_to_tensor(op).to(device) if isinstance(op, qt.Qobj) else op for op in e_op]
        #print(e_op,"second wala")
    elif isinstance(e_op, dict):
        e_op = {k: qobj_to_tensor(v).to(device) if isinstance(v, qt.Qobj) else v for k, v in e_op.items()}
        #print(e_op,"third wala")

    dtlist = torch.tensor(tlist, dtype=torch.float64, device = device)
    dt = dtlist[1] - dtlist[0]
    normalize_output = options.get("normalize_output", True) if options else True
    store_states = options.get("store_states", True) if options else True

    if batch:
        psi_stack = torch.stack(psi0, dim=1)
        print("this is satisfied")
        state = psi_stack.clone()
    else:
        state = psi0.clone()
        print("state is:",state)

    states = []
    expectations = []

    def rhs(t, state):
        H_t = H(t) if callable(H) else H
        return -1j * torch.matmul(H_t, state)

    for t in dtlist:
        #print(t)
        if store_states:
            states.append(state.clone())

        if e_op is not None:
            if callable(e_op):
                e_op(t.item(), state)
            elif isinstance(e_op, torch.Tensor):
                if batch:
                    expectations.append([
                        torch.matmul(state[:, i].conj().T, torch.matmul(e_op, state[:, i])).item()
                        for i in range(state.shape[1])
                    ])
                else:
                    expectations.append(torch.matmul(state.conj().T, torch.matmul(e_op, state)).item())
            elif isinstance(e_op, list):
                if batch:
                    expectations.append([
                        [torch.matmul(state[:, i].conj().T, torch.matmul(op, state[:, i])).item()
                         for op in e_op] for i in range(state.shape[1])
                    ])
                else:
                    expectations.append([
                        torch.matmul(state.conj().T, torch.matmul(op, state)).item() for op in e_op
                    ])
            elif isinstance(e_op, dict):
                if batch:
                    expectations.append([
                        {key: torch.matmul(state[:, i].conj().T, torch.matmul(op, state[:, i])).item()
                         for key, op in e_op.items()} for i in range(state.shape[1])
                    ])
                else:
                    expectations.append({
                        key: torch.matmul(state.conj().T, torch.matmul(op, state)).item()
                        for key, op in e_op.items()
                    })

        state = rk4_step(rhs, t, state, dt)

        if normalize_output:
            if batch:
                state = state / torch.linalg.norm(state, dim=0, keepdim=True)
            else:
                state = state / torch.norm(state)

        # Default init
    final_state = None
    states_qobj = None

    try:
        if batch:
            print("enters this if")
            final_state = [tensor_to_qobj(state[:, i]).to(device) for i in range(state.shape[1])]
            print(final_state)
            if store_states:
                states_qobj = [
                    [tensor_to_qobj(states[j][:, i]).to(device) for j in range(len(states))]
                    for i in range(state.shape[1])
                ]
        else:
            print(states)
            # state_vector = np.array([t.item() for t in states])
            # ket = Qobj(state_vector, dims=dims)
            for item in states :
                print(item)

            if dims is None:
                print("ye else to chal raha hai")
                dims = [[state.shape[0]], [1]]
                final_state = tensor_to_qobj(state, dims=dims).to(device)
            if store_states:               
                states_qobj = [tensor_to_qobj(s, dims=dims) for s in states]
                print("ye else to chal raha hai")
                print(states_qobj)
    except Exception as e:
        print("Error during final_state conversion:", e)
        print("State shape:", state.shape)
        final_state = None
        states_qobj = None

    result = Result(
        states=states_qobj,
        expect=np.array(expectations).reshape(-1,1),
        #expect=expect(expectations) if e_op is not None else None,
        final_state=final_state,
        times=list(tlist) if isinstance(tlist, np.ndarray) else tlist
    )

    return result
