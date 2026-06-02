import torch
import numpy as np
from typing import Callable, Union, List, Dict
import qutip as qt
import time
# import julia
# julia.install()
from julia import Julia
from juliacall import QuantumODESolver as jl #.QuantumODESolver.QuantumODESolver

jl.include("QuantumODESolver.jl")
jl.eval("using .QuantumODESolver")
solver = jl.jl.QuantumODESolver
#Julia(compiled_modules=False)
#from julia import Main 
# Main.include("QuantumODESolver.jl")
# solver = Main.QuantumODESolver
     
try:
    from torchdiffeq import odeint
    _TORCHDIFFEQ_AVAILABLE = False
except ImportError:
    _TORCHDIFFEQ_AVAILABLE = False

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
                if callable(coeff):
                    try:
                        coeff_val = coeff(t.item(), args) if args else coeff(t.item())
                    except TypeError:
                        coeff_val = coeff(t.item())
                else:
                    coeff_val = coeff
                H_total += coeff_val * H_op
            return -1j * torch.matmul(H_total, psi)

    elif isinstance(H, qt.Qobj):
        H = qobj_to_tensor(H)
        def H_func(t, psi): return -1j * torch.matmul(H, psi)
    elif callable(H):
        def H_func(t, psi):
            H_t = H(t.item())
            H_t = qobj_to_tensor(H_t) if isinstance(H_t, qt.Qobj) else H_t.to(device)
            return -1j * torch.matmul(H_t, psi)
    else:
        raise TypeError("H must be either a Qobj or a callable or a list of [Qobj, coefficient]")

    t_tensor = torch.tensor(tlist, dtype=torch.float32, device=device)

    rtol = float(options.get("rtol", 1e-6)) if options else 1e-6
    atol = float(options.get("atol", 1e-8)) if options else 1e-8
    normalize_output = options.get("normalize_output", True) if options else True
    store_states = options.get("store_states", True) if options else True

    # start = time.time()
    if _TORCHDIFFEQ_AVAILABLE:
        try:
            solution = odeint(H_func, psi0_tensor.to(dtype=torch.complex64), t_tensor, method='dopri5', rtol=rtol, atol=atol)
        except Exception as e:
            raise RuntimeError(f"ODE integration failed: {e}")
        states = [solution[i] for i in range(len(t_tensor))] if store_states else []
        final_state = tensor_to_qobj(solution[-1], dims=dims) if dims else None
    else:
        #start = time.time()
        dt = t_tensor[1] - t_tensor[0]
        state = psi0_tensor.clone().to(device)
        states = []
        for t in t_tensor:
            if store_states:
                jl.eval("""
                    fuction H_func(t) 
                    [0.0 + 0im exp(-1im *t);
                     exp(1im *t) 0.0 +0im]
                    end        
                          """)
                sol = solver.solver_schrodinger_adaptive(jl.H_func, state, dt, solver=jl.Tsit5(), saveat=0.1)
                times = sol.t
                states = sol.u
                states.append(state.clone())
            # k1 = H_func(t, state)
            # k2 = H_func(t + dt / 2, state + dt * k1 / 2)
            # k3 = H_func(t + dt / 2, state + dt * k2 / 2)
            # k4 = H_func(t + dt, state + dt * k3)
            # state = state + (dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
            # end = time.time() - start
            #print(end)
            if normalize_output:
                try:
                    norm = torch.linalg.vector_norm(state)
                    if norm > 0:
                        state = state / norm
                except Exception:
                    pass
        final_state = tensor_to_qobj(state, dims=dims) if dims else None

    # end = time.time() - start
    #print(end)
    states_qobj = [tensor_to_qobj(s, dims=dims) for s in states] if store_states else None

    expect_qobj = []
    if e_ops is not None:
        if isinstance(e_ops, qt.Qobj):
            e_ops = qobj_to_tensor(e_ops)
        elif isinstance(e_ops, list):
            e_ops = [qobj_to_tensor(op) if isinstance(op, qt.Qobj) else op.to(device) for op in e_ops]

        expectations = []
        for state in states:
            if isinstance(e_ops, torch.Tensor):
                val = torch.matmul(state.conj(), torch.matmul(e_ops, state))
                expectations.append(val.real.item())
            elif isinstance(e_ops, list):
                #exp_list = []
                for op in e_ops:
                    val = torch.matmul(state.conj(), torch.matmul(op, state))
                    #exp_list.append(val.real.item())
                expectations.append(val.real.item())

        #print(expectations)
        #stacked = torch.tensor(expectations, dtype=torch.float32, device="cpu").flatten().unsqueeze(1).numpy()
        #print(stacked)
        expect_qobj = [np.array(expectations)]
        #print(expect_qobj)

    return Result(
        states=states_qobj,
        expect=expect_qobj,
        final_state=final_state,
        times=list(tlist)
    )