
import torch
import numpy as np
import qutip as qt
from torchdiffeq import odeint

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#print(f"Using device: {device}")

class Result:
    def __init__(self, states=None, expect=None, final_state=None, times=None):
        self.states = states if states is not None else []
        self.expect = expect if expect is not None else []
        self.final_state = final_state
        self.times = list(times) if times is not None else []

    def __repr__(self):
        return (
            f"<Result\n"
            f"  Solver: sesolve_gpu\n"
            f"  Time interval: [{self.times[0]}, {self.times[-1]}] ({len(self.times)} steps)\n"
            f"  States saved.\n"
            f">"
        )

def qobj_to_tensor(q: qt.Qobj) -> torch.Tensor:
    return torch.tensor(q.full(), dtype=torch.complex128, device=device)

def tensor_to_qobj(t: torch.Tensor, dims=None) -> qt.Qobj:
    return qt.Qobj(t.detach().cpu().numpy(), dims=dims)

def complex_to_real(x: torch.Tensor) -> torch.Tensor:
    return torch.view_as_real(x)

def real_to_complex(x: torch.Tensor) -> torch.Tensor:
    return torch.view_as_complex(x)

def wrap_complex_ode_batched(f, batch_size, dim):
    def wrapped(t, y_real):
        y = real_to_complex(y_real.reshape(-1, 2)).reshape(batch_size, dim)
        dydt = f(t, y)
        return complex_to_real(dydt).reshape(-1)
    return wrapped

def sesolve_gpu(H, psi0, tlist, args=None, options=None):
    # --------------------------
    # 1️⃣ Parse initial states
    # --------------------------
    if isinstance(psi0, list):
        psi0_tensor = torch.stack([
            qobj_to_tensor(p).flatten() if isinstance(p, qt.Qobj) else p.to(device)
            for p in psi0
        ], dim=0)
        dims = psi0[0].dims if isinstance(psi0[0], qt.Qobj) else None
    else:
        psi0_tensor = qobj_to_tensor(psi0).flatten().unsqueeze(0) if isinstance(psi0, qt.Qobj) else psi0.unsqueeze(0)
        dims = psi0.dims if isinstance(psi0, qt.Qobj) else None

    batch_size, dim = psi0_tensor.shape

    # --------------------------
    # 2️⃣ Build Hamiltonian ODE
    # --------------------------
    if isinstance(H, list):
        H_static = qobj_to_tensor(H[0]) if isinstance(H[0], qt.Qobj) else H[0].to(device)
        H_td = []
        for op, coeff in H[1:]:
            op_t = qobj_to_tensor(op) if isinstance(op, qt.Qobj) else op.to(device)
            H_td.append((op_t, coeff))

        def H_func(t, psi):
            Ht = H_static.clone()
            for op, coeff in H_td:
                val = coeff(t.item(), args) if callable(coeff) and args else coeff(t.item()) if callable(coeff) else coeff
                Ht += val * op
            return -1j * torch.einsum('ij,bj->bi', Ht, psi)

    elif isinstance(H, qt.Qobj):
        H_t = qobj_to_tensor(H)
        def H_func(t, psi):
            return -1j * torch.einsum('ij,bj->bi', H_t, psi)

    elif callable(H):
        def H_func(t, psi):
            H_t = H(t.item())
            H_t = qobj_to_tensor(H_t) if isinstance(H_t, qt.Qobj) else H_t.to(device)
            return -1j * torch.einsum('ij,bj->bi', H_t, psi)
    else:
        raise TypeError("H must be Qobj, list or callable.")

    # --------------------------
    # 3️⃣ Prepare ODE solve
    # --------------------------
    t_tensor = torch.tensor(tlist, device=device, dtype=torch.float64)
    dt = float(options.get("dt", (t_tensor[1] - t_tensor[0]).item())) if options else (t_tensor[1] - t_tensor[0]).item()
    rtol = float(options.get("rtol", 1e-5)) if options else 1e-5
    atol = float(options.get("atol", 1e-7)) if options else 1e-7

    psi0_real = complex_to_real(psi0_tensor).view(-1)

    # --------------------------
    # 4️⃣ Integrate using torchdiffeq
    # --------------------------
    wrapped = wrap_complex_ode_batched(H_func, batch_size, dim)
    sol_real = odeint(wrapped, psi0_real, t_tensor, method='dopri8', rtol=rtol, atol=atol)
    sol = real_to_complex(sol_real.view(len(tlist), batch_size, dim, 2)).squeeze(-1)

    # --------------------------
    # 5️⃣ Rebuild Qobj output
    # --------------------------
    result = {}
    for b in range(batch_size):
        result[b] = [tensor_to_qobj(sol[i, b], dims=dims) for i in range(len(t_tensor))]

    
    return Result(
        states = result[0] if batch_size == 1 else result,
        final_state = result[0][-1] if batch_size == 1 else {k: v[-1] for k,v in result.items()},
        times = list(t_tensor.cpu().numpy())
    )
