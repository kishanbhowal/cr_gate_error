import torch
import numpy as np
from typing import Callable, List, Union, Dict, Any
from dataclasses import dataclass

# Initialize PyJulia
from julia import Julia
Julia(compiled_modules=False)

# Load Julia module
from julia import Main
Main.include("/Users/qumacm4a/Desktop/pytorch/SchrSolver.jl")  # ✅ Change this to your actual path

# Define Julia Hamiltonian (can skip if H is passed from user)
Main.eval("""
σx = [0.0 + 0im 1.0 + 0im; 1.0 + 0im 0.0 + 0im]
σz = [1.0 + 0im 0.0 + 0im; 0.0 + 0im -1.0 + 0im]
H(t) = σx + sin(t) * σz
""")

# Result object like QuTiP
@dataclass
class Result:
    states: List[torch.Tensor]
    expect: Union[List[float], List[List[float]], Dict[str, List[float]]] = None


def julia_solve_segment(H_julia_name: str, psi0: torch.Tensor, t0: float, t1: float, dt: float,
                        backend: str = "metal", device: str = "mps") -> torch.Tensor:
    """
    Call Julia Schrödinger solver for high-resolution time evolution.
    """
    psi0_np = psi0.detach().cpu().numpy()
    H_julia = getattr(Main, H_julia_name)  # Get the Julia function H

    result = Main.SchrSolver.solve_segment(H_julia, psi0_np, (t0, t1), dt, backend=backend)
    return torch.tensor(np.array(result), dtype=torch.cfloat, device=device)


def sesolve_torch_with_julia(
    psi0: torch.Tensor,
    tlist: List[float],
    e_ops: Union[None, Callable[[float, torch.Tensor], float], List[Callable], Dict[str, Callable]] = None,
    dt: float = 0.01,
    backend: str = "metal",
    device: str = "mps",
    H_julia_name: str = "H"
) -> Result:
    """
    PyTorch + Julia hybrid sesolve that delegates fine time evolution to Julia.
    """

    psi = psi0.to(device)
    states = [psi.clone()]
    expectations = [] if e_ops is not None else None

    for i in range(len(tlist) - 1):
        t0, t1 = float(tlist[i]), float(tlist[i + 1])

        # Use Julia to evolve from t0 to t1
        segment = julia_solve_segment(H_julia_name, psi, t0, t1, dt, backend=backend, device=device)

        # Only final state from segment needed to match QuTiP logic
        psi = segment[-1]
        states.append(psi.clone())

        if e_ops is not None:
            if callable(e_ops):
                expectations.append(e_ops(t1, psi))
            elif isinstance(e_ops, list):
                expectations.append([op(t1, psi) for op in e_ops])
            elif isinstance(e_ops, dict):
                if i == 0:
                    expectations = {key: [] for key in e_ops}
                for key, op in e_ops.items():
                    expectations[key].append(op(t1, psi))

    return Result(states=states, expect=expectations)

