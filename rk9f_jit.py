import jax
import jax.numpy as jnp
import qutip as qt
import numpy as np
import diffrax
from typing import Callable, Union, List

device = jax.devices("cpu")[0]
print(f"Using JAX device: {device}")

class Result:
    def __init__(self, states=None, expect=None, final_state=None, times=None):
        self.states = states if states is not None else []
        self.expect = expect if expect is not None else []
        self.final_state = final_state
        self.times = list(times) if times is not None else []

    def __repr__(self):
        return (
            f"<Result\n"
            f"  Solver: sesolve_gpu (JAX-Diffrax)\n"
            f"  Time interval: [{self.times[0]}, {self.times[-1]}] ({len(self.times)} steps)\n"
            f"  Number of e_ops: {len(self.expect)}\n>"
        )

def qobj_to_jax(q: qt.Qobj) -> jnp.ndarray:
    return jnp.array(q.full(), dtype=jnp.complex128)

def tensor_to_qobj(t: jnp.ndarray, dims=None) -> qt.Qobj:
    return qt.Qobj(np.array(t), dims=dims)

def sesolve_gpu(H, psi0, tlist, e_ops=None, args=None, options=None, propagator=False) -> Result:
    tlist = jnp.array(tlist, dtype=jnp.float64)
    t0, t1 = float(tlist[0]), float(tlist[-1])

    if isinstance(psi0, qt.Qobj):
        dims = psi0.dims
        psi0 = qobj_to_jax(psi0).flatten()
    else:
        dims = None
        psi0 = psi0.flatten()

    psi0 = jax.device_put(psi0, device=device)

    # Determine H_func
    if isinstance(H, list):
        H_static = qobj_to_jax(H[0]) if isinstance(H[0], qt.Qobj) else H[0]
        H_td = []
        for H_op, coeff in H[1:]:
            H_op = qobj_to_jax(H_op) if isinstance(H_op, qt.Qobj) else H_op
            H_td.append((H_op, coeff))

        def hamiltonian(t, args):
            H_total = H_static
            for H_op, coeff in H_td:
                cval = coeff(t, args) if callable(coeff) else coeff
                H_total = H_total + cval * H_op
            return H_total

    elif isinstance(H, qt.Qobj):
        H_matrix = qobj_to_jax(H)
        def hamiltonian(t, args): return H_matrix

    elif callable(H):
        def hamiltonian(t, args):
            H_t = H(t)
            return qobj_to_jax(H_t) if isinstance(H_t, qt.Qobj) else H_t

    else:
        raise TypeError("Invalid Hamiltonian type")

    # Define Schrodinger RHS
    def schrodinger_rhs(t, y, args):
        Ht = hamiltonian(t, args)
        return -1j * (Ht @ y)

    # Solver config
    rtol = float(options.get("rtol", 1e-7)) if options else 1e-7
    atol = float(options.get("atol", 1e-8)) if options else 1e-8
    solver = diffrax.Dopri5(rtol=rtol, atol=atol)
    saveat = diffrax.SaveAt(ts=tlist)


    # Solve the ODE
    sol = diffrax.diffeqsolve(
        diffrax.ODETerm(schrodinger_rhs),
        solver=solver,
        t0=t0,
        t1=t1,
        dt0=options.get("dt", 0.1) if options else 0.1,
        y0=psi0,
        args=args,
        saveat=saveat,
    )

    states = list(sol.ys)
    final_state = tensor_to_qobj(sol.ys[-1], dims=dims) if dims else None
    states_qobj = [tensor_to_qobj(s, dims=dims) for s in states]

    # Expectation values
    expect_qobj = []
    if e_ops is not None:
        if isinstance(e_ops, qt.Qobj):
            e_ops = [e_ops]
        e_ops = [qobj_to_jax(op) if isinstance(op, qt.Qobj) else op for op in e_ops]

        def expectation(psi, op):
            return jnp.real(jnp.vdot(psi, op @ psi))

        expectations = []
        for op in e_ops:
            exps = [expectation(state, op) for state in sol.ys]
            expectations.append(np.array(exps))
        expect_qobj = expectations

    return Result(
        states=states_qobj,
        expect=expect_qobj,
        final_state=final_state,
        times=np.array(tlist)
    )
