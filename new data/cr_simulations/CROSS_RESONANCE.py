"""Cross-resonance gate simulation with Dynamiqs.

The script models a two-qubit effective CR Hamiltonian,

    H = 1/2 * (IX * IX_rate + ZI * ZI_rate + ZX * ZX_rate + ZZ * ZZ_rate),

with optional amplitude damping and pure dephasing.  It reconstructs the
Pauli-transfer matrix by evolving the 16 Hermitian two-qubit Pauli operators,
then reports gate fidelity and a Pauli-twirled error model suitable as a first
input for stabilizer/error-correction studies.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import dynamiqs as dq
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import expm


PAULI_SINGLE = ("I", "X", "Y", "Z")


@dataclass(frozen=True)
class CRParams:
    """All rates use rad/ns and all decoherence times use ns."""

    zx_rate: float = 2 * math.pi * 0.0040
    ix_rate: float = 2 * math.pi * 0.0012
    zi_rate: float = 2 * math.pi * 0.0004
    zz_rate: float = 2 * math.pi * 0.0002
    target_angle: float = math.pi / 2
    t1_control: float = 30_000.0
    t1_target: float = 28_000.0
    tphi_control: float = 45_000.0
    tphi_target: float = 40_000.0
    samples: int = 101

    @property
    def gate_time(self) -> float:
        return self.target_angle / abs(self.zx_rate)


def pauli_ops() -> dict[str, dq.QArray]:
    single = {
        "I": dq.eye(2),
        "X": dq.sigmax(),
        "Y": dq.sigmay(),
        "Z": dq.sigmaz(),
    }
    return {
        a + b: dq.tensor(single[a], single[b]).asdense()
        for a in PAULI_SINGLE
        for b in PAULI_SINGLE
    }


def dense_np(op: dq.QArray) -> np.ndarray:
    return np.asarray(op.to_numpy(), dtype=np.complex128)


def build_hamiltonian(params: CRParams, ops: dict[str, dq.QArray]) -> dq.QArray:
    return (
        0.5
        * (
            params.ix_rate * ops["IX"]
            + params.zi_rate * ops["ZI"]
            + params.zx_rate * ops["ZX"]
            + params.zz_rate * ops["ZZ"]
        )
    ).asdense()


def build_jump_ops(params: CRParams) -> list[dq.QArray]:
    ident = dq.eye(2)
    sm = dq.sigmam()
    z = dq.sigmaz()

    jumps: list[dq.QArray] = []
    if params.t1_control > 0:
        jumps.append((math.sqrt(1.0 / params.t1_control) * dq.tensor(sm, ident)).asdense())
    if params.t1_target > 0:
        jumps.append((math.sqrt(1.0 / params.t1_target) * dq.tensor(ident, sm)).asdense())
    if params.tphi_control > 0:
        jumps.append((math.sqrt(1.0 / (2 * params.tphi_control)) * dq.tensor(z, ident)).asdense())
    if params.tphi_target > 0:
        jumps.append((math.sqrt(1.0 / (2 * params.tphi_target)) * dq.tensor(ident, z)).asdense())
    return jumps

def ideal_zx_unitary(params: CRParams, ops: dict[str, dq.QArray]) -> np.ndarray:
    zx = dense_np(ops["ZX"])
    sign = 1 if params.zx_rate >= 0 else -1
    return expm(-0.5j * sign * params.target_angle * zx)


def evolve_operator(
    operator: dq.QArray,
    hamiltonian: dq.QArray,
    jumps: list[dq.QArray],
    tsave: jnp.ndarray,
) -> np.ndarray:
    result = dq.mesolve(
        hamiltonian,
        jumps,
        operator,
        tsave,
        options=dq.Options(save_states=False, progress_meter=False),
    )
    return np.asarray(result.final_state.to_numpy(), dtype=np.complex128)


def process_ptm(
    ops: dict[str, dq.QArray],
    hamiltonian: dq.QArray,
    jumps: list[dq.QArray],
    tsave: jnp.ndarray,
) -> tuple[list[str], np.ndarray]:
    labels = [a + b for a in PAULI_SINGLE for b in PAULI_SINGLE]
    matrices = [dense_np(ops[label]) for label in labels]
    dim = matrices[0].shape[0]

    ptm = np.zeros((len(labels), len(labels)), dtype=np.float64)
    for col, label in enumerate(labels):
        evolved = evolve_operator(ops[label], hamiltonian, jumps, tsave)
        for row, pauli in enumerate(matrices):
            ptm[row, col] = np.real_if_close(np.trace(pauli @ evolved) / dim)
    return labels, ptm


def ideal_ptm(labels: list[str], ops: dict[str, dq.QArray], unitary: np.ndarray) -> np.ndarray:
    matrices = [dense_np(ops[label]) for label in labels]
    dim = matrices[0].shape[0]
    ptm = np.zeros((len(labels), len(labels)), dtype=np.float64)
    for col, pauli in enumerate(matrices):
        evolved = unitary @ pauli @ unitary.conj().T
        for row, basis in enumerate(matrices):
            ptm[row, col] = np.real_if_close(np.trace(basis @ evolved) / dim)
    return ptm


def average_gate_fidelity(ptm: np.ndarray, target_ptm: np.ndarray) -> float:
    dim = 4
    process_trace = np.trace(target_ptm.T @ ptm)
    return float((process_trace + dim) / (dim * (dim + 1)))


def pauli_twirled_probabilities(
    labels: list[str],
    error_ptm: np.ndarray,
    ops: dict[str, dq.QArray],
) -> dict[str, float]:
    diagonal = np.real(np.diag(error_ptm))
    paulis = [dense_np(ops[label]) for label in labels]
    signs = np.zeros((len(labels), len(labels)), dtype=np.float64)

    for row, basis in enumerate(paulis):
        for col, err in enumerate(paulis):
            conjugated = err @ basis @ err.conj().T
            signs[row, col] = np.real_if_close(np.trace(basis @ conjugated) / 4)

    probs = signs.T @ diagonal / len(labels)
    probs[np.abs(probs) < 1e-12] = 0.0
    return {label: float(prob) for label, prob in zip(labels, probs)}


def simulate(params: CRParams) -> dict[str, object]:
    ops = pauli_ops()
    hamiltonian = build_hamiltonian(params, ops)
    jumps = build_jump_ops(params)
    tsave = jnp.linspace(0.0, params.gate_time, params.samples)

    labels, ptm = process_ptm(ops, hamiltonian, jumps, tsave)
    target = ideal_ptm(labels, ops, ideal_zx_unitary(params, ops))
    error_ptm = ptm @ np.linalg.inv(target)
    fidelity = average_gate_fidelity(ptm, target)
    depolarizing_p = 4.0 / 3.0 * max(0.0, 1.0 - fidelity)
    pauli_probs = pauli_twirled_probabilities(labels, error_ptm, ops)

    return {
        "params": asdict(params) | {"gate_time_ns": params.gate_time},
        "average_gate_fidelity": fidelity,
        "average_gate_infidelity": 1.0 - fidelity,
        "equivalent_two_qubit_depolarizing_p": depolarizing_p,
        "pauli_labels": labels,
        "ptm": ptm.tolist(),
        "ideal_ptm": target.tolist(),
        "error_ptm": error_ptm.tolist(),
        "pauli_twirled_probabilities": pauli_probs,
    }


def plot_error_probabilities(data: dict[str, object], path: Path) -> None:
    probs = data["pauli_twirled_probabilities"]
    assert isinstance(probs, dict)
    error_items = [(label, prob) for label, prob in probs.items() if label != "II"]
    error_items.sort(key=lambda item: abs(item[1]), reverse=True)
    top = error_items[:12]

    fig, ax = plt.subplots(figsize=(9, 4.8))
    labels = [label for label, _ in top]
    values = [max(0.0, float(value)) for _, value in top]
    ax.bar(labels, values, color="#33658a")
    ax.set_ylabel("Pauli-twirled probability")
    ax.set_title("Dominant CR gate Pauli errors")
    ax.set_yscale("log")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--zx-rate-mhz", type=float, default=4.0)
    parser.add_argument("--ix-rate-mhz", type=float, default=1.2)
    parser.add_argument("--zi-rate-mhz", type=float, default=0.4)
    parser.add_argument("--zz-rate-mhz", type=float, default=0.2)
    parser.add_argument("--target-angle", type=float, default=math.pi / 2)
    parser.add_argument("--t1-control-ns", type=float, default=30_000.0)
    parser.add_argument("--t1-target-ns", type=float, default=28_000.0)
    parser.add_argument("--tphi-control-ns", type=float, default=45_000.0)
    parser.add_argument("--tphi-target-ns", type=float, default=40_000.0)
    parser.add_argument("--samples", type=int, default=101)
    return parser.parse_args()


def mhz_to_rad_per_ns(value_mhz: float) -> float:
    return 2 * math.pi * value_mhz * 1e-3


def main() -> None:
    args = parse_args()
    params = CRParams(
        zx_rate=mhz_to_rad_per_ns(args.zx_rate_mhz),
        ix_rate=mhz_to_rad_per_ns(args.ix_rate_mhz),
        zi_rate=mhz_to_rad_per_ns(args.zi_rate_mhz),
        zz_rate=mhz_to_rad_per_ns(args.zz_rate_mhz),
        target_angle=args.target_angle,
        t1_control=args.t1_control_ns,
        t1_target=args.t1_target_ns,
        tphi_control=args.tphi_control_ns,
        tphi_target=args.tphi_target_ns,
        samples=args.samples,
    )

    data = simulate(params)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "cr_gate_results.json"
    plot_path = args.output_dir / "pauli_errors.png"
    json_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    plot_error_probabilities(data, plot_path)

    probs = data["pauli_twirled_probabilities"]
    assert isinstance(probs, dict)
    dominant = sorted(
        ((label, prob) for label, prob in probs.items() if label != "II"),
        key=lambda item: abs(item[1]),
        reverse=True,
    )[:5]

    print(f"Gate time: {data['params']['gate_time_ns']:.3f} ns")
    print(f"Average gate fidelity to ZX90: {data['average_gate_fidelity']:.8f}")
    print(f"Average gate infidelity: {data['average_gate_infidelity']:.3e}")
    print(f"Equivalent 2q depolarizing p: {data['equivalent_two_qubit_depolarizing_p']:.3e}")
    print("Dominant Pauli-twirled errors:")
    for label, prob in dominant:
        print(f"  {label}: {prob:.3e}")
    print(f"Wrote {json_path}")
    print(f"Wrote {plot_path}")


if __name__ == "__main__":
    main()