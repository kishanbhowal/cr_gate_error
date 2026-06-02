module SchrSolver

using LinearAlgebra
using DifferentialEquations
using CUDA
using Metal
using OrdinaryDiffEq

export solve_segment

"""
    solve_segment(H::Function, ψ₀::Vector{ComplexF64}, tspan::Tuple{Float64, Float64}, dt::Float64;
                  backend::String="cpu")

Solve the time-dependent Schrödinger equation dψ/dt = -im * H(t) * ψ over `tspan`
with initial state `ψ₀` and time step `dt`.

Arguments:
- H: a function H(t) returning a Hermitian matrix (can use closures or interpolation).
- ψ₀: initial state vector.
- tspan: (t0, t1)
- dt: time step size
- backend: "cpu", "cuda", or "metal"
"""
function solve_segment(H::Function, ψ₀::Vector{ComplexF64}, tspan::Tuple{Float64, Float64}, dt::Float64;
                       backend::String="cpu")

    f(t, ψ) = -im * H(t) * ψ

    prob = ODEProblem(f, ψ₀, tspan)

    # Select fast method (non-stiff, adaptive)
    solver = Tsit5()

    if backend == "cpu"
        sol = solve(prob, solver, dt=dt, saveat=dt)
    elseif backend == "cuda"
        ψ₀_gpu = CUDA.CuArray(ψ₀)
        f_gpu(t, ψ) = -im * H(t) * ψ
        prob_gpu = ODEProblem(f_gpu, ψ₀_gpu, tspan)
        sol = solve(prob_gpu, solver, dt=dt, saveat=dt)
        return Array.(sol)  # return to CPU
    elseif backend == "metal"
        ψ₀_mtl = Metal.MtlArray(ψ₀)
        f_mtl(t, ψ) = -im * H(t) * ψ
        prob_mtl = ODEProblem(f_mtl, ψ₀_mtl, tspan)
        sol = solve(prob_mtl, solver, dt=dt, saveat=dt)
        return Array.(sol)
    else
        error("Unsupported backend: $backend")
    end

    return sol.u
end

end # module
