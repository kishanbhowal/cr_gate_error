using LinearAlgebra
using DifferentialEquations

# RHS: Schrödinger equation
function schrodinger_rhs!(dψ, ψ, p, t)
    H_t = p[:H](t)
    dψ[:] = -1im * H_t * ψ
end

# Solver wrapper
function solve_adaptive_rk4(H_func::Function, ψ0::Vector{ComplexF64}, tlist::Vector{Float64}; rtol=1e-6, atol=1e-8)
    p = Dict(:H => H_func)
    prob = ODEProblem(schrodinger_rhs!, ψ0, (tlist[1], tlist[end]), p)
    sol = solve(prob, Tsit5(); saveat=tlist, reltol=rtol, abstol=atol)
    return sol.u
end
