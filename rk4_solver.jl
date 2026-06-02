using DifferentialEquations
using LinearAlgebra

function schrodinger_rhs!(dψ, ψ, p, t)
    H = p.H
    dψ[:] = -im * H * ψ
end

function solve_rk4(H::Matrix{ComplexF64}, ψ0::Vector{ComplexF64}, tspan::Tuple{Float64, Float64}, tlist::Vector{Float64})
    prob = ODEProblem(schrodinger_rhs!, ψ0, tspan, (; H=H))
    sol = solve(prob, RK4(), saveat=tlist)
    return sol.u  # returns array of states
end
