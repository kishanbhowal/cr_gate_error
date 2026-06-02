# test_rk4.jl

function say_hello(name::String)
    return "Hello from Julia, " * name * "!"
end

function square_array(arr::Vector{Float64})
    return arr .^ 2
end
