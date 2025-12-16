using NPZ
using JSON
include("../other_cleansers/spectre/dkk17.jl")

# Get command line arguments
array_path = ARGS[1]
params_path = ARGS[2]
output_path = ARGS[3]

# Load data
reps = npzread(array_path)
params = JSON.parsefile(params_path)

# Call the appropriate function
func_name = params["function"]

try
    if func_name == "rcov"
        result = rcov(reps, params["eps"], params["tau"], params["k"])
    elseif func_name == "rmean"
        result = rmean(reps, params["eps"], params["tau"], params["nu"])
    else
        error("Unknown function: $func_name")
    end
    
    # Save result
    npzwrite(output_path, result)
    
    # Signal success
    println("SUCCESS")
catch e
    println("ERROR: $e")
    exit(1)
end
