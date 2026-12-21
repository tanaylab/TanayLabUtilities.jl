"""
Report what Julia compiled for our packages, to find what their workloads miss. Julia writes a compile trace when it
starts with `--trace-compile=<file> --trace-compile-timing`. [`compile_report`](@ref) summarizes such a trace.

If the environment variable `METACELLS_TRACE_COMPILE` is set, the report of the session's trace is written at exit,
beside the trace: a trace `<name>.jl` gets the report `<name>.txt`. This needs the session to start with a trace file
and its timing. Otherwise, loading the package warns that there will be no report. The variable is the base name of the
files of a traced session, for the tools which start Julia with a trace (`1` means `metacells_compiles` in the working
directory).
"""
module CompileReports

export compile_report

# Our Julia packages. A compiled method belongs to the first of these that it names.
const OUR_PACKAGES = ("MetacellsGraphs", "Metacells", "SomeGraphs", "DataAxesFormats", "TanayLabUtilities")

# A line of a compile trace written with `--trace-compile-timing`: the time, the method, and whether it was compiled
# again because a loaded package invalidated it.
const TRACE_LINE = r"^#=\s*([0-9.]+) ms =# (precompile\(.*\))( # recompile)?$"

# The trace this session writes, and the file its report is written into at exit, if `METACELLS_TRACE_COMPILE` is set.
TRACE_PATH::String = ""
REPORT_PATH::String = ""

function __init__()::Nothing
    if !isempty(get(ENV, "METACELLS_TRACE_COMPILE", "")) && ccall(:jl_generating_output, Cint, ()) == 0
        options = Base.JLOptions()
        trace_path = options.trace_compile == C_NULL ? "" : unsafe_string(options.trace_compile)
        if trace_path in ("", "stderr", "stdout") || options.trace_compile_timing == 0
            @warn (
                "METACELLS_TRACE_COMPILE is set, but Julia didn't start with " *
                "--trace-compile=<file> --trace-compile-timing, so there will be no compile report"
            )
        else
            global TRACE_PATH = abspath(trace_path)
            global REPORT_PATH = report_path_of_trace(TRACE_PATH)
            atexit(write_compile_report)
        end
    end
    return nothing
end

# The path of the report of the trace at the `trace_path`: `<name>.jl` gets `<name>.txt`.
function report_path_of_trace(trace_path::AbstractString)::String
    return endswith(trace_path, ".jl") ? trace_path[1:(end - 3)] * ".txt" : trace_path * ".txt"
end

# Write the report of this session's trace into its report file.
function write_compile_report()::Nothing
    mkpath(dirname(REPORT_PATH))
    write(REPORT_PATH, compile_report(TRACE_PATH))
    return nothing
end

"""
    compile_report(trace_path::AbstractString)::String

The report of the methods of our packages in a compile trace written with `--trace-compile-timing`. It starts with the
versions of Julia and of our loaded packages. Then, for each of our packages, it lists the methods compiled for it, with
the total time of each, most time first. A method compiled again, because a loaded package invalidated it, is marked
`# recompile`. A method belongs to the first of our packages that it names. If none of our methods compiled, the report
says `Nothing compiled.`

```jldoctest
trace_path = tempname()
write(
    trace_path,
    "#=   12.5 ms =# precompile(Tuple{typeof(TanayLabUtilities.Brief.brief), Int64})\\n" *
    "#=    3.0 ms =# precompile(Tuple{typeof(Base.sum), Vector{Int64}})\\n" *
    "#=    1.5 ms =# precompile(Tuple{typeof(TanayLabUtilities.Brief.brief), Int64}) # recompile\\n",
)
report = compile_report(trace_path)
print(report[findfirst("What compiled", report).start:end])

# output

What compiled of each of our Julia packages (for their Workloads):
TanayLabUtilities:
        14.0 ms precompile(Tuple{typeof(TanayLabUtilities.Brief.brief), Int64}) # recompile
```
"""
function compile_report(trace_path::AbstractString)::String
    milliseconds_per_statement_per_package = Dict{String, Dict{String, Float64}}()
    recompiled_statements = Set{String}()
    if isfile(trace_path)
        for line in eachline(trace_path)
            trace_match = match(TRACE_LINE, line)
            if trace_match !== nothing
                statement = String(trace_match[2]::AbstractString)
                package = our_package(statement)
                if package !== nothing
                    milliseconds_per_statement =
                        get!(Dict{String, Float64}, milliseconds_per_statement_per_package, package)
                    milliseconds_per_statement[statement] =
                        get(milliseconds_per_statement, statement, 0.0) + parse(Float64, trace_match[1]::AbstractString)
                    if trace_match[3] !== nothing
                        push!(recompiled_statements, statement)
                    end
                end
            end
        end
    end

    lines = versions_lines()
    push!(lines, "")
    if isempty(milliseconds_per_statement_per_package)
        push!(lines, "Nothing compiled.")
    else
        push!(lines, "What compiled of each of our Julia packages (for their Workloads):")
        for package in OUR_PACKAGES
            milliseconds_per_statement = get(milliseconds_per_statement_per_package, package, nothing)
            if milliseconds_per_statement !== nothing
                push!(lines, "$(package):")
                for (statement, milliseconds) in sort!(collect(milliseconds_per_statement); by = pair -> -pair[2])
                    recompile = statement in recompiled_statements ? " # recompile" : ""
                    push!(lines, "    $(lpad(string(round(milliseconds; digits = 1)), 8)) ms $(statement)$(recompile)")
                end
            end
        end
    end
    return join(lines, "\n") * "\n"
end

# The first of our packages that a compiled method names, if any.
function our_package(statement::AbstractString)::Union{String, Nothing}
    for package in OUR_PACKAGES
        if occursin("$(package).", statement)
            return package
        end
    end
    return nothing
end

# The lines of the report with the versions of Julia and of our loaded packages.
function versions_lines()::Vector{String}
    lines = ["Julia: $(VERSION)"]
    loaded_modules = Dict(key.name => loaded_module for (key, loaded_module) in Base.loaded_modules)
    for package in OUR_PACKAGES
        loaded_module = get(loaded_modules, package, nothing)
        if loaded_module !== nothing
            push!(lines, "$(package): $(pkgversion(loaded_module))")
        end
    end
    return lines
end

end  # module
