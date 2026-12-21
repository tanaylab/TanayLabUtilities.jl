import TanayLabUtilities.CompileReports
import TanayLabUtilities.CompileReports.report_path_of_trace
import TanayLabUtilities.CompileReports.write_compile_report

nested_test("compile_reports") do
    trace_path = tempname()

    nested_test("our methods") do
        write(
            trace_path,
            "#=    2.0 ms =# precompile(Tuple{typeof(Metacells.Contracts.gene_axis), Symbol})\n" *
            "#=   12.5 ms =# precompile(Tuple{typeof(TanayLabUtilities.Brief.brief), Int64})\n" *
            "#=    3.0 ms =# precompile(Tuple{typeof(Base.sum), Vector{Int64}})\n" *
            "precompile(Tuple{typeof(TanayLabUtilities.Brief.brief), Float64})\n" *
            "#=   20.0 ms =# precompile(Tuple{typeof(MetacellsGraphs.plot), Metacells.Contracts.Axis})\n" *
            "#=    1.5 ms =# precompile(Tuple{typeof(TanayLabUtilities.Brief.brief), Int64}) # recompile\n" *
            "#=    4.0 ms =# precompile(Tuple{typeof(TanayLabUtilities.Brief.brief), Bool})\n",
        )
        report = compile_report(trace_path)
        @test startswith(report, "Julia: $(VERSION)\nTanayLabUtilities: $(pkgversion(TanayLabUtilities))\n\n")
        @test report[findfirst("What compiled", report).start:end] ==
              "What compiled of each of our Julia packages (for their Workloads):\n" *
              "MetacellsGraphs:\n" *
              "        20.0 ms precompile(Tuple{typeof(MetacellsGraphs.plot), Metacells.Contracts.Axis})\n" *
              "Metacells:\n" *
              "         2.0 ms precompile(Tuple{typeof(Metacells.Contracts.gene_axis), Symbol})\n" *
              "TanayLabUtilities:\n" *
              "        14.0 ms precompile(Tuple{typeof(TanayLabUtilities.Brief.brief), Int64}) # recompile\n" *
              "         4.0 ms precompile(Tuple{typeof(TanayLabUtilities.Brief.brief), Bool})\n"
        return nothing
    end

    nested_test("nothing compiled") do
        write(trace_path, "#=    3.0 ms =# precompile(Tuple{typeof(Base.sum), Vector{Int64}})\n")
        @test endswith(compile_report(trace_path), "\n\nNothing compiled.\n")
        return nothing
    end

    nested_test("no trace") do
        @test endswith(compile_report(tempname()), "\n\nNothing compiled.\n")
        return nothing
    end

    nested_test("report path") do
        @test report_path_of_trace("/traces/run.123.jl") == "/traces/run.123.txt"
        @test report_path_of_trace("/traces/run.trace") == "/traces/run.trace.txt"
        return nothing
    end

    nested_test("warns without a timed trace") do
        command = `$(Base.julia_cmd()) --project=$(Base.active_project()) --eval "using TanayLabUtilities"`
        errors = IOBuffer()
        run(pipeline(addenv(command, "METACELLS_TRACE_COMPILE" => "1"); stderr = errors))
        @test occursin("so there will be no compile report", String(take!(errors)))
        return nothing
    end

    nested_test("at exit") do
        write(trace_path, "#=    4.0 ms =# precompile(Tuple{typeof(TanayLabUtilities.Brief.brief), Bool})\n")
        report_path = joinpath(tempname(), "traced.$(getpid()).txt")
        previous_trace_path = CompileReports.TRACE_PATH
        previous_report_path = CompileReports.REPORT_PATH
        CompileReports.TRACE_PATH = trace_path
        CompileReports.REPORT_PATH = report_path
        try
            write_compile_report()
        finally
            CompileReports.TRACE_PATH = previous_trace_path
            CompileReports.REPORT_PATH = previous_report_path
        end
        @test read(report_path, String) == compile_report(trace_path)
        return nothing
    end
end
