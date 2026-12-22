"""
Generic utilities used by the Julia code for the Tanay lab.

This is a somewhat arbitrary collection of "generally useful" functions, created on an as-needed bases. No claim is made
for true universality or for suitability for a particular purpose.

If you write `using TanayLabUtilities` everything will be exported into your global namespaces. Since this is a
collection of loosely related functions, you may prefer to write `using TanayLabUtilities.SomethingSpecific` instead, or
just import the specific symbol(s) you need.

!!! note

    Loading this package sets BLAS to a single thread for the whole process. BLAS results depend on the number of its
    threads, so this makes results reproducible. The setting is left alone if any of `OPENBLAS_NUM_THREADS`,
    `GOTO_NUM_THREADS`, `OMP_NUM_THREADS` or `MKL_NUM_THREADS` is set. A value other than 1 logs a warning, since
    results then aren't reproducible. Calling `BLAS.set_num_threads` after loading the package also overrides the
    setting. Either way, BLAS uses a single thread while parallel loops run, so their workers don't each start BLAS
    threads.

The included modules are:

![](assets/modules.svg)
"""
module TanayLabUtilities

using Reexport

include("types.jl")
@reexport using .Types

include("barriers.jl")
@reexport using .Barriers

include("brief.jl")
@reexport using .Brief

include("flame_time.jl")
@reexport using .FlameTime

include("logger.jl")
@reexport using .Logger

include("parallel_storage.jl")
@reexport using .ParallelStorage

include("unique_names.jl")
@reexport using .UniqueNames

include("duplicates.jl")
@reexport using .Duplicates

include("handlers.jl")
@reexport using .Handlers

include("documentation.jl")
@reexport using .Documentation

include("read_only_arrays.jl")
@reexport using .ReadOnlyArrays

include("matrix_layouts.jl")
@reexport using .MatrixLayouts

include("checked_turbo.jl")
@reexport using .CheckedTurbo

include("cross_validations.jl")
@reexport using .CrossValidations

include("pending_values.jl")
@reexport using .PendingValues

include("global_weak_cache.jl")
@reexport using .GlobalWeakCache

include("mostly_read_write_locks.jl")
@reexport using .MostlyReadWriteLocks

include("handoff_rings.jl")
@reexport using .HandoffRings

include("parallel_loops.jl")
@reexport using .ParallelLoops

include("matrix_formats.jl")
@reexport using .MatrixFormats

include("kmeans.jl")
@reexport using .KMeans

include("permute.jl")
@reexport using .Permute

include("parallel_distances.jl")
@reexport using .ParallelDistances

include("cached_ispath.jl")
@reexport using .CachedIsPath

include("extended_read_write_locks.jl")
@reexport using .ExtendedReadWriteLocks

include("sparse_statistics.jl")
@reexport using .SparseStatistics

include("sparse_columns.jl")
@reexport using .SparseColumns

include("downsample.jl")
@reexport using .Downsample

include("zero_correlation.jl")
@reexport using .ZeroCorrelation

include("grouped_correlations.jl")
@reexport using .GroupedCorrelations

include("chi_squared.jl")
@reexport using .ChiSquared

include("memory_mappings.jl")
@reexport using .MemoryMappings

include("band_sweeps.jl")
@reexport using .BandSweeps

include("bits_loops.jl")
@reexport using .BitsLoops

include("strip_major_matrices.jl")
@reexport using .StripMajorMatrices

include("compile_reports.jl")
@reexport using .CompileReports

include("workloads.jl")

end  # module
