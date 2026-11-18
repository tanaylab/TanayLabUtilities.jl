nested_test("grouped_correlations") do
    # Reference: per-series Pearson correlation between fixed and variable, averaged over series,
    # using the same zero-variance-as-0 convention as the incremental code.
    function reference_mean(fixed, variable)
        n_series = size(fixed, 2)
        return mean(zero_cor_between_vectors(fixed[:, s], variable[:, s]) for s in 1:n_series)
    end

    nested_test("correlation_from_sums of a constant series is zero") do
        # Repeating 0.1 five times leaves a positive rounding residue in `n Σx² - (Σx)²` and in the covariance.
        correlation_from_sums = TanayLabUtilities.GroupedCorrelations.correlation_from_sums
        fixed = fill(0.1, 5)
        variable = [3.3, 1.7, 8.8, 0.2, 4.4]
        @test correlation_from_sums(
            sum(fixed),
            sum(fixed .^ 2),
            sum(variable),
            sum(variable .^ 2),
            sum(fixed .* variable),
            5,
        ) == 0
    end

    nested_test("build + mean_correlation match per-series Pearson") do
        fixed = Float32[1 2 3; 3 1 4; 2 4 2; 5 1 3]
        variable = Float32[2 1 4; 1 3 2; 4 2 1; 1 5 3]
        for sizes in ([2, 2], [1, 3], [4], [1, 1, 1, 1])
            grouped = GroupedSeriesCorrelations(fixed, variable, sizes)
            @test mean_correlation(grouped) ≈ reference_mean(fixed, variable) atol = 1e-6
        end
    end

    nested_test("build keeps a fixed matrix of its type") do
        fixed = Float32[1 2; 3 1; 2 4; 5 1]
        variable = Float32[2 1; 1 3; 4 2; 1 5]
        @test GroupedSeriesCorrelations(fixed, variable, [2, 2]).fixed_per_point_per_series === fixed
    end

    nested_test("correlation_per_series! matches zero_cor per series") do
        fixed = Float32[1 2; 3 1; 2 4; 5 1]
        variable = Float32[2 1; 1 3; 4 2; 1 5]
        grouped = GroupedSeriesCorrelations(fixed, variable, [2, 2])
        per_series = Vector{Float64}(undef, 2)
        correlation_per_series!(grouped, per_series)
        @test per_series[1] ≈ zero_cor_between_vectors(fixed[:, 1], variable[:, 1]) atol = 1e-6
        @test per_series[2] ≈ zero_cor_between_vectors(fixed[:, 2], variable[:, 2]) atol = 1e-6
    end

    nested_test("what-if is non-mutating and matches a fresh build") do
        fixed = Float32[1 2; 3 1; 2 4; 5 1]
        variable = Float32[2 1; 1 3; 4 2; 1 5]
        grouped = GroupedSeriesCorrelations(fixed, variable, [2, 2])
        baseline = mean_correlation(grouped)
        new_variable = Float32[5 5; 1 2]
        score = mean_correlation_if_group_replaced(grouped, 1, new_variable)
        @test mean_correlation(grouped) == baseline
        replaced = copy(variable)
        replaced[1:2, :] .= new_variable
        @test score ≈ reference_mean(fixed, replaced) atol = 1e-6
    end

    nested_test("replace_group! commits and matches a fresh build") do
        fixed = Float32[1 2; 3 1; 2 4; 5 1]
        variable = Float32[2 1; 1 3; 4 2; 1 5]
        grouped = GroupedSeriesCorrelations(fixed, variable, [2, 2])
        new_variable = Float32[5 5; 1 2]
        what_if_score = mean_correlation_if_group_replaced(grouped, 1, new_variable)
        replace_group!(grouped, 1, new_variable)
        @test_throws "the totals are stale" mean_correlation(grouped)
        update_totals!(grouped)
        @test mean_correlation(grouped) ≈ what_if_score atol = 1e-7
        replaced = copy(variable)
        replaced[1:2, :] .= new_variable
        @test mean_correlation(grouped) ≈ reference_mean(fixed, replaced) atol = 1e-6
    end

    nested_test("multi-group commit matches a fresh build") do
        n_points, n_series = 12, 5
        sizes = [4, 4, 4]
        fixed = rand(Float32, n_points, n_series)
        variable = rand(Float32, n_points, n_series)
        grouped = GroupedSeriesCorrelations(fixed, variable, sizes)
        new_variable_1 = rand(Float32, 4, n_series)
        new_variable_3 = rand(Float32, 4, n_series)
        replace_group!(grouped, 1, new_variable_1)
        replace_group!(grouped, 3, new_variable_3)
        update_totals!(grouped)
        replaced = copy(variable)
        replaced[1:4, :] .= new_variable_1
        replaced[9:12, :] .= new_variable_3
        @test mean_correlation(grouped) ≈ reference_mean(fixed, replaced) atol = 1e-5
    end

    nested_test("the totals don't depend on the order of the replaced groups") do
        rng = Random.Xoshiro(1)
        sizes = [5, 7, 6, 9]
        n_points, n_series = sum(sizes), 6
        fixed = randn(rng, n_points, n_series) .* 100
        variable = randn(rng, n_points, n_series) .* 100
        new_variable_per_group = [randn(rng, size, n_series) .* 1000 for size in sizes]
        new_is_active_per_group = [rand(rng, Bool, size) for size in sizes]
        correlations_per_order = map((1:4, 4:-1:1)) do order
            grouped = GroupedSeriesCorrelations(fixed, variable, sizes)
            for group_index in order
                replace_group!(
                    grouped,
                    group_index,
                    new_variable_per_group[group_index],
                    new_is_active_per_group[group_index],
                )
            end
            update_totals!(grouped)
            return correlation_per_series!(grouped, zeros(n_series))
        end
        @test correlations_per_order[1] == correlations_per_order[2]
    end

    nested_test("sums of many values far from zero are accurate") do
        rng = Random.Xoshiro(1)
        n_group_points = 100_000
        fixed = Float32.(-15 .+ 0.5 .* randn(rng, 2 * n_group_points, 2))
        variable = Float32.(0.3 .* fixed .+ 0.5 .* randn(rng, 2 * n_group_points, 2))
        new_variable = Float32.(0.6 .* fixed[1:n_group_points, :] .+ 0.5 .* randn(rng, n_group_points, 2))
        new_is_active = rand(rng, Bool, n_group_points)
        replaced = copy(variable)
        replaced[1:n_group_points, :] .= new_variable
        is_active = vcat(new_is_active, trues(n_group_points))
        reference = reference_mean(Float64.(fixed), Float64.(replaced))
        masked_reference = reference_mean(Float64.(fixed[is_active, :]), Float64.(replaced[is_active, :]))

        grouped = GroupedSeriesCorrelations(fixed, variable, [n_group_points, n_group_points])
        @test mean_correlation(grouped) ≈ reference_mean(Float64.(fixed), Float64.(variable)) atol = 1e-9
        @test mean_correlation_if_group_replaced(grouped, 1, new_variable) ≈ reference atol = 1e-9
        @test mean_correlation_if_group_replaced(grouped, 1, new_variable, new_is_active) ≈ masked_reference atol = 1e-9
        @test mean_correlation_if_group_replaced(
            grouped,
            1,
            new_variable,
            new_is_active,
            collect(1:n_group_points),
            [1, 2],
        ) ≈ masked_reference atol = 1e-9

        replace_group!(grouped, 1, new_variable)
        update_totals!(grouped)
        @test mean_correlation(grouped) ≈ reference atol = 1e-9
        replace_group!(grouped, 1, new_variable, new_is_active)
        update_totals!(grouped)
        @test mean_correlation(grouped) ≈ masked_reference atol = 1e-9
        replace_group!(grouped, 1, new_variable, fill(true, n_group_points), collect(1:n_group_points), [1, 2])
        update_totals!(grouped)
        @test mean_correlation(grouped) ≈ reference atol = 1e-9
    end

    nested_test("indirect-gather: masks stored in bits are rejected") do
        fixed = Float32[1 2; 3 1; 2 4; 5 1]
        variable = Float32[2 1; 1 3; 4 2; 1 5]
        grouped = GroupedSeriesCorrelations(fixed, variable, [2, 2])
        @test_throws "stored in bits" mean_correlation_if_group_replaced(grouped, 1, variable, trues(4), [2, 4], [1, 2])
        @test_throws "stored in bits" replace_group!(grouped, 1, variable, trues(4), [2, 4], [1, 2])
    end

    nested_test("zero-variance series returns 0") do
        constant_fixed = ones(Float32, 4, 2)
        variable = Float32[2 1; 1 3; 4 2; 1 5]
        @test mean_correlation(GroupedSeriesCorrelations(constant_fixed, variable, [2, 2])) == 0.0

        fixed = Float32[2 1; 1 3; 4 2; 1 5]
        constant_variable = ones(Float32, 4, 2)
        @test mean_correlation(GroupedSeriesCorrelations(fixed, constant_variable, [2, 2])) == 0.0
    end

    nested_test("no series gives 0") do
        grouped = GroupedSeriesCorrelations(zeros(Float32, 4, 0), zeros(Float32, 4, 0), [2, 2])
        @test mean_correlation(grouped) == 0.0
        @test mean_correlation_if_group_replaced(grouped, 1, zeros(Float32, 2, 0)) == 0.0
        @test mean_correlation_if_group_replaced(grouped, 1, zeros(Float32, 2, 0), [true, false]) == 0.0
        @test mean_correlation_if_group_replaced(
            grouped,
            1,
            zeros(Float32, 3, 0),
            [true, false, true],
            [3, 1],
            Int[],
        ) == 0.0
    end

    nested_test("wrong-size variable matrix is rejected") do
        fixed = Float32[1 2; 3 1; 2 4; 5 1]
        variable = Float32[2 1; 1 3; 4 2; 1 5]
        grouped = GroupedSeriesCorrelations(fixed, variable, [2, 2])
        @test_throws ErrorException mean_correlation_if_group_replaced(grouped, 1, Float32[5 5 5; 1 2 3])
        @test_throws ErrorException mean_correlation_if_group_replaced(grouped, 1, Float32[5 5; 1 2; 7 8])
        @test_throws ErrorException replace_group!(grouped, 1, Float32[5 5 5; 1 2 3])
        @test_throws ErrorException GroupedSeriesCorrelations(fixed, Float32[1 2; 3 4], [1, 1])
    end

    nested_test("check_turbo macros reject non-turbo arrays") do
        @test_throws ErrorException @check_turbo_vector(["a", "b"])
        @test_throws ErrorException @check_turbo_matrix(["a" "b"; "c" "d"])
    end

    nested_test("check_turbo_vector rejects non-vector values") do
        @test_throws ErrorException @check_turbo_vector(Float32[1 2; 3 4])
        @test_throws ErrorException @check_turbo_vector(42)
    end

    nested_test("check_turbo_matrix rejects non-matrix values") do
        @test_throws ErrorException @check_turbo_matrix(Float32[1, 2, 3])
        @test_throws ErrorException @check_turbo_matrix(42)
    end

    nested_test("assert_matrix rejects non-matrix values") do
        @test_throws ErrorException @assert_matrix(Float32[1, 2, 3])
        @test_throws ErrorException @assert_matrix(42)
    end

    nested_test("mask: all-active default is identical to explicit trues") do
        fixed = Float32[1 2; 3 1; 2 4; 5 1]
        variable = Float32[2 1; 1 3; 4 2; 1 5]
        grouped_default = GroupedSeriesCorrelations(fixed, variable, [2, 2])
        grouped_explicit = GroupedSeriesCorrelations(fixed, variable, [2, 2]; is_active_per_point = trues(4))
        @test mean_correlation(grouped_default) == mean_correlation(grouped_explicit)
    end

    nested_test("mask: build with mask matches per-series Pearson over active points only") do
        fixed = Float32[1 2 3; 3 1 4; 2 4 2; 5 1 3]
        variable = Float32[2 1 4; 1 3 2; 4 2 1; 1 5 3]
        is_active = Bool[true, false, true, true]
        grouped = GroupedSeriesCorrelations(fixed, variable, [2, 2]; is_active_per_point = is_active)
        active_fixed = fixed[is_active, :]
        active_variable = variable[is_active, :]
        @test mean_correlation(grouped) ≈ reference_mean(active_fixed, active_variable) atol = 1e-6
    end

    nested_test("mask: replace_group! with new mask updates totals + active count") do
        fixed = Float32[1 2; 3 1; 2 4; 5 1]
        variable = Float32[2 1; 1 3; 4 2; 1 5]
        grouped = GroupedSeriesCorrelations(fixed, variable, [2, 2])
        new_variable = Float32[5 5; 1 2]
        new_mask = Bool[false, true]
        replace_group!(grouped, 1, new_variable, new_mask)
        update_totals!(grouped)
        replaced_variable = copy(variable)
        replaced_variable[1:2, :] .= new_variable
        is_active_now = Bool[false, true, true, true]
        expected_mean = reference_mean(fixed[is_active_now, :], replaced_variable[is_active_now, :])
        @test mean_correlation(grouped) ≈ expected_mean atol = 1e-5
        @test grouped.is_active_per_point == is_active_now
        @test grouped.n_active_per_group == [1, 2]
    end

    nested_test("mask: what-if with new mask is non-mutating and matches the commit") do
        fixed = Float32[1 2; 3 1; 2 4; 5 1]
        variable = Float32[2 1; 1 3; 4 2; 1 5]
        grouped = GroupedSeriesCorrelations(fixed, variable, [2, 2])
        baseline = mean_correlation(grouped)
        baseline_mask = copy(grouped.is_active_per_point)
        new_variable = Float32[5 5; 1 2]
        new_mask = Bool[false, true]
        score_what_if = mean_correlation_if_group_replaced(grouped, 1, new_variable, new_mask)
        @test mean_correlation(grouped) == baseline
        @test grouped.is_active_per_point == baseline_mask
        replace_group!(grouped, 1, new_variable, new_mask)
        update_totals!(grouped)
        @test mean_correlation(grouped) ≈ score_what_if atol = 1e-7
    end

    nested_test("mask: all points masked off returns 0") do
        fixed = Float32[1 2; 3 1; 2 4; 5 1]
        variable = Float32[2 1; 1 3; 4 2; 1 5]
        is_active = Bool[false, false, false, false]
        grouped = GroupedSeriesCorrelations(fixed, variable, [2, 2]; is_active_per_point = is_active)
        @test mean_correlation(grouped) == 0.0
    end

    nested_test("mask: flipping points back to active restores their fixed-side contribution") do
        fixed = Float32[1 2; 3 1; 2 4; 5 1]
        variable = Float32[2 1; 1 3; 4 2; 1 5]
        baseline = GroupedSeriesCorrelations(fixed, variable, [2, 2])
        baseline_mean = mean_correlation(baseline)
        # Mask a point off, then mask it back on with the original variable values - should round-trip.
        grouped = GroupedSeriesCorrelations(fixed, variable, [2, 2])
        replace_group!(grouped, 1, variable[1:2, :], Bool[false, true])
        replace_group!(grouped, 1, variable[1:2, :], Bool[true, true])
        update_totals!(grouped)
        @test mean_correlation(grouped) ≈ baseline_mean atol = 1e-5
        @test grouped.n_active_per_group == [2, 2]
    end

    nested_test("indirect-gather: replace_group! and what-if match the direct variant") do
        fixed = Float32[1 2; 3 1; 2 4; 5 1]
        variable = Float32[2 1; 1 3; 4 2; 1 5]
        # The indirect-gather variants take a wider source matrix indexed via a per-point row map and a per-series
        # column map. Build a wider source whose (row_for_point, col_for_series) cells hold the same per-point/per-
        # series values as the direct call would use; both variants must then produce the same result.
        wide_variable = Float32[
            0   0   0   0
            5   0   5   0
            0   0   0   0
            1   0   2   0
        ]
        wide_is_active = Bool[true, true, false, true]  # rows 2 and 4 active; row 3 disabled
        source_index_per_point = [2, 4]            # group 1's two points pull from wide rows 2 and 4
        series_position_per_series = [1, 3]        # series 1 and 2 read wide columns 1 and 3
        is_active_per_group_point = wide_is_active[source_index_per_point]

        # What-if against a reference built from the direct 4-arg variant.
        reference = GroupedSeriesCorrelations(fixed, variable, [2, 2])
        direct_new = Float32[5 5; 1 2]
        direct_what_if = mean_correlation_if_group_replaced(reference, 1, direct_new, is_active_per_group_point)

        indirect = GroupedSeriesCorrelations(fixed, variable, [2, 2])
        indirect_what_if = mean_correlation_if_group_replaced(
            indirect,
            1,
            wide_variable,
            wide_is_active,
            source_index_per_point,
            series_position_per_series,
        )
        @test indirect_what_if ≈ direct_what_if atol = 1e-7
        @test mean_correlation(indirect) == mean_correlation(reference)  # non-mutating

        # Commit via the indirect-gather variant; result must match a direct commit.
        replace_group!(reference, 1, direct_new, is_active_per_group_point)
        replace_group!(indirect, 1, wide_variable, wide_is_active, source_index_per_point, series_position_per_series)
        update_totals!(reference)
        update_totals!(indirect)
        @test mean_correlation(indirect) ≈ mean_correlation(reference) atol = 1e-7
        @test indirect.is_active_per_point == reference.is_active_per_point
        @test indirect.n_active_per_group == reference.n_active_per_group
    end
end
