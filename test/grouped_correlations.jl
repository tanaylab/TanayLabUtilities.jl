nested_test("grouped_correlations") do
    # Reference: per-series Pearson correlation between fixed and variable, averaged over series,
    # using the same zero-variance-as-0 convention as the incremental code.
    function reference_mean(fixed, variable)
        n_series = size(fixed, 2)
        return mean(zero_cor_between_vectors(fixed[:, s], variable[:, s]) for s in 1:n_series)
    end

    # The rows of the group `group_index` when the groups of `sizes` are laid out in consecutive rows.
    function group_rows(sizes, group_index)
        first_row = 1 + sum(sizes[1:(group_index - 1)]; init = 0)
        return first_row:(first_row + sizes[group_index] - 1)
    end

    # The sums of a group's active points per series, and their number, by `fill_group_sums!`.
    function group_sums(fixed, variable, is_active, source_index_per_point, series_position_per_series)
        n_series = length(series_position_per_series)
        sums = (
            sum_fixed_per_series = zeros(n_series),
            sum_squared_fixed_per_series = zeros(n_series),
            sum_variable_per_series = zeros(n_series),
            sum_squared_variable_per_series = zeros(n_series),
            sum_product_per_series = zeros(n_series),
        )
        n_active = fill_group_sums!(;
            sums...,
            fixed_per_source_per_series_position = fixed,
            variable_per_source_per_series_position = variable,
            is_active_per_source = is_active,
            source_index_per_point,
            series_position_per_series,
        )
        return (; sums..., n_active)
    end

    # The sums of a group's new variable values and mask, with the group's own rows of `fixed` as its fixed values.
    function own_rows_sums(fixed, sizes, group_index, new_variable, new_is_active)
        return group_sums(
            fixed[group_rows(sizes, group_index), :],
            new_variable,
            new_is_active,
            collect(1:sizes[group_index]),
            collect(1:size(fixed, 2)),
        )
    end

    # Query the correlations if the group's variable values and mask were replaced, with the group's own rows of `fixed`
    # as its fixed values.
    function what_if(grouped, fixed, sizes, group_index, new_variable, new_is_active = fill(true, sizes[group_index]))
        sums = own_rows_sums(fixed, sizes, group_index, new_variable, new_is_active)
        return mean_correlation_if_group_replaced(grouped, group_index; sums...)
    end

    # Commit the group's variable values and mask, with the group's own rows of `fixed` as its fixed values.
    function replace(grouped, fixed, sizes, group_index, new_variable, new_is_active = fill(true, sizes[group_index]))
        sums = own_rows_sums(fixed, sizes, group_index, new_variable, new_is_active)
        return replace_group!(grouped, group_index; sums...)
    end

    # Build the correlations of per-point values whose groups are laid out in consecutive rows, filling each group from
    # its own rows.
    function build(fixed, variable, sizes; is_active = fill(true, size(fixed, 1)))
        grouped = GroupedSeriesCorrelations(length(sizes), size(fixed, 2))
        for group_index in eachindex(sizes)
            rows = group_rows(sizes, group_index)
            replace(grouped, fixed, sizes, group_index, variable[rows, :], is_active[rows])
        end
        update_totals!(grouped)
        return grouped
    end

    nested_test("correlation_from_sums of a constant series is zero") do
        # Repeating 0.1 five times leaves a positive rounding residue in `n * sum(x .^ 2) - sum(x)^2` and in the
        # covariance.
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
            grouped = build(fixed, variable, sizes)
            @test isapprox(mean_correlation(grouped), reference_mean(fixed, variable); atol = 1e-6)
        end
    end

    nested_test("the totals of a new correlation are stale until it is filled") do
        grouped = GroupedSeriesCorrelations(2, 2)
        @test grouped.n_active_per_group == [0, 0]
        @test_throws "the totals are stale" mean_correlation(grouped)
    end

    nested_test("correlation_per_series! matches zero_cor per series") do
        fixed = Float32[1 2; 3 1; 2 4; 5 1]
        variable = Float32[2 1; 1 3; 4 2; 1 5]
        grouped = build(fixed, variable, [2, 2])
        per_series = Vector{Float64}(undef, 2)
        correlation_per_series!(grouped, per_series)
        @test isapprox(per_series[1], zero_cor_between_vectors(fixed[:, 1], variable[:, 1]); atol = 1e-6)
        @test isapprox(per_series[2], zero_cor_between_vectors(fixed[:, 2], variable[:, 2]); atol = 1e-6)
    end

    nested_test("what-if is non-mutating and matches a fresh build") do
        fixed = Float32[1 2; 3 1; 2 4; 5 1]
        variable = Float32[2 1; 1 3; 4 2; 1 5]
        grouped = build(fixed, variable, [2, 2])
        baseline = mean_correlation(grouped)
        new_variable = Float32[5 5; 1 2]
        score = what_if(grouped, fixed, [2, 2], 1, new_variable)
        @test mean_correlation(grouped) == baseline
        replaced = copy(variable)
        replaced[1:2, :] .= new_variable
        @test isapprox(score, reference_mean(fixed, replaced); atol = 1e-6)
    end

    nested_test("replace_group! commits and matches a fresh build") do
        fixed = Float32[1 2; 3 1; 2 4; 5 1]
        variable = Float32[2 1; 1 3; 4 2; 1 5]
        grouped = build(fixed, variable, [2, 2])
        new_variable = Float32[5 5; 1 2]
        what_if_score = what_if(grouped, fixed, [2, 2], 1, new_variable)
        replace(grouped, fixed, [2, 2], 1, new_variable)
        @test_throws "the totals are stale" mean_correlation(grouped)
        update_totals!(grouped)
        @test isapprox(mean_correlation(grouped), what_if_score; atol = 1e-7)
        replaced = copy(variable)
        replaced[1:2, :] .= new_variable
        @test isapprox(mean_correlation(grouped), reference_mean(fixed, replaced); atol = 1e-6)
    end

    nested_test("multi-group commit matches a fresh build") do
        n_points, n_series = 12, 5
        sizes = [4, 4, 4]
        fixed = rand(Float32, n_points, n_series)
        variable = rand(Float32, n_points, n_series)
        grouped = build(fixed, variable, sizes)
        new_variable_1 = rand(Float32, 4, n_series)
        new_variable_3 = rand(Float32, 4, n_series)
        replace(grouped, fixed, sizes, 1, new_variable_1)
        replace(grouped, fixed, sizes, 3, new_variable_3)
        update_totals!(grouped)
        replaced = copy(variable)
        replaced[1:4, :] .= new_variable_1
        replaced[9:12, :] .= new_variable_3
        @test isapprox(mean_correlation(grouped), reference_mean(fixed, replaced); atol = 1e-5)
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
            grouped = build(fixed, variable, sizes)
            for group_index in order
                replace(
                    grouped,
                    fixed,
                    sizes,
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
        sizes = [n_group_points, n_group_points]
        fixed = Float32.(-15 .+ 0.5 .* randn(rng, 2 * n_group_points, 2))
        variable = Float32.(0.3 .* fixed .+ 0.5 .* randn(rng, 2 * n_group_points, 2))
        new_variable = Float32.(0.6 .* fixed[1:n_group_points, :] .+ 0.5 .* randn(rng, n_group_points, 2))
        new_is_active = rand(rng, Bool, n_group_points)
        replaced = copy(variable)
        replaced[1:n_group_points, :] .= new_variable
        is_active = vcat(new_is_active, trues(n_group_points))
        reference = reference_mean(Float64.(fixed), Float64.(replaced))
        masked_reference = reference_mean(Float64.(fixed[is_active, :]), Float64.(replaced[is_active, :]))

        grouped = build(fixed, variable, sizes)
        @test isapprox(mean_correlation(grouped), reference_mean(Float64.(fixed), Float64.(variable)); atol = 1e-9)
        @test isapprox(what_if(grouped, fixed, sizes, 1, new_variable), reference; atol = 1e-9)
        @test isapprox(what_if(grouped, fixed, sizes, 1, new_variable, new_is_active), masked_reference; atol = 1e-9)

        replace(grouped, fixed, sizes, 1, new_variable)
        update_totals!(grouped)
        @test isapprox(mean_correlation(grouped), reference; atol = 1e-9)
        replace(grouped, fixed, sizes, 1, new_variable, new_is_active)
        update_totals!(grouped)
        @test isapprox(mean_correlation(grouped), masked_reference; atol = 1e-9)
        replace(grouped, fixed, sizes, 1, new_variable)
        update_totals!(grouped)
        @test isapprox(mean_correlation(grouped), reference; atol = 1e-9)
    end

    nested_test("masks stored in bits are rejected") do
        fixed = Float32[1 2; 3 1; 2 4; 5 1]
        variable = Float32[2 1; 1 3; 4 2; 1 5]
        @test_throws "stored in bits" group_sums(fixed, variable, trues(4), [2, 4], [1, 2])
    end

    nested_test("zero-variance series returns 0") do
        constant_fixed = ones(Float32, 4, 2)
        variable = Float32[2 1; 1 3; 4 2; 1 5]
        @test mean_correlation(build(constant_fixed, variable, [2, 2])) == 0.0

        fixed = Float32[2 1; 1 3; 4 2; 1 5]
        constant_variable = ones(Float32, 4, 2)
        @test mean_correlation(build(fixed, constant_variable, [2, 2])) == 0.0
    end

    nested_test("no series gives 0") do
        grouped = build(zeros(Float32, 4, 0), zeros(Float32, 4, 0), [2, 2])
        @test mean_correlation(grouped) == 0.0
        @test what_if(grouped, zeros(Float32, 4, 0), [2, 2], 1, zeros(Float32, 2, 0), [true, false]) == 0.0
    end

    nested_test("wrong-size sums are rejected") do
        fixed = Float32[1 2; 3 1; 2 4; 5 1]
        variable = Float32[2 1; 1 3; 4 2; 1 5]
        grouped = build(fixed, variable, [2, 2])
        one_series_sums = group_sums(fixed, variable, fill(true, 4), [1, 2], [1])
        @test_throws ErrorException mean_correlation_if_group_replaced(grouped, 1; one_series_sums...)
        @test_throws ErrorException replace_group!(grouped, 1; one_series_sums...)
        sums = group_sums(fixed, variable, fill(true, 4), [1, 2], [1, 2])
        @test_throws AssertionError replace_group!(grouped, 3; sums...)
        @test_throws ErrorException fill_group_sums!(;
            sum_fixed_per_series = zeros(1),
            sum_squared_fixed_per_series = zeros(2),
            sum_variable_per_series = zeros(2),
            sum_squared_variable_per_series = zeros(2),
            sum_product_per_series = zeros(2),
            fixed_per_source_per_series_position = fixed,
            variable_per_source_per_series_position = variable,
            is_active_per_source = fill(true, 4),
            source_index_per_point = [1, 2],
            series_position_per_series = [1, 2],
        )
    end

    nested_test("the sums of a group's parts add up to its sums") do
        rng = Random.Xoshiro(1)
        fixed = randn(rng, Float32, 9, 4)
        variable = randn(rng, Float32, 9, 4)
        is_active = rand(rng, Bool, 9)
        series_position_per_series = [4, 1, 3]
        whole = group_sums(fixed, variable, is_active, collect(1:9), series_position_per_series)
        parts = [group_sums(fixed, variable, is_active, rows, series_position_per_series) for rows in ([1:4;], [5:9;])]
        @test whole.n_active == parts[1].n_active + parts[2].n_active
        for key in keys(whole)
            @test isapprox(whole[key], parts[1][key] .+ parts[2][key]; atol = 1e-9)
        end
    end

    nested_test("assert_matrix rejects non-matrix values") do
        @test_throws ErrorException @assert_matrix(Float32[1, 2, 3])
        @test_throws ErrorException @assert_matrix(42)
    end

    nested_test("mask: build with mask matches per-series Pearson over active points only") do
        fixed = Float32[1 2 3; 3 1 4; 2 4 2; 5 1 3]
        variable = Float32[2 1 4; 1 3 2; 4 2 1; 1 5 3]
        is_active = Bool[true, false, true, true]
        grouped = build(fixed, variable, [2, 2]; is_active)
        active_fixed = fixed[is_active, :]
        active_variable = variable[is_active, :]
        @test isapprox(mean_correlation(grouped), reference_mean(active_fixed, active_variable); atol = 1e-6)
    end

    nested_test("mask: replace_group! with new mask updates totals + active count") do
        fixed = Float32[1 2; 3 1; 2 4; 5 1]
        variable = Float32[2 1; 1 3; 4 2; 1 5]
        grouped = build(fixed, variable, [2, 2])
        new_variable = Float32[5 5; 1 2]
        new_mask = Bool[false, true]
        replace(grouped, fixed, [2, 2], 1, new_variable, new_mask)
        update_totals!(grouped)
        replaced_variable = copy(variable)
        replaced_variable[1:2, :] .= new_variable
        is_active_now = Bool[false, true, true, true]
        expected_mean = reference_mean(fixed[is_active_now, :], replaced_variable[is_active_now, :])
        @test isapprox(mean_correlation(grouped), expected_mean; atol = 1e-5)
        @test grouped.n_active_per_group == [1, 2]
    end

    nested_test("mask: what-if with new mask is non-mutating and matches the commit") do
        fixed = Float32[1 2; 3 1; 2 4; 5 1]
        variable = Float32[2 1; 1 3; 4 2; 1 5]
        grouped = build(fixed, variable, [2, 2])
        baseline = mean_correlation(grouped)
        new_variable = Float32[5 5; 1 2]
        new_mask = Bool[false, true]
        score_what_if = what_if(grouped, fixed, [2, 2], 1, new_variable, new_mask)
        @test mean_correlation(grouped) == baseline
        @test grouped.n_active_per_group == [2, 2]
        replace(grouped, fixed, [2, 2], 1, new_variable, new_mask)
        update_totals!(grouped)
        @test isapprox(mean_correlation(grouped), score_what_if; atol = 1e-7)
    end

    nested_test("mask: all points masked off returns 0") do
        fixed = Float32[1 2; 3 1; 2 4; 5 1]
        variable = Float32[2 1; 1 3; 4 2; 1 5]
        grouped = build(fixed, variable, [2, 2]; is_active = fill(false, 4))
        @test mean_correlation(grouped) == 0.0
    end

    nested_test("mask: flipping points back to active restores their fixed-side contribution") do
        fixed = Float32[1 2; 3 1; 2 4; 5 1]
        variable = Float32[2 1; 1 3; 4 2; 1 5]
        baseline_mean = mean_correlation(build(fixed, variable, [2, 2]))
        # Mask a point off, then mask it back on with the original variable values - should round-trip.
        grouped = build(fixed, variable, [2, 2])
        replace(grouped, fixed, [2, 2], 1, variable[1:2, :], Bool[false, true])
        replace(grouped, fixed, [2, 2], 1, variable[1:2, :], Bool[true, true])
        update_totals!(grouped)
        @test isapprox(mean_correlation(grouped), baseline_mean; atol = 1e-5)
        @test grouped.n_active_per_group == [2, 2]
    end

    nested_test("groups read their points and series from shared sources") do
        fixed = Float32[1 2; 3 1; 2 4; 5 1]
        variable = Float32[2 1; 1 3; 4 2; 1 5]
        # The sources hold group 1's points in rows 2 and 4 and its series in columns 1 and 3. Row 3 is inactive.
        wide_fixed = Float32[
            0 0 0 0
            1 0 2 0
            9 9 9 9
            3 0 1 0
        ]
        wide_variable = Float32[
            0 0 0 0
            5 0 5 0
            0 0 0 0
            1 0 2 0
        ]
        wide_is_active = Bool[true, true, false, true]
        source_index_per_point = [2, 4]
        series_position_per_series = [1, 3]

        compact = build(fixed, variable, [2, 2])
        compact_new = Float32[5 5; 1 2]
        compact_what_if = what_if(compact, fixed, [2, 2], 1, compact_new)

        wide = build(fixed, variable, [2, 2])
        wide_sums =
            group_sums(wide_fixed, wide_variable, wide_is_active, source_index_per_point, series_position_per_series)
        wide_what_if = mean_correlation_if_group_replaced(wide, 1; wide_sums...)
        @test isapprox(wide_what_if, compact_what_if; atol = 1e-7)
        @test mean_correlation(wide) == mean_correlation(compact)

        replace(compact, fixed, [2, 2], 1, compact_new)
        replace_group!(wide, 1; wide_sums...)
        update_totals!(compact)
        update_totals!(wide)
        @test isapprox(mean_correlation(wide), mean_correlation(compact); atol = 1e-7)
        @test wide.n_active_per_group == compact.n_active_per_group
    end
end
