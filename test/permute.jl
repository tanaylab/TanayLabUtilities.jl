nested_test("permute") do
    source = Bool[row == column || row + column == 9 for row in 1:3, column in 1:8]
    rows_permutation = [3, 1, 2]
    columns_permutation = collect(8:-1:1)

    nested_test("destinations stored in bits") do
        for destination in (falses(3, 8), view(falses(3, 9), :, 1:8))
            @test_throws "stored in bits" permute_dense_matrix_columns!(; destination, source, columns_permutation)
            @test_throws "stored in bits" permute_dense_matrix_rows!(; destination, source, rows_permutation)
            @test_throws "stored in bits" permute_dense_matrix_both!(;
                destination,
                source,
                rows_permutation,
                columns_permutation,
            )
        end
    end

    nested_test("Bool destinations") do
        destination = zeros(Bool, 3, 8)
        permute_dense_matrix_both!(; destination, source, rows_permutation, columns_permutation)
        @test destination == source[rows_permutation, columns_permutation]
    end
end
