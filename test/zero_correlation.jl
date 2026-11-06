nested_test("zero_correlation") do
    float32_matrix = Float32[1 2 3 4; 1 3 2 5; 2 1 4 3]
    integer_matrix = [1 2 3 4; 1 3 2 5; 2 1 4 3]

    nested_test("float32 input gives float32") do
        @test eltype(zero_cor_between_matrix_columns(float32_matrix)) == Float32
        @test eltype(zero_cor_between_matrices_columns(float32_matrix, float32_matrix)) == Float32
        @test eltype(zero_cor_between_vector_and_matrix_columns(float32_matrix[:, 2], float32_matrix)) == Float32
    end

    nested_test("integer input gives float32") do
        @test eltype(zero_cor_between_matrix_columns(integer_matrix)) == Float32
        @test eltype(zero_cor_between_matrices_columns(integer_matrix, integer_matrix)) == Float32
        @test eltype(zero_cor_between_vector_and_matrix_columns(integer_matrix[:, 2], integer_matrix)) == Float32
    end
end
