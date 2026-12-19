nested_test("types") do
    maybe_value(is_present::Bool)::Maybe{Int} = is_present ? 1 : nothing
    unsure_value(is_known::Bool)::Unsure{Int} = is_known ? 1 : missing
    @test Base.return_types(maybe_value, (Bool,)) == [Maybe{Int}]
    @test Base.return_types(unsure_value, (Bool,)) == [Unsure{Int}]
    @test !is_unspecialized_type(Int)
end
