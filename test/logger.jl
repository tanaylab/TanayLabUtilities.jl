@logged function logged_sum(x::Int; y::Int = 1)::Int
    return x + y
end

nested_test("logger") do
    @test logged_sum(1; y = 2) == 3
end
