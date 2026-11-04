nested_test("read_only_arrays") do
    nested_test("is_read_only_array does not read the data") do
        costly = CostlyReadOnly([1, 2, 3], Ref(0))
        @test is_read_only_array(costly)
        @test is_read_only_array(NamedArray(costly))
        @test is_read_only_array(view(costly, 1:2))
        @test costly.n_reads[] == 0
        @test costly == [1, 2, 3]
        @test costly.n_reads[] == 3
    end
end
