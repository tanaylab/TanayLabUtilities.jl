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

    nested_test("read_only_array of a view") do
        base = [0 1 2; 3 4 0]
        read_only_view = read_only_array(view(base, :, 2:3))
        @test read_only_view isa SubArray
        @test is_read_only_array(read_only_view)
        @test read_only_view == base[:, 2:3]
        @test read_only_array(read_only_view) === read_only_view
        view_of_read_only = view(read_only_array(base), :, 2:3)
        @test read_only_array(view_of_read_only) === view_of_read_only
    end
end
