nested_test("bits_loops") do
    bits = falses(130)
    bits[[1, 2, 64, 65, 70, 130]] .= true

    nested_test("foreach_true_index") do
        nested_test("all") do
            indices = Int[]
            @foreach_true_index bits index begin
                push!(indices, index)
            end
            @test indices == [1, 2, 64, 65, 70, 130]
            return nothing
        end

        nested_test("continue") do
            indices = Int[]
            @foreach_true_index bits index begin
                if index == 2
                    continue
                end
                push!(indices, index)
            end
            @test indices == [1, 64, 65, 70, 130]
            return nothing
        end

        # A `break` ends the whole loop, not just the 64 bits of the current chunk.
        nested_test("break") do
            indices = Int[]
            @foreach_true_index bits index begin
                push!(indices, index)
                if index == 2
                    break
                end
            end
            @test indices == [1, 2]
            return nothing
        end

        nested_test("empty") do
            indices = Int[]
            @foreach_true_index falses(0) index begin
                push!(indices, index)
            end
            @test isempty(indices)
            return nothing
        end
    end

    nested_test("foreach_true_index_position") do
        nested_test("all") do
            pairs = Tuple{Int, Int}[]
            @foreach_true_index_position bits index position begin
                push!(pairs, (index, position))
            end
            @test pairs == [(1, 1), (2, 2), (64, 3), (65, 4), (70, 5), (130, 6)]
            return nothing
        end

        nested_test("break") do
            pairs = Tuple{Int, Int}[]
            @foreach_true_index_position bits index position begin
                push!(pairs, (index, position))
                if index == 2
                    break
                end
            end
            @test pairs == [(1, 1), (2, 2)]
            return nothing
        end
    end
end
