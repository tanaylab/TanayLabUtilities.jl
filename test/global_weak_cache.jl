nested_test("global_weak_cache") do
    path = joinpath(mktempdir(), "data")
    write(path, "first")
    first = get_through_global_weak_cache(path, :test) do _
        return [1]
    end

    nested_test("same file") do
        @test get_through_global_weak_cache(path, :test) do _
            return [2]
        end === first
    end

    # The new file exists while the old one does, so it has another inode.
    nested_test("replaced file") do
        new_path = path * ".new"
        write(new_path, "second")
        mv(new_path, path; force = true)
        @test get_through_global_weak_cache(path, :test) do _
            return [2]
        end == [2]
    end
end
