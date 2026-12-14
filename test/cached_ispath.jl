nested_test("cached_ispath") do
    base = mktempdir()

    real = joinpath(base, "real")
    mkdir(real)

    alias = joinpath(base, "alias")
    symlink(real, alias)

    target_real = joinpath(real, "junk.txt")
    target_alias = joinpath(alias, "junk.txt")

    cached_ispath(target_alias)

    open(target_real, "w") do io
        return write(io, "hi")
    end
    report_modified!(target_alias)

    @assert cached_ispath(target_real)
    @assert cached_ispath(target_alias)

    @test cached_ispath("/")

    new_real = joinpath(real, "new.txt")
    new_alias = joinpath(alias, "new.txt")
    unreported_real = joinpath(real, "unreported.txt")

    nested_test("modified") do
        nested_test("through the real path") do
            @test !cached_ispath(new_alias)
            write(new_real, "hi")
            report_modified!(new_real)
            @test cached_ispath(new_alias)
            @test cached_ispath(new_real)
        end

        nested_test("through the alias") do
            @test !cached_ispath(new_real)
            write(new_real, "hi")
            report_modified!(new_alias)
            @test cached_ispath(new_real)
            @test cached_ispath(new_alias)
        end

        nested_test("root") do
            report_modified!("/")
            @test cached_ispath("/")
        end
    end

    nested_test("created") do
        nested_test("cached") do
            @test !cached_ispath(new_real)
            write(new_real, "hi")
            write(unreported_real, "hi")
            report_created!(new_real)
            @test cached_ispath(new_real)
            @test cached_ispath(new_alias)
            @test !cached_ispath(unreported_real)
        end

        nested_test("through the alias") do
            @test !cached_ispath(new_real)
            write(new_real, "hi")
            write(unreported_real, "hi")
            report_created!(new_alias)
            @test cached_ispath(new_real)
            @test cached_ispath(new_alias)
            @test !cached_ispath(unreported_real)
        end

        nested_test("through an unresolved alias") do
            other_alias = joinpath(base, "other_alias")
            symlink(real, other_alias)
            @test !cached_ispath(new_real)
            write(new_real, "hi")
            report_created!(joinpath(other_alias, "new.txt"))
            @test cached_ispath(new_real)
        end

        nested_test("not cached") do
            directory = joinpath(base, "not_cached")
            mkdir(directory)
            path = joinpath(directory, "new.txt")
            write(path, "hi")
            report_created!(path)
            @test cached_ispath(path)
        end

        nested_test("twice") do
            write(new_real, "hi")
            report_created!(new_real)
            report_created!(new_real)
            @test cached_ispath(new_real)
        end

        nested_test("directory") do
            directory = joinpath(real, "directory")
            mkdir(directory)
            write(joinpath(directory, "old.txt"), "hi")
            @test cached_ispath(joinpath(directory, "old.txt"))
            rm(directory; recursive = true)
            mkdir(directory)
            write(joinpath(directory, "new.txt"), "hi")
            report_created!(directory * "/")
            @test cached_ispath(directory)
            @test cached_ispath(joinpath(directory, "new.txt"))
            @test !cached_ispath(joinpath(directory, "old.txt"))
        end

        nested_test("root") do
            report_created!("/")
            @test cached_ispath("/")
        end
    end

    nested_test("deleted") do
        nested_test("cached") do
            @test cached_ispath(target_real)
            rm(target_real)
            report_deleted!(target_real)
            @test !cached_ispath(target_real)
            @test !cached_ispath(target_alias)
        end

        nested_test("through the alias") do
            @test cached_ispath(target_real)
            rm(target_real)
            report_deleted!(target_alias)
            @test !cached_ispath(target_real)
            @test !cached_ispath(target_alias)
        end

        nested_test("not listed") do
            report_deleted!(joinpath(real, "never.txt"))
            @test !cached_ispath(joinpath(real, "never.txt"))
            @test cached_ispath(target_real)
        end

        nested_test("directory") do
            directory = joinpath(real, "directory")
            mkdir(directory)
            report_created!(directory)
            write(joinpath(directory, "old.txt"), "hi")
            @test cached_ispath(joinpath(directory, "old.txt"))
            rm(directory; recursive = true)
            report_deleted!(directory)
            @test !cached_ispath(directory)
            mkdir(directory)
            write(joinpath(directory, "new.txt"), "hi")
            report_created!(directory)
            @test cached_ispath(joinpath(directory, "new.txt"))
            @test !cached_ispath(joinpath(directory, "old.txt"))
        end

        nested_test("root") do
            report_deleted!("/")
            @test cached_ispath("/")
        end
    end

    nested_test("no directory") do
        nested_test("missing") do
            @test !cached_ispath(joinpath(base, "missing", "new.txt"))
        end

        nested_test("file") do
            @test !cached_ispath(joinpath(target_real, "new.txt"))
        end

        nested_test("created later") do
            directory = joinpath(base, "later")
            @test !cached_ispath(joinpath(directory, "new.txt"))
            mkdir(directory)
            write(joinpath(directory, "new.txt"), "hi")
            @test cached_ispath(joinpath(directory, "new.txt"))
        end
    end
end
