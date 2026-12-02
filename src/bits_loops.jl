"""
Efficient iterations on bits.
"""
module BitsLoops

export @foreach_true_index
export @foreach_true_index_position

"""
    @foreach_true_index bits index begin
        ...use index...
    end

Iterate on all indices for which `bits` are `true` and invoke `body(index)` for each. This efficiently skips 64-bit
chunks so is reasonably efficient for sparse bit vectors. It also does this with no allocations (unlike using
`findall`). A `continue` in the body moves to the next index, and a `break` ends the iteration.
"""
macro foreach_true_index(bits, index_var, body)
    return quote
        let chunks = $(esc(bits)).chunks, n_bits = length($(esc(bits))), n_chunks = length(chunks)
            chunk_index = 0
            word = zero(UInt64)
            @inbounds while true
                while word == 0 && chunk_index < n_chunks
                    chunk_index += 1
                    word = chunk_word(chunks, chunk_index, n_bits)
                end
                if word == 0
                    break
                end
                $(esc(index_var)) = (chunk_index - 1) * 64 + trailing_zeros(word) + 1
                # The current bit is cleared before the body runs, so a `continue` in it moves to the next bit. The body
                # runs in this loop itself, so a `break` in it ends the whole iteration.
                word &= word - one(UInt64)
                $(esc(body))
            end
        end
    end
end

"""
    @foreach_true_index_position bits index position begin
        ...use index and position...
    end

Similar to [`@foreach_true_index`](@ref) but calls `body` with both the index of the entry and its position (the number
of true values up to and including it, so the first true entry is at position 1).
"""
macro foreach_true_index_position(bits, index_var, position_var, body)
    return quote
        let chunks = $(esc(bits)).chunks, n_bits = length($(esc(bits))), n_chunks = length(chunks)
            $(esc(position_var)) = 0
            chunk_index = 0
            word = zero(UInt64)
            @inbounds while true
                while word == 0 && chunk_index < n_chunks
                    chunk_index += 1
                    word = chunk_word(chunks, chunk_index, n_bits)
                end
                if word == 0
                    break
                end
                $(esc(index_var)) = (chunk_index - 1) * 64 + trailing_zeros(word) + 1
                $(esc(position_var)) += 1
                # The current bit is cleared before the body runs, so a `continue` in it moves to the next bit. The body
                # runs in this loop itself, so a `break` in it ends the whole iteration.
                word &= word - one(UInt64)
                $(esc(body))
            end
        end
    end
end

# The bits of the chunk at `chunk_index` of the `chunks` of `n_bits` bits. The unused bits past the end of the last
# chunk are cleared.
@inline function chunk_word(chunks::Vector{UInt64}, chunk_index::Int, n_bits::Int)::UInt64
    @inbounds word = chunks[chunk_index]
    if chunk_index == length(chunks)
        remainder = n_bits & 63
        if remainder != 0
            word &= (one(UInt64) << remainder) - one(UInt64)
        end
    end
    return word
end

end
