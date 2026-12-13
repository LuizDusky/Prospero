#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace Libs::Graphics::Metal {
// A failed clean read cannot establish that a guest allocation is empty.
// Only advance the checked flip after a successful comparison or upload.
struct CubeSnapshot {
    std::vector<uint8_t> bytes;
    uint64_t flip = 0;

    enum class Result { Reuse, Replace, Unavailable };
    template<class Read, class Matches>
    Result Check(uint64_t now, std::size_t size, std::vector<uint8_t>& scratch, Read read, Matches matches) {
        if (!size) return Result::Unavailable;
        if (bytes.size() == size && (flip == now || matches(bytes.data(), size))) {
            flip = now;
            return Result::Reuse;
        }
        // A mismatch can also mean unavailable backing. Recheck ownership on
        // the actual read and never upload or advance on a failed read.
        scratch.resize(size);
        if (!read(scratch.data(), size)) return Result::Unavailable;
        if (bytes != scratch) return Result::Replace;
        flip = now;
        return Result::Reuse;
    }
};
}
