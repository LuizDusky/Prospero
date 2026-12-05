#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace Libs::Graphics {

// CPU-submitted root packets have a lifetime independent of the host queue.
// Copy exactly the submitted bytes; keep all indirect targets and data pointers
// live. This is opt-in until producer/consumer ownership is verified in-game.
class Pm4RootSnapshot {
public:
    Pm4RootSnapshot() = default;
    Pm4RootSnapshot(const Pm4RootSnapshot&) = delete;
    Pm4RootSnapshot& operator=(const Pm4RootSnapshot&) = delete;
    Pm4RootSnapshot(Pm4RootSnapshot&&) noexcept = default;
    Pm4RootSnapshot& operator=(Pm4RootSnapshot&&) noexcept = default;

    template<class ReadBacking>
    bool Capture(std::span<const uint32_t> source, ReadBacking&& read_backing) {
        m_words.reset();
        // A defensive diagnostic budget, not a command truncation. An
        // unsupported source remains live and is reported by the caller.
        if (source.empty() || source.size_bytes() > (16u << 20u)) return false;
        auto words=std::make_shared<std::vector<uint32_t>>(source.size());
        if (!read_backing(reinterpret_cast<uint64_t>(source.data()),
                          words->data(), source.size_bytes()) ||
            !ValidInitialHeader(*words)) return false;
        m_words=std::move(words);
        return true;
    }

    [[nodiscard]] std::span<const uint32_t> Words() const noexcept {
        return m_words?std::span<const uint32_t>(*m_words):std::span<const uint32_t>{};
    }
    [[nodiscard]] std::shared_ptr<const std::vector<uint32_t>> ShareWords() const noexcept {return m_words;}
    [[nodiscard]] std::span<const uint32_t> Fetch(std::span<const uint32_t> live) const noexcept {
        return m_words ? Words() : live;
    }
    // Owned cursors point into host storage. Diagnostics for a root or an
    // indirect parent must still identify the original guest address.
    [[nodiscard]] uint64_t GuestBase(std::span<const uint32_t> cursor, uint64_t submitted_address) const noexcept {
        if (m_words && cursor.data() == m_words->data()) return submitted_address;
        return reinterpret_cast<uint64_t>(cursor.data());
    }
    [[nodiscard]] static bool ValidInitialHeader(std::span<const uint32_t> words) noexcept {
        if (words.empty()) return false;
        const uint32_t first = words.front();
        return first == 0x80000000u || ((first >> 30u) == 3u &&
            ((first >> 16u) & 0x3fffu) + 2u <= words.size());
    }
private:
    std::shared_ptr<const std::vector<uint32_t>> m_words;
};

} // namespace Libs::Graphics
