#pragma once
#include <cstdint>

namespace Libs::Graphics {
// GPU-thread-owned, one instance per command processor. Interleaved queues must not
// erase another processor's retry identity; unknown packet addresses never elide.
class Pm4WaitRetry {
public:
    bool Failed(uint64_t submit, uint64_t packet) {
        const bool retry = packet != 0 && packet == m_packet && submit == m_submit;
        m_submit = submit;
        m_packet = packet;
        return retry;
    }
    void Clear() { m_packet = 0; m_submit = 0; }
private:
    uint64_t m_submit = 0;
    uint64_t m_packet = 0;
};
} // namespace Libs::Graphics
