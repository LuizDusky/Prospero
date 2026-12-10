#pragma once
#include <cstdint>
#include <span>

namespace Libs::Graphics {

// Pure packet-to-task preparation. No CP state, guest address reads,
// resource materialization, renderer calls, or speculation about execution.
// Addresses are numeric operands, NOT pointers dereferenced by a worker.
struct Pm4PreparedWork {
    enum class Kind : uint8_t {
        None, DrawAuto, DrawIndexed, DrawIndexOffset, DrawIndirect,
        DrawIndirectMulti, DispatchDirect, DispatchIndirectAbsolute,
        DispatchIndirectRelative
    };
    uint64_t address=0;
    uint32_t a=0,b=0,c=0,d=0;
    Kind kind=Kind::None;
    bool indexed=false;
    bool operator==(const Pm4PreparedWork&) const=default;

    [[nodiscard]] static Pm4PreparedWork Decode(std::span<const uint32_t> p) {
        if(p.size()<2 || (p[0]>>30)!=3u ||
           (((p[0]>>16)&0x3fffu)+2u)!=p.size())return {};
        // Predication remains the ordered interpreter's responsibility.
        const auto h=p[0]&~1u;
        const auto addr=[&](std::size_t lo){return uint64_t(p[lo])|(uint64_t(p[lo+1])<<32u);};
        switch(h) {
        case 0xc0012d00u:
            if((p[2]&~0x22u)==0)return {.a=p[1],.kind=Kind::DrawAuto};
            break;
        case 0xc0042700u:
            if(p[4]<=p[1] && (p[5]&~0x20u)==0)
                return {.address=addr(2),.a=p[4],.kind=Kind::DrawIndexed};
            break;
        case 0xc0073a00u:
            if(p[7]<=p[4] && (p[8]&~0xa0u)==0)
                return {.address=addr(2),.a=p[1],.b=p[7],.kind=Kind::DrawIndexed};
            break;
        case 0xc0033500u:
            if(p[3]<=p[1] && (p[4]&~0x20u)==0)
                return {.a=p[2],.b=p[3],.kind=Kind::DrawIndexOffset};
            break;
        case 0xc0032400u:case 0xc0032500u:
            return {.a=p[1],.b=p[4],.kind=Kind::DrawIndirect,.indexed=h==0xc0032500u};
        case 0xc0082c00u:case 0xc0083800u:
            return {.address=(p[4]&(1u<<30))?addr(6):0,.a=p[1],.b=p[5],.c=p[8],.d=p[9],
                    .kind=Kind::DrawIndirectMulti,.indexed=h==0xc0083800u};
        case 0xc0021600u:
            return {.address=addr(1),.a=p[3],.kind=Kind::DispatchIndirectAbsolute};
        case 0xc0011600u:
            return {.a=p[1],.b=p[2],.kind=Kind::DispatchIndirectRelative};
        default:
            // Same length/opcode acceptance as CpOpDispatchDirect.
            if(((h>>8u)&0xffu)==0x15u && p.size()==5)
                return {.a=p[1],.b=p[2],.c=p[3],.d=p[4],.kind=Kind::DispatchDirect};
            break;
        }
        return {};
    }
};

} // namespace Libs::Graphics
