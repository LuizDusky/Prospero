#pragma once
#include <span>
#include <cstdint>
#include <cstddef>
namespace Libs::Graphics {
// Only the actual executing WAIT packet may nominate a suffix. The
// header and exact handler length must still agree, even for a live IB.
inline bool IsContinuationWait(uint32_t header,uint32_t length) noexcept {
    if((header>>30)!=3 || (header&0xfeu) || ((header>>16)&0x3fffu)+2u!=length)return false;
    const auto op=(header>>8)&255u;
    return (op==0x3cu && length==7u) || (op==0x93u && length==9u);
}
// Read-only hint over a private bounded copy beginning at an actual packet
// boundary. Stop at an incomplete or invalid packet. Never move the live PC.
inline size_t CompletePm4Window(std::span<const uint32_t> words) noexcept {
    size_t offset=0;
    while(offset<words.size()){
        const uint32_t h=words[offset];
        if(h==0x80000000u){++offset;continue;}
        if((h>>30)!=3u)break;
        const uint32_t length=((h>>16)&0x3fffu)+2u;
        if(length>words.size()-offset)break;
        offset+=length;
    }
    return offset;
}
}
