#pragma once
#include <cstdint>
#include <limits>
namespace Libs::Usbd {
struct EventTimeout {int64_t seconds,microseconds;};
static_assert(sizeof(EventTimeout)==16);
inline bool DecodeEventTimeout(EventTimeout t,uint64_t& nanos){
    if(t.seconds<0 || t.microseconds<0 || t.microseconds>=1000000)return false;
    const auto fraction=uint64_t(t.microseconds)*1000;
    if(uint64_t(t.seconds)>(UINT64_MAX-fraction)/1000000000ull)return false;
    nanos=uint64_t(t.seconds)*1000000000ull+fraction;
    return true;
}
}
