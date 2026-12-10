#pragma once
#include <cstdint>
#include <span>
#include <cstddef>
namespace Libs::Graphics {
// A deliberately narrow immutable root grammar. No indirect command/data
// fetch packet, conditional execution, CPU-visible write, event, or wait.
// A direct dispatch still uses the normal runtime resource resolver and
// GPU ordering. This is a batch eligibility hint, NOT a dependency proof
// for bypassing a WAIT_REG_MEM or reading GPU-dirty memory.
enum class ComputeRootReject : uint32_t {None,Empty,TooLong,Type,Flags,Truncated,Opcode,Register,NoDispatch};
struct ComputeRootCheck {
    ComputeRootReject reason=ComputeRootReject::None;
    uint32_t header=0,operand=0,offset=0;
    explicit operator bool() const noexcept {return reason==ComputeRootReject::None;}
};
// Audited against MakeShaderDispatchTable and HwShSetCsRegister.
// Writes to these ranges only update ordered CP state. The original
// handler still runs; no register or resource value is assumed.
inline bool IsComputeInlineState(uint32_t reg,size_t count) noexcept {
    if(!count)return false;
    const auto within=[&](uint32_t lo,uint32_t hi){
        return reg>=lo && reg<=hi && count<=size_t(hi-reg)+1;
    };
    return within(0x204,0x209)||within(0x20c,0x20d)||within(0x212,0x213)||
           within(0x215,0x215)||within(0x218,0x218)||within(0x228,0x228)||
           within(0x22a,0x22a)||within(0x240,0x24f);
}
inline ComputeRootCheck CheckComputeRoundGroupRoot(std::span<const uint32_t> words,
                                                     unsigned mode=1) noexcept {
    if(words.empty())return {ComputeRootReject::Empty};
    if(words.size()>1024)return {ComputeRootReject::TooLong};
    bool dispatch=false;
    for(size_t at=0;at<words.size();) {
        const auto h=words[at];
        if(h==0x80000000u){++at;continue;}
        const auto reject=[&](ComputeRootReject why){return ComputeRootCheck{why,h,at+1<words.size()?words[at+1]:0u,uint32_t(at)};};
        if((h>>30)!=3)return reject(ComputeRootReject::Type);
        const auto op=(h>>8)&255u;
        // Bit 1 is the compute shader type, not predication, on these
        // exact native SET_SH_REG/DISPATCH_DIRECT forms.
        if((h&0xffu) && !(mode==2 && (h&0xffu)==2u && (op==0x76u||op==0x15u)))
            return reject(ComputeRootReject::Flags);
        const size_t n=((h>>16)&0x3fffu)+2u;
        if(n>words.size()-at)return reject(ComputeRootReject::Truncated);
        if(op==0x15u && n==5) {
            dispatch=true;
        } else if(op==0x76u && n>=3) {
            const auto reg=words[at+1];
            if(mode==2){
                if(!IsComputeInlineState(reg,n-2))return reject(ComputeRootReject::Register);
            }else if(reg<0x240u || reg>0x24fu || n-2>0x250u-reg)return reject(ComputeRootReject::Register);
        } else if(mode==2 && op==0x10u && (words[at+1]&0xffff0000u)!=0x68750000u){
            // Plain NOP only. CpOpMarker may flip or write labels;
            // all markers and custom NOPs stay outside admission.
        } else return reject(ComputeRootReject::Opcode);
        at+=n;
    }
    return dispatch?ComputeRootCheck{}:ComputeRootCheck{ComputeRootReject::NoDispatch};
}
inline bool IsComputeRoundGroupRoot(std::span<const uint32_t> words,unsigned mode=1) noexcept {
    return bool(CheckComputeRoundGroupRoot(words,mode));
}
// Nominal structural census, NOT an execution trace. Some custom packets
// consume different lengths or branch; do not turn this census into an
// admission proof. Count all barriers in bounded immutable roots instead
// of stopping at the first unsupported state write.
struct ComputeRootShape {
    bool complete=false;
    uint32_t packets=0,dispatch=0,wait=0,release=0,acquire=0,indirect=0,
        write=0,reset=0,other=0;
};
inline ComputeRootShape InspectComputeRoot(std::span<const uint32_t> words) noexcept {
    ComputeRootShape s{};
    if(words.empty()||words.size()>1024)return s;
    for(size_t at=0;at<words.size();){
        auto h=words[at];
        if(h==0x80000000u){++s.packets;++at;continue;}
        const size_t n=((h>>16)&0x3fffu)+2u;
        if((h>>30)!=3 || n>words.size()-at)return s;
        ++s.packets;
        const auto op=(h>>8)&255u, r=(h>>2)&63u;
        if(op==0x15u || op==0x16u)++s.dispatch;
        else if(op==0x3cu || op==0x93u || op==0x86u || op==0x88u || op==0x59u)++s.wait;
        else if(op==0x46u || op==0x47u || op==0x48u || op==0x49u || (op==0x10u && r==0x18u))++s.release;
        else if(op==0x58u || (op==0x10u && r==0x14u))++s.acquire;
        else if(op==0x3fu)++s.indirect;
        else if(op==0x37u || op==0x40u || op==0x50u || (op==0x10u && (r==0x15u || r==0x19u)))++s.write;
        else if(h==0xc0001024u)++s.reset;
        else if(op==0x76u && n>=3 && IsComputeInlineState(words[at+1],n-2)){}
        else if(op==0x10u && !r && !(h&1u) && (words[at+1]&0xffff0000u)!=0x68750000u){}
        else ++s.other;
        if(op==0x16u)++s.indirect;
        at+=n;
    }
    s.complete=true;return s;
}
} // namespace Libs::Graphics
