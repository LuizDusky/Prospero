#include "graphics/host_gpu/metal/metalLabelBlit.h"
#import <Foundation/Foundation.h>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <sys/mman.h>
#include <unistd.h>
#include <fcntl.h>

using namespace Libs::Graphics::Metal;

static void Check(bool condition,const char* message) {
    if(!condition){std::fprintf(stderr,"FAIL: %s\n",message);std::exit(1);}
}
static void Completed(id<MTLCommandBuffer> cb) {
    [cb waitUntilCompleted];
    if(cb.status!=MTLCommandBufferStatusCompleted)
        std::fprintf(stderr,"Metal: %s\n",cb.error.localizedDescription.UTF8String);
    Check(cb.status==MTLCommandBufferStatusCompleted,"command buffer failed");
}

int main() { @autoreleasepool {
    auto device=MTLCreateSystemDefaultDevice();
    Check(device!=nil && device.hasUnifiedMemory,"requires UMA Metal");
    auto queue=[device newCommandQueue];
    auto gate=[device newSharedEvent];
    auto current_gate=[device newSharedEvent];
    auto next_gate=[device newSharedEvent];
    auto prefix=[device newEvent];
    auto source=[device newBufferWithLength:64 options:MTLResourceStorageModeShared];
    auto producer=[device newBufferWithLength:16 options:MTLResourceStorageModeShared];
    Check(queue&&gate&&current_gate&&next_gate&&prefix&&source&&producer,"test allocations");
    // Two mappings of one shared backing, just like the emulator's guest
    // mapping and permanent direct-memory alias. The guest VA is never wrapped.
    char name[]="/tmp/kyty-label-blit.XXXXXX";
    int fd=mkstemp(name);Check(fd>=0,"shared backing fd");unlink(name);
    const size_t page=getpagesize();
    Check(ftruncate(fd,page)==0,"shared backing size");
    auto* backing=static_cast<uint8_t*>(mmap(nullptr,page,PROT_READ|PROT_WRITE,MAP_SHARED,fd,0));
    auto* guest=static_cast<uint8_t*>(mmap(nullptr,page,PROT_READ|PROT_WRITE,MAP_SHARED,fd,0));
    Check(backing!=MAP_FAILED && guest!=MAP_FAILED,"shared aliases");
    std::memset(guest,0xcd,page);
    auto dst=[device newBufferWithBytesNoCopy:backing length:page
                options:MTLResourceStorageModeShared deallocator:nil];
    Check(dst!=nil,"backing alias Metal buffer");
    const std::array<uint64_t,4> values={0x123456789abcdef0ull,0xfedcba9876543210ull,
                                       0xa1b2c3d4ull,0x1020304050607080ull};
    std::memcpy(source.contents,values.data(),sizeof(values));
    auto read32=[&](size_t offset) {return *reinterpret_cast<volatile uint32_t*>(guest+offset);};
    auto read64=[&](size_t offset) {return *reinterpret_cast<volatile uint64_t*>(guest+offset);};
    Check(!ValidLabelRange(0,4)&&!ValidLabelRange(3,4)&&!ValidLabelRange(4,8)&&
          !ValidLabelRange(8,2)&&ValidLabelRange(8,8)&&ValidLabelRange(4,4),"range policy");
    {
        auto invalid=[queue commandBuffer];
        const std::array<LabelBlitCopy,1> bad={LabelBlitCopy{dst,page-4,8}};
        Check(!EncodeLabelBlitTail(invalid,prefix,1,source,0,bad),"out of bounds rejected");
    }
    auto a=[queue commandBuffer];
    [a encodeWaitForEvent:gate value:1];
    auto fill=[a blitCommandEncoder];
    [fill fillBuffer:producer range:NSMakeRange(0,4) value:0x42];
    [fill endEncoding];
    Check(EncodeLabelBlitTail(a,prefix,1,nil,0,{}),"first prefix");
    [a commit];
    auto b=[queue commandBuffer];
    // The label also depends on this buffer's unrelated preceding work.
    [b encodeWaitForEvent:current_gate value:1];
    fill=[b blitCommandEncoder];
    [fill fillBuffer:producer range:NSMakeRange(4,4) value:0x79];
    [fill endEncoding];
    const std::array<LabelBlitCopy,2> batch={LabelBlitCopy{dst,16,4},LabelBlitCopy{dst,24,8}};
    Check(EncodeLabelBlitTail(b,prefix,2,source,0,batch),"second prefix and batch");
    [b commit];
    auto c=[queue commandBuffer];
    [c encodeWaitForEvent:next_gate value:1];
    const std::array<LabelBlitCopy,2> last={LabelBlitCopy{dst,16,4},LabelBlitCopy{dst,40,8}};
    Check(EncodeLabelBlitTail(c,prefix,3,source,16,last),"third prefix and repeated label");
    [c commit];
    // A later CB is permitted to reach its own gate before earlier work.
    // Release that gate *only after* the first proof, and make sure the
    // label has not been published while the earlier CB is blocked.
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    Check(read32(16)==0xcdcdcdcdu && read64(24)==0xcdcdcdcdcdcdcdcdull,"published before earlier GPU work");
    current_gate.signaledValue=1;
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    Check(read32(16)==0xcdcdcdcdu && read64(24)==0xcdcdcdcdcdcdcdcdull,
          "independent current gate cannot bypass an earlier CB");
    gate.signaledValue=1;
    Completed(a);
    Completed(b);
    Check(read32(16)==uint32_t(values[0])&&read64(24)==values[1],"first exact labels and guest alias visibility");
    Check(static_cast<uint32_t*>(producer.contents)[0]==0x42424242u &&
          static_cast<uint32_t*>(producer.contents)[1]==0x79797979u,"preceding writes complete");
    Check(read32(20)==0xcdcdcdcdu && read64(40)==0xcdcdcdcdcdcdcdcdull,"guards and future label");
    next_gate.signaledValue=1;
    Completed(c);
    Check(read32(16)==uint32_t(values[2])&&read64(24)==values[1]&&read64(40)==values[3],"later labels");
    Check(read32(12)==0xcdcdcdcdu&&read32(20)==0xcdcdcdcdu&&read32(32)==0xcdcdcdcdu&&read32(48)==0xcdcdcdcdu,"scratch guards");
    auto d=[queue commandBuffer];
    [d encodeWaitForEvent:next_gate value:2];
    const std::array<LabelBlitCopy,1> final={LabelBlitCopy{dst,56,8}};
    Check(EncodeLabelBlitTail(d,prefix,4,source,0,final),"current CB gate");
    [d commit];
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    Check(read64(56)==0xcdcdcdcdcdcdcdcdull,"current CB not complete");
    next_gate.signaledValue=2;Completed(d);
    Check(read64(56)==values[0],"current gate exact result");
    d=nil;
    dst=nil;
    // Drop all CB references before removing the shared backing.
    a=nil;b=nil;c=nil;fill=nil;
    munmap(backing,page);munmap(guest,page);close(fd);
    std::puts("Label blit passed: real Metal prefix, 4 gated CBs, 5 exact 32/64-bit writes through aliased shared memory, guards and bounds");
} }
