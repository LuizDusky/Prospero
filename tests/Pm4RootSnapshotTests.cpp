#include "graphics/guest_gpu/command_processor/pm4RootSnapshot.h"
#include <array>
#include <cstdio>
#include <cstring>
#include <deque>
#include <cstdlib>
#include <utility>

using Libs::Graphics::Pm4RootSnapshot;
static void Check(bool ok,const char* message) { if(!ok){std::fprintf(stderr,"%s\n",message);std::exit(1);} }
int main() {
    constexpr uint32_t original_header=0xc0017600u;
    std::array<uint32_t,5> guest{original_header,0x215u,0u,0x80000000u,0x80000000u};
    auto reader=[](uint64_t address,void* dst,size_t bytes){std::memcpy(dst,reinterpret_cast<void*>(address),bytes);return true;};
    Pm4RootSnapshot root;
    Check(root.Capture(guest,reader),"valid compute root rejected");
    const auto original=root.Words();
    guest[0]=0xbe90662du; guest[1]=0u; guest[3]=0x3c64ec08u;
    Check(root.Fetch(guest)[0]==original_header && root.Fetch(guest)[1]==0x215u && root.Fetch(guest)[3]==0x80000000u,"overwritten producer changed saved commands");
    std::deque<Pm4RootSnapshot> queue;
    queue.push_back(std::move(root));
    Pm4RootSnapshot active=std::move(queue.front());queue.pop_front();
    queue.push_front(std::move(active));
    Check(queue.front().Words().data()==original.data(),"suspended cursor pointer invalidated by queue move");
    Check(queue.front().Fetch(guest)[0]==original_header,"requeued snapshot changed");
    Check(queue.front().GuestBase(queue.front().Words(),0x925ba98138ull)==0x925ba98138ull,"owned parent lost guest address");
    Check(queue.front().GuestBase(guest,0x1234u)==reinterpret_cast<uint64_t>(guest.data()),"indirect parent acquired root address");
    const std::array<uint32_t,5> invalid_race{0x3e0cac46u,0x3e2cf03cu,0u,0xc0061050u,0x80000000u};
    Check(!Pm4RootSnapshot::ValidInitialHeader(invalid_race),"race prefix treated as a valid command");
    Pm4RootSnapshot invalid;
    Check(!invalid.Capture(guest,reader) && invalid.Fetch(guest).data()==guest.data(),"invalid input silently rewritten");
    guest[0]=0xc0107600u;
    Check(!invalid.Capture(guest,reader),"truncated first packet accepted");
    guest[0]=original_header;
    Check(!invalid.Capture(guest,[](uint64_t,void*,size_t){return false;}),"unavailable backing accepted");
    guest[0]=0x80000000u;
    Check(invalid.Capture(guest,reader),"valid TYPE2 padding rejected");
    std::puts("PM4 root snapshot: producer overwrite, queue move/resume, invalid/truncated header, unavailable backing and padding passed");
}
