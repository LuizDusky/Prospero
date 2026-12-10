#include "common/platform/macFaultSnapshot.h"
#include <sys/mman.h>
#include <unistd.h>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
static void Check(bool ok, const char* message) {
    if (!ok) { std::fprintf(stderr, "%s\n", message); std::exit(1); }
}
int main() {
    const size_t page=static_cast<size_t>(sysconf(_SC_PAGESIZE));
    auto* memory=static_cast<unsigned char*>(mmap(nullptr,page*2,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANON,-1,0));
    Check(memory!=MAP_FAILED,"mmap failed");
    for(size_t i=0;i<page;++i) memory[i]=static_cast<unsigned char>(i*13+7);
    std::array<unsigned char,192> bytes{};
    const auto address=reinterpret_cast<uint64_t>(memory);
    Check(Common::ReadMacFaultSnapshot(address+64,bytes.data(),bytes.size()),"valid snapshot failed");
    Check(std::memcmp(bytes.data(),memory+64,bytes.size())==0,"snapshot bytes changed");
    Check(mprotect(memory+page,page,PROT_NONE)==0,"mprotect failed");
    Check(!Common::ReadMacFaultSnapshot(address+page,bytes.data(),bytes.size()),"protected range reported success");
    Check(!Common::ReadMacFaultSnapshot(address+page-16,bytes.data(),32),"partial protected range reported success");
    Check(!Common::ReadMacFaultSnapshot(0,bytes.data(),bytes.size()),"null range accepted");
    Check(!Common::ReadMacFaultSnapshot(UINT64_MAX-31,bytes.data(),64),"overflow accepted");
    Check(!Common::ReadMacFaultSnapshot(address,bytes.data(),513),"diagnostic bound exceeded");
    Check(munmap(memory,page*2)==0,"munmap failed");
    Check(!Common::ReadMacFaultSnapshot(address,bytes.data(),bytes.size()),"unmapped range reported success");
    std::puts("PASS: exact bounded fault snapshots; protected, partial, unmapped, null, overflow and oversize reads rejected without direct fault");
}
