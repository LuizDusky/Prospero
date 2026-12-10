#include "common/abi.h"
#include "common/emulatorConfig.h"
#include "common/logging/log.h"
#include "common/subsystems.h"
#include "common/threads.h"
#include "kernel/fileSystem.h"
#include "kernel/memory.h"
#include "libs/errno.h"
#include "loader/symbolDatabase.h"
#include "loader/guest_cpu/guest_cpu.h"
#include <type_traits>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#if defined(__APPLE__)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace Libs::LibKernelApr { void InitLibKernel_1_Apr(Loader::SymbolDatabase*); }
namespace Libs::LibAmpr { void InitAmpr_1(Loader::SymbolDatabase*); }
using namespace Libs::LibKernel;
namespace Mem=Memory;
static void Check(bool b,const char* what){if(!b){std::fprintf(stderr,"FAIL: %s\n",what);std::exit(1);}}
int main(){
    Common::InitializeThreads();
    Common::Subsystems subsystems;
    subsystems.Initialize<Config::Lifecycle>();
    Config::ConfigOptions options;options.printf_direction=Config::LogDirection::Silent;Config::Load(options);
    subsystems.Initialize<Log::Lifecycle>();
    subsystems.Initialize<Mem::Lifecycle>();
    FileSystem::Initialize();
    constexpr uint32_t bytes=65536;
    std::array<uint8_t,bytes> data{};
    for(size_t i=0;i<data.size();++i)data[i]=uint8_t(i*17u+(i>>8));
    auto dir=std::filesystem::temp_directory_path()/("prospero-apr-test-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directory(dir);
    {std::ofstream f(dir/"payload.dat",std::ios::binary);f.write(reinterpret_cast<const char*>(data.data()),data.size());Check(bool(f),"file fixture");}
    FileSystem::Mount(dir,"/app0");
    Loader::SymbolDatabase symbols;
    Libs::LibKernelApr::InitLibKernel_1_Apr(&symbols);
    Libs::LibAmpr::InitAmpr_1(&symbols);
    auto find=[&](const char* n){auto* p=symbols.FindByNid(n,Loader::SymbolType::Func);Check(p!=nullptr,"resolve export");return p->vaddr;};
    struct Result {int32_t result;uint32_t error_offset;};
#if KYTY_GUEST_CPU_EMULATED
    auto bind=[&]<typename R>(const char* name) {
        return [address=find(name)]<typename... A>(A... args)->R {
            auto word=[](auto arg)->uint64_t {
                if constexpr(std::is_pointer_v<decltype(arg)>)return reinterpret_cast<uint64_t>(arg);
                else return static_cast<uint64_t>(arg);
            };
            std::array<uint64_t,sizeof...(A)> words{word(args)...};
            auto value=Loader::GuestCpu::CallGuest(address,words.data(),words.size());
            if constexpr(!std::is_void_v<R>)return static_cast<R>(value);
        };
    };
    auto resolve=bind.template operator()<int>("w5fcCG+t31g");
    auto construct=bind.template operator()<void>("8aI7R7WaOlc");
    auto construct_apr=bind.template operator()<void>("a8uLzYY--tM");
    auto destroy=bind.template operator()<void>("GuchCTefuZw");
    auto set_buffer=bind.template operator()<int>("N-FSPA4S3nI");
    auto direct=bind.template operator()<int>("bFEs0Gs6D2A");
    auto automatic=bind.template operator()<int>("Eul7AGEpjLo");
    auto end=bind.template operator()<int>("X169CE6G3Y4");
    auto read=bind.template operator()<int>("mQ16-QdKv7k");
    auto write=bind.template operator()<int>("sJXyWHjP-F8");
    auto submit=bind.template operator()<int>("ASoW5WE-UPo");
    auto wait=bind.template operator()<int>("rqwFKI4PAiM");
    auto offset=bind.template operator()<uint64_t>("GnxKOHEawhk");
#else
    using Resolve=int(KYTY_SYSV_ABI*)(const char*,const char* const*,uint32_t,uint32_t*,uint64_t*,uint32_t*);
    using Unary=void(KYTY_SYSV_ABI*)(void*);
    using ConstructApr=void(KYTY_SYSV_ABI*)(void*,void*,void*);
    using SetBuffer=int(KYTY_SYSV_ABI*)(void*,void*,uint32_t);
    using MapDirect=int(KYTY_SYSV_ABI*)(void*,uint64_t,uint64_t,uint64_t,int32_t,int32_t);
    using MapAuto=int(KYTY_SYSV_ABI*)(void*,uint64_t,uint64_t,int32_t,int32_t);
    using MapEnd=int(KYTY_SYSV_ABI*)(void*);
    using ReadFile=int(KYTY_SYSV_ABI*)(void*,uint64_t,uint64_t,uint32_t,void*,uint64_t,uint64_t);
    using WriteAddress=int(KYTY_SYSV_ABI*)(void*,volatile uint64_t*,uint64_t);
    using Submit=int(KYTY_SYSV_ABI*)(void*,uint32_t,Result*,uint32_t*);
    using Wait=int(KYTY_SYSV_ABI*)(uint32_t);
    using Offset=uint64_t(KYTY_SYSV_ABI*)(void*);
    auto resolve=reinterpret_cast<Resolve>(find("w5fcCG+t31g"));
    auto construct=reinterpret_cast<Unary>(find("8aI7R7WaOlc"));
    auto construct_apr=reinterpret_cast<ConstructApr>(find("a8uLzYY--tM"));
    auto destroy=reinterpret_cast<Unary>(find("GuchCTefuZw"));
    auto set_buffer=reinterpret_cast<SetBuffer>(find("N-FSPA4S3nI"));
    auto direct=reinterpret_cast<MapDirect>(find("bFEs0Gs6D2A"));
    auto automatic=reinterpret_cast<MapAuto>(find("Eul7AGEpjLo"));
    auto end=reinterpret_cast<MapEnd>(find("X169CE6G3Y4"));
    auto read=reinterpret_cast<ReadFile>(find("mQ16-QdKv7k"));
    auto write=reinterpret_cast<WriteAddress>(find("sJXyWHjP-F8"));
    auto submit=reinterpret_cast<Submit>(find("ASoW5WE-UPo"));
    auto wait=reinterpret_cast<Wait>(find("rqwFKI4PAiM"));
    auto offset=reinterpret_cast<Offset>(find("GnxKOHEawhk"));
#endif
    uint32_t file=0,error=0;uint64_t size=0;const char* path="/app0/payload.dat";
    Check(resolve("",&path,1,&file,&size,&error)==OK && size==bytes,"resolve real file");
    struct Buffer{std::array<uint64_t,5> header{};std::array<uint32_t,256> records{};} b;
    auto* cb=b.header.data();
    auto setup=[&]{
        construct(cb);construct_apr(cb,&b.header[3],&b.header[4]);
        Check(set_buffer(cb,b.records.data(),sizeof(b.records))==OK,"init command buffer");
    };
    auto queue=[&]{Result r{1234,5678};uint32_t id=0;Check(submit(cb,3,&r,&id)==OK&&wait(id)==OK,"actual asynchronous submission");return r;};
    auto append_read=[&](uint64_t address,uint64_t length){return read(cb,reinterpret_cast<uint64_t>(&b.header[3]),reinterpret_cast<uint64_t>(&b.header[4]),file,reinterpret_cast<void*>(address),length,0);};

    constexpr uint64_t va=Mem::kExtendedMemoryBase+0x10000000;
    int64_t phys=-1;
    Check(Mem::KernelAllocateMainDirectMemory(bytes,0x4000,0,&phys)==OK,"allocate physical backing");
    void* alias=nullptr;
    Check(Mem::KernelMapDirectMemory(&alias,bytes,3,0,phys,0x4000)==OK,"alias physical backing");
    setup();
    Check(direct(cb,va,phys,bytes,0,0x80|3)==OK,"record direct map");
    Check(direct(cb,va,phys,bytes,0,3)==KERNEL_ERROR_EPERM,"nested map rejected");
    Check(append_read(va,bytes)==OK && end(cb)==OK,"read mapped data before end");
    uint64_t done=0;Check(write(cb,&done,1)==OK,"record completion fence");
    Check(queue().result==OK && done==1,"direct map then file read then fence");
    Check(std::memcmp(reinterpret_cast<void*>(va),data.data(),bytes)==0 && std::memcmp(alias,data.data(),bytes)==0,"all 65536 file bytes visible in both aliases");
    destroy(cb);
    Check(Mem::KernelMunmap(va,bytes)==OK && Mem::KernelMunmap(reinterpret_cast<uint64_t>(alias),bytes)==OK &&
          Mem::KernelReleaseDirectMemory(phys,bytes)==OK,"release direct aliases");
    std::puts("PASS: actual APR MapDirectBegin/read/MapEnd/fence and physical alias contents");

    constexpr uint64_t donated=0x200000;
    Check(Mem::AllocateDirectMemory(0,Mem::KernelGetDirectMemorySize(),donated,donated,0,&phys,true)==OK,"donate automatic memory");
    setup();Check(automatic(cb,va,bytes,0,0x80|3)==OK && append_read(va,bytes)==OK && end(cb)==OK,"record auto map and read");
    Check(queue().result==OK && std::memcmp(reinterpret_cast<void*>(va),data.data(),bytes)==0,"auto mapped real file");
    destroy(cb);Check(Mem::KernelMunmap(va,bytes)==OK && Mem::KernelReleaseDirectMemory(phys,donated)==OK,"release automatic backing");
    std::puts("PASS: actual APR MapBegin automatic allocation and real file bytes");

#if defined(__APPLE__)
    auto fault=[&](uint64_t address){
        setup();const auto error_offset=offset(cb);
        Check(append_read(address,bytes)==OK,"record invalid destination (execution validation)");
        done=0;Check(write(cb,&done,7)==OK,"append dependent fence");
        const auto r=queue();Check(r.result==KERNEL_ERROR_EFAULT&&r.error_offset==error_offset&&done==0,"fault returned with exact packet offset; no success fence");
        destroy(cb);
    };
#if defined(__aarch64__)
    if(const char* mode=std::getenv("KYTY_PRT_HOST_RESIDENCY");mode && std::strcmp(mode,"1")==0){
        constexpr uint64_t prt=0xb000000000ull, aperture=0x200000000ull;
        Check(Mem::KernelSetPrtAperture(1,reinterpret_cast<void*>(0x3000000000ull),aperture)==KERNEL_ERROR_ENOMEM,
            "reject old host-reserved PRT address");
        Check(Mem::KernelSetPrtAperture(1,reinterpret_cast<void*>(prt),aperture)==OK,
            "reserve virtual 8 GiB PRT aperture without committing");
        void* base=nullptr;size_t extent=0;
        Check(Mem::KernelGetPrtAperture(1,&base,&extent)==OK && reinterpret_cast<uint64_t>(base)==prt && extent==aperture,
            "query aperture identity");
        Check(Mem::KernelSetPrtAperture(1,base,extent)==OK,"repeat registration idempotent");
        Check(Mem::KernelSetPrtAperture(2,reinterpret_cast<void*>(prt+bytes),bytes)==KERNEL_ERROR_ENOMEM,
            "reject overlapping aperture");
        void* hint=base;
        Check(Mem::KernelReserveVirtualRange(&hint,bytes,0,0x4000)==OK &&
            reinterpret_cast<uint64_t>(hint)>=prt+aperture,"ordinary allocations avoid PRT holes");
        Check(Mem::KernelMunmap(reinterpret_cast<uint64_t>(hint),bytes)==OK,"release ordinary reservation");
        fault(prt);
        Check(Mem::KernelAllocateMainDirectMemory(bytes,0x4000,0,&phys)==OK,"PRT physical backing");
        alias=nullptr;
        Check(Mem::KernelMapDirectMemory(&alias,bytes,3,0,phys,0x4000)==OK,"PRT alias");
        setup();
        Check(direct(cb,prt+bytes,phys,bytes,0,0x80|3)==OK && append_read(prt+bytes,bytes)==OK && end(cb)==OK,
            "PRT explicit direct map and APR file read");
        Check(queue().result==OK && std::memcmp(alias,data.data(),bytes)==0 &&
            std::memcmp(reinterpret_cast<void*>(prt+bytes),data.data(),bytes)==0,"PRT page and physical alias match file");
        destroy(cb);
        std::array<uint8_t,bytes*3> sparse{};
        sparse.fill(0x5a);
        Check(Mem::TryReadSparseBacking(prt,sparse.data(),sparse.size()),"sparse backing read");
        for(size_t i=0;i<bytes;++i)Check(sparse[i]==0 && sparse[2*bytes+i]==0 && sparse[bytes+i]==data[i],
            "nonresident holes distinct from real resident page");
        Check(Mem::KernelSetPrtAperture(1,nullptr,0)==KERNEL_ERROR_EBUSY,"cannot detach resident aperture");
        Check(Mem::KernelMunmap(prt+bytes,bytes)==OK && Mem::KernelMunmap(reinterpret_cast<uint64_t>(alias),bytes)==OK &&
            Mem::KernelReleaseDirectMemory(phys,bytes)==OK,"unmap and release PRT direct backing");
        fault(prt+bytes);
        Check(Mem::AllocateDirectMemory(0,Mem::KernelGetDirectMemorySize(),donated,donated,0,&phys,true)==OK,
            "PRT automatic donated memory");
        setup();
        Check(automatic(cb,prt+2*bytes,bytes,0,0x80|3)==OK && append_read(prt+2*bytes,bytes)==OK && end(cb)==OK,
            "PRT explicit automatic map");
        Check(queue().result==OK && std::memcmp(reinterpret_cast<void*>(prt+2*bytes),data.data(),bytes)==0,
            "PRT automatic page contains real file");
        destroy(cb);
        Check(Mem::KernelMunmap(prt+2*bytes,bytes)==OK && Mem::KernelReleaseDirectMemory(phys,donated)==OK,
            "release PRT automatic page");
        fault(prt+2*bytes);
        Check(Mem::KernelSetPrtAperture(1,nullptr,0)==OK,"release empty aperture");
        Check(Mem::MapAutomaticMemory(prt,bytes,0,3)==KERNEL_ERROR_EINVAL,"auto mapping only inside registered aperture");
        std::puts("PASS: PRT 8 GiB virtual exclusion; direct and automatic resident pages; sparse holes, aliases, actual APR bytes and unmap");
    }
#endif
    fault(0x3000000000ull);
    const auto page=static_cast<size_t>(sysconf(_SC_PAGESIZE));
    void* guard=mmap(nullptr,page*2,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANON,-1,0);
    Check(guard!=MAP_FAILED,"guard fixture");std::memset(guard,0x5a,page);
    Check(mprotect(static_cast<uint8_t*>(guard)+page,page,PROT_NONE)==0,"guard second page");
    Check(!Mem::TryWriteAprFileData(reinterpret_cast<uint64_t>(guard)+page-16,data.data(),32),"cross-protection span rejected");
    for(size_t i=0;i<page;++i)Check(static_cast<uint8_t*>(guard)[i]==0x5a,"failed preflight did not mutate first page");
    Check(mprotect(guard,page,PROT_READ)==0,"readonly fixture");
    Check(!Mem::TryWriteAprFileData(reinterpret_cast<uint64_t>(guard),data.data(),16),"readonly rejected");
    munmap(guard,page*2);
    Check(!Mem::TryWriteAprFileData(reinterpret_cast<uint64_t>(guard),data.data(),16),"unmapped rejected");
    std::puts("PASS: exact GT7 fault address, readonly/unmapped/cross-page rejection and failed APR stops dependent fence");
#endif
    FileSystem::Umount("/app0");FileSystem::Shutdown();std::filesystem::remove_all(dir);
    subsystems.Destroy();
    std::puts("PASS: APR memory transfer integration");
}
