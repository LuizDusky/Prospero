#include "common/abi.h"
#include "common/emulatorConfig.h"
#include "common/logging/log.h"
#include "common/subsystems.h"
#include "common/threads.h"
#include "kernel/extendedPrt.h"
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

#if KYTY_GUEST_CPU_EMULATED && defined(__APPLE__) && defined(__aarch64__)
    {
        // AMD CLZERO must clear exactly the 64-byte guest line even on 128-byte Apple hosts.
        const auto code = Mem::AllocateRuntimeMemory(0, 0x4000, Common::VirtualMemory::Mode::ExecuteReadWrite,
                                                     "AMD instruction test");
        Check(code != 0, "guest instruction space");
        constexpr uint8_t zero[] = {0x48,0x89,0xf8, 0x0f,0x01,0xfc, 0xc3}; // mov rax,rdi; clzero; ret
        constexpr uint8_t wake[] = {0x48,0x89,0xf8, 0x31,0xc9, 0x31,0xd2, 0x0f,0x01,0xfa,
                                    0x0f,0x01,0xfb, 0x48,0x8b,0x07, 0xc3}; // monitorx; mwaitx; load
        std::memcpy(reinterpret_cast<void*>(code),zero,sizeof(zero));
        std::memcpy(reinterpret_cast<void*>(code+64),wake,sizeof(wake));
        alignas(128) std::array<uint8_t,256> lines{};
        for (unsigned at: {75u,129u}) {
            lines.fill(0xa5);
            uint64_t arg=reinterpret_cast<uint64_t>(lines.data()+at);
            Loader::GuestCpu::CallGuest(code,&arg,1);
            for (size_t i=0;i<lines.size();++i)
                Check(lines[i]==(i/64==at/64?0:0xa5),"CLZERO guest width and alignment");
            arg=reinterpret_cast<uint64_t>(lines.data());
            Check(Loader::GuestCpu::CallGuest(code+64,&arg,1)==0xa5a5a5a5a5a5a5a5ull,"monitor/wait and reload");
        }
        Check(Mem::FreeGuestMemory(code,0x4000),"release instruction fixture");
        std::puts("PASS: guest CLZERO alignment, both neighboring lines and MONITORX/MWAITX reload");
    }
    {
        auto reserve=bind.template operator()<int>("ZJCgt+aPHAU");
        auto commit=bind.template operator()<int>("d3lKWPM6odc");
        auto submit_amm=bind.template operator()<int>("OJf3vCckPAM");
        auto wait_amm=bind.template operator()<int>("HXymib4T8gc");
        auto flush=[&] {
            Result r{1234,5678};
            uint32_t id=0;
            Check(submit_amm(b.records.data(),uint32_t(offset(cb)),2,&r,&id)==OK &&
                  wait_amm(id)==OK && r.result==OK,"AMM submission and completion");
            destroy(cb);
        };
        auto publish=bind.template operator()<int>("jK+yuYCI7MA");
        auto publish_word=bind.template operator()<int>("3wn42MWTzTs");
        auto await_counter=bind.template operator()<int>("cQb8Zr8Q0Y0");
        auto copy_word=bind.template operator()<int>("t4ExS+SwLjs");
        setup();
        Check(publish(cb,127,0,0,0,0)==KERNEL_ERROR_EINVAL &&
              publish(cb,0,1,1,5,0)==KERNEL_ERROR_EINVAL &&
              await_counter(cb,128,1,0,1,0,0,0)==KERNEL_ERROR_EINVAL &&
              await_counter(cb,0,8,0,1,0,0,0)==KERNEL_ERROR_EINVAL &&
              await_counter(cb,0,1,0,7,0,0,0)==KERNEL_ERROR_EINVAL &&
              offset(cb)==0,"invalid counter fields rejected before recording");
        uint64_t low=0,high=0;
        Check(publish(cb,80,0,0x123456780000ffffull,0,0)==OK &&
              publish(cb,80,2,1,4,0)==OK && publish(cb,80,7,0xab,1,0)==OK &&
              publish(cb,80,7,0x0b,2,0)==OK && publish(cb,80,6,0xf0,3,0)==OK &&
              await_counter(cb,80,7,0x20,0,1,0x7f,0)==OK &&
              await_counter(cb,80,2,0xffff,4,0,0,0)==OK &&
              await_counter(cb,80,6,0,6,0,0,0)==OK &&
              copy_word(cb,&low,80,0)==OK && copy_word(cb,&high,81,0)==OK,
              "record pair, subword, masked, wrapping and signed operations");
        flush();
        Check(low==0xa0f00000 && high==0x12345678,"counter pair and field contents");
        setup();
        Check(publish_word(cb,80,1234)==OK && copy_word(cb,&low,80,0)==OK,
              "legacy word store and readback");
        flush();
        Check(low==1234,"completion ABI takes a single 32-bit value");
        std::puts("PASS: AMPR counter fields, masks, comparisons, operations and readback");
        Check(Mem::AllocateDirectMemory(0,Mem::KernelGetDirectMemorySize(),donated,donated,0,&phys,true)==OK,
              "donated sparse backing");
        // Submit the consumer first. A lower-priority APR marker proves that the
        // worker visited the blocked queue before AMM could possibly map the tile.
        Buffer consumer;
        auto* reader=consumer.header.data();
        construct(reader);
        construct_apr(reader,&consumer.header[3],&consumer.header[4]);
        Result pending{1234,5678},marker{};
        uint32_t consumer_id=0,marker_id=0;
        uint64_t before=0,after=0,other=0;
        Check(set_buffer(reader,consumer.records.data(),sizeof(consumer.records))==OK &&
              write(reader,&before,1)==OK && await_counter(reader,10,1,0,1,0,0,0)==OK &&
              read(reader,reinterpret_cast<uint64_t>(&consumer.header[3]),
                   reinterpret_cast<uint64_t>(&consumer.header[4]),file,reinterpret_cast<void*>(va+bytes),bytes,0)==OK &&
              write(reader,&after,1)==OK && submit(reader,0,&pending,&consumer_id)==OK,
              "queue read behind the counter before mapping");
        setup();
        Check(write(cb,&other,1)==OK && submit(cb,3,&marker,&marker_id)==OK &&
              wait(marker_id)==OK && marker.result==OK && other==1 && before==1 &&
              after==0 && pending.result==1234,"only the waiting queue stops");
        destroy(cb);
        setup();
        constexpr uint64_t span=donated+bytes;
        Check(reserve(cb,va,span)==OK && commit(cb,va+bytes,bytes,12,3)==OK,"record sparse tile");
        Check(Mem::CommitExtendedPrt(va+bytes,bytes,12,3)==KERNEL_ERROR_EINVAL,"commands deferred");
        Check(publish(cb,10,1,1,0,0)==OK,"publish after AMM map");
        flush();
        Check(wait(consumer_id)==OK && pending.result==OK && after==1 &&
              std::memcmp(reinterpret_cast<void*>(va+bytes),data.data(),bytes)==0,
              "APR sees real data only after AMM has committed the tile");
        destroy(reader);
        std::puts("PASS: APR submitted first, AMM publishes after map, real read and completion");
        Check(Mem::CommitExtendedPrt(va+1,bytes,12,3)==KERNEL_ERROR_EINVAL,"misaligned sparse request");
        Check(Mem::CommitExtendedPrt(va+span-bytes,2*bytes,12,3)==KERNEL_ERROR_EINVAL,"outside reservation");
        Check(Mem::CommitExtendedPrt(va,2*bytes,11,3)==KERNEL_ERROR_EINVAL,"incompatible type");
        Check(Mem::CommitExtendedPrt(va+bytes,bytes,12,1)==KERNEL_ERROR_EINVAL,"incompatible protection");
        Check(!Mem::TryWriteAprFileData(va,data.data(),bytes),"failed commit preserved sparse hole");
        Check(Mem::CommitExtendedPrt(va,span,12,3)==KERNEL_ERROR_EAGAIN,"donated memory exhaustion");
        Check(!Mem::TryWriteAprFileData(va,data.data(),bytes),"roll back first hole on later failure");
        setup();
        Check(commit(cb,va+bytes,bytes,12,3)==OK && commit(cb,va,3*bytes,12,3)==OK,"overlapping requests");
        flush();
        Check(std::memcmp(reinterpret_cast<void*>(va+bytes),data.data(),bytes)==0,"existing tile preserved");
        Check(Mem::TryWriteAprFileData(va,data.data(),bytes) &&
              Mem::TryWriteAprFileData(va+2*bytes,data.data(),bytes) &&
              !Mem::TryWriteAprFileData(va+3*bytes,data.data(),bytes),"only requested tiles backed");
        auto unmap_tile=bind.template operator()<int>("3A2X6OCHtnA");
        Check(Mem::UnmapToExtendedPrt(va-bytes,2*bytes)==KERNEL_ERROR_EINVAL,
              "reject unmap that would cross the reservation");
        setup();
        Check(unmap_tile(cb,va+bytes,bytes)==OK &&
              std::memcmp(reinterpret_cast<void*>(va+bytes),data.data(),bytes)==0,
              "unmap remains deferred until submission");
        flush();
        Check(!Mem::TryWriteAprFileData(va+bytes,data.data(),bytes) &&
              std::memcmp(reinterpret_cast<void*>(va),data.data(),bytes)==0 &&
              std::memcmp(reinterpret_cast<void*>(va+2*bytes),data.data(),bytes)==0,
              "release only the requested tile");
        setup();
        Check(unmap_tile(cb,va,span)==OK && commit(cb,va,donated,12,3)==OK,
              "release across holes and reuse the entire physical donation");
        flush();
        Check(Mem::TryWriteAprFileData(va+bytes,data.data(),bytes),"tile can be committed again");
        Check(Mem::KernelMunmap(va,span)==OK && Mem::KernelReleaseDirectMemory(phys,donated)==OK,
              "release sparse reservation and donated backing");
        std::puts("PASS: deferred AMM sparse mapping, overlap, bounds, residency and release");
    }
#endif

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
