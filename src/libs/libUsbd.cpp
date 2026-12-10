#include "libs/libUsbd.h"
#include "libs/libs.h"
#include "kernel/memory.h"
#include "kernel/pthread.h"
#include "loader/symbolDatabase.h"
#include <atomic>
#include <chrono>
#include <cstdio>
#if defined(__APPLE__)
#include <mach/mach.h>
#include <mach/mach_vm.h>
#endif
namespace Libs::Usbd {
LIB_VERSION("Usbd_v1",1,"Usbd_v1",1,1);
static std::atomic<uint32_t> calls{0};
static int KYTY_SYSV_ABI Init(){return 0;}
static int KYTY_SYSV_ABI Exit(){return 0;}
// The SDK uses the default USB context, not a libusb_context argument.
// This implementation exposes no host USB devices. It services the
// no-event timeout path only, not transfers or enumeration.
static int KYTY_SYSV_ABI HandleEventsTimeout(const EventTimeout* tv){
    EventTimeout t{};
    const auto addr=reinterpret_cast<uint64_t>(tv);
    bool readable=addr && LibKernel::Memory::TryReadBacking(addr,&t,sizeof(t));
#if defined(__APPLE__)
    // Guest stacks may live outside the direct-memory backing store.
    // A checked Mach read avoids dereferencing an unvalidated guest pointer.
    if(!readable && addr && addr<=UINT64_MAX-sizeof(t)){
        mach_vm_size_t received=0;
        readable=mach_vm_read_overwrite(mach_task_self(),addr,sizeof(t),
            reinterpret_cast<mach_vm_address_t>(&t),&received)==KERN_SUCCESS && received==sizeof(t);
    }
#endif
    uint64_t nanos=0;
    const bool valid=readable && DecodeEventTimeout(t,nanos);
    const auto n=calls.fetch_add(1,std::memory_order_relaxed);
    if(n<16)std::fprintf(stderr,"[UsbdEvents] arg=%llx readable=%u sec=%lld usec=%lld valid=%u ns=%llu\n",
        (unsigned long long)addr,unsigned(readable),(long long)t.seconds,(long long)t.microseconds,
        unsigned(valid),(unsigned long long)nanos);
    // libusb-style invalid argument. Do not invent a delay for invalid
    // arguments or a zero requested timeout. The ABI remains experimental.
    if(!valid)return -2;
    const LibKernel::KernelTimespec requested{int64_t(nanos/1000000000),int64_t(nanos%1000000000)};
    return LibKernel::KernelNanosleep(&requested,nullptr)==0?0:-1;
}
LIB_DEFINE(InitUsbd_1){
    // Opt in pending validation of the actual guest ABI and behavior.
    const char* on=std::getenv("KYTY_USBD_EVENTS");
    if(!on || on[0]!='1')return;
    LIB_FUNC("TOhg7P6kTH4",Init);
    LIB_FUNC("Fq6+0Fm55xU",Exit);
    LIB_FUNC("+wU6CGuZcWk",HandleEventsTimeout);
}
}
