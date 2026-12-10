#include "graphics/host_gpu/metal/metalCompletionTimeline.h"
#include "graphics/host_gpu/metal/metalWaitPolicy.h"
#include "graphics/guest_gpu/command_processor/pm4WaitRetry.h"
#include <atomic>
#include <cstring>
#import <Metal/Metal.h>
#include <cstdio>
#include <memory>
#include <thread>
#include <semaphore>
using namespace Libs::Graphics::Metal;
using namespace std::chrono_literals;
static void Check(bool ok,const char* message){if(!ok){std::fprintf(stderr,"%s\n",message);std::exit(1);}}
static void TestWaitRetry(id<MTLDevice> device, id<MTLCommandQueue> queue) {
    using Libs::Graphics::Pm4WaitRetry;
    Pm4WaitRetry graphics, compute;
    Check(!graphics.Failed(7, 0) && !graphics.Failed(7, 0), "unknown packet was treated as retry");
    Check(!graphics.Failed(7, 0x1000) && graphics.Failed(7, 0x1000), "same packet identity lost");
    Check(!compute.Failed(8, 0x2000) && graphics.Failed(7, 0x1000), "interleaved queue erased wait identity");
    Check(!graphics.Failed(8, 0x1000) && !graphics.Failed(8, 0x1004), "new submit or PC reused retry");
    graphics.Clear();
    Check(!graphics.Failed(8, 0x1004), "satisfied/reset wait reused retry");

    WaitSubmitState state {.ordered=true, .prefix=true, .scheduler_open=true,
                           .current_tick=2, .priority_active=true, .active_tick=1,
                           .priority_queued=true, .queued_tick=1};
    Check(!WaitNeedsSubmit(state), "submitted priority tick forced another submit");
    const auto base = state;
    state.ordered=false; Check(WaitNeedsSubmit(state), "unordered completion elided a wait"); state=base;
    state.prefix=false; Check(WaitNeedsSubmit(state), "non-prefix completion elided a wait"); state=base;
    state.open_work=true; Check(WaitNeedsSubmit(state), "other queue work or pending fill was omitted"); state=base;
    state.normal_pending=true; Check(WaitNeedsSubmit(state), "normal callback/AfterTicks was omitted"); state=base;
    state.scheduler_open=false; Check(WaitNeedsSubmit(state), "closed scheduler elided a wait"); state=base;
    state.active_tick=2; Check(WaitNeedsSubmit(state), "current active priority was omitted"); state=base;
    state.queued_tick=3; Check(WaitNeedsSubmit(state), "future queued priority was omitted"); state=base;

    // Exercise the production gate with a real pending GPU prefix and a priority
    // callback. Neither alternating CP polls nor elision may publish its label early.
    id<MTLSharedEvent> gate=[device newSharedEvent];
    id<MTLBuffer> data=[device newBufferWithLength:16 options:MTLResourceStorageModeShared];
    std::memset(data.contents,0,16);
    auto timeline=std::make_shared<CompletionTimeline>();
    auto prefix=std::make_shared<QueueCompletionPrefix>();
    id<MTLCommandBuffer> work=[queue commandBuffer];
    [work encodeWaitForEvent:gate value:1];
    auto encoder=[work blitCommandEncoder];
    [encoder fillBuffer:data range:NSMakeRange(0,16) value:0x62]; [encoder endEncoding];
    const auto serial=prefix->Submit();
    [work addCompletedHandler:^(id<MTLCommandBuffer> cb){prefix->Finish(serial,cb.status==MTLCommandBufferStatusCompleted);}];
    [work commit];
    std::atomic<uint32_t> label{0}, deliveries{0};
    std::thread priority([&] {
        if(timeline->WaitFor(1,3000ms)==CompletionTimeline::Result::Complete) {
            const auto* bytes=static_cast<const uint8_t*>(data.contents);
            if(bytes[0]==0x62 && bytes[15]==0x62) {
                deliveries.fetch_add(1,std::memory_order_relaxed);
                label.store(0x62,std::memory_order_release);
            }
        }
    });
    graphics.Clear(); compute.Clear();
    uint64_t submits=0;
    for(unsigned poll=0;poll<1000;++poll) {
        for(unsigned queue_index=0;queue_index<2;++queue_index) {
            auto& tracker=queue_index ? compute : graphics;
            const bool retry=tracker.Failed(42+queue_index,0x1000+queue_index*0x100);
            if(!retry || WaitNeedsSubmit(state)) {
                prefix->AttachLatest(timeline,++submits);
                state.current_tick=submits+1;
            }
        }
    }
    Check(submits==2 && prefix->Submitted()==1,"alternating retries generated extra submits");
    Check(timeline->WaitFor(2,20ms)==CompletionTimeline::Result::Pending && label.load()==0,
          "wait retry published priority label before GPU completion");
    gate.signaledValue=1;
    Check(timeline->WaitFor(2,3000ms)==CompletionTimeline::Result::Complete,"wait retry prefix never completed");
    priority.join();
    Check(label.load(std::memory_order_acquire)==0x62 && deliveries.load()==1,
          "priority label not delivered exactly once after visible GPU write");
    state.active_tick=state.current_tick;
    Check(WaitNeedsSubmit(state),"new priority obligation did not force submit after completion");
    std::puts("PASS: wait retry policy; 2,000 interleaved polls, 2 first-poll submits, real GPU gate, exact-once visible label");
}

static void TestPrefixLabelPublication(id<MTLDevice> dev,id<MTLCommandQueue> queue) {
    auto prefix=std::make_shared<QueueCompletionPrefix>();
    auto timeline=std::make_shared<CompletionTimeline>();
    std::atomic<unsigned> count{0};
    // Ready synthetic prefix: a concurrent later physical completion and
    // attachment must not skip an in-progress publication on an empty queue.
    std::binary_semaphore started{0},resume{0};
    std::thread submitter([&]{
        prefix->AttachLatest(timeline,1,[&]{
            Check(count.fetch_add(1)==0,"first publication order");
            started.release();resume.acquire();
        });
    });
    started.acquire();
    Check(!timeline->IsComplete(1)&&prefix->Submitted()==0,"synthetic publication escaped");
    prefix->AttachLatest(timeline,2,[&]{Check(count.fetch_add(1)==1,"concurrent synthetic attach order");});
    const auto serial=prefix->Submit();
    prefix->AttachLatest(timeline,3,[&]{Check(count.fetch_add(1)==2,"physical completion overtook synthetic action");});
    prefix->Finish(serial,true);
    Check(!timeline->IsComplete(3)&&prefix->Completed()==0,"physical prefix overtook active publication");
    resume.release();submitter.join();
    Check(prefix->WaitIdle()&&timeline->IsComplete(3)&&count.load()==3,"synthetic/physical sequence not drained");

    // Real GPU writes from different CBs, plus a label on an already
    // submitted logical tick. Every label must see completed GPU work and
    // every timeline waiter must see the corresponding label.
    auto gate=[dev newSharedEvent];
    auto data=[dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
    std::memset(data.contents,0,16);
    auto a=[queue commandBuffer];
    [a encodeWaitForEvent:gate value:1];
    auto enc=[a blitCommandEncoder];[enc fillBuffer:data range:NSMakeRange(0,8) value:0x57];[enc endEncoding];
    const auto s1=prefix->Submit();
    prefix->AttachLatest(timeline,4,[&]{
        Check(static_cast<uint8_t*>(data.contents)[7]==0x57,"action before real GPU producer");
        Check(count.fetch_add(1)==3,"first GPU publication order");
    });
    [a addCompletedHandler:^(id<MTLCommandBuffer> cb){prefix->Finish(s1,cb.status==MTLCommandBufferStatusCompleted);}];
    [a commit];
    prefix->AttachLatest(timeline,5,[&]{Check(count.fetch_add(1)==4,"coalesced empty tick order");});
    auto b=[queue commandBuffer];
    enc=[b blitCommandEncoder];[enc fillBuffer:data range:NSMakeRange(8,8) value:0x9d];[enc endEncoding];
    const auto s2=prefix->Submit();
    prefix->AttachLatest(timeline,6,[&]{
        Check(static_cast<uint8_t*>(data.contents)[15]==0x9d,"second producer not visible");
        Check(count.fetch_add(1)==5,"second GPU publication order");
    });
    [b addCompletedHandler:^(id<MTLCommandBuffer> cb){prefix->Finish(s2,cb.status==MTLCommandBufferStatusCompleted);}];
    [b commit];
    Check(timeline->WaitFor(6,20ms)==CompletionTimeline::Result::Pending && count.load()==3,"premature direct label");
    gate.signaledValue=1;
    Check(timeline->WaitFor(6,3000ms)==CompletionTimeline::Result::Complete&&count.load()==6&&prefix->WaitIdle(),"GPU prefix labels not visible at logical completion");
    auto fail=prefix->Submit();
    prefix->AttachLatest(timeline,7,[&]{count.fetch_add(100);});
    prefix->Finish(fail,false);
    Check(timeline->WaitFor(7,1ms)==CompletionTimeline::Result::Failed&&count.load()==6&&!prefix->WaitIdle(),"failed GPU prefix published label");
    std::puts("PASS: direct label publication; concurrent synthetic/physical prefix, 3 real GPU-dependent logical ticks, ordered exactly-once actions and no publish on failure");
}


static void TestChainedTailPublication() {
    for(bool chain : {false,true}) {
        QueueCompletionPrefix p;
        auto t=std::make_shared<CompletionTimeline>();
        unsigned n=0;
        auto a=p.Submit();p.AttachLatest(t,1,[&]{Check(n++==0,"chain first order");},true,true);
        Check(p.ArmLabelTail(a,chain),"chain first arm");
        auto b=p.Submit();p.AttachLatest(t,2,[&]{Check(n++==1,"chain second order");},true,true);
        Check(p.ArmLabelTail(b,chain),"chain second arm");
        auto c=p.Submit();p.AttachLatest(t,3,[&]{Check(n++==2,"chain host order");});
        auto d=p.Submit();p.AttachLatest(t,4,[&]{Check(n++==3,"chain last order");},true,true);
        Check(p.ArmLabelTail(d,chain),"chain last arm");
        p.LabelTailReached(d);p.Finish(c,true);p.LabelTailReached(b);
        Check(n==0,"unobserved predecessor was skipped");
        p.LabelTailReached(a);
        Check(n==(chain?2u:1u),"chain publication did not respect mode");
        Check(!t->IsComplete(1)&&p.Completed()==0,"chain prematurely advanced timeline");
        p.Finish(b,true);Check(n==(chain?2u:1u),"out-of-order Finish bypassed frontier");
        p.Finish(a,true);
        Check(n==4 && t->IsComplete(3)&&!t->IsComplete(4),"chain host barrier/order failed");
        p.Finish(d,true);Check(n==4&&t->IsComplete(4)&&p.WaitIdle(),"chain did not retire");
        const auto stats=p.TakeLabelTailStats();
        Check(stats.ahead_actions==(chain?1u:0u),"chain ahead count");
    }
    // The last armed record can acquire a new host-only obligation after
    // the event was observed; later labels must not pass that action.
    QueueCompletionPrefix p;auto t=std::make_shared<CompletionTimeline>();unsigned n=0;
    const auto a=p.Submit();p.AttachLatest(t,1,[&]{Check(n++==0,"late safe order");},true,true);
    Check(p.ArmLabelTail(a,true),"late arm");p.LabelTailReached(a);
    p.AttachLatest(t,2,[&]{Check(n++==1,"late unsafe order");});
    const auto b=p.Submit();p.AttachLatest(t,3,[&]{Check(n++==2,"late second order");},true,true);
    Check(p.ArmLabelTail(b,true),"late second arm");p.LabelTailReached(b);
    Check(n==1&&!t->IsComplete(1),"late unsafe barrier ignored");
    p.Finish(a,true);Check(n==3&&!t->IsComplete(3),"late unsafe not drained");
    p.Finish(b,true);Check(t->IsComplete(3)&&p.WaitIdle(),"late chain completion");
    QueueCompletionPrefix q;auto qt=std::make_shared<CompletionTimeline>();
    unsigned published=0;
    auto x=q.Submit();q.AttachLatest(qt,1,[&]{++published;},true,true);
    Check(q.ArmLabelTail(x,true),"certificate first arm");
    q.AttachLatest(qt,2); // unknown deferred callback on coalesced logical tick
    auto y=q.Submit();q.AttachLatest(qt,3,[&]{++published;},true,true);
    Check(q.ArmLabelTail(y,true),"certificate second arm");
    q.LabelTailReached(x);q.LabelTailReached(y);
    Check(published==1&&!qt->IsComplete(2),"unknown scheduler tick bypassed");
    q.Finish(x,true);Check(published==2&&qt->IsComplete(2)&&!qt->IsComplete(3),"certificate barrier not released");
    q.Finish(y,true);
    std::puts("PASS: chained label publication preserves host frontier, out-of-order tails, exact-once, and late unsafe barriers");
}

// Real same-queue GPU tails with host retirement deliberately delayed
// by the test harness; data visibility is checked before either Finish.
static void TestChainedTailGpu(id<MTLDevice> device,id<MTLCommandQueue> queue) {
    auto p=std::make_shared<QueueCompletionPrefix>();
    auto t=std::make_shared<CompletionTimeline>();
    auto data=[device newBufferWithLength:32 options:MTLResourceStorageModeShared];
    std::memset(data.contents,0,32);
    auto event=[device newSharedEvent];
    auto listener=[[MTLSharedEventListener alloc] initWithDispatchQueue:dispatch_queue_create("tail-chain-gpu-test",DISPATCH_QUEUE_SERIAL)];
    std::atomic<unsigned> count{0};auto pub=&count;
    std::counting_semaphore<2> delivered{0};auto sem=&delivered;
    auto a=[queue commandBuffer];auto ae=[a blitCommandEncoder];
    [ae fillBuffer:data range:NSMakeRange(0,16) value:0x31];[ae endEncoding];
    const auto sa=p->Submit();
    p->AttachLatest(t,1,[&]{
        for(unsigned i=0;i<16;++i)Check(static_cast<uint8_t*>(data.contents)[i]==0x31,"first real chain data");
        Check(pub->fetch_add(1)==0,"first real chain order");sem->release();
    },true,true);
    Check(p->ArmLabelTail(sa,true),"first real chain arm");
    [a encodeSignalEvent:event value:1];
    [event notifyListener:listener atValue:1 block:^(id<MTLSharedEvent>,uint64_t){p->LabelTailReached(sa);}];
    [a commit];
    auto b=[queue commandBuffer];[b encodeWaitForEvent:event value:1];
    auto be=[b blitCommandEncoder];[be fillBuffer:data range:NSMakeRange(16,16) value:0x72];[be endEncoding];
    const auto sb=p->Submit();
    p->AttachLatest(t,2,[&]{
        for(unsigned i=16;i<32;++i)Check(static_cast<uint8_t*>(data.contents)[i]==0x72,"second real chain data");
        Check(pub->fetch_add(1)==1,"second real chain order");sem->release();
    },true,true);
    Check(p->ArmLabelTail(sb,true),"second real chain arm");
    [b encodeSignalEvent:event value:2];
    [event notifyListener:listener atValue:2 block:^(id<MTLSharedEvent>,uint64_t){p->LabelTailReached(sb);}];
    [b commit];
    Check(delivered.try_acquire_for(3s)&&delivered.try_acquire_for(3s),"real chained GPU tails not delivered");
    Check(count==2&&p->Completed()==0&&!t->IsComplete(1),"chain GPU advanced logical ticks");
    [a waitUntilCompleted];[b waitUntilCompleted];
    Check(a.status==MTLCommandBufferStatusCompleted&&b.status==MTLCommandBufferStatusCompleted,"real chain GPU execution failed");
    p->Finish(sb,true);Check(!t->IsComplete(2),"out-of-order host completion retired prefix");
    p->Finish(sa,true);
    Check(p->WaitIdle()&&t->IsComplete(2)&&count==2,"real chain retirement failed");
    Check(p->TakeLabelTailStats().ahead_actions==1,"real chain ahead telemetry");
    std::puts("PASS: two real ordered GPU tails, exact 32 bytes visible before host retirement");
}

static void TestLabelTail(id<MTLDevice> device,id<MTLCommandQueue> queue){
    // Model out-of-order notifications, unsafe action, late attach, and
    // exact once publication without releasing the host completion tick.
    {
        auto p=std::make_shared<QueueCompletionPrefix>();
        auto t=std::make_shared<CompletionTimeline>();
        std::atomic<unsigned> n{0};
        const auto a=p->Submit();
        p->AttachLatest(t,1,[&]{Check(n++==0,"prior completion order");});
        const auto b=p->Submit();
        p->AttachLatest(t,2,[&]{Check(n++==1,"early label order");},true);
        Check(p->ArmLabelTail(b),"tail admission failed");
        p->LabelTailReached(b);
        Check(n==0 && !t->IsComplete(2),"tail overtook earlier physical completion");
        p->Finish(a,true);
        Check(n==2 && t->IsComplete(1) && !t->IsComplete(2) && p->Completed()==a,"tail released tick");
        p->AttachLatest(t,3,[&]{Check(n++==2,"late label order");},true);
        Check(n==3 && !t->IsComplete(3),"late label released host tick");
        p->AttachLatest(t,4,[&]{Check(n++==3,"unsafe action order");});
        p->AttachLatest(t,5,[&]{Check(n++==4,"label overtook unsafe action");},true);
        p->LabelTailReached(b);
        Check(n==3 && !t->IsComplete(5),"unsafe completion action ran on tail");
        p->Finish(b,true);
        Check(n==5 && t->IsComplete(5) && p->WaitIdle(),"tail double published");
        p->LabelTailReached(b);
        auto stats=p->TakeLabelTailStats();
        Check(stats.armed==1 && stats.reached==1 && stats.early_actions==2 && stats.late==1,"tail stats mismatch");
    }
    {
        auto p=std::make_shared<QueueCompletionPrefix>();auto t=std::make_shared<CompletionTimeline>();
        const auto s=p->Submit();unsigned n=0;
        p->AttachLatest(t,1,[&]{++n;},true);Check(p->ArmLabelTail(s),"failure arm");
        p->Finish(s,false);p->LabelTailReached(s);
        Check(n==0 && t->WaitFor(1,1ms)==CompletionTimeline::Result::Failed,"failed tail published");
    }
    // Real Metal tail signal after a GPU write. A separate gate following
    // the signal is ONLY in this fixture: demonstrates early publication
    // without advancing actual completion, retiring resources, or guessing.
    auto p=std::make_shared<QueueCompletionPrefix>();auto t=std::make_shared<CompletionTimeline>();
    auto tail=[device newSharedEvent];auto gate=[device newSharedEvent];
    auto listener=[[MTLSharedEventListener alloc] initWithDispatchQueue:dispatch_queue_create("label-tail-test",DISPATCH_QUEUE_SERIAL)];
    auto data=[device newBufferWithLength:16 options:MTLResourceStorageModeShared];
    std::memset(data.contents,0,16);
    std::atomic<unsigned> published{0};auto pub=&published;
    std::binary_semaphore delivered{0};auto sem=&delivered;
    auto cb=[queue commandBuffer];auto enc=[cb blitCommandEncoder];
    [enc fillBuffer:data range:NSMakeRange(0,16) value:0x6d];[enc endEncoding];
    auto serial=p->Submit();
    p->AttachLatest(t,1,[&]{
        for(unsigned i=0;i<16;++i)Check(static_cast<uint8_t*>(data.contents)[i]==0x6d,"GPU data invisible at real tail");
        Check(pub->fetch_add(1)==0,"real tail duplicate");sem->release();
    },true);
    Check(p->ArmLabelTail(serial),"real tail admission");
    [cb encodeSignalEvent:tail value:1];[cb encodeWaitForEvent:gate value:1];
    [tail notifyListener:listener atValue:1 block:^(id<MTLSharedEvent>,uint64_t){p->LabelTailReached(serial);}];
    [cb addCompletedHandler:^(id<MTLCommandBuffer> done){p->Finish(serial,done.status==MTLCommandBufferStatusCompleted);}];
    [cb commit];
    Check(delivered.try_acquire_for(2s) && published==1,"real GPU tail never published");
    Check(!t->IsComplete(1) && cb.status!=MTLCommandBufferStatusCompleted,"real tail advanced actual completion");
    gate.signaledValue=1;
    Check(t->WaitFor(1,3s)==CompletionTimeline::Result::Complete && p->WaitIdle() && published==1,"real completion missing or duplicate publication");
    std::puts("PASS: label tail: real GPU event and data visibility, ordered prefix, host-only callback fallback, exact-once, actual tick retention, failure");
}
static void TestObservedTailPoll(id<MTLDevice> device,id<MTLCommandQueue> queue) {
    auto p=std::make_shared<QueueCompletionPrefix>();auto t=std::make_shared<CompletionTimeline>();
    auto before=[device newSharedEvent];auto tail=[device newSharedEvent];auto after=[device newSharedEvent];
    auto data=[device newBufferWithLength:64 options:MTLResourceStorageModeShared];
    std::memset(data.contents,0,64);
    std::atomic<unsigned> published{0};auto pub=&published;
    auto cb=[queue commandBuffer];[cb encodeWaitForEvent:before value:1];
    auto enc=[cb blitCommandEncoder];[enc fillBuffer:data range:NSMakeRange(0,64) value:0x37];[enc endEncoding];
    auto serial=p->Submit();
    p->AttachLatest(t,1,[&]{
        for(unsigned i=0;i<64;++i)Check(static_cast<uint8_t*>(data.contents)[i]==0x37,"direct event poll observed stale GPU data");
        Check(pub->fetch_add(1)==0,"direct event poll duplicate action");
    },true);
    Check(p->ArmLabelTail(serial),"poll arm");
    [cb encodeSignalEvent:tail value:serial];[cb encodeWaitForEvent:after value:1];
    [cb addCompletedHandler:^(id<MTLCommandBuffer> done){p->Finish(serial,done.status==MTLCommandBufferStatusCompleted);}];
    [cb commit];
    Check(tail.signaledValue<serial && published==0 && !t->IsComplete(1),"unreached GPU tail");
    before.signaledValue=1;
    const auto deadline=std::chrono::steady_clock::now()+3s;
    while(tail.signaledValue<serial && std::chrono::steady_clock::now()<deadline)std::this_thread::yield();
    Check(tail.signaledValue>=serial,"actual GPU signal timeout");
    p->LabelTailReached(serial);
    Check(published==1 && !t->IsComplete(1),"poll must publish only actual GPU data, not completion");
    p->LabelTailReached(serial); // a duplicate listener event must remain harmless
    Check(published==1,"duplicate listener notification");
    after.signaledValue=1;
    Check(t->WaitFor(1,3s)==CompletionTimeline::Result::Complete && p->WaitIdle() && published==1,"real host completion");
    std::puts("PASS: direct shared-event observation, 64 actual GPU bytes, duplicate notification, no premature host tick");
}
// Same actual GPU event semantics as the native 1ms wait. A timeout
// must not publish or retire anything. A real signal may publish only
// eligible label actions, while the host retirement remains pending.
static void TestNativeTailWait(id<MTLDevice> dev,id<MTLCommandQueue> queue){
    using Clock=std::chrono::steady_clock;
    auto prefix=std::make_shared<QueueCompletionPrefix>();
    auto timeline=std::make_shared<CompletionTimeline>();
    auto tail=[dev newSharedEvent],gate=[dev newSharedEvent],after=[dev newSharedEvent];
    auto data=[dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
    std::atomic<unsigned> published{0};auto counter=&published;
    auto cb=[queue commandBuffer];[cb encodeWaitForEvent:gate value:1];
    auto e=[cb blitCommandEncoder];[e fillBuffer:data range:NSMakeRange(0,64) value:0x51];[e endEncoding];
    const auto serial=prefix->Submit();
    prefix->AttachLatest(timeline,1,[&]{
        for(unsigned i=0;i<64;++i)Check(static_cast<const uint8_t*>(data.contents)[i]==0x51,"native wait saw stale data");
        Check(counter->fetch_add(1)==0,"native wait duplicated publication");
    },true);
    Check(prefix->ArmLabelTail(serial),"native wait arm");
    [cb encodeSignalEvent:tail value:serial];[cb encodeWaitForEvent:after value:1];
    [cb addCompletedHandler:^(id<MTLCommandBuffer> done){prefix->Finish(serial,done.status==MTLCommandBufferStatusCompleted);}];
    [cb commit];
    Check(![tail waitUntilSignaledValue:serial timeoutMS:1],"false native wait signal");
    Check(published==0&&!timeline->IsComplete(1),"timeout prematurely published");
    gate.signaledValue=1;
    const auto deadline=Clock::now()+3s;
    while(tail.signaledValue<serial && Clock::now()<deadline)[tail waitUntilSignaledValue:serial timeoutMS:1];
    Check(tail.signaledValue>=serial,"real native wait missed signal");
    prefix->LabelTailReached(serial);
    prefix->LabelTailReached(serial);
    Check(published==1&&!timeline->IsComplete(1),"native wait retired host work or duplicated label");
    after.signaledValue=1;
    Check(timeline->WaitFor(1,3s)==CompletionTimeline::Result::Complete&&prefix->WaitIdle(),"native wait real completion");
    std::puts("PASS: native shared-event 1ms timeout, exact GPU bytes, exact-once label, real completion boundary");
}
int main(){@autoreleasepool{
    id<MTLDevice> dev=MTLCreateSystemDefaultDevice();Check(dev!=nil,"missing Metal device");
    id<MTLCommandQueue> queue=[dev newCommandQueue];
    TestWaitRetry(dev, queue);
    TestPrefixLabelPublication(dev,queue);
    TestLabelTail(dev,queue);
    TestObservedTailPoll(dev,queue);
    TestNativeTailWait(dev,queue);
    TestChainedTailPublication();
    TestChainedTailGpu(dev,queue);
    id<MTLSharedEvent> gate=[dev newSharedEvent];
    id<MTLBuffer> data=[dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
    auto timeline=std::make_shared<CompletionTimeline>();
    id<MTLCommandBuffer> first=[queue commandBuffer];
    [first encodeWaitForEvent:gate value:1];
    id<MTLBlitCommandEncoder> blit=[first blitCommandEncoder];
    [blit fillBuffer:data range:NSMakeRange(0,16) value:0x5a];[blit endEncoding];
    [first addCompletedHandler:^(id<MTLCommandBuffer> cb){if(cb.status==MTLCommandBufferStatusCompleted)timeline->Complete(1);else timeline->Fail(1);}];
    [first commit];
    id<MTLCommandBuffer> marker=[queue commandBuffer];
    [marker addCompletedHandler:^(id<MTLCommandBuffer> cb){if(cb.status==MTLCommandBufferStatusCompleted)timeline->Complete(2);else timeline->Fail(2);}];
    [marker commit];
    Check(timeline->WaitFor(1,20ms)==CompletionTimeline::Result::Pending && !timeline->IsComplete(1),"first tick released before GPU gate");
    Check(timeline->WaitFor(2,20ms)==CompletionTimeline::Result::Pending,"empty marker overtook prior GPU work");
    gate.signaledValue=1;
    Check(timeline->WaitFor(2,3000ms)==CompletionTimeline::Result::Complete,"completion callback did not release timeline");
    Check(timeline->IsComplete(1) && static_cast<uint8_t*>(data.contents)[0]==0x5a && static_cast<uint8_t*>(data.contents)[15]==0x5a,"GPU data not visible at completion");
    timeline->Complete(1);Check(timeline->Completed()==2,"late callback regressed completed tick");
    timeline->Fail(3);Check(timeline->WaitFor(3,1ms)==CompletionTimeline::Result::Failed,"failed GPU tick signaled success");
    // Prefix mode must wait for actual queued work, not an artificial marker.
    auto prefix=std::make_shared<QueueCompletionPrefix>();
    auto a=std::make_shared<CompletionTimeline>(),b=std::make_shared<CompletionTimeline>();
    prefix->AttachLatest(a,1);Check(a->IsComplete(1),"empty queue did not release logical tick");
    id<MTLSharedEvent> gate2=[dev newSharedEvent];
    id<MTLCommandBuffer> work=[queue commandBuffer];
    [work encodeWaitForEvent:gate2 value:1];
    auto enc=[work blitCommandEncoder];
    [enc fillBuffer:data range:NSMakeRange(0,16) value:0x37];[enc endEncoding];
    const auto serial=prefix->Submit();
    [work addCompletedHandler:^(id<MTLCommandBuffer> cb){prefix->Finish(serial,cb.status==MTLCommandBufferStatusCompleted);}];
    [work commit];
    for(unsigned tick=2;tick<=10001;++tick)prefix->AttachLatest(a,tick);
    prefix->AttachLatest(b,1);
    Check(prefix->Submitted()==1&&a->WaitFor(10001,20ms)==CompletionTimeline::Result::Pending&&b->WaitFor(1,20ms)==CompletionTimeline::Result::Pending,
          "coalesced ticks escaped pending GPU work");
    gate2.signaledValue=1;
    Check(a->WaitFor(10001,3000ms)==CompletionTimeline::Result::Complete&&b->WaitFor(1,3000ms)==CompletionTimeline::Result::Complete&&
          static_cast<uint8_t*>(data.contents)[15]==0x37,"coalesced GPU result missing");
    Check(prefix->WaitIdle()&&prefix->Completed()==1,"prefix did not drain");
    const auto s2=prefix->Submit(),s3=prefix->Submit();
    prefix->AttachLatest(a,10002);prefix->Finish(s3,true);
    Check(a->WaitFor(10002,1ms)==CompletionTimeline::Result::Pending,"later callback skipped earlier completion");
    prefix->Finish(s2,true);Check(a->IsComplete(10002),"contiguous completion did not drain");
    const auto s4=prefix->Submit();prefix->AttachLatest(a,10003);prefix->AttachLatest(a,10004);
    prefix->Finish(s4,false);
    Check(a->WaitFor(10003,1ms)==CompletionTimeline::Result::Failed&&a->WaitFor(10004,1ms)==CompletionTimeline::Result::Failed&&!prefix->WaitIdle(),
          "failed prefix released a logical tick");
    std::puts("PASS: 10,001 logical ticks on one actual GPU command buffer; two timelines, delayed gate, visibility, out-of-order callbacks, failure");
    std::puts("Metal timeline: pending gate, ordered empty marker, GPU writes visible, monotonic tick and failed tick passed");
}}
