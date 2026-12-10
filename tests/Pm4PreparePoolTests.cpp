#include "graphics/guest_gpu/command_processor/pm4PreparePool.h"
#include "graphics/guest_gpu/command_processor/pm4ContinuationWindow.h"
#include "graphics/guest_gpu/command_processor/pm4RootSnapshot.h"
#include "graphics/guest_gpu/command_processor/pm4ComputeRoundGroup.h"
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>
using namespace Libs::Graphics;
static void Check(bool ok,const char* message) {if(!ok){std::fprintf(stderr,"FAIL: %s\n",message);std::exit(1);}}
using Pool=Pm4PreparePool<uint32_t(*)(uint32_t)>;
static uint32_t A(uint32_t x){return x+1;}
static uint32_t B(uint32_t x){return x^0xffu;}
static void Await(const std::shared_ptr<Pool::Job>& job) {
    Check(bool(job),"job admitted");
    const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(10);
    while(!job->Ready() && std::chrono::steady_clock::now()<deadline)std::this_thread::yield();
    Check(job->Ready(),"job completion deadline");
}
static Pool::Storage Source(std::vector<uint32_t> words) {
    return std::make_shared<const std::vector<uint32_t>>(std::move(words));
}
int main() {
    const std::vector<uint32_t> group={0xc0017600,0x240,7,0x80000000,0xc0031500,1,2,3,0};
    Check(IsComputeRoundGroupRoot(group),"owned direct compute group grammar");
    auto checked=group;checked[4]=0xc0033c00;
    auto rejected=CheckComputeRoundGroupRoot(checked);
    Check(rejected.reason==ComputeRootReject::Opcode && rejected.header==0xc0033c00 && rejected.offset==4,"exact first rejected opcode");
    checked=group;checked[1]=0x250;
    rejected=CheckComputeRoundGroupRoot(checked);
    Check(rejected.reason==ComputeRootReject::Register && rejected.operand==0x250 && rejected.offset==0,"exact rejected register");
    Check(CheckComputeRoundGroupRoot({}).reason==ComputeRootReject::Empty,"missing immutable snapshot");
    for(uint32_t h:{0xc0031501u,0xc0031502u,0xc0031600u,0xc0033c00u,0xc0034900u,0xc0033f00u}){
        auto bad=group;bad[4]=h;Check(!IsComputeRoundGroupRoot(bad),"predicated/indirect/wait/release rejected");
    }
    auto bad=group;bad[1]=0x250;Check(!IsComputeRoundGroupRoot(bad),"out-of-range register rejected");
    bad=group;bad.pop_back();Check(!IsComputeRoundGroupRoot(bad),"truncated root rejected");
    Check(!IsComputeRoundGroupRoot(std::span(group).first(4)),"no dispatch rejected");
    const std::vector<uint32_t> expanded={
        0xc0017600,0x215,0,0xc0027602,0x20c,0x123,0,
        0xc0037600,0x207,8,8,1,0xc0001000,0,
        0xc0031502,1,2,3,0};
    Check(!IsComputeRoundGroupRoot(expanded) && IsComputeRoundGroupRoot(expanded,2),"audited extended state grammar");
    auto ext=expanded;ext[4]=0x20d;
    Check(!IsComputeRoundGroupRoot(ext,2),"range crosses register hole");
    ext=expanded;ext[12]=0xc0001024;
    Check(!IsComputeRoundGroupRoot(ext,2),"custom reset excluded");
    ext=expanded;ext[13]=0x68750777;
    Check(!IsComputeRoundGroupRoot(ext,2),"flip marker excluded");
    ext=expanded;ext[14]=0xc0031503;
    Check(!IsComputeRoundGroupRoot(ext,2),"predication excluded");
    auto boundary=expanded;
    boundary.insert(boundary.end(),{0xc0053c00,0x13,0,0,1,0xffffffff,0,
        0xc0061060,0,0,0,0,0,0,0,0xc0023f00,0,0,0});
    auto shape=InspectComputeRoot(boundary);
    Check(shape.complete && shape.dispatch==1 && shape.wait==1 && shape.release==1 && shape.indirect==1,"whole nominal root census");
    Check(!IsComputeRoundGroupRoot(boundary,2),"real dependency packets excluded");
    boundary.pop_back();Check(!InspectComputeRoot(boundary).complete,"incomplete structural trace rejected");
    std::array<uint32_t(*)(uint32_t),256> table{};
    table[0x76]=A;table[0x10]=B;
    Pool pool(table,10,1,256,2u*1024u*1024u);
    Check(pool.WorkerCount()==10,"10 requested workers");
    // Snapshot stays immutable after guest writes, root move and destruction.
    std::vector<uint32_t> guest={0xc0017601,0x215,0x1234,0x80000000,0xc0001000,0xabcd,0xc000ff00,0};
    auto reader=[](uint64_t addr,void* dst,size_t bytes){std::memcpy(dst,reinterpret_cast<void*>(addr),bytes);return true;};
    Pm4RootSnapshot root;
    Check(root.Capture(guest,reader),"snapshot");
    auto original=root.Words().data();
    auto job=pool.Submit(root.ShareWords());
    root=Pm4RootSnapshot{};
    guest.assign(guest.size(),0xdeadbeef);
    Await(job);Check(job->Valid()&&job->Words().data()==original&&job->PacketCount()==4,"immutable lifetime");
    size_t hint=0;
    auto p=job->Lookup(0,hint);
    Check(p&&p->header==0xc0017601&&p->opcode==0x76&&p->length==3&&p->handler==A,"exact header and predicate");
    Check(job->Lookup(0,hint)==p,"suspended retry");
    Check(job->LookupChecked(0,hint,0xc0017601)==p,"live header match");
    Check(!job->LookupChecked(0,hint,0xc0017600),"live predicate changed");
    Check(!job->LookupChecked(0,hint,0xc0001000),"live opcode and length changed");
    Check(!job->LookupChecked(1,hint,0xc0017601),"changed packet boundary stays live");
    Check(!job->Lookup(1,hint),"non-boundary stays live");
    p=job->Lookup(3,hint);Check(p&&p->length==1&&p->header==0x80000000,"padding");
    p=job->Lookup(6,hint);Check(p&&p->opcode==0xff&&p->handler==nullptr,"unknown opcode not hidden");
    p=job->Lookup(4,hint);Check(p&&p->handler==B&&p->length==2,"branch back to prior packet");
    auto invalid=pool.Submit(Source({0xc0007600,1,0x12345678}));
    Await(invalid);Check(!invalid->Valid()&&!invalid->Lookup(0,hint),"invalid tail must fall back");
    auto truncated=pool.Submit(Source({0xc0047600,1}));
    Await(truncated);Check(!truncated->Valid(),"truncated packet rejected");
    // Retained ready jobs still consume the budget; no unlimited queued
    // metadata buildup when the GPU is slower than the preparers.
    {
        Pool bounded(table,2,3,1,8);
        Check(!bounded.Submit(Source({0xc0007600,1})),"small root fallback");
        auto retained=bounded.Submit(Source({0xc0017600,1,2}));
        Await(retained);
        Check(!bounded.Submit(Source({0xc0017600,3,4})),"retained plan bounded");
        retained.reset();
        // Worker may still be dropping its temporary reference.
        std::shared_ptr<Pool::Job> next;
        for(unsigned i=0;i<1000&&!next;++i) {next=bounded.Submit(Source({0xc0017600,3,4}));if(!next)std::this_thread::yield();}
        Await(next);Check(next->Valid(),"released lease reusable");
        auto s=bounded.TakeStats();
        Check(s.small==1&&s.over_budget>=1,"fallback accounting");
    }
    // Independent large roots run across the actual worker pool. Verify
    // every decoded packet against sequential interpretation.
    constexpr unsigned count=100,packets=2048;
    std::vector<std::shared_ptr<Pool::Job>> jobs;
    for(unsigned n=0;n<count;++n) {
        std::vector<uint32_t> words;words.reserve(packets*3);
        for(unsigned i=0;i<packets;++i){words.push_back(0xc0017600u|((i&1)?1:0));words.push_back(n);words.push_back(i);}
        jobs.push_back(pool.Submit(Source(std::move(words))));
        Check(bool(jobs.back()),"large root admission");
    }
    for(unsigned n=0;n<count;++n){
        Await(jobs[n]);Check(jobs[n]->Valid()&&jobs[n]->PacketCount()==packets,"large plan");
        size_t cursor=0;
        for(unsigned i=0;i<packets;++i) {
            auto q=jobs[n]->Lookup(i*3,cursor);
            Check(q&&q->length==3&&q->handler==A&&q->header==(0xc0017600u|(i&1))&&jobs[n]->Words()[i*3+1]==n&&jobs[n]->Words()[i*3+2]==i,"parallel plan equivalence");
        }
    }
    auto stats=pool.TakeStats();
    Check(stats.active_workers>=2&&stats.finished>=count&&stats.invalid==2,"parallel work and validation accounting");
    std::printf("PASS: %zu workers used, %u roots / %u packets equivalent; immutable lifetime, retry, branch, invalid and bounded fallback\n",
                stats.active_workers,count,count*packets);
    // Contended small admissions should not enter the worker queue or
    // lose statistics even while another thread drains reporting windows.
    {
        Pool fast(table,3,128);const auto small=Source({0xc0007600,1});
        constexpr unsigned producers=8,iterations=50000;
        std::atomic<unsigned> finished{0};std::vector<std::thread> threads;
        for(unsigned i=0;i<producers;++i)threads.emplace_back([&]{for(unsigned j=0;j<iterations;++j)Check(!fast.Submit(small),"small admitted");finished.fetch_add(1);});
        uint64_t offered=0,rejected=0;
        while(finished.load()!=producers){auto s=fast.TakeStats();offered+=s.offered;rejected+=s.small;Check(!s.admitted,"small queue work");std::this_thread::yield();}
        for(auto& t:threads)t.join();auto tail=fast.TakeStats();offered+=tail.offered;rejected+=tail.small;
        Check(offered==producers*iterations&&rejected==offered,"small concurrent admission stats lost");
        std::puts("PASS: 400000 concurrent small PM4 admissions accounted, zero queued jobs");
    }
    // Workers produce ordered typed tasks for multiple draws/dispatches
    // across independent roots. Payload mutations with identical headers
    // must fall back; malformed/unsupported commands never become tasks.
    {
        using W=Pm4PreparedWork;using K=W::Kind;
        auto handlers=table;handlers.fill(A);
        Pool typed(handlers,10,1,128,2u*1024u*1024u,true);
        const std::vector<std::vector<uint32_t>> packets={
            {0xc0012d01,17,0x22},
            {0xc0042700,100,0x12345678,0x92,51,0x20},
            {0xc0073a00,81,0x12345000,0x92,8,0,0,5,0xa0},
            {0xc0033500,100,12,50,0},
            {0xc0032500,64,0,0,2},
            {0xc0083800,128,0,0,1u<<30,7,0x100,0x92,20,2},
            {0xc0082c00,256,0,0,0,2,0x100,0x92,16,2},
            {0xc0031502,30,17,32,0x10},
            {0xc0021600,0x43210000,0x92,1},
            {0xc0011600,36,1},
            {0xc0012d00,9,0xffffffff},
            {0xc0042700,1,0,0,2,0},
            {0xc0073a00,81,0,0,2,0,0,3,0},
            {0xc0023f00,0,0,0}
        };
        const std::vector<W> expected={
            {.a=17,.kind=K::DrawAuto},
            {.address=0x9212345678ull,.a=51,.kind=K::DrawIndexed},
            {.address=0x9212345000ull,.a=81,.b=5,.kind=K::DrawIndexed},
            {.a=12,.b=50,.kind=K::DrawIndexOffset},
            {.a=64,.b=2,.kind=K::DrawIndirect,.indexed=true},
            {.address=0x9200000100ull,.a=128,.b=7,.c=20,.d=2,.kind=K::DrawIndirectMulti,.indexed=true},
            {.a=256,.b=2,.c=16,.d=2,.kind=K::DrawIndirectMulti},
            {.a=30,.b=17,.c=32,.d=0x10,.kind=K::DispatchDirect},
            {.address=0x9243210000ull,.a=1,.kind=K::DispatchIndirectAbsolute},
            {.a=36,.b=1,.kind=K::DispatchIndirectRelative},
            {},{},{},{}
        };
        std::vector<uint32_t> stream;std::vector<size_t> offsets;
        for(size_t i=0;i<packets.size();++i) {
            offsets.push_back(stream.size());stream.insert(stream.end(),packets[i].begin(),packets[i].end());
            Check(W::Decode(packets[i])==expected[i],"direct typed decode");
            auto truncated=packets[i];truncated.pop_back();Check(W::Decode(truncated).kind==K::None,"truncated task");
        }
        std::vector<std::shared_ptr<Pool::Job>> batches;
        for(unsigned i=0;i<100;++i)batches.push_back(typed.Submit(Source(stream)));
        for(auto& batch:batches) {
            Await(batch);Check(batch->Valid()&&batch->WorkCount()==10,"multi-work batch");
            size_t hint=0;
            for(size_t i=0;i<packets.size();++i) {
                auto p=batch->Lookup(offsets[i],hint);Check(p!=nullptr,"task cursor");
                auto w=batch->WorkFor(*p,packets[i],false);
                if(i>=10){Check(!w,"invalid or opaque packet fallback");continue;}
                Check(w&&*w==expected[i],"prepared task identity");
                Check(batch->WorkFor(*p,packets[i],true)==w,"owned task");
                for(size_t j=0;j<packets[i].size();++j) {
                    auto changed=packets[i];changed[j]^=1;
                    Check(!batch->WorkFor(*p,changed,false),"changed live task payload rejected");
                }
                auto short_live=packets[i];short_live.pop_back();
                Check(!batch->WorkFor(*p,short_live,false),"short live task rejected");
            }
        }
        // Extract only bounded, aligned, plain direct IB targets. An
        // opaque branch never becomes a speculative child fetch request.
        auto indirect=typed.Submit(Source({
            0xc0023f00,0x1000,0x92,0x0f200080,
            0xc0023f01,0x2000,0x92,0x0f300100,
            0xc0023f00,0x2001,0x92,0x0f200080,
            0xc0023f00,0,0,0x0f200080,
            0xc00c3f00,0,0,0,0,0,0,0,0,0,0,0,0,0
        }));
        Await(indirect);auto targets=indirect->IndirectTargets();
        Check(targets.size()==2&&targets[0].address==0x9200001000ull&&targets[0].dwords==128&&targets[0].offset==0&&
            targets[1].address==0x9200002000ull&&targets[1].dwords==256&&targets[1].offset==4,"exact direct IB lookahead only");
        auto s=typed.TakeStats();Check(s.work_items==1000&&s.active_workers>=2,"actual typed worker task count");
        std::printf("PASS: 100 independent roots, 1000 typed draw/dispatch tasks, %zu workers; all changed payload words, predicates, truncated and opaque packets rejected\n",s.active_workers);
    }
    Check(IsContinuationWait(0xc0053c00,7),"exact WAIT32 boundary");
    Check(IsContinuationWait(0xc0079300,9),"exact WAIT64 boundary");
    Check(IsContinuationWait(0xc0079301,9),"already executed predicated WAIT");
    Check(!IsContinuationWait(0xc0079302,9),"custom flags not early eligible");
    Check(!IsContinuationWait(0xc0079300,7),"mismatched length rejected");
    Check(!IsContinuationWait(0xc0071000,9),"custom NOP cannot nominate early suffix");
    Check(!IsContinuationWait(0x40079300,9),"malformed header");
    // A bounded continuation is a plan over complete captured packets
    // only; an incomplete final packet never becomes an admitted task.
    {
        std::vector<uint32_t> live={0xc0012d01,42,0x22,0x80000000,0xc0042700,100,0x12345678,0x92,51,0x20,0xc0031500,1};
        Check(CompletePm4Window(live)==10,"partial tail trimmed");
        auto invalid=live;invalid[4]=0x12345678;
        Check(CompletePm4Window(invalid)==4,"invalid boundary trimmed");
        Check(CompletePm4Window(std::span(live).first(2))==0,"initial truncated packet");
        Check(CompletePm4Window(std::span(live).first(10))==10,"exact full window");
        auto h=table;h.fill(A);Pool typed(h,2,1,8,1024,true);
        auto words=live;words.resize(CompletePm4Window(words));
        auto job=typed.Submit(Source(words));Await(job);
        Check(job->Valid()&&job->WorkCount()==2,"continuation prepared exact two draws");
        size_t hint=0;auto p=job->LookupChecked(0,hint,live[0]);
        Check(p&&job->WorkFor(*p,live,false)->a==42,"live continuation draw");
        live[1]=43;Check(!job->WorkFor(*p,live,false),"same header changed payload");
        Check(!job->Lookup(10,hint),"no task in incomplete tail");
        std::puts("PASS: bounded PM4 continuation complete-prefix, invalid/truncated fallback, live payload change");
    }
    // A ready plan can outlive the pool.
    std::shared_ptr<Pool::Job> survivor;
    {Pool short_lived(table,2,1);survivor=short_lived.Submit(Source({0xc0007600,1}));}
    Check(survivor->Valid()&&survivor->Words()[1]==1,"shutdown lifetime");
}
