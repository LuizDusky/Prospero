#include "graphics/guest_gpu/command_processor/pm4PreparePool.h"
#include "graphics/guest_gpu/command_processor/pm4RootSnapshot.h"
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
    // A ready plan can outlive the pool.
    std::shared_ptr<Pool::Job> survivor;
    {Pool short_lived(table,2,1);survivor=short_lived.Submit(Source({0xc0007600,1}));}
    Check(survivor->Valid()&&survivor->Words()[1]==1,"shutdown lifetime");
}
