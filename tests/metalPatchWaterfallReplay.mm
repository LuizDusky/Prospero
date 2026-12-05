// Diagnostic replay of a captured branched 1->4 patch stage with modeled
// descriptors, contents, and SRT words. Not a replay of game memory.
// Verify lane-independent output, guard storage, and actual HS factors.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "graphics/host_gpu/metal/metalQuadTessellation.h"
#include "graphics/shader/recompiler/backend/msl/MslStageMetadata.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
using namespace Libs::Graphics::Metal;
static void Check(bool ok,const char* msg){if(!ok){std::fprintf(stderr,"%s\n",msg);std::exit(1);}}
static uint32_t F(float x){return std::bit_cast<uint32_t>(x);}
static id<MTLFunction> Load(id<MTLDevice> dev,const char* path) {
    NSError* err=nil;auto src=[NSString stringWithContentsOfFile:[NSString stringWithUTF8String:path] encoding:NSUTF8StringEncoding error:&err];
    Check(src!=nil,"MSL input unavailable");
    auto lib=[dev newLibraryWithSource:src options:nil error:&err];
    if(!lib)std::fprintf(stderr,"%s\n",err.localizedDescription.UTF8String);
    Check(lib!=nil,"shader compilation failed");return [lib newFunctionWithName:@"main0"];
}
static id<MTLComputePipelineState> Compute(id<MTLDevice> dev,id<MTLFunction> fn) {
    NSError* err=nil;auto pipe=[dev newComputePipelineStateWithFunction:fn error:&err];
    if(!pipe)std::fprintf(stderr,"%s\n",err.localizedDescription.UTF8String);Check(pipe!=nil,"pipeline failed");return pipe;
}
static id<MTLBuffer> Buffer(id<MTLDevice> dev,size_t bytes,const void* contents=nullptr) {
    auto b=[dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];Check(b!=nil,"buffer allocation failed");
    if(contents)std::memcpy(b.contents,contents,bytes);else std::memset(b.contents,0,bytes);return b;
}
int main(int argc,char** argv){@autoreleasepool{
    Check(argc==3,"usage: metalPatchWaterfallReplay LS.metal HS.metal");
    auto dev=MTLCreateSystemDefaultDevice();Check(dev!=nil,"no Metal device");
    auto lfn=Load(dev,argv[1]),hfn=Load(dev,argv[2]);auto ls=Compute(dev,lfn),hs=Compute(dev,hfn);
    constexpr uint32_t n=37,guard=0xdeadbeefu;
    std::array<uint32_t,n*10> verts{};
    for(unsigned i=0;i<n;++i) {
        auto* v=verts.data()+10*i;
        v[0]=F(0.1f+0.01f*i);v[1]=F(0.2f+0.01f*i);v[2]=F(0.3f+0.005f*i);
        v[3]=((5000u+50u*i)<<16)|32768u;
        v[4]=F(0.5f);v[5]=F(0.5f);v[6]=F(0.5f);v[7]=F(1.f);v[8]=F(1.f);v[9]=F(1.f);
    }
    // Exercise the exact empty descriptor that blocked the real draw.
    const std::array<uint32_t,4> null_desc{};
    const std::array<uint32_t,4> empty_desc{0x1234u,48u<<16u,0,0x5204u};
    const std::array<uint32_t,4> small_desc{0x1234u,48u<<16u,1,0x5204u};
    const std::array<uint32_t,4> bad_desc{0,48u<<16u,1,0x5204u};
    Check(PlanQuadBuffer(null_desc,false,false).kind==QuadBufferKind::Empty,"null V# rejected");
    Check(PlanQuadBuffer(empty_desc,false,false).kind==QuadBufferKind::Empty,"empty V# rejected");
    Check(PlanQuadBuffer(small_desc,false,false).bytes==48,"logical V# bounds lost");
    Check(PlanQuadBuffer(bad_desc,false,false).kind==QuadBufferKind::Invalid,"nonempty null address accepted");
    Check(PlanQuadBuffer(null_desc,true,false).kind==QuadBufferKind::Invalid,"write to null patch buffer accepted");
    auto geometry=Buffer(dev,sizeof(verts),verts.data());
    std::array<uint32_t,256> flat{};
    auto flat_ls=Buffer(dev,sizeof(flat),flat.data());
    std::array<uint32_t,32> flat_hs{};flat_hs[4]=flat_hs[5]=F(1);flat_hs[6]=F(1);
    auto hs_srt=Buffer(dev,sizeof(flat_hs),flat_hs.data());
    const float corners[]={0,0,1,0,0,1,1,1};
    auto corner=Buffer(dev,sizeof(corners),corners);
    std::array<id<MTLTexture>,6> images;
    for(unsigned i=0;i<6;++i) {
        auto desc=[MTLTextureDescriptor new];desc.textureType=i<4?MTLTextureType2D:MTLTextureType3D;
        desc.pixelFormat=MTLPixelFormatRGBA32Float;desc.width=desc.height=2;desc.depth=i<4?1:2;
        desc.storageMode=MTLStorageModeShared;desc.usage=MTLTextureUsageShaderRead;
        images[i]=[dev newTextureWithDescriptor:desc];Check(images[i]!=nil,"texture allocation failed");
        std::array<float,32> values;values.fill(0.25f+0.1f*i);
        [images[i] replaceRegion:MTLRegionMake3D(0,0,0,2,2,desc.depth) mipmapLevel:0 slice:0
                      withBytes:values.data() bytesPerRow:32 bytesPerImage:64];
    }
    auto sampdesc=[MTLSamplerDescriptor new];sampdesc.supportArgumentBuffers=YES;
    auto sampler=[dev newSamplerStateWithDescriptor:sampdesc];Check(sampler!=nil,"sampler creation failed");
    auto la=[lfn newArgumentEncoderWithBufferIndex:0];auto lab=Buffer(dev,la.encodedLength);[la setArgumentBuffer:lab offset:0];
    [la setBuffer:geometry offset:0 atIndex:0];[la setBuffer:geometry offset:0 atIndex:1];
    for(unsigned i=0;i<6;++i)[la setTexture:images[i] atIndex:64+i];
    for(unsigned i=0;i<3;++i)[la setSamplerState:sampler atIndex:128+i];
    [la setBuffer:flat_ls offset:0 atIndex:160];
    auto ha=[hfn newArgumentEncoderWithBufferIndex:0];auto hab=Buffer(dev,ha.encodedLength);[ha setArgumentBuffer:hab offset:0];
    [ha setBuffer:corner offset:0 atIndex:0];[ha setBuffer:hs_srt offset:0 atIndex:160];
    std::array<uint32_t,Libs::Graphics::ShaderRecompiler::Msl::TessStageMetadataWords> ls_sizes{},hs_sizes{};ls_sizes[0]=ls_sizes[1]=sizeof(verts);hs_sizes[0]=sizeof(corners);
    uint32_t pc[32]{};
    auto queue=[dev newCommandQueue];
    std::vector<QuadInvocation> input;
    for(uint32_t i=0;i<n;++i)input.push_back({i,0});
    auto inv=Buffer(dev,input.size()*sizeof(QuadInvocation),input.data());
    auto local=Buffer(dev,(n*10+4)*4),control=Buffer(dev,(n*48+4)*4),aux=Buffer(dev,(n*24+4)*4),factors=Buffer(dev,(n*6+4)*4),fault=Buffer(dev,n*4);
    auto fill=[&](id<MTLBuffer> buf){std::fill_n(static_cast<uint32_t*>(buf.contents),buf.length/4,guard);};
    for(unsigned branch=0;branch<2;++branch) {
        // Variant's LS has a simpler input path and a complex path containing
        // three register-index waterfalls. Disable optional later lighting
        // branches in this controlled fixture. No claim of reference pixels.
        flat.fill(F(1));flat[0x44]=branch?0u:1u;flat[0x7f]=0u;flat[0xa3]=1u;
        for(unsigned i=0;i<16;++i)flat[0x47+i]=F(i%5==0?1.f:0.f);
        std::memcpy(flat_ls.contents,flat.data(),sizeof(flat));
        auto dispatch=[&](unsigned group_size,bool reversed,bool batched=false) {
            for(unsigned i=0;i<n;++i) input[i]={reversed?n-1-i:i,0};
            std::memcpy(inv.contents,input.data(),input.size()*sizeof(QuadInvocation));
            fill(local);fill(control);fill(aux);fill(factors);std::memset(fault.contents,0,fault.length);
            auto cb=[queue commandBuffer];auto enc=[cb computeCommandEncoder];
            [enc setComputePipelineState:ls];[enc setBuffer:lab offset:0 atIndex:0];[enc setBytes:pc length:sizeof(pc) atIndex:1];
            [enc setBytes:ls_sizes.data() length:sizeof(ls_sizes) atIndex:25];
            [enc useResource:geometry usage:MTLResourceUsageRead];[enc useResource:flat_ls usage:MTLResourceUsageRead];
            for(auto image:images)[enc useResource:image usage:MTLResourceUsageRead|MTLResourceUsageSample];
            [enc setBuffer:inv offset:0 atIndex:2];[enc setBuffer:local offset:0 atIndex:3];[enc setBytes:&n length:4 atIndex:7];[enc setBuffer:fault offset:0 atIndex:8];
            [enc dispatchThreads:MTLSizeMake(n,1,1) threadsPerThreadgroup:MTLSizeMake(group_size,1,1)];
            if(batched)QuadPhaseBarrier(enc);else {[enc endEncoding];enc=[cb computeCommandEncoder];}
            [enc setComputePipelineState:hs];[enc setBuffer:hab offset:0 atIndex:0];[enc setBytes:pc length:sizeof(pc) atIndex:1];
            [enc setBytes:hs_sizes.data() length:sizeof(hs_sizes) atIndex:25];[enc useResource:corner usage:MTLResourceUsageRead];[enc useResource:hs_srt usage:MTLResourceUsageRead];
            [enc setBuffer:local offset:0 atIndex:3];[enc setBuffer:control offset:0 atIndex:4];[enc setBuffer:aux offset:0 atIndex:5];[enc setBuffer:factors offset:0 atIndex:6];[enc setBytes:&n length:4 atIndex:7];[enc setBuffer:fault offset:0 atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(n,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];[enc endEncoding];[cb commit];[cb waitUntilCompleted];
            if(cb.status!=MTLCommandBufferStatusCompleted)std::fprintf(stderr,"%s\n",cb.error.localizedDescription.UTF8String);
            Check(cb.status==MTLCommandBufferStatusCompleted,"patch compute command failed");
            const auto* l=static_cast<const uint32_t*>(local.contents);const auto* h=static_cast<const uint32_t*>(control.contents);
            const auto* a=static_cast<const uint32_t*>(aux.contents);const auto* f=static_cast<const uint32_t*>(factors.contents);const auto* e=static_cast<const uint32_t*>(fault.contents);
            std::vector<uint32_t> result(n*58);
            for(unsigned p=0;p<n;++p) {
                Check(!e[p],"patch bounds/loop-cap fault");
                const unsigned id=input[p].vertex;
                for(unsigned j=0;j<10;++j) {Check(l[10*p+j]!=guard,"local output missing");result[58*id+j]=l[10*p+j];}
                for(unsigned cp=0;cp<4;++cp)for(unsigned j=0;j<12;++j) {
                    const auto bits=h[48*p+12*cp+j];
                    Check((bits==guard)==(j==11),"control write/padding mismatch");
                    result[58*id+10+12*cp+j]=bits;
                }
                for(unsigned j=0;j<24;++j)Check(a[24*p+j]==(j%4==0?F(1):guard),"patch auxiliary record mismatch");
                for(unsigned j=0;j<6;++j)Check(f[6*p+j]==F(1),"actual HS factor mismatch");
            }
            for(unsigned j=0;j<4;++j)Check(l[10*n+j]==guard && h[48*n+j]==guard && a[24*n+j]==guard && f[6*n+j]==guard,"patch guard overwritten");
            return result;
        };
        auto one=dispatch(1,false),many=dispatch(32,true);
        Check(one==many,"patch outputs depend on neighboring host invocations");
        Check(one==dispatch(1,false,true) && many==dispatch(32,true,true),"batched LS/HS changed captured outputs");
        std::puts("PASS: captured separate vs batched LS/HS bit-identical");
        bool different=false;for(unsigned i=1;i<n;++i)if(!std::equal(one.begin(),one.begin()+10,one.begin()+58*i))different=true;
        Check(different,"fixture did not exercise varying input");
        unsigned nonfinite=0;
        for(unsigned i=0;i<n;++i) for(unsigned j=0;j<10;++j) nonfinite+=!std::isfinite(std::bit_cast<float>(one[58*i+j]));
        std::printf("Variant 2 LS branch %u: %u patches, %zu identical LS/HS words across reversed batch vs one-thread groups; all factors and guards valid; modeled local nonfinite=%u\n",branch,n,one.size(),nonfinite);
    }
}}
