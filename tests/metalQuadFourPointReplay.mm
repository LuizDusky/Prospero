// Third captured quad triplet, replayed with bounded modeled resource data.
// The captured program and generated source/fixtures remain outside the repo.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "graphics/host_gpu/metal/metalQuadTessellation.h"
#include "graphics/shader/recompiler/backend/msl/MslStageMetadata.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
using namespace Libs::Graphics::Metal;

static void Check(bool ok,const char* why){if(!ok){std::fprintf(stderr,"%s\n",why);std::exit(1);}}
static uint32_t F(float value){return std::bit_cast<uint32_t>(value);}
static id<MTLBuffer> Buffer(id<MTLDevice> dev,size_t bytes,const void* contents=nullptr) {
    auto result=[dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    Check(result!=nil,"4CP buffer allocation failed");
    if(contents)std::memcpy(result.contents,contents,bytes);else std::memset(result.contents,0,bytes);
    return result;
}
static id<MTLLibrary> Library(id<MTLDevice> dev,NSString* source) {
    NSError* err=nil;auto lib=[dev newLibraryWithSource:source options:nil error:&err];
    if(!lib)std::fprintf(stderr,"%s\n",err.localizedDescription.UTF8String);
    Check(lib!=nil,"4CP library compile failed");return lib;
}
static id<MTLComputePipelineState> Compute(id<MTLDevice> dev,id<MTLFunction> fn) {
    NSError* err=nil;auto pipe=[dev newComputePipelineStateWithFunction:fn error:&err];
    if(!pipe)std::fprintf(stderr,"%s\n",err.localizedDescription.UTF8String);
    Check(pipe!=nil,"4CP compute pipeline failed");return pipe;
}
struct Binding {
    id<MTLBuffer> ab=nil,srt=nil;
    std::array<id<MTLBuffer>,3> buf{};
    std::array<uint32_t,Libs::Graphics::ShaderRecompiler::Msl::TessStageMetadataWords> sizes{};
    uint32_t count=0;
    void Init(id<MTLDevice> dev,id<MTLFunction> fn,const char* msl,const std::array<id<MTLBuffer>,3>& inputs,id<MTLBuffer> interleaved) {
        std::string path=std::string(msl)+".fixture";auto* f=std::fopen(path.c_str(),"rb");
        Check(f!=nullptr,"4CP fixture missing");
        uint32_t header[2];Check(std::fread(header,4,2,f)==2 && header[0]<=3 && header[1]<=1024,"4CP fixture header");
        count=header[0];auto enc=[fn newArgumentEncoderWithBufferIndex:0];Check(enc!=nil,"4CP argument encoder missing");
        ab=Buffer(dev,enc.encodedLength);[enc setArgumentBuffer:ab offset:0];
        for(unsigned i=0;i<count;++i) {
            std::array<uint32_t,4> d;Check(std::fread(d.data(),4,4,f)==4,"4CP descriptor fixture missing");
            const auto range=PlanQuadBuffer(d,false,false);
            Check(range.kind==QuadBufferKind::Backed,"4CP fixture descriptor invalid");
            unsigned index=range.address==0x800000?0:range.address==0x900000?1:range.address==0xa00000?2:3;
            Check(index<3 && inputs[index] && range.bytes==inputs[index].length,"4CP unexpected descriptor address/size");
            buf[i]=inputs[index];sizes[i]=range.bytes;[enc setBuffer:buf[i] offset:0 atIndex:i];
        }
        std::vector<uint32_t> flat(header[1]);
        Check(std::fread(flat.data(),4,flat.size(),f)==flat.size() && std::fgetc(f)==EOF,"4CP malformed SRT");std::fclose(f);
        if(!flat.empty()){srt=Buffer(dev,flat.size()*4,flat.data());[enc setBuffer:srt offset:0 atIndex:160];}
        auto* pull=std::fopen((std::string(msl)+".pull").c_str(),"rb");
        if(pull) {
            Check(count==0 && interleaved!=nil,"embedded pull fixture overlaps storage V#");
            constexpr uint32_t elem[]={16,8,12};
            for(unsigned j=0;j<3;++j) {
                std::array<uint32_t,4> d;
                Check(std::fread(d.data(),4,4,pull)==4,"embedded pull descriptor missing");
                const auto range=PlanQuadVertexBuffer(d,elem[j]);
                Check(range.kind==QuadBufferKind::Backed && range.address>=0x800000,"embedded vertex range invalid");
                const uint64_t offset=range.address-0x800000;
                Check(offset+range.bytes<=interleaved.length,"interleaved attribute reached past allocation");
                sizes[32+j]=range.bytes;
                [enc setBuffer:interleaved offset:offset atIndex:32+j];
                buf[count++]=interleaved;
            }
            Check(std::fgetc(pull)==EOF,"malformed pull fixture");std::fclose(pull);
            std::printf("Embedded vertex pull: 3 V# at slots 32..34, valid byte extents %u/%u/%u\n",sizes[32],sizes[33],sizes[34]);
        }
    }
    void Bind(id<MTLComputeCommandEncoder> enc) const {
        uint32_t pc[32]{};
        [enc setBuffer:ab offset:0 atIndex:0];[enc setBytes:pc length:sizeof(pc) atIndex:1];
        [enc setBytes:sizes.data() length:sizeof(sizes) atIndex:25];
        for(unsigned i=0;i<count;++i)[enc useResource:buf[i] usage:MTLResourceUsageRead];
        if(srt)[enc useResource:srt usage:MTLResourceUsageRead];
    }
    void Bind(id<MTLRenderCommandEncoder> enc) const {
        uint32_t pc[32]{};
        [enc setVertexBuffer:ab offset:0 atIndex:0];[enc setVertexBytes:pc length:sizeof(pc) atIndex:1];
        [enc setVertexBytes:sizes.data() length:sizeof(sizes) atIndex:25];
        for(unsigned i=0;i<count;++i)[enc useResource:buf[i] usage:MTLResourceUsageRead stages:MTLRenderStageVertex];
        if(srt)[enc useResource:srt usage:MTLResourceUsageRead stages:MTLRenderStageVertex];
    }
};
static constexpr const char* helper=R"MSL(
#include <metal_stdlib>
using namespace metal;
struct Out { float4 position [[position]]; float4 param0 [[user(locn0)]]; };
[[patch(quad,4)]] vertex Out layout_probe(device const uint* record [[buffer(4)]], float2 uv [[position_in_patch]],uint p [[patch_id]]) {
    Out out;
    const float left=p==0?-0.95f:0.05f;
    out.position=float4(left+uv.x*0.9f,-0.9f+uv.y*1.8f,0.5f,1);
    // Read a known point from each of the four HS records of the actual LS/HS.
    out.param0=float4(as_type<float>(record[p*48]),as_type<float>(record[p*48+12]),
                     as_type<float>(record[p*48+24]),as_type<float>(record[p*48+36]));
    return out;
}
struct In { float4 param0 [[user(locn0)]]; };
fragment float4 color_probe(In in [[stage_in]]) {
    if(!all(isfinite(in.param0)))return float4(0,0,1,1);
    return in.param0.x<0.3f?float4(1,0,0,1):float4(0,1,0,1);
}
)MSL";
int main(int argc,char** argv){@autoreleasepool{
    Check(argc==4,"usage: metalQuadFourPointReplay LS.metal HS.metal TES.metal");
    auto dev=MTLCreateSystemDefaultDevice();Check(dev!=nil,"no Metal device");
    std::array<id<MTLFunction>,3> fn;
    for(unsigned i=0;i<3;++i){
        NSError* err=nil;auto src=[NSString stringWithContentsOfFile:[NSString stringWithUTF8String:argv[i+1]] encoding:NSUTF8StringEncoding error:&err];
        Check(src!=nil,"4CP MSL missing");fn[i]=[Library(dev,src) newFunctionWithName:@"main0"];Check(fn[i]!=nil,"4CP main0 missing");
    }
    auto ls=Compute(dev,fn[0]),hs=Compute(dev,fn[1]);
    auto lib=Library(dev,[NSString stringWithUTF8String:helper]);
    auto probe=[lib newFunctionWithName:@"layout_probe"],pixel=[lib newFunctionWithName:@"color_probe"];
    const auto pipeline=[&](id<MTLFunction> vertex,uint32_t topology){
        auto d=[MTLRenderPipelineDescriptor new];d.vertexFunction=vertex;d.fragmentFunction=pixel;
        d.colorAttachments[0].pixelFormat=MTLPixelFormatRGBA8Unorm;
        Check(ConfigureQuadPipeline(d,vertex,topology),"4CP pipeline configuration rejected");
        Check(d.tessellationOutputWindingOrder==(topology==2?MTLWindingClockwise:MTLWindingCounterClockwise),"4CP wrong winding");
        NSError* err=nil;auto result=[dev newRenderPipelineStateWithDescriptor:d error:&err];
        if(!result)std::fprintf(stderr,"%s\n",err.localizedDescription.UTF8String);Check(result!=nil,"4CP render pipeline failed");return result;
    };
    auto real= pipeline(fn[2],2),cw=pipeline(probe,2),ccw=pipeline(probe,3);
    constexpr uint32_t vertices=8,patches=2,guard=0xdeadbeefu;
    uint32_t patch_count=0;
    Check(QuadPatchCount(vertices,4,patch_count)&&patch_count==patches,"4CP patch count failed");
    Check(!QuadPatchCount(7,4,patch_count)&&!QuadPatchCount(8,0,patch_count),"invalid patch count accepted");
    Check(QuadPatchCount(44,22,patch_count)&&patch_count==2 && !QuadPatchCount(43,22,patch_count),"22CP patch count failed");
    QuadScratchSizes scratch22;
    Check(GetQuadScratchSizes(2,24,192,96,scratch22,22) && scratch22.local==1056 && scratch22.control==1536 && scratch22.aux==192 && scratch22.raw_factors==48 && scratch22.faults==8,"22CP scratch layout failed");
    QuadScratchSizes scratch;
    Check(GetQuadScratchSizes(patches,36,48,96,scratch,4)&&scratch.local==288&&scratch.control==384&&scratch.aux==192&&scratch.raw_factors==48&&scratch.faults==8,"4CP scratch layout failed");
    std::array<uint32_t,vertices*4> pos{};
    std::array<uint32_t,vertices*2> uv{};
    std::array<uint32_t,vertices*3> edge{};
    for(unsigned i=0;i<vertices;++i){
        pos[4*i]=F(0.07f+float(i)*0.09f);pos[4*i+1]=F(0.11f+float(i)*0.0375f);pos[4*i+2]=F(0.25f);pos[4*i+3]=F(1.f);
        uv[2*i]=F(0.125f+float(i)*0.0625f);uv[2*i+1]=F(0.2f+float(i)*0.075f);
        edge[3*i]=F(0.09f+float(i%4)*0.18f+float(i/4)*0.05f);
        edge[3*i+1]=F(0.13f+float(i%4)*0.12f+float(i/4)*0.04f);
        edge[3*i+2]=F(0.1f+float(i%4)*0.04f);
    }
    std::array<id<MTLBuffer>,3> input{Buffer(dev,sizeof(pos),pos.data()),Buffer(dev,sizeof(uv),uv.data()),Buffer(dev,sizeof(edge),edge.data())};
    std::array<uint32_t,vertices*9> interleaved_data{};
    for(unsigned i=0;i<vertices;++i) {
        std::copy_n(edge.data()+3*i,3,interleaved_data.data()+9*i);
        std::copy_n(pos.data()+4*i,4,interleaved_data.data()+9*i+3);
        std::copy_n(uv.data()+2*i,2,interleaved_data.data()+9*i+7);
    }
    auto interleaved=Buffer(dev,sizeof(interleaved_data),interleaved_data.data());
    std::array<Binding,3> binding;
    for(unsigned i=0;i<3;++i)binding[i].Init(dev,fn[i],argv[i+1],input,interleaved);
    const std::array<uint32_t,4> last{0x800018u,36u<<16,8u,0x30000000u};
    Check(PlanQuadVertexBuffer(last,12).bytes==264,"interleaved attribute tail extent incorrect");
    const std::array<uint32_t,4> constant{0x800000u,0,1,0x20000000u};
    Check(PlanQuadVertexBuffer(constant,16).bytes==16,"zero-stride vertex constant lost");
    auto invalid=last;invalid[1]|=1u<<31;
    Check(PlanQuadVertexBuffer(invalid,12).kind==QuadBufferKind::Invalid,"swizzled vertex attribute accepted");
    invalid=last;invalid[2]=0;
    Check(PlanQuadVertexBuffer(invalid,12).kind==QuadBufferKind::Empty,"empty vertex descriptor rejected");

    std::vector<QuadInvocation> inv;
    std::string error;
    const uint16_t indices[]={0,2,1,3,4,6,5,7};
    Check(BuildQuadInvocations(vertices,0,0,2,{reinterpret_cast<const uint8_t*>(indices),sizeof(indices)},inv,error),"4CP index gather failed");
    auto iv=Buffer(dev,inv.size()*sizeof(QuadInvocation),inv.data());
    const auto guarded=[&](size_t bytes){auto b=Buffer(dev,bytes+16);std::fill_n(static_cast<uint32_t*>(b.contents),b.length/4,guard);return b;};
    auto local=guarded(scratch.local),control=guarded(scratch.control),aux=guarded(scratch.aux),raw=guarded(scratch.raw_factors),fault=Buffer(dev,scratch.faults);
    auto factors=Buffer(dev,patches*sizeof(MTLQuadTessellationFactorsHalf));
    auto queue=[dev newCommandQueue];auto cb=[queue commandBuffer];auto enc=[cb computeCommandEncoder];
    [enc setComputePipelineState:ls];binding[0].Bind(enc);
    [enc setBuffer:iv offset:0 atIndex:2];[enc setBuffer:local offset:0 atIndex:3];[enc setBytes:&patches length:4 atIndex:7];[enc setBuffer:fault offset:0 atIndex:8];
    [enc dispatchThreads:MTLSizeMake(vertices,1,1) threadsPerThreadgroup:MTLSizeMake(vertices,1,1)];[enc endEncoding];
    enc=[cb computeCommandEncoder];[enc setComputePipelineState:hs];binding[1].Bind(enc);
    [enc setBuffer:local offset:0 atIndex:3];[enc setBuffer:control offset:0 atIndex:4];[enc setBuffer:aux offset:0 atIndex:5];[enc setBuffer:raw offset:0 atIndex:6];[enc setBytes:&patches length:4 atIndex:7];[enc setBuffer:fault offset:0 atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(patches,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];[enc endEncoding];[cb commit];[cb waitUntilCompleted];
    if(cb.status!=MTLCommandBufferStatusCompleted)std::fprintf(stderr,"%s\n",cb.error.localizedDescription.UTF8String);
    Check(cb.status==MTLCommandBufferStatusCompleted,"4CP LS/HS command failed");
    auto* l=static_cast<const uint32_t*>(local.contents);auto* h=static_cast<const uint32_t*>(control.contents);
    auto* a=static_cast<const uint32_t*>(aux.contents);auto* r=static_cast<const uint32_t*>(raw.contents);
    auto* f=static_cast<const uint32_t*>(fault.contents);
    for(unsigned p=0;p<patches;++p) {
        Check(f[p]==0,"4CP bounds fault");
        for(unsigned cp=0;cp<4;++cp) {
            const unsigned i=p*4+cp,id=indices[i];const uint32_t expected[]={pos[id*4],pos[id*4+1],pos[id*4+2],pos[id*4+3],uv[id*2],uv[id*2+1],edge[id*3],edge[id*3+1],edge[id*3+2]};
            for(unsigned j=0;j<9;++j) {
                if(l[i*9+j]!=expected[j]||h[i*12+j]!=expected[j])std::fprintf(stderr,"p=%u cp=%u j=%u LS=%08x HS=%08x want=%08x\n",p,cp,j,l[i*9+j],h[i*12+j],expected[j]);
                Check(l[i*9+j]==expected[j] && h[i*12+j]==expected[j],"4CP LS/HS data mismatch");
            }
            for(unsigned j=9;j<12;++j)Check(h[i*12+j]==guard,"4CP HS padding overwritten");
        }
        const unsigned order[]={4,5,0,1,2,3};
        std::printf("4CP patch %u factors:",p);
        for(unsigned j=0;j<6;++j){std::printf(" %g",double(std::bit_cast<float>(r[p*6+j])));Check(a[p*24+4*j]==r[p*6+order[j]],"4CP auxiliary factor mismatch");}
        std::puts("");
        for(unsigned j=0;j<24;++j)if(j%4)Check(a[p*24+j]==guard,"4CP auxiliary padding overwritten");
    }
    for(unsigned j=0;j<4;++j)Check(l[vertices*9+j]==guard&&h[vertices*12+j]==guard&&a[patches*24+j]==guard&&r[patches*6+j]==guard,"4CP scratch guard overwritten");
    const bool packed=PackQuadFactors({r,patches*6},{static_cast<MTLQuadTessellationFactorsHalf*>(factors.contents),patches},error);
    if(!packed)std::fprintf(stderr,"%s\n",error.c_str());Check(packed,"4CP actual factors rejected");
    const auto* packed_factors=static_cast<const MTLQuadTessellationFactorsHalf*>(factors.contents);
    for(unsigned p=0;p<patches;++p){bool culled=false;for(unsigned j=0;j<4;++j)culled|=std::bit_cast<float>(r[p*6+j])<=0.f;
        for(unsigned j=0;j<6;++j)Check((j<4?packed_factors[p].edgeTessellationFactor[j]:packed_factors[p].insideTessellationFactor[j-4])==(culled?0:std::bit_cast<uint16_t>(static_cast<_Float16>(std::clamp(std::bit_cast<float>(r[p*6+j]),1.f,64.f)))),"4CP packed factor normalization wrong");}
    // Distinct factors, including independent inside axes; reject malformed
    // storage without altering a previously packed destination.
    std::array<uint32_t,6> different{F(1),F(3),F(5),F(7),F(9),F(11)};
    MTLQuadTessellationFactorsHalf mapped{};
    Check(PackQuadFactors(different,{&mapped,1},error),"unequal factors rejected");
    for(unsigned j=0;j<6;++j)Check((j<4?mapped.edgeTessellationFactor[j]:mapped.insideTessellationFactor[j-4])==std::bit_cast<uint16_t>(static_cast<_Float16>(2*j+1)),"quad factor axis reordered");
    auto saved=mapped;different[5]=0x7fc00000u;
    Check(!PackQuadFactors(different,{&mapped,1},error)&&!std::memcmp(&mapped,&saved,sizeof(mapped)),"invalid factors changed destination");
    auto td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:64 height:32 mipmapped:NO];
    td.storageMode=MTLStorageModeShared;td.usage=MTLTextureUsageRenderTarget;
    auto target=[dev newTextureWithDescriptor:td];Check(target!=nil,"4CP target failed");
    const auto render=[&](id<MTLRenderPipelineState> pipe,bool actual,MTLCullMode cull) {
        auto cb=[queue commandBuffer];auto pass=[MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture=target;pass.colorAttachments[0].loadAction=MTLLoadActionClear;
        pass.colorAttachments[0].clearColor=MTLClearColorMake(0,0,0,1);pass.colorAttachments[0].storeAction=MTLStoreActionStore;
        auto enc=[cb renderCommandEncoderWithDescriptor:pass];[enc setRenderPipelineState:pipe];
        [enc setFrontFacingWinding:MTLWindingClockwise];[enc setCullMode:cull];
        if(actual)binding[2].Bind(enc);
        [enc setVertexBuffer:control offset:0 atIndex:4];
        if(actual)[enc setVertexBytes:&patches length:4 atIndex:7];
        [enc setTessellationFactorBuffer:factors offset:0 instanceStride:0];
        [enc drawPatches:4 patchStart:0 patchCount:patches patchIndexBuffer:nil patchIndexBufferOffset:0 instanceCount:1 baseInstance:0];
        [enc endEncoding];[cb commit];[cb waitUntilCompleted];
        if(cb.status!=MTLCommandBufferStatusCompleted)std::fprintf(stderr,"%s\n",cb.error.localizedDescription.UTF8String);
        Check(cb.status==MTLCommandBufferStatusCompleted,"4CP TES render command failed");
        std::array<uint8_t,64*32*4> out;
        [target getBytes:out.data() bytesPerRow:64*4 fromRegion:MTLRegionMake2D(0,0,64,32) mipmapLevel:0];
        return out;
    };
    // Real TES is executed with modeled uniforms (not a game-image oracle).
    (void)render(real,true,MTLCullModeNone);
    // Layout probe uses the real HS output and actual factors to prove both
    // patch records reach Metal rasterization independently.
    auto out=render(cw,false,MTLCullModeNone),out_ccw=render(ccw,false,MTLCullModeNone);
    unsigned red=0,green=0,blue=0;
    for(unsigned i=0;i<64*32;++i){red+=out[i*4]==255;green+=out[i*4+1]==255;blue+=out[i*4+2]==255;}
    Check(red>600&&green>600&&blue==0,"4CP independent patch coverage invalid");
    Check(out==out_ccw,"changing tessellator winding changed uncullled coverage");
    auto cw_culled=render(cw,false,MTLCullModeBack),ccw_culled=render(ccw,false,MTLCullModeBack);
    const auto visible=[](const auto& pixels){unsigned n=0;for(unsigned i=0;i<64*32;++i)n+=(pixels[4*i]||pixels[4*i+1]||pixels[4*i+2]);return n;};
    Check((visible(cw_culled)==0 && visible(ccw_culled)>1200)||(visible(ccw_culled)==0 && visible(cw_culled)>1200),"quad winding/culling did not invert");
    std::printf("PASS 4CP: 72 LS + 72 HS exact words, 12 real factors, intact guards; layout red=%u green=%u; actual TES command completed\n",red,green);
}}
