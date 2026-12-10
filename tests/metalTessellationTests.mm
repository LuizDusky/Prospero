#include "../src/graphics/host_gpu/metal/metalQuadTessellation.h"
#include "../src/graphics/host_gpu/metal/metalQuadScratchPool.h"
#include "../src/graphics/shader/nativeTessellationPhaseMsl.h"
#include <chrono>
#include <semaphore>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

// Exercise the native Metal scheduling and patch storage shape observed on
// the first GT7 tessellated draw: 1 local record -> 4 control records -> quad
// patch. This is independent synthetic shader code, not a game shader replay.
static const char* source=R"MSL(
#include <metal_stdlib>
using namespace metal;
struct LocalRecord { float2 seed; }; // 8 bytes
struct ControlRecord { float4 position; float4 attributes; uint4 data; }; // 48 bytes
struct PatchAux { uint4 value[6]; }; // 96 bytes, distinct from control points

kernel void prepare_local(device const float2* seeds [[buffer(0)]], device LocalRecord* local_records [[buffer(1)]],
                          uint patch_index [[thread_position_in_grid]]) {
    local_records[patch_index].seed=seeds[patch_index];
}
kernel void prepare_control(device const LocalRecord* local_records [[buffer(0)]],
                            device ControlRecord* control_records [[buffer(1)]],
                            device PatchAux* aux [[buffer(2)]],device float* factors [[buffer(3)]],
                            constant float* requested [[buffer(4)]], uint id [[thread_position_in_grid]]) {
    const uint p=id/4u, cp=id%4u;
    float2 seed=local_records[p].seed;
    float2 corner=float2(float(cp&1u),float(cp>>1u));
    control_records[id].position=float4(seed.x+corner.x*0.9f, -0.9f+corner.y*1.8f,0.0f,1.0f);
    control_records[id].attributes=float4(corner, float(p),1.0f);
    control_records[id].data=uint4(p,cp,0x1234u,0x5678u);
    if(cp==0u){
        for(uint i=0;i<6;++i) aux[p].value[i]=uint4(100u*p+i,0u,0u,0u);
        for(uint i=0;i<6;++i) factors[p*6+i]=requested[p];
    }
}
struct VertexOut { float4 position [[position]]; float4 color; };
[[patch(quad, 4)]] vertex VertexOut evaluate_patch(device const ControlRecord* controls [[buffer(0)]],
    device const PatchAux* aux [[buffer(1)]], float2 uv [[position_in_patch]], uint p [[patch_id]]) {
    VertexOut out;
    const uint base=4u*p;
    out.position=mix(mix(controls[base].position,controls[base+1].position,uv.x),
                     mix(controls[base+2].position,controls[base+3].position,uv.x),uv.y);
    const bool right=aux[p].value[5].x==105u;
    const bool valid=controls[base+3].data.y==3u && controls[base+3].data.z==0x1234u && controls[base].data.x==p;
    out.color=valid?(right?float4(0,1,0,1):float4(1,0,0,1)):float4(0,0,1,1);
    return out;
}
fragment float4 shade_patch(VertexOut in [[stage_in]]) { return in.color; }
)MSL";
static void Check(bool ok,const char* message){if(!ok){std::fprintf(stderr,"%s\n",message);std::exit(1);}}
static id<MTLComputePipelineState> Pipeline(id<MTLDevice> dev,id<MTLLibrary> lib,NSString* name){
    NSError* error=nil;id<MTLComputePipelineState> state=[dev newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:&error];
    if(!state)std::fprintf(stderr,"%s\n",error.localizedDescription.UTF8String);Check(state!=nil,"compute pipeline failed");return state;
}
// Large indexed input lists are not large patch counts. Exercise the full
// host planner, Metal input dispatch, factor conversion and tessellator with
// synthetic 4/24-CP data. This is not a captured game-shader replay.
static void TestLargeQuadDraw(id<MTLDevice> dev,id<MTLCommandQueue> queue) {
    using namespace Libs::Graphics::Metal;
    constexpr uint32_t vertices=78648;
    uint32_t patches=0;
    Check(!QuadPatchCount(vertices,1,patches),"real patch limit bypassed");
    Check(!QuadPatchCount(vertices,16,patches) && !QuadPatchCount(vertices,22,patches),"partial patch accepted");
    Check(QuadPatchCount(MaxQuadInvocations,MaxQuadInputControlPoints,patches) && patches==MaxQuadPatches,"maximum valid invocation count rejected");
    Check(!QuadPatchCount(MaxQuadInvocations+MaxQuadInputControlPoints,MaxQuadInputControlPoints,patches),"invocation cap bypassed");
    QuadScratchSizes scratch{};
    Check(!GetQuadScratchSizes(MaxQuadPatches,4,4,960,scratch,1),"total scratch budget ignored invocation/factor storage");
    std::vector<uint16_t> indices(vertices);
    for(uint32_t i=0;i<vertices;++i)indices[i]=uint16_t(i*29u+65530u);
    const std::span<const uint8_t> bytes(reinterpret_cast<const uint8_t*>(indices.data()),indices.size()*sizeof(uint16_t));
    std::string why;std::vector<QuadInvocation> inv;
    Check(!BuildQuadInvocations(vertices,13,7,2,bytes.first(bytes.size()-2),inv,why),"short index list accepted");
    Check(!BuildQuadInvocations(vertices,UINT32_MAX,7,2,bytes,inv,why),"overflowed vertex accepted");
    Check(BuildQuadInvocations(vertices,13,7,2,bytes,inv,why) && inv.size()==vertices,"large indexed list rejected");
    for(uint32_t i=0;i<vertices;++i)Check(inv[i]==QuadInvocation{uint32_t(indices[i])+13,7},"large input index/instance changed");
    const char* msl=R"MSL(
#include <metal_stdlib>
using namespace metal;
kernel void large_local(device const uint2* inv [[buffer(0)]], device uint* local [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    local[i*6]=inv[i].x;local[i*6+1]=inv[i].y;
    for(uint k=2;k<6;++k)local[i*6+k]=i+k;
}
kernel void large_control(device const uint* local [[buffer(0)]],device uint* controls [[buffer(1)]],device uint* aux [[buffer(2)]],device float* factors [[buffer(3)]],constant uint& cp [[buffer(4)]],uint p [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]) {
    if(lane) return;
    uint sum=0;for(uint i=0;i<cp;++i)sum+=local[(p*cp+i)*6];
    aux[p*24]=sum;
    for(uint c=0;c<4;++c){controls[(p*4+c)*48]=p+1;controls[(p*4+c)*48+1]=sum;}
    for(uint k=0;k<6;++k)factors[p*6+k]=1.0f;
}
struct V{float4 pos [[position]];float4 color;};
[[patch(quad,4)]] vertex V large_eval(device const uint* controls [[buffer(0)]],constant uint& rows [[buffer(1)]],float2 uv [[position_in_patch]],uint p [[patch_id]]) {
    V v;uint id=controls[p*192];
    v.pos=float4(-1.0f+(float(p%64)+uv.x)/32.0f,1.0f-2.0f*(float(p/64)+uv.y)/float(rows),0,1);
    v.color=float4(float(id&255)/255.0f,float((id>>8)&255)/255.0f,id==p+1?1.0f:0.0f,1);return v;
}
fragment float4 large_frag(V v [[stage_in]]){return v.color;}
)MSL";
    NSError* err=nil;auto lib=[dev newLibraryWithSource:[NSString stringWithUTF8String:msl] options:nil error:&err];
    if(!lib)std::fprintf(stderr,"%s\n",err.localizedDescription.UTF8String);Check(lib!=nil,"large patch shaders failed");
    auto lp=Pipeline(dev,lib,@"large_local"),hp=Pipeline(dev,lib,@"large_control"),fp=NewQuadFactorPipeline(dev,&err);
    Check(fp!=nil,"large factor pipeline failed");
    auto pd=[MTLRenderPipelineDescriptor new];pd.vertexFunction=[lib newFunctionWithName:@"large_eval"];pd.fragmentFunction=[lib newFunctionWithName:@"large_frag"];pd.colorAttachments[0].pixelFormat=MTLPixelFormatRGBA8Unorm;
    Check(ConfigureQuadPipeline(pd,pd.vertexFunction,3,2),"large patch pipeline config failed");auto rp=[dev newRenderPipelineStateWithDescriptor:pd error:&err];Check(rp!=nil,"large render pipeline failed");
    auto input=[dev newBufferWithBytes:inv.data() length:inv.size()*sizeof(QuadInvocation) options:MTLResourceStorageModeShared];Check(input!=nil,"large invocations allocation failed");
    for(uint32_t cp:{4u,24u}) {
        Check(QuadPatchCount(vertices,cp,patches) && patches==vertices/cp,"large list patch calculation wrong");
        Check(GetQuadScratchSizes(patches,24,192,96,scratch,cp),"valid large patch scratch rejected");
        const auto make=[&](size_t n){auto b=[dev newBufferWithLength:n options:MTLResourceStorageModeShared];Check(b!=nil,"large scratch allocation failed");std::memset(b.contents,0,n);return b;};
        auto local=make(scratch.local),control=make(scratch.control),aux=make(scratch.aux),raw=make(scratch.raw_factors),fault=make(scratch.faults),packed=make(patches*sizeof(MTLQuadTessellationFactorsHalf));
        std::fill_n(static_cast<uint32_t*>(raw.contents),size_t(patches)*6,0x7fc00000u);
        uint32_t rows=(patches+63)/64;auto td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:128 height:rows*2 mipmapped:NO];td.storageMode=MTLStorageModeShared;td.usage=MTLTextureUsageRenderTarget;auto target=[dev newTextureWithDescriptor:td];Check(target!=nil,"large target failed");
        auto cb=[queue commandBuffer];auto enc=[cb computeCommandEncoder];[enc setComputePipelineState:lp];[enc setBuffer:input offset:0 atIndex:0];[enc setBuffer:local offset:0 atIndex:1];[enc dispatchThreads:MTLSizeMake(vertices,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];QuadPhaseBarrier(enc);
        [enc setComputePipelineState:hp];[enc setBuffer:local offset:0 atIndex:0];[enc setBuffer:control offset:0 atIndex:1];[enc setBuffer:aux offset:0 atIndex:2];[enc setBuffer:raw offset:0 atIndex:3];[enc setBytes:&cp length:4 atIndex:4];[enc dispatchThreadgroups:MTLSizeMake(patches,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];QuadPhaseBarrier(enc);EncodeQuadFactors(enc,fp,raw,packed,fault,patches);[enc endEncoding];
        auto pass=[MTLRenderPassDescriptor renderPassDescriptor];pass.colorAttachments[0].texture=target;pass.colorAttachments[0].loadAction=MTLLoadActionClear;pass.colorAttachments[0].storeAction=MTLStoreActionStore;auto draw=[cb renderCommandEncoderWithDescriptor:pass];[draw setRenderPipelineState:rp];[draw setVertexBuffer:control offset:0 atIndex:0];[draw setVertexBytes:&rows length:4 atIndex:1];[draw setTessellationFactorBuffer:packed offset:0 instanceStride:0];[draw drawPatches:4 patchStart:0 patchCount:patches patchIndexBuffer:nil patchIndexBufferOffset:0 instanceCount:1 baseInstance:0];[draw endEncoding];[cb commit];[cb waitUntilCompleted];Check(cb.status==MTLCommandBufferStatusCompleted,"large patch GPU execution failed");
        std::vector<uint8_t> pixels(128*rows*2*4);[target getBytes:pixels.data() bytesPerRow:128*4 fromRegion:MTLRegionMake2D(0,0,128,rows*2) mipmapLevel:0];
        const auto* words=static_cast<const uint32_t*>(local.contents);for(uint32_t i=0;i<vertices;++i)Check(words[i*6]==inv[i].vertex && words[i*6+1]==inv[i].instance && words[i*6+5]==i+5,"large local records corrupted");
        const auto* sums=static_cast<const uint32_t*>(aux.contents);const auto* faults=static_cast<const uint32_t*>(fault.contents);
        for(uint32_t p=0;p<patches;++p){uint32_t sum=0;for(uint32_t k=0;k<cp;++k)sum+=inv[p*cp+k].vertex;Check(sums[p*24]==sum && !faults[p],"large control/factor result corrupted");const size_t px=(size_t(p/64*2+1)*128+(p%64*2+1))*4;Check(pixels[px]==((p+1)&255) && pixels[px+1]==((p+1)>>8) && pixels[px+2]==255,"large patch output pixel/identity wrong");}
        std::printf("PASS: %u indices, %u CP, %u patches, every input record and rendered patch pixel verified\n",vertices,cp,patches);
    }
}

static void TestGenericPatchShapeMatrix() {
    using namespace Libs::Graphics;
    using namespace Libs::Graphics::Metal;
    uint32_t n=0;QuadScratchSizes s{};unsigned shapes=0;
    for(uint32_t cp=1;cp<=NativeTessellationMaxControlPoints;++cp)for(uint32_t out=1;out<=NativeTessellationMaxControlPoints;++out)for(uint32_t domain:{1u,2u}) {
        for(uint32_t partition=0;partition<4;++partition)for(uint32_t winding:{2u,3u}) {
            Check(NativeTessellationShape(cp,out,domain,partition,winding),"valid generic shape rejected");++shapes;
        }
        Check(QuadPatchCount(cp*73,cp,n,out) && n==73,"generic patch count wrong");
        if(cp>1)Check(!QuadPatchCount(cp*73-1,cp,n,out),"partial generic patch accepted");
        Check(GetQuadScratchSizes(73,24,192,96,s,cp,out,domain) && s.local==73*cp*24 && s.control==73*out*192 && s.raw_factors==73*(domain==1?16:24),"generic scratch shape wrong");
        Check(!NativeTessellationShape(cp,out,0,2,2) && !NativeTessellationShape(cp,out,3,2,2),"unsupported patch domain accepted");
        Check(!NativeTessellationShape(cp,out,domain,4,2) && !NativeTessellationShape(cp,out,domain,2,1),"unimplemented partition or topology accepted");
        Check(!GetQuadScratchSizes(MaxQuadPatches,32768,8192,32768,s,cp,out,domain),"scratch budget bypassed");
    }
    Check(!QuadPatchCount(1,0,n) && !QuadPatchCount(33,33,n) && !QuadPatchCount(4,4,n,0) && !QuadPatchCount(4,4,n,33),"invalid control count accepted");
    Check(!GetQuadScratchSizes(1,24,192,96,s,1,4,0),"unsupported factor domain accepted");
    std::printf("PASS: all 1024 input/output pairs, %u domain/partition/winding combinations and invalid count/size rejection\n",shapes);
}

static void TestTrianglePatch(id<MTLDevice> dev,id<MTLCommandQueue> queue) {
    using namespace Libs::Graphics::Metal;
    constexpr uint32_t cp=15,vertices=45,patches=3;
    uint32_t n=0;QuadScratchSizes scratch;
    Check(QuadPatchCount(vertices,cp,n,3) && n==patches,"triangle count rejected");
    Check(!QuadPatchCount(vertices-1,cp,n,3) && !Libs::Graphics::NativeTessellationShape(cp,0,1,2,2),"triangle count accepted wrong shape");
    Check(GetQuadScratchSizes(patches,24,192,96,scratch,cp,3,1) && scratch.local==1080 && scratch.control==1728 && scratch.aux==288 && scratch.raw_factors==48 && scratch.faults==12,"triangle scratch layout wrong");
    const char* msl=R"MSL(
#include <metal_stdlib>
using namespace metal;
kernel void tri_local(device const uint2* inv [[buffer(0)]],device uint* local [[buffer(1)]],uint i [[thread_position_in_grid]]) {local[i*6]=inv[i].x;local[i*6+1]=inv[i].y;}
kernel void tri_control(device const uint* local [[buffer(0)]],device uint* controls [[buffer(1)]],device uint* aux [[buffer(2)]],device uint* factors [[buffer(3)]],uint p [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]) {
    if(lane) return;
    uint sum=0;for(uint i=0;i<15;++i)sum+=local[(p*15+i)*6];aux[p*24]=sum;
    for(uint c=0;c<3;++c){controls[(p*3+c)*48]=p+1;controls[(p*3+c)*48+1]=sum;}
    factors[p*4]=as_type<uint>(1.0f);factors[p*4+1]=as_type<uint>(3.0f);factors[p*4+2]=as_type<uint>(5.0f);factors[p*4+3]=p==2?0x7fc00000u:as_type<uint>(3.0f);
}
struct V{float4 pos [[position]];float4 color;};
[[patch(triangle,3)]] vertex V tri_eval(device const uint* controls [[buffer(0)]],float3 uv [[position_in_patch]],uint p [[patch_id]]) {
    V v;uint id=controls[p*144];float2 a=float2(-0.95f+0.65f*p,-0.75f);float2 b=a+float2(0.55f,0);float2 c=a+float2(0.275f,1.5f);
    v.pos=float4(uv.x*a+uv.y*b+uv.z*c,0,1);
    const bool valid=id==p+1 && controls[p*144+96]==id && abs(uv.x+uv.y+uv.z-1.0f)<0.0001f;
    v.color=valid?float4(p==0,p==1,p==2,1):float4(1,0,1,1);return v;
}
fragment float4 tri_frag(V v [[stage_in]]){return v.color;}
)MSL";
    NSError* err=nil;auto lib=[dev newLibraryWithSource:[NSString stringWithUTF8String:msl] options:nil error:&err];if(!lib)std::fprintf(stderr,"%s\n",err.localizedDescription.UTF8String);Check(lib!=nil,"triangle shader compile failed");
    auto lp=Pipeline(dev,lib,@"tri_local"),hp=Pipeline(dev,lib,@"tri_control"),fp=NewPatchFactorPipeline(dev,&err,4);Check(fp!=nil,"triangle factor pipeline failed");
    auto pd=[MTLRenderPipelineDescriptor new];pd.vertexFunction=[lib newFunctionWithName:@"tri_eval"];pd.fragmentFunction=[lib newFunctionWithName:@"tri_frag"];pd.colorAttachments[0].pixelFormat=MTLPixelFormatRGBA8Unorm;
    Check(pd.vertexFunction.patchType==MTLPatchTypeTriangle && pd.vertexFunction.patchControlPointCount==3,"triangle function reflection wrong");
    Check(ConfigurePatchPipeline(pd,pd.vertexFunction,2,2) && !ConfigureQuadPipeline(pd,pd.vertexFunction,2,2),"triangle pipeline config wrong");auto rp=[dev newRenderPipelineStateWithDescriptor:pd error:&err];Check(rp!=nil,"triangle pipeline failed");
    std::vector<QuadInvocation> inv;std::string why;Check(BuildQuadInvocations(vertices,7,2,0,{},inv,why),"triangle invocation plan failed");
    auto input=[dev newBufferWithBytes:inv.data() length:inv.size()*sizeof(QuadInvocation) options:MTLResourceStorageModeShared];Check(input!=nil,"triangle input failed");
    const auto make=[&](size_t size){auto b=[dev newBufferWithLength:size options:MTLResourceStorageModeShared];Check(b!=nil,"triangle scratch allocation failed");std::memset(b.contents,0,size);return b;};
    auto local=make(scratch.local),control=make(scratch.control),aux=make(scratch.aux),raw=make(scratch.raw_factors),fault=make(scratch.faults),packed=make(patches*sizeof(MTLTriangleTessellationFactorsHalf));std::fill_n(static_cast<uint32_t*>(raw.contents),patches*4,0x7fc00000u);
    auto td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:96 height:48 mipmapped:NO];td.storageMode=MTLStorageModeShared;td.usage=MTLTextureUsageRenderTarget;auto target=[dev newTextureWithDescriptor:td];Check(target!=nil,"triangle target failed");
    auto cb=[queue commandBuffer];auto enc=[cb computeCommandEncoder];[enc setComputePipelineState:lp];[enc setBuffer:input offset:0 atIndex:0];[enc setBuffer:local offset:0 atIndex:1];[enc dispatchThreads:MTLSizeMake(vertices,1,1) threadsPerThreadgroup:MTLSizeMake(vertices,1,1)];QuadPhaseBarrier(enc);[enc setComputePipelineState:hp];[enc setBuffer:local offset:0 atIndex:0];[enc setBuffer:control offset:0 atIndex:1];[enc setBuffer:aux offset:0 atIndex:2];[enc setBuffer:raw offset:0 atIndex:3];[enc dispatchThreadgroups:MTLSizeMake(patches,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];QuadPhaseBarrier(enc);EncodeQuadFactors(enc,fp,raw,packed,fault,patches);[enc endEncoding];
    auto pass=[MTLRenderPassDescriptor renderPassDescriptor];pass.colorAttachments[0].texture=target;pass.colorAttachments[0].loadAction=MTLLoadActionClear;pass.colorAttachments[0].storeAction=MTLStoreActionStore;auto draw=[cb renderCommandEncoderWithDescriptor:pass];[draw setRenderPipelineState:rp];[draw setVertexBuffer:control offset:0 atIndex:0];[draw setTessellationFactorBuffer:packed offset:0 instanceStride:0];[draw drawPatches:3 patchStart:0 patchCount:patches patchIndexBuffer:nil patchIndexBufferOffset:0 instanceCount:1 baseInstance:0];[draw endEncoding];[cb commit];[cb waitUntilCompleted];Check(cb.status==MTLCommandBufferStatusCompleted,"triangle GPU command failed");
    const auto* local_words=static_cast<const uint32_t*>(local.contents);const auto* aux_words=static_cast<const uint32_t*>(aux.contents);const auto* control_words=static_cast<const uint32_t*>(control.contents);const auto* flags=static_cast<const uint32_t*>(fault.contents);const auto* halves=static_cast<const uint16_t*>(packed.contents);const std::array<float,4> expected{1,3,5,3};
    for(uint32_t i=0;i<vertices;++i)Check(local_words[i*6]==inv[i].vertex && local_words[i*6+1]==inv[i].instance,"triangle local record mismatch");
    for(uint32_t p=0;p<patches;++p){uint32_t sum=0;for(uint32_t i=0;i<cp;++i)sum+=inv[p*cp+i].vertex;Check(aux_words[p*24]==sum,"triangle patch isolation failed");for(uint32_t c=0;c<3;++c)Check(control_words[(p*3+c)*48]==p+1 && control_words[(p*3+c)*48+1]==sum,"triangle output record mismatch");Check(flags[p]==(p==2?0x80000000u:0u),"triangle factor fault mismatch");for(uint32_t k=0;k<4;++k)Check(halves[p*4+k]==(p==2?0:std::bit_cast<uint16_t>(static_cast<_Float16>(expected[k]))),"triangle factor order/stride mismatch");}
    std::vector<uint8_t> pixels(96*48*4);[target getBytes:pixels.data() bytesPerRow:96*4 fromRegion:MTLRegionMake2D(0,0,96,48) mipmapLevel:0];
    for(uint32_t p=0;p<patches;++p){const unsigned x=unsigned(((-0.95f+0.65f*p+0.275f)+1)*48);const size_t px=(24*96+x)*4;Check(pixels[px]==(p==0?255:0) && pixels[px+1]==(p==1?255:0) && pixels[px+2]==0,"triangle barycentric render/cull failed");}
    std::puts("PASS: native 15->3 triangle LS/HS/TES, four unequal factors, three-point records, barycentric pixels and invalid-factor isolation");
}

// Exercise native Metal's independent domain and control-point reflection.
// Small render targets avoid competing with a running game's large draws.
static void TestNativePatchMatrix(id<MTLDevice> dev,id<MTLCommandQueue> queue) {
    using namespace Libs::Graphics;
    using namespace Libs::Graphics::Metal;
    std::string msl=R"MSL(
#include <metal_stdlib>
using namespace metal;
struct V {float4 pos [[position]];float4 color;};
fragment float4 shape_frag(V v [[stage_in]]) { return v.color; }
)MSL";
    for(uint32_t domain:{1u,2u})for(uint32_t cp=1;cp<=32;++cp) {
        const std::string c=std::to_string(cp),name="shape_"+std::to_string(domain)+"_"+c;
        msl+="[[patch("+std::string(domain==1?"triangle":"quad")+", "+c+")]] vertex V "+name+"(device const uint* records [[buffer(0)]], "+(domain==1?"float3":"float2")+" uv [[position_in_patch]], uint p [[patch_id]]) { V v; uint sum=0; for(uint i=0;i<"+c+"u;++i) sum+=records[p*"+c+"u+i];";
        if(domain==1)msl+="v.pos=float4(uv.x*float2(-0.9f,-0.9f)+uv.y*float2(0.9f,-0.9f)+uv.z*float2(0,0.9f),0,1);";
        else msl+="v.pos=float4(uv*1.8f-0.9f,0,1);";
        msl+="v.color=float4(float(sum=="+std::to_string(cp*(cp+1)/2)+"u),float(p==0u),0,1);return v;}\n";
    }
    NSError* error=nil;auto lib=[dev newLibraryWithSource:[NSString stringWithUTF8String:msl.c_str()] options:nil error:&error];if(!lib)std::fprintf(stderr,"%s\n",error.localizedDescription.UTF8String);Check(lib!=nil,"generic patch functions compile failed");
    constexpr MTLTessellationPartitionMode expected[]={MTLTessellationPartitionModeInteger,MTLTessellationPartitionModePow2,MTLTessellationPartitionModeFractionalOdd,MTLTessellationPartitionModeFractionalEven};
    auto frag=[lib newFunctionWithName:@"shape_frag"];
    auto td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:16 height:16 mipmapped:NO];td.storageMode=MTLStorageModeShared;td.usage=MTLTextureUsageRenderTarget;auto tex=[dev newTextureWithDescriptor:td];Check(tex!=nil,"matrix target failed");
    std::array<uint32_t,32> records;for(uint32_t i=0;i<32;++i)records[i]=i+1;auto control=[dev newBufferWithBytes:records.data() length:sizeof(records) options:MTLResourceStorageModeShared];
    std::array<_Float16,6> tess{2.25,2.25,2.25,2.25,2.25,2.25};auto factors=[dev newBufferWithBytes:tess.data() length:sizeof(tess) options:MTLResourceStorageModeShared];
    unsigned checked=0,draws=0;
    for(uint32_t domain:{1u,2u})for(uint32_t cp=1;cp<=32;++cp) {@autoreleasepool{
        const auto name="shape_"+std::to_string(domain)+"_"+std::to_string(cp);auto fn=[lib newFunctionWithName:[NSString stringWithUTF8String:name.c_str()]];
        Check(fn && fn.patchControlPointCount==cp && fn.patchType==(domain==1?MTLPatchTypeTriangle:MTLPatchTypeQuad),"generic patch reflection wrong");++checked;
        // Every output count is reflected; render representative boundaries
        // and non-corner counts in each partition/winding mode.
        if(cp!=1 && cp!=2 && cp!=3 && cp!=4 && cp!=7 && cp!=16 && cp!=32)continue;
        for(uint32_t partition=0;partition<4;++partition)for(uint32_t topology:{2u,3u}) {
            auto pd=[MTLRenderPipelineDescriptor new];pd.vertexFunction=fn;pd.fragmentFunction=frag;pd.colorAttachments[0].pixelFormat=MTLPixelFormatRGBA8Unorm;
            Check(ConfigurePatchPipeline(pd,fn,topology,partition) && pd.tessellationPartitionMode==expected[partition] && pd.tessellationOutputWindingOrder==(topology==2?MTLWindingClockwise:MTLWindingCounterClockwise),"partition/winding mapping wrong");
            auto rp=[dev newRenderPipelineStateWithDescriptor:pd error:&error];if(!rp)std::fprintf(stderr,"domain=%u cp=%u partition=%u topology=%u %s\n",domain,cp,partition,topology,error.localizedDescription.UTF8String);Check(rp!=nil,"generic patch pipeline failed");
            auto cb=[queue commandBuffer];auto pass=[MTLRenderPassDescriptor renderPassDescriptor];pass.colorAttachments[0].texture=tex;pass.colorAttachments[0].loadAction=MTLLoadActionClear;pass.colorAttachments[0].storeAction=MTLStoreActionStore;auto enc=[cb renderCommandEncoderWithDescriptor:pass];
            [enc setRenderPipelineState:rp];[enc setVertexBuffer:control offset:0 atIndex:0];[enc setTessellationFactorBuffer:factors offset:0 instanceStride:0];[enc drawPatches:cp patchStart:0 patchCount:1 patchIndexBuffer:nil patchIndexBufferOffset:0 instanceCount:1 baseInstance:0];[enc endEncoding];[cb commit];[cb waitUntilCompleted];Check(cb.status==MTLCommandBufferStatusCompleted,"generic native patch GPU draw failed");
            uint8_t pixel[4]{};[tex getBytes:pixel bytesPerRow:4 fromRegion:MTLRegionMake2D(8,8,1,1) mipmapLevel:0];Check(pixel[0]==255 && pixel[1]==255 && pixel[2]==0,"generic control records/pixel mismatch");++draws;
        }
    }}
    std::printf("PASS: %u native output/domain functions reflected, %u real draws across four partition modes and two windings\n",checked,draws);
}

// Real 64-thread patch dispatch, with a statically restricted lower-half
// collective prefix and two ordered readback phases. Verify mask bit 31,
// the zero high word, inactive lane isolation and replayed scalar writes.
static void TestNativeSubgroupReplay(id<MTLDevice> dev,id<MTLCommandQueue> queue) {
    const char* msl=R"MSL(
#include <metal_stdlib>
using namespace metal;
inline uint4 kyty_ballot(bool v) {simd_vote vote=simd_ballot(v);return uint4(as_type<uint2>((simd_vote::vote_t)vote),0u,0u);}
kernel void prefix(device uint* control [[buffer(0)]],device uint* result [[buffer(1)]],device atomic_uint* faults [[buffer(2)]],constant uint& cp [[buffer(3)]],constant uint& phase [[buffer(4)]],uint p [[threadgroup_position_in_grid]],uint liid [[thread_index_in_threadgroup]],uint width [[threads_per_simdgroup]],uint lane [[thread_index_in_simdgroup]]) {
    if(width!=32u){atomic_fetch_or_explicit(faults+p,0x10000000u,memory_order_relaxed);return;}
    if(lane!=(liid&31u))atomic_fetch_or_explicit(faults+p,0x10000000u,memory_order_relaxed);
    // No physical barrier inside the divergent guest control prefix.
    // The ordered replay dispatch is the cross-lane memory boundary.
    if(liid<cp) {
        const uint4 vote=kyty_ballot(((liid+p)%3u)!=1u);
        const uint old=liid+100u*p+1000u;
        const uint newval=liid==cp-1u?vote.x:old;
        if(phase==0u){control[p*32u+liid]=newval;return;}
        result[p*32u+liid]=newval^control[p*32u+((liid+1u)%cp)];
        if(vote.y || vote.z || vote.w)atomic_fetch_or_explicit(faults+p,1u,memory_order_relaxed);
    }
}
)MSL";
    NSError* err=nil;auto lib=[dev newLibraryWithSource:[NSString stringWithUTF8String:msl] options:nil error:&err];if(!lib)std::fprintf(stderr,"%s\n",err.localizedDescription.UTF8String);Check(lib!=nil,"subgroup replay Metal compile failed");
    auto pipe=Pipeline(dev,lib,@"prefix");Check(pipe.threadExecutionWidth==32,"subgroup replay width mismatch");
    constexpr uint32_t patches=7;auto control=[dev newBufferWithLength:patches*32*4 options:MTLResourceStorageModeShared],result=[dev newBufferWithLength:patches*32*4 options:MTLResourceStorageModeShared],fault=[dev newBufferWithLength:patches*4 options:MTLResourceStorageModeShared];
    Check(control && result && fault,"subgroup replay allocation failed");
    for(bool batched:{false,true})for(uint32_t cp:{1u,3u,4u,19u,32u}){
        std::memset(control.contents,0,control.length);std::memset(result.contents,0,result.length);std::memset(fault.contents,0,fault.length);
        auto cb=[queue commandBuffer];auto enc=[cb computeCommandEncoder];
        const auto dispatch=[&](id<MTLComputeCommandEncoder> e,uint32_t phase){[e setComputePipelineState:pipe];[e setBuffer:control offset:0 atIndex:0];[e setBuffer:result offset:0 atIndex:1];[e setBuffer:fault offset:0 atIndex:2];[e setBytes:&cp length:4 atIndex:3];[e setBytes:&phase length:4 atIndex:4];[e dispatchThreadgroups:MTLSizeMake(patches,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];};
        dispatch(enc,0);if(batched)Libs::Graphics::Metal::QuadPhaseBarrier(enc);else{[enc endEncoding];enc=[cb computeCommandEncoder];}dispatch(enc,1);[enc endEncoding];[cb commit];[cb waitUntilCompleted];Check(cb.status==MTLCommandBufferStatusCompleted,"subgroup replay GPU command failed");
        const auto* data=static_cast<const uint32_t*>(control.contents);const auto* out=static_cast<const uint32_t*>(result.contents);const auto* flags=static_cast<const uint32_t*>(fault.contents);
        for(uint32_t p=0;p<patches;++p){uint32_t mask=0;for(uint32_t i=0;i<cp;++i)if((i+p)%3!=1)mask|=1u<<i;const auto expected=[&](uint32_t i){return i==cp-1?mask:i+100*p+1000;};Check(!flags[p],"native subgroup mask high word/width mismatch");for(uint32_t i=0;i<32;++i){Check(data[p*32+i]==(i<cp?expected(i):0u),"native ballot/write lane wrong");Check(out[p*32+i]==(i<cp?expected(i)^expected((i+1)%cp):0u),"ordered subgroup replay wrong");}}
    }
    std::puts("PASS: 70 real patch subgroups, 1/3/4/19/32 active lanes, exact ballot masks, lane writes and ordered replay in both encoder modes");
}

// Exact original stage ABI, distinct argument-buffer layouts, independent
// LS input count / HS output count, uniform barriers and optional ordered
// replay. Compare the whole set of raw and packed records on the actual GPU.
static void TestFusedPatchPhases(id<MTLDevice> dev,id<MTLCommandQueue> queue) {
    using namespace Libs::Graphics;
    constexpr uint32_t patches=9;
    const auto compile=[&](const std::string& src){NSError* err=nil;auto opt=[MTLCompileOptions new];opt.languageVersion=MTLLanguageVersion3_0;auto lib=[dev newLibraryWithSource:[NSString stringWithUTF8String:src.c_str()] options:opt error:&err];if(!lib)std::fprintf(stderr,"%s\n",err.localizedDescription.UTF8String);Check(lib!=nil,"phase fusion library failed");return lib;};
    unsigned cases=0;
    for(uint32_t cp:{1u,3u,4u,16u,22u,32u})for(uint32_t fc:{4u,6u})for(bool readback:{false,true}) {
        const uint32_t ocp=fc==4?3:4;
        const std::string ls=R"MSL(#include <metal_stdlib>
#include <simd/simd.h>
using namespace metal;
struct KytyArgumentBuffer { device const uint* data [[id(3)]]; };
struct PushData { uint v; };
kernel void main0(constant KytyArgumentBuffer& ab [[buffer(0)]], constant PushData& pc_data [[buffer(1)]], constant uint* sizes [[buffer(25)]], device const uint2* tess_invocations [[buffer(2)]], device uint* tess_local [[buffer(3)]], constant uint& tess_count [[buffer(7)]], device atomic_uint* tess_fault [[buffer(8)]], uint tess_vertex [[thread_position_in_grid]]) {
    const uint tess_patch=tess_vertex/)MSL"+std::to_string(cp)+R"MSL(u;
    if(tess_patch>=tess_count)return;
    const uint2 inv=tess_invocations[tess_vertex];
    if(inv.y==0xffffffffu)return;
    tess_local[2u*tess_vertex]=ab.data[inv.x]+pc_data.v+sizes[0];
    tess_local[2u*tess_vertex+1u]=inv.y;
}
)MSL";
        std::string hs=R"MSL(#include <metal_stdlib>
#include <simd/simd.h>
using namespace metal;
struct KytyArgumentBuffer { device const uint* data [[id(5)]]; };
struct PushData { uint v; };
kernel void main0(constant KytyArgumentBuffer& ab [[buffer(0)]], constant PushData& pc_data [[buffer(1)]], constant uint* sizes [[buffer(25)]], device const uint* tess_local [[buffer(3)]], device uint* tess_control [[buffer(4)]], device uint* tess_aux [[buffer(5)]], device uint* tess_factors [[buffer(6)]], constant uint& tess_count [[buffer(7)]], device atomic_uint* tess_fault [[buffer(8)]], uint tess_patch [[threadgroup_position_in_grid]], uint liid [[thread_index_in_threadgroup]])MSL";
        if(readback)hs+=", constant uint& tess_phase [[buffer(9)]], uint tess_simd_width [[threads_per_simdgroup]], uint tess_simd_lane [[thread_index_in_simdgroup]]";
        hs+=") {\n    if(tess_patch>=tess_count)return;\n";
        if(readback)hs+="    if(tess_simd_width!=32u || tess_simd_lane!=(liid&31u))atomic_fetch_or_explicit(tess_fault+tess_patch,0x10000000u,memory_order_relaxed);\n";
        hs+="    if(liid < "+std::to_string(ocp)+"u) {\n        const uint base=tess_patch * "+std::to_string(cp*2)+"u + 2u*(liid % "+std::to_string(cp)+"u);\n        const uint c=tess_patch * "+std::to_string(ocp)+"u + liid;\n        uint v=tess_local[base]+tess_local[base+1u]+ab.data[liid]+pc_data.v+sizes[0];\n";
        if(readback)hs+="        uint vote=as_type<uint2>((simd_vote::vote_t)simd_ballot((liid+tess_patch)%2u==0u)).x;\n        if(tess_phase==0u){tess_control[c]=v^vote;return;}\n        tess_aux[c]=tess_control[tess_patch*"+std::to_string(ocp)+"u+((liid+1u)%"+std::to_string(ocp)+"u)]^v;\n";
        else hs+="        tess_control[c]=v; tess_aux[c]=v^0x12ab34cdu;\n";
        hs+="    }\n";
        if(readback)hs+="    if(tess_phase==0u)return;\n";
        hs+="    if(liid==0u){for(uint i=0;i<"+std::to_string(fc)+"u;++i)tess_factors[tess_patch*"+std::to_string(fc)+"u+i]=(tess_patch==2u && i==0u)?0xbf800000u:(tess_patch==5u && i==1u)?0x7fc00000u:0x40000000u; if(tess_patch==6u)atomic_fetch_or_explicit(tess_fault+tess_patch,1u,memory_order_relaxed);}\n}\n";
        Check(FuseNativePatchFactors(hs,fc,readback,readback),"fixture factor ABI rejected");
        std::string combined;Check(FuseNativePatchPhases(ls,hs,cp,readback,combined),"fixture phase fusion ABI rejected");
        std::string bad;Check(!FuseNativePatchPhases(ls,hs,cp==32?31:cp+1,readback,bad),"wrong input CP accepted");
        auto llib=compile(ls),hlib=compile(hs),flib=compile(combined);
        auto lp=Pipeline(dev,llib,@"main0"),hp=Pipeline(dev,hlib,@"main0"),fp=Pipeline(dev,flib,@"main0");
        auto lfn=[llib newFunctionWithName:@"main0"],hfn=[hlib newFunctionWithName:@"main0"],ffn=[flib newFunctionWithName:@"main0"];
        auto le=[lfn newArgumentEncoderWithBufferIndex:0],he=[hfn newArgumentEncoderWithBufferIndex:0],fle=[ffn newArgumentEncoderWithBufferIndex:11],fhe=[ffn newArgumentEncoderWithBufferIndex:0];
        Check(le&&he&&fle&&fhe&&le.encodedLength==fle.encodedLength&&he.encodedLength==fhe.encodedLength&&le.alignment==fle.alignment&&he.alignment==fhe.alignment,"phase argument ABI mismatch");
        const auto make=[&](size_t n){return [dev newBufferWithLength:n options:MTLResourceStorageModeShared];};
        auto la=make(le.encodedLength),ha=make(he.encodedLength),ld=make(patches*cp*4),hd=make(ocp*4),inv=make(patches*cp*8);
        [le setArgumentBuffer:la offset:0];[le setBuffer:ld offset:0 atIndex:3];[he setArgumentBuffer:ha offset:0];[he setBuffer:hd offset:0 atIndex:5];
        for(uint32_t i=0;i<patches*cp;++i){static_cast<uint32_t*>(ld.contents)[i]=i*19+7;static_cast<uint32_t*>(inv.contents)[2*i]=i;static_cast<uint32_t*>(inv.contents)[2*i+1]=(i%7==4)?0xffffffffu:i*3;}
        for(uint32_t i=0;i<ocp;++i)static_cast<uint32_t*>(hd.contents)[i]=i*31+5;
        const std::array<size_t,6> lengths{size_t(patches*cp*8),size_t(patches*ocp*4),size_t(patches*ocp*4),size_t(patches*fc*4),size_t(patches*4),size_t(patches*fc*2)};
        std::array<std::vector<uint8_t>,6> reference;
        for(bool fused:{false,true}) {
            std::array<id<MTLBuffer>,6> b;for(size_t i=0;i<b.size();++i){b[i]=make(lengths[i]);std::memset(b[i].contents,i==3?0xff:0,lengths[i]);}
            uint32_t lpush=101,hpush=202,lsize=11,hsize=22;auto cb=[queue commandBuffer];auto enc=[cb computeCommandEncoder];
            const auto bindlocal=[&](NSUInteger a,NSUInteger p,NSUInteger z){[enc setBuffer:la offset:0 atIndex:a];[enc setBytes:&lpush length:4 atIndex:p];[enc setBytes:&lsize length:4 atIndex:z];[enc setBuffer:inv offset:0 atIndex:2];[enc useResource:ld usage:MTLResourceUsageRead];};
            if(!fused){[enc setComputePipelineState:lp];bindlocal(0,1,25);[enc setBuffer:b[0] offset:0 atIndex:3];[enc setBytes:&patches length:4 atIndex:7];[enc setBuffer:b[4] offset:0 atIndex:8];[enc dispatchThreads:MTLSizeMake(patches*cp,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];Metal::QuadPhaseBarrier(enc);}
            for(uint32_t phase=0;phase<(readback?2u:1u);++phase){const bool merge=fused&&phase==0;[enc setComputePipelineState:merge?fp:hp];[enc setBuffer:ha offset:0 atIndex:0];[enc setBytes:&hpush length:4 atIndex:1];[enc setBytes:&hsize length:4 atIndex:25];[enc useResource:hd usage:MTLResourceUsageRead];if(merge)bindlocal(11,12,26);[enc setBuffer:b[0] offset:0 atIndex:3];[enc setBuffer:b[1] offset:0 atIndex:4];[enc setBuffer:b[2] offset:0 atIndex:5];[enc setBuffer:b[3] offset:0 atIndex:6];[enc setBytes:&patches length:4 atIndex:7];[enc setBuffer:b[4] offset:0 atIndex:8];if(readback)[enc setBytes:&phase length:4 atIndex:9];[enc setBuffer:b[5] offset:0 atIndex:10];[enc dispatchThreadgroups:MTLSizeMake(patches,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];if(readback&&phase==0)Metal::QuadPhaseBarrier(enc);}
            [enc endEncoding];[cb commit];[cb waitUntilCompleted];Check(cb.status==MTLCommandBufferStatusCompleted,"phase fusion GPU command failed");
            for(size_t i=0;i<b.size();++i){auto bytes=static_cast<const uint8_t*>(b[i].contents);if(!fused)reference[i].assign(bytes,bytes+lengths[i]);else Check(!std::memcmp(reference[i].data(),bytes,lengths[i]),"fused phase result differs");}
            auto* fault=static_cast<const uint32_t*>(b[4].contents);Check(fault[0]==0&&fault[2]==0&&fault[5]==NativeTessellationFactorFault&&fault[6]==1,"phase fault semantics changed");
            const auto* packed=static_cast<const uint16_t*>(b[5].contents);for(uint32_t p=0;p<patches;++p)for(uint32_t i=0;i<fc;++i)Check(packed[p*fc+i]==((p==2||p==5||p==6)?0u:0x4000u),"phase packed factors wrong");
        }
        ++cases;
    }
    std::printf("PASS: fused LS/HS %u GPU cases, six exact scratch buffers, independent argument layouts, 1..32 input CP, triangles/quads, ordered subgroup replay and fault bits\n",cases);
}

// The game can emit negative outer factors intentionally. Check all factor
// slots, both native domains, neighboring patch isolation and four partition
// modes, without depending on captured guest resources.
static void TestFiniteFactorSemantics(id<MTLDevice> dev,id<MTLCommandQueue> queue) {
    using namespace Libs::Graphics;
    using namespace Libs::Graphics::Metal;
    constexpr uint32_t width=128,height=16,patches=16;
    const char* msl=R"MSL(
#include <metal_stdlib>
using namespace metal;
struct V {float4 pos [[position]];float4 color;};
inline V tile(float2 xy,uint p){V v;v.pos=float4(-1.0f+(float(p)+xy.x)/8.0f,xy.y*2.0f-1.0f,0,1);v.color=float4(1,float(p+1)/255.0f,0,1);return v;}
[[patch(quad,4)]] vertex V factor_quad(float2 uv [[position_in_patch]],uint p [[patch_id]]){return tile(uv,p);}
[[patch(triangle,3)]] vertex V factor_tri(float3 uv [[position_in_patch]],uint p [[patch_id]]){return tile(uv.x*float2(0,0)+uv.y*float2(1,0)+uv.z*float2(0.5f,1),p);}
fragment float4 factor_frag(V v [[stage_in]]){return v.color;}
)MSL";
    NSError* err=nil;auto lib=[dev newLibraryWithSource:[NSString stringWithUTF8String:msl] options:nil error:&err];if(!lib)std::fprintf(stderr,"%s\n",err.localizedDescription.UTF8String);Check(lib!=nil,"factor semantics shader compile failed");
    auto td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:width height:height mipmapped:NO];td.storageMode=MTLStorageModeShared;td.usage=MTLTextureUsageRenderTarget;auto target=[dev newTextureWithDescriptor:td];Check(target!=nil,"factor semantics target failed");
    const auto F=[](float v){return std::bit_cast<uint32_t>(v);};
    for(uint32_t domain:{1u,2u}) {
        const uint32_t edges=domain==1?3:4,fc=edges+(domain==1?1:2),cp=domain==1?3:4;
        std::vector<uint32_t> words(patches*fc,F(2.f)),expected_fault(patches),expected_cull(patches);
        const auto set=[&](uint32_t p,uint32_t slot,uint32_t value){words[p*fc+slot]=value;};
        // p0 normal; p1 exact observed negative value; p2..5 edge culls.
        if(domain==2){const uint32_t actual[]{0x3ef6666au,0xba62d44du,0x3eff8253u,0x3ef6e49au,0x3e767330u,0x3efaf45fu};std::copy_n(actual,6,words.data()+fc);}
        else set(1,1,0xba62d44du);
        expected_cull[1]=1;
        for(uint32_t j=0;j<edges;++j){set(2+j,j,F(j%2?-0.f:-1.f));expected_cull[2+j]=1;}
        // p6 negative inside, p7 positive f32 subnormal, p8 huge finite,
        // p9 positive below one, p10..12 genuine nonfinite faults,
        // p13 previous producer fault even though its edge is negative,
        // p14 positive zero edge and p15 zero inside.
        for(uint32_t j=edges;j<fc;++j)set(6,j,F(-3.f));
        set(7,0,1u);set(7,edges,0x33000000u);
        set(8,0,0x7f7fffffu);set(8,edges,F(65.f));
        for(uint32_t j=0;j<fc;++j)set(9,j,F(0.25f));
        set(10,0,0x7fc00000u);set(11,edges,0x7f800000u);set(12,0,0xff800000u);
        for(uint32_t j=10;j<=12;++j)expected_fault[j]=NativeTessellationFactorFault;
        set(13,0,F(-1.f));expected_fault[13]=NativeTessellationControlLoopFault;
        set(14,edges-1,F(0.f));expected_cull[14]=1;
        set(15,edges,F(0.f));
        auto raw=[dev newBufferWithBytes:words.data() length:words.size()*4 options:MTLResourceStorageModeShared];auto packed=[dev newBufferWithLength:words.size()*2 options:MTLResourceStorageModeShared];auto fault=[dev newBufferWithLength:patches*4 options:MTLResourceStorageModeShared];
        Check(raw && packed && fault,"factor semantics scratch allocation failed");
        auto fp=NewPatchFactorPipeline(dev,&err,fc);Check(fp!=nil,"factor semantics packer compile failed");
        // Exercise the actual no-readback wrapper with independent factor
        // writers and inactive lanes returning early from the original HS.
        std::string fused_source=R"MSL(#include <metal_stdlib>
using namespace metal;
struct KytyArgumentBuffer { device uint* dummy [[id(0)]]; };
struct PushData { uint ignored; };
kernel void main0(constant KytyArgumentBuffer& ab [[buffer(0)]], constant PushData& pc_data [[buffer(1)]], constant uint* sizes [[buffer(25)]], device const uint* tess_local [[buffer(3)]], device uint* tess_control [[buffer(4)]], device uint* tess_aux [[buffer(5)]], device uint* tess_factors [[buffer(6)]], constant uint& tess_count [[buffer(7)]], device atomic_uint* tess_fault [[buffer(8)]], uint tess_patch [[threadgroup_position_in_grid]], uint liid [[thread_index_in_threadgroup]]) {
    if(tess_patch>=tess_count || liid>=FACTOR_COUNT) return;
    tess_factors[tess_patch*FACTOR_COUNT+liid]=tess_local[tess_patch*FACTOR_COUNT+liid];
}
)MSL";
        fused_source="#define FACTOR_COUNT "+std::to_string(fc)+"u\n"+fused_source;
        Check(FuseNativePatchFactors(fused_source,fc,false,false),"no-readback wrapper not selected");
        auto flib=[dev newLibraryWithSource:[NSString stringWithUTF8String:fused_source.c_str()] options:nil error:&err];
        if(!flib)std::fprintf(stderr,"%s\n",err.localizedDescription.UTF8String);
        Check(flib!=nil,"fused factor library failed");
        auto ffn=[flib newFunctionWithName:@"main0"];auto fpipe=[dev newComputePipelineStateWithFunction:ffn error:&err];Check(fpipe!=nil,"fused factor pipeline failed");
        auto fused_raw=[dev newBufferWithLength:words.size()*4 options:MTLResourceStorageModeShared];
        auto fused_packed=[dev newBufferWithLength:words.size()*2 options:MTLResourceStorageModeShared];
        auto fused_fault=[dev newBufferWithLength:patches*4 options:MTLResourceStorageModeShared];
        auto arg=[ffn newArgumentEncoderWithBufferIndex:0];auto ab=[dev newBufferWithLength:std::max<NSUInteger>(8,arg.encodedLength) options:MTLResourceStorageModeShared];
        [arg setArgumentBuffer:ab offset:0];[arg setBuffer:fused_raw offset:0 atIndex:0];
        std::memset(fused_fault.contents,0,fused_fault.length);static_cast<uint32_t*>(fused_fault.contents)[13]=NativeTessellationControlLoopFault;
        std::fill_n(static_cast<uint32_t*>(fused_raw.contents),words.size(),0x7fc00000u);
        auto fc_cb=[queue commandBuffer];auto fe=[fc_cb computeCommandEncoder];[fe setComputePipelineState:fpipe];uint32_t push[32]{},sizes[64]{};
        [fe setBuffer:ab offset:0 atIndex:0];[fe setBytes:push length:sizeof(push) atIndex:1];[fe setBytes:sizes length:sizeof(sizes) atIndex:25];
        [fe setBuffer:raw offset:0 atIndex:3];[fe setBuffer:fused_raw offset:0 atIndex:4];[fe setBuffer:fused_raw offset:0 atIndex:5];[fe setBuffer:fused_raw offset:0 atIndex:6];[fe setBytes:&patches length:4 atIndex:7];[fe setBuffer:fused_fault offset:0 atIndex:8];[fe setBuffer:fused_packed offset:0 atIndex:10];
        [fe useResource:fused_raw usage:MTLResourceUsageRead|MTLResourceUsageWrite];[fe dispatchThreadgroups:MTLSizeMake(patches,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];[fe endEncoding];[fc_cb commit];[fc_cb waitUntilCompleted];Check(fc_cb.status==MTLCommandBufferStatusCompleted,"fused factor command failed");
        Check(!std::memcmp(fused_raw.contents,words.data(),words.size()*4),"fused raw factors differ");

        for(uint32_t partition=0;partition<4;++partition){
            std::memset(fault.contents,0,fault.length);static_cast<uint32_t*>(fault.contents)[13]=NativeTessellationControlLoopFault;
            auto pd=[MTLRenderPipelineDescriptor new];pd.vertexFunction=[lib newFunctionWithName:domain==1?@"factor_tri":@"factor_quad"];pd.fragmentFunction=[lib newFunctionWithName:@"factor_frag"];pd.colorAttachments[0].pixelFormat=MTLPixelFormatRGBA8Unorm;Check(ConfigurePatchPipeline(pd,pd.vertexFunction,2,partition),"factor semantics pipeline config failed");auto rp=[dev newRenderPipelineStateWithDescriptor:pd error:&err];Check(rp!=nil,"factor semantics pipeline failed");
            auto cb=[queue commandBuffer];auto enc=[cb computeCommandEncoder];EncodeQuadFactors(enc,fp,raw,packed,fault,patches);[enc endEncoding];
            auto pass=[MTLRenderPassDescriptor renderPassDescriptor];pass.colorAttachments[0].texture=target;pass.colorAttachments[0].loadAction=MTLLoadActionClear;pass.colorAttachments[0].storeAction=MTLStoreActionStore;
            auto draw=[cb renderCommandEncoderWithDescriptor:pass];[draw setRenderPipelineState:rp];[draw setTessellationFactorBuffer:packed offset:0 instanceStride:0];[draw drawPatches:cp patchStart:0 patchCount:patches patchIndexBuffer:nil patchIndexBufferOffset:0 instanceCount:1 baseInstance:0];[draw endEncoding];[cb commit];[cb waitUntilCompleted];Check(cb.status==MTLCommandBufferStatusCompleted,"factor semantics GPU command failed");
            Check(!std::memcmp(fused_packed.contents,packed.contents,words.size()*2) && !std::memcmp(fused_fault.contents,fault.contents,patches*4),"fused factors or faults differ from separate dispatch");
            Check(!std::memcmp(raw.contents,words.data(),words.size()*4),"raw factor diagnostics mutated");const auto* flags=static_cast<const uint32_t*>(fault.contents);const auto* half=static_cast<const uint16_t*>(packed.contents);
            std::array<uint8_t,width*height*4> pixels{};[target getBytes:pixels.data() bytesPerRow:width*4 fromRegion:MTLRegionMake2D(0,0,width,height) mipmapLevel:0];
            for(uint32_t p=0;p<patches;++p){
                Check(flags[p]==expected_fault[p],"finite factor misclassified or producer fault lost");const bool culled=expected_cull[p]||expected_fault[p];
                for(uint32_t j=0;j<fc;++j){const auto value=std::bit_cast<float>(words[p*fc+j]);const auto expected=culled?0u:std::bit_cast<uint16_t>(static_cast<_Float16>(std::clamp(value,1.f,64.f)));Check(half[p*fc+j]==expected,"factor normalization differs from reference");}
                const auto* pixel=pixels.data()+(8*width+p*8+4)*4;Check(pixel[0]==(culled?0:255) && pixel[1]==(culled?0:p+1),"finite factor discard/render pixel mismatch");
                if(domain==2 && !expected_fault[p]){MTLQuadTessellationFactorsHalf host{};std::string why;Check(PackQuadFactors({words.data()+p*fc,fc},{&host,1},why),"CPU finite factor normalization rejected");Check(!std::memcmp(&host,half+p*fc,sizeof(host)),"CPU/GPU factor normalization mismatch");}
            }
        }
    }
    std::puts("PASS: 128 native triangle/quad factor cases over four partition modes; observed negative edge, signed zero, negative inside, tiny/large finite values, nonfinite and producer faults; exact pixels, fused/separate factors and CPU/GPU packing");
}

static void TestPatchTypedImageRead(id<MTLDevice> dev,id<MTLCommandQueue> queue) {
    using namespace Libs::Graphics::Metal;
    const char* msl=R"MSL(
#include <metal_stdlib>
using namespace metal;
struct A{texture2d_array<uint> u [[id(64)]];texture2d_array<int> s [[id(65)]];};
struct V{float4 p [[position]];float4 c;};
[[patch(quad,4)]] vertex V evaluate(constant A& a [[buffer(0)]],float2 uv [[position_in_patch]]) {V v;v.p=float4(uv*2-1,0,1);v.c=float4(float(a.u.read(uint2(0),1,0).x)/255.f,float(-a.s.read(uint2(0),1,0).x)/255.f,0,1);return v;}
fragment float4 color(V v [[stage_in]]){return v.c;}
)MSL";
    NSError* error=nil;auto lib=[dev newLibraryWithSource:[NSString stringWithUTF8String:msl] options:nil error:&error];Check(lib!=nil,"typed patch image shader failed");
    auto td=[MTLTextureDescriptor new];td.textureType=MTLTextureType2DArray;td.width=1;td.height=1;td.arrayLength=2;td.storageMode=MTLStorageModeShared;td.usage=MTLTextureUsageShaderRead;td.pixelFormat=MTLPixelFormatR32Uint;auto u=[dev newTextureWithDescriptor:td];td.pixelFormat=MTLPixelFormatR32Sint;auto s=[dev newTextureWithDescriptor:td];Check(u&&s,"typed array allocation failed");
    const uint32_t pos=87;const int32_t neg=-123;
    [u replaceRegion:MTLRegionMake2D(0,0,1,1) mipmapLevel:0 slice:1 withBytes:&pos bytesPerRow:4 bytesPerImage:4];[s replaceRegion:MTLRegionMake2D(0,0,1,1) mipmapLevel:0 slice:1 withBytes:&neg bytesPerRow:4 bytesPerImage:4];
    Check(PatchTextureNumeric(u.pixelFormat)==PatchSampleNumeric::Uint&&PatchTextureNumeric(s.pixelFormat)==PatchSampleNumeric::Sint&&PatchTextureNumeric(MTLPixelFormatR32Float)==PatchSampleNumeric::Float&&PatchTextureNumeric(MTLPixelFormatInvalid)==PatchSampleNumeric::Invalid,"typed image classification wrong");
    auto v=[lib newFunctionWithName:@"evaluate"];auto ae=[v newArgumentEncoderWithBufferIndex:0];auto args=[dev newBufferWithLength:ae.encodedLength options:MTLResourceStorageModeShared];[ae setArgumentBuffer:args offset:0];[ae setTexture:u atIndex:64];[ae setTexture:s atIndex:65];
    auto pd=[MTLRenderPipelineDescriptor new];pd.vertexFunction=v;pd.fragmentFunction=[lib newFunctionWithName:@"color"];pd.colorAttachments[0].pixelFormat=MTLPixelFormatRGBA8Unorm;Check(ConfigurePatchPipeline(pd,v,2,2),"typed image patch config failed");auto pipeline=[dev newRenderPipelineStateWithDescriptor:pd error:&error];Check(pipeline!=nil,"typed image pipeline failed");
    auto target_desc=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:8 height:8 mipmapped:NO];target_desc.storageMode=MTLStorageModeShared;target_desc.usage=MTLTextureUsageRenderTarget;auto target=[dev newTextureWithDescriptor:target_desc];auto pass=[MTLRenderPassDescriptor renderPassDescriptor];pass.colorAttachments[0].texture=target;pass.colorAttachments[0].loadAction=MTLLoadActionClear;pass.colorAttachments[0].storeAction=MTLStoreActionStore;
    _Float16 levels[6]={2,2,2,2,2,2};auto factors=[dev newBufferWithBytes:levels length:sizeof(levels) options:MTLResourceStorageModeShared];auto cb=[queue commandBuffer];auto enc=[cb renderCommandEncoderWithDescriptor:pass];[enc setRenderPipelineState:pipeline];[enc setVertexBuffer:args offset:0 atIndex:0];[enc useResource:u usage:MTLResourceUsageRead|MTLResourceUsageSample stages:MTLRenderStageVertex];[enc useResource:s usage:MTLResourceUsageRead|MTLResourceUsageSample stages:MTLRenderStageVertex];[enc setTessellationFactorBuffer:factors offset:0 instanceStride:0];[enc drawPatches:4 patchStart:0 patchCount:1 patchIndexBuffer:nil patchIndexBufferOffset:0 instanceCount:1 baseInstance:0];[enc endEncoding];[cb commit];[cb waitUntilCompleted];uint8_t pixel[4]{};[target getBytes:pixel bytesPerRow:4 fromRegion:MTLRegionMake2D(4,4,1,1) mipmapLevel:0];Check(cb.status==MTLCommandBufferStatusCompleted&&pixel[0]==87&&pixel[1]==123,"typed patch array read wrong");puts("PASS: exact unsigned/signed array reads at native TES argument slots, format compatibility and GPU pixel");
}

int main(int argc,char** argv){@autoreleasepool{
    id<MTLDevice> dev=MTLCreateSystemDefaultDevice();Check(dev!=nil,"missing Metal device");
    NSError* error=nil;MTLCompileOptions* opts=[MTLCompileOptions new];
    id<MTLLibrary> lib=[dev newLibraryWithSource:[NSString stringWithUTF8String:source] options:opts error:&error];
    if(!lib)std::fprintf(stderr,"%s\n",error.localizedDescription.UTF8String);Check(lib!=nil,"patch MSL compile failed");
    auto local=Pipeline(dev,lib,@"prepare_local");auto control=Pipeline(dev,lib,@"prepare_control");
    MTLRenderPipelineDescriptor* pd=[MTLRenderPipelineDescriptor new];
    pd.vertexFunction=[lib newFunctionWithName:@"evaluate_patch"];pd.fragmentFunction=[lib newFunctionWithName:@"shade_patch"];
    pd.colorAttachments[0].pixelFormat=MTLPixelFormatRGBA8Unorm;
    id<MTLRenderPipelineState> pipelines[2];
    for (unsigned i=0; i<2; ++i) {
        Check(Libs::Graphics::Metal::ConfigureQuadPipeline(pd,pd.vertexFunction,3,2+i),"quad partition rejected");
        Check(pd.tessellationPartitionMode==(i==0 ? MTLTessellationPartitionModeFractionalOdd : MTLTessellationPartitionModeFractionalEven),"wrong Metal partition");
        pipelines[i]=[dev newRenderPipelineStateWithDescriptor:pd error:&error];
        Check(pipelines[i]!=nil,"quad render pipeline failed");
    }
    static_assert(sizeof(MTLQuadTessellationFactorsHalf)==12);
    const float seed[4]={-0.95f,0.0f,0.05f,0.0f};
    auto seeds=[dev newBufferWithBytes:seed length:sizeof(seed) options:MTLResourceStorageModeShared];
    auto ls=[dev newBufferWithLength:2*8 options:MTLResourceStorageModeShared];
    auto hs=[dev newBufferWithLength:2*4*48 options:MTLResourceStorageModeShared];
    auto aux=[dev newBufferWithLength:2*96 options:MTLResourceStorageModeShared];
    auto tf=[dev newBufferWithLength:2*sizeof(MTLQuadTessellationFactorsHalf) options:MTLResourceStorageModeShared];
    MTLTextureDescriptor* td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:64 height:32 mipmapped:NO];td.storageMode=MTLStorageModeShared;td.usage=MTLTextureUsageRenderTarget;
    id<MTLTexture> rt=[dev newTextureWithDescriptor:td];Check(rt!=nil,"target allocation failed");
    auto queue=[dev newCommandQueue];
    TestGenericPatchShapeMatrix();
    TestNativePatchMatrix(dev,queue);
    if(argc==2 && std::strcmp(argv[1],"--shape-only")==0)return 0;
    TestLargeQuadDraw(dev,queue);
    TestTrianglePatch(dev,queue);
    TestNativeSubgroupReplay(dev,queue);
    TestFusedPatchPhases(dev,queue);
    TestFiniteFactorSemantics(dev,queue);
    TestPatchTypedImageRead(dev,queue);
    auto packing=Libs::Graphics::Metal::NewQuadFactorPipeline(dev,&error);
    Check(packing!=nil,"quad factor packing pipeline failed");
    auto raw=[dev newBufferWithLength:12*sizeof(float) options:MTLResourceStorageModeShared];
    auto faults=[dev newBufferWithLength:2*sizeof(uint32_t) options:MTLResourceStorageModeShared];
    // Invalid writes and existing shader bounds faults must zero only their patch.
    const std::array<uint32_t,4> invalid{0x7fc00000u,0x7f800000u,0xff800000u,0x3f800000u};
    const std::array<float,6> valid{0x1p-24f,0.25f,1.f,1.75f,6.125f,64.0f};
    for (size_t i=0;i<invalid.size();++i) {
        auto words=static_cast<uint32_t*>(raw.contents);
        std::memcpy(words,valid.data(),sizeof(valid));
        std::copy_n(words,6,words+6);
        words[6+i%6]=invalid[i];
        auto flags=static_cast<uint32_t*>(faults.contents);
        flags[0]=0; flags[1]=i==invalid.size()-1 ? 2u : 0u;
        auto cmd=[queue commandBuffer];auto encoder=[cmd computeCommandEncoder];
        Libs::Graphics::Metal::EncodeQuadFactors(encoder,packing,raw,tf,faults,2);
        [encoder endEncoding];[cmd commit];[cmd waitUntilCompleted];
        Check(cmd.status==MTLCommandBufferStatusCompleted,"factor packing GPU command failed");
        Check(flags[0]==0 && flags[1]==(i==invalid.size()-1 ? 2u : 0x80000000u),"factor fault isolation failed");
        auto halves=static_cast<uint16_t*>(tf.contents);
        for (size_t j=0;j<6;++j) {
            Check(halves[j]==std::bit_cast<uint16_t>(static_cast<_Float16>(std::clamp(valid[j],1.f,64.f))),"factor differs from CPU conversion");
            Check(halves[6+j]==0,"faulted patch escaped culling");
        }
    }
    // The factor packer must preserve the exact producing stage and keep
    // independent causes distinguishable when both faults are present.
    for(uint32_t prior:{Libs::Graphics::NativeTessellationLocalLoopFault,Libs::Graphics::NativeTessellationControlLoopFault})for(bool bad:{false,true}) {
        auto* words=static_cast<uint32_t*>(raw.contents);std::memcpy(words,valid.data(),sizeof(valid));std::copy_n(words,6,words+6);if(bad)words[11]=0x7fc00000u;
        auto* flags=static_cast<uint32_t*>(faults.contents);flags[0]=0;flags[1]=prior;
        auto cb=[queue commandBuffer];auto enc=[cb computeCommandEncoder];Libs::Graphics::Metal::EncodeQuadFactors(enc,packing,raw,tf,faults,2);[enc endEncoding];[cb commit];[cb waitUntilCompleted];
        Check(cb.status==MTLCommandBufferStatusCompleted && flags[0]==0 && flags[1]==(prior|(bad?Libs::Graphics::NativeTessellationFactorFault:0u)),"loop/factor diagnosis collapsed");
        const auto* halves=static_cast<const uint16_t*>(tf.contents);for(unsigned j=0;j<6;++j)Check(halves[6+j]==0,"producer loop fault escaped culling");
    }
    std::puts("PASS: independent LS/HS iteration faults and combined factor fault preserved by real GPU packer");
    std::memset(faults.contents,0,faults.length);
    std::array<std::array<uint8_t,64*32*4>,4> reference{};
    for(unsigned mode=0;mode<2;++mode)for(unsigned test=0;test<4;++test){
        float factors[2]={3.0f,test%2==0?3.0f:0.0f};
        auto cb=[queue commandBuffer];auto enc=[cb computeCommandEncoder];
        [enc setComputePipelineState:local];[enc setBuffer:seeds offset:0 atIndex:0];[enc setBuffer:ls offset:0 atIndex:1];
        [enc dispatchThreads:MTLSizeMake(2,1,1) threadsPerThreadgroup:MTLSizeMake(2,1,1)];
        if(mode)Libs::Graphics::Metal::QuadPhaseBarrier(enc);else {[enc endEncoding];enc=[cb computeCommandEncoder];}
        [enc setComputePipelineState:control];[enc setBuffer:ls offset:0 atIndex:0];[enc setBuffer:hs offset:0 atIndex:1];
        [enc setBuffer:aux offset:0 atIndex:2];[enc setBuffer:raw offset:0 atIndex:3];[enc setBytes:factors length:sizeof(factors) atIndex:4];
        [enc dispatchThreads:MTLSizeMake(8,1,1) threadsPerThreadgroup:MTLSizeMake(8,1,1)];
        if(mode)Libs::Graphics::Metal::QuadPhaseBarrier(enc);else {[enc endEncoding];enc=[cb computeCommandEncoder];}
        Libs::Graphics::Metal::EncodeQuadFactors(enc,packing,raw,tf,faults,2);
        [enc endEncoding];
        MTLRenderPassDescriptor* pass=[MTLRenderPassDescriptor renderPassDescriptor];pass.colorAttachments[0].texture=rt;
        pass.colorAttachments[0].loadAction=MTLLoadActionClear;pass.colorAttachments[0].clearColor=MTLClearColorMake(0,0,0,1);pass.colorAttachments[0].storeAction=MTLStoreActionStore;
        auto draw=[cb renderCommandEncoderWithDescriptor:pass];[draw setRenderPipelineState:pipelines[test/2]];[draw setCullMode:MTLCullModeNone];
        [draw setVertexBuffer:hs offset:0 atIndex:0];[draw setVertexBuffer:aux offset:0 atIndex:1];[draw setTessellationFactorBuffer:tf offset:0 instanceStride:0];
        [draw drawPatches:4 patchStart:0 patchCount:2 patchIndexBuffer:nil patchIndexBufferOffset:0 instanceCount:1 baseInstance:0];[draw endEncoding];[cb commit];[cb waitUntilCompleted];
        if(cb.status!=MTLCommandBufferStatusCompleted)std::fprintf(stderr,"%s\n",cb.error.localizedDescription.UTF8String);Check(cb.status==MTLCommandBufferStatusCompleted,"quad patch command failed");
        uint8_t pixels[64*32*4];[rt getBytes:pixels bytesPerRow:64*4 fromRegion:MTLRegionMake2D(0,0,64,32) mipmapLevel:0];
        if(mode)Check(std::memcmp(pixels,reference[test].data(),sizeof(pixels))==0,"batched phase changed pixels");
        else std::memcpy(reference[test].data(),pixels,sizeof(pixels));
        const uint8_t* a=pixels+(16*64+16)*4;const uint8_t* b=pixels+(16*64+48)*4;
        Check(a[0]==255 && a[1]==0 && a[2]==0,"left patch or storage mapping wrong");
        Check(b[0]==0 && b[1]==(test%2==0?255:0) && b[2]==0,"right patch identity or zero factor culling wrong");
        uint32_t* records=static_cast<uint32_t*>(hs.contents);auto* patch_data=static_cast<uint32_t*>(aux.contents);
        for(unsigned i=0;i<8;++i)Check(records[12*i+8]==i/4 && records[12*i+9]==i%4,"control stride or patch isolation wrong");
        for(unsigned p=0;p<2;++p)for(unsigned j=0;j<6;++j)Check(patch_data[24*p+j*4]==100*p+j,"patch auxiliary data overwritten");
        std::printf("Native quad patch test %u mode=%s: GPU local/control/evaluation, patch isolation, pixels and factor culling passed\n",test+1,mode?"batched":"separate");
    }
    using namespace Libs::Graphics::Metal;
    auto pool=std::make_shared<QuadScratchPool>(4096,8);
    auto lease=std::make_shared<QuadScratchLease>(pool);
    auto alloc=[&]{return [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];};
    auto buf=lease->Acquire(256,alloc);Check(buf!=nil,"pool allocation failed");
    auto gate=[dev newSharedEvent];auto first=[queue commandBuffer];auto second=[queue commandBuffer];
    auto blit=[first blitCommandEncoder];[blit fillBuffer:buf range:NSMakeRange(0,256) value:0x5a];[blit endEncoding];
    auto validated=std::make_shared<std::binary_semaphore>(0),finished=std::make_shared<std::binary_semaphore>(0);
    [first addCompletedHandler:^(id<MTLCommandBuffer> done){Check(done.status==MTLCommandBufferStatusCompleted,"pool producer failed");Check(static_cast<uint8_t*>(buf.contents)[0]==0x5a,"pool producer data lost");lease->Complete();validated->release();}];
    [second encodeWaitForEvent:gate value:1];auto dest=alloc();blit=[second blitCommandEncoder];[blit copyFromBuffer:buf sourceOffset:0 toBuffer:dest destinationOffset:0 size:256];[blit endEncoding];
    [second addCompletedHandler:^(id<MTLCommandBuffer> done){Check(done.status==MTLCommandBufferStatusCompleted,"pool consumer failed");Check(static_cast<uint8_t*>(dest.contents)[0]==0x5a,"scratch reused before consumer");lease->Complete();finished->release();}];
    [first commit];[second commit];validated->acquire();Check(pool->GetStats().count==0,"pool returned on producer completion alone");
    auto other=pool->Acquire(256,alloc);Check(other!=buf,"live scratch was recycled");
    gate.signaledValue=1;finished->acquire();Check(pool->GetStats().count==1,"pool did not recycle after both completions");
    auto reused=pool->Acquire(256,alloc);Check(reused==buf,"exact-size pool reuse failed");
    auto different=pool->Acquire(128,[&]{return [dev newBufferWithLength:128 options:MTLResourceStorageModeShared];});Check(different.length==128 && different!=buf,"pool size isolation failed");
    pool->Return({reused,other,different});Check(pool->GetStats().count==3,"pool count wrong");
    auto limited=std::make_shared<QuadScratchPool>(256,1);limited->Return({buf,other});Check(limited->GetStats().count==1 && limited->GetStats().bytes==256,"pool budget exceeded");
    std::puts("PASS: real GPU producer + gated consumer, exact-size reuse, no early recycling, bounded pool");
    // Larger backing is legal only for explicit record-sized scratch.
    // Reuse a 288-byte allocation for 256 logical bytes. The tail sentinel
    // must survive a real GPU consumer and the allocation stays leased.
    {
        auto near=std::make_shared<QuadScratchPool>(1024,8,true);
        auto big=[dev newBufferWithLength:288 options:MTLResourceStorageModeShared];
        std::memset(big.contents,0xa7,big.length);near->Return({big});
        auto hold=std::make_shared<QuadScratchLease>(near);
        auto reused=hold->Acquire(256,alloc);Check(reused==big&&near->GetStats().bytes==0,"near-fit capacity accounting");
        std::memset(reused.contents,0x25,256);
        auto unrelated=near->Acquire(256,alloc);Check(unrelated!=reused,"leased near-fit scratch reused early");
        auto cmd=[queue commandBuffer];auto blit=[cmd blitCommandEncoder];
        [blit fillBuffer:reused range:NSMakeRange(0,256) value:0x42];[blit endEncoding];
        [cmd commit];[cmd waitUntilCompleted];Check(cmd.status==MTLCommandBufferStatusCompleted,"near-fit GPU write");
        hold->Complete();Check(near->GetStats().count==0,"near-fit returned on first completion");
        const auto* b=static_cast<const uint8_t*>(reused.contents);for(unsigned i=0;i<288;++i)Check(b[i]==(i<256?0x42:0xa7),"near-fit logical span or tail modified");
        hold->Complete();Check(near->GetStats().bytes==288&&near->GetStats().count==1,"actual capacity not restored");
        auto too_large=near->Acquire(224,[&]{return [dev newBufferWithLength:224 options:MTLResourceStorageModeShared];});Check(too_large!=big&&too_large.length==224,"oversize near-fit reused");
        auto exact=near->Acquire(288,[&]{return [dev newBufferWithLength:288 options:MTLResourceStorageModeShared];});Check(exact==big,"exact capacity unavailable");
        std::puts("PASS: near-fit GPU logical span, tail sentinel, two-phase lifetime and exact capacity accounting");
    }
    // A stale scene fills all retained capacity. A new scene with much
    // larger per-patch records must replace completed stale buffers instead
    // of allocating on every draw. Compare both policies with the same
    // budget and exact GPU completion (including leased-buffer exclusion).
    for(bool replace:{false,true}) {
        constexpr size_t budget=65536;
        auto stale=std::make_shared<QuadScratchPool>(budget,128,true,replace);
        std::vector<id<MTLBuffer>> old;
        for(unsigned i=0;i<64;++i)old.push_back([dev newBufferWithLength:1024 options:MTLResourceStorageModeShared]);
        stale->Return(old);old.clear();
        const auto before=stale->GetStats();Check(before.bytes==budget,"scene-A pool setup");
        uint64_t wrong=0;
        auto start=std::chrono::steady_clock::now();
        for(unsigned i=0;i<64;++i) @autoreleasepool {
            QuadScratchLease hold(stale);
            auto b=hold.Acquire(4096,[&]{return [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];});
            auto c=hold.Acquire(8192,[&]{return [dev newBufferWithLength:8192 options:MTLResourceStorageModeShared];});
            Check(b&&c&&b!=c,"scene-B aliased scratch");
            auto cb=[queue commandBuffer];auto e=[cb blitCommandEncoder];[e fillBuffer:b range:NSMakeRange(0,4096) value:uint8_t(i)];[e fillBuffer:c range:NSMakeRange(0,8192) value:uint8_t(255-i)];[e endEncoding];[cb commit];[cb waitUntilCompleted];Check(cb.status==MTLCommandBufferStatusCompleted,"replacement GPU command failed");
            for(size_t j=0;j<4096;++j)wrong+=static_cast<uint8_t*>(b.contents)[j]!=i;
            for(size_t j=0;j<8192;++j)wrong+=static_cast<uint8_t*>(c.contents)[j]!=255-i;
            hold.Complete();hold.Complete();
            Check(stale->GetStats().bytes<=budget,"replacement exceeded retained budget");
        }
        const auto st=stale->GetStats();Check(!wrong&&st.hits==(replace?126u:0u)&&st.misses==(replace?2u:128u)&&st.evictions==(replace?12u:0u),"scene-change replacement or accounting wrong");
        std::printf("PASS: scene-change scratch replace=%u hits=%llu misses=%llu evictions=%llu retained=%llu, exact GPU bytes; wall_ms=%.3f\n",unsigned(replace),(unsigned long long)st.hits,(unsigned long long)st.misses,(unsigned long long)st.evictions,(unsigned long long)st.bytes,std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count());
    }
    // Vary logical scratch sizes across successive completed batches, not
    // merely repeated requests of the same size. Compare the bounded pools.
    for(bool near:{false,true}) {
        auto varied=std::make_shared<QuadScratchPool>(64ull<<20,4096,near);
        const auto start=std::chrono::steady_clock::now();
        for(unsigned i=0;i<4000;++i) @autoreleasepool {
            QuadScratchLease hold(varied);
            for(unsigned j=0;j<7;++j) {
                const size_t n=256u+(j+1u)*256u+(i*137u%16384u)*4u;
                auto b=hold.Acquire(n,[&]{return [dev newBufferWithLength:n options:MTLResourceStorageModeShared];});
                Check(b&&b.length>=n,"undersized scratch");std::memset(b.contents,0,n);
            }
            hold.Complete();hold.Complete();
        }
        auto st=varied->GetStats();Check(st.hits+st.misses==28000&&st.bytes<=64ull<<20,"varied scratch accounting");
        std::printf("Varied scratch near=%d draws=4000 ms=%.3f hits=%llu misses=%llu retained_bytes=%llu\n",int(near),std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count(),(unsigned long long)st.hits,(unsigned long long)st.misses,(unsigned long long)st.bytes);
    }

    // Bind the same cached encoder to distinct argument/SRT allocations,
    // encode all dispatches before submitting, then verify the GPU sees each
    // original argument value. Exercise both compute and render consumers.
    const char* arg_source=R"msl(
#include <metal_stdlib>
using namespace metal;
struct A { device const uint* words [[id(0)]]; device const uint* srt [[id(160)]]; };
kernel void read_a(constant A& a [[buffer(0)]],device uint* out [[buffer(1)]],constant uint& i [[buffer(2)]]){out[i]=a.words[0]+a.srt[0];}
struct V{float4 pos [[position]];uint value [[flat]];};
vertex V read_v(constant A& a [[buffer(0)]],uint id [[vertex_id]]){V v;v.pos=float4(id==1?3.0f:-1.0f,id==2?3.0f:-1.0f,0,1);v.value=a.words[0]+a.srt[0];return v;}
fragment float4 read_p(V v [[stage_in]]){return float4(float(v.value)/255.0f,0,0,1);}
)msl";
    auto arglib=[dev newLibraryWithSource:[NSString stringWithUTF8String:arg_source] options:nil error:&error];
    if(!arglib)std::fprintf(stderr,"%s\n",error.localizedDescription.UTF8String);Check(arglib!=nil,"binding test MSL failed");
    auto afn=[arglib newFunctionWithName:@"read_a"],vfn=[arglib newFunctionWithName:@"read_v"];
    auto apipe=[dev newComputePipelineStateWithFunction:afn error:&error];Check(apipe!=nil,"binding test compute pipeline failed");
    auto rd=[MTLRenderPipelineDescriptor new];rd.vertexFunction=vfn;rd.fragmentFunction=[arglib newFunctionWithName:@"read_p"];rd.colorAttachments[0].pixelFormat=MTLPixelFormatRGBA8Unorm;
    auto rpipe=[dev newRenderPipelineStateWithDescriptor:rd error:&error];Check(rpipe!=nil,"binding test render pipeline failed");
    auto argpool=std::make_shared<QuadScratchPool>();QuadArgumentEncoderCache cache;
    auto make_owned=[&](QuadScratchLease& l,size_t n){return l.Acquire(n,[&]{return [dev newBufferWithLength:n options:MTLResourceStorageModeShared];});};
    for(unsigned round=0;round<2;++round) {
        auto hold=std::make_shared<QuadScratchLease>(argpool);auto cmd=[queue commandBuffer];auto enc=[cmd computeCommandEncoder];
        auto out=[dev newBufferWithLength:16 options:MTLResourceStorageModeShared];[enc setComputePipelineState:apipe];
        for(uint32_t i=0;i<4;++i){auto ae=cache.Get(afn);auto a=make_owned(*hold,ae.encodedLength),v=make_owned(*hold,4),flat=make_owned(*hold,4);
            std::memset(a.contents,0,a.length);*static_cast<uint32_t*>(v.contents)=i+round*20;*static_cast<uint32_t*>(flat.contents)=100+i;
            [ae setArgumentBuffer:a offset:0];[ae setBuffer:v offset:0 atIndex:0];[ae setBuffer:flat offset:0 atIndex:160];
            [enc setBuffer:a offset:0 atIndex:0];[enc setBuffer:out offset:0 atIndex:1];[enc setBytes:&i length:4 atIndex:2];[enc useResource:v usage:MTLResourceUsageRead];[enc useResource:flat usage:MTLResourceUsageRead];[enc dispatchThreads:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];}
        [enc endEncoding];
        auto ae=cache.Get(vfn);auto a=make_owned(*hold,ae.encodedLength),v=make_owned(*hold,4),flat=make_owned(*hold,4);
        std::memset(a.contents,0,a.length);*static_cast<uint32_t*>(v.contents)=17+round;*static_cast<uint32_t*>(flat.contents)=25;
        [ae setArgumentBuffer:a offset:0];[ae setBuffer:v offset:0 atIndex:0];[ae setBuffer:flat offset:0 atIndex:160];
        auto rp=[MTLRenderPassDescriptor renderPassDescriptor];rp.colorAttachments[0].texture=rt;rp.colorAttachments[0].loadAction=MTLLoadActionClear;rp.colorAttachments[0].storeAction=MTLStoreActionStore;
        auto draw=[cmd renderCommandEncoderWithDescriptor:rp];[draw setRenderPipelineState:rpipe];[draw setVertexBuffer:a offset:0 atIndex:0];[draw useResource:v usage:MTLResourceUsageRead stages:MTLRenderStageVertex];[draw useResource:flat usage:MTLResourceUsageRead stages:MTLRenderStageVertex];[draw drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];[draw endEncoding];
        [cmd commit];[cmd waitUntilCompleted];Check(cmd.status==MTLCommandBufferStatusCompleted,"cached binding GPU command failed");
        auto* words=static_cast<uint32_t*>(out.contents);for(unsigned i=0;i<4;++i)Check(words[i]==100+round*20+i*2,"argument encoder rebinding modified earlier dispatch");
        uint8_t px[4];[rt getBytes:px bytesPerRow:4 fromRegion:MTLRegionMake2D(16,16,1,1) mipmapLevel:0];Check(px[0]==42+round,"cached argument vertex binding lost");
        hold->Complete();hold->Complete();
    }
    Check(cache.Hits()>=6 && argpool->GetStats().hits==15,"argument encoder or stage allocation cache not used");
    std::puts("PASS: cached exact-function encoders and leased arguments/SRT across compute+vertex, original values and pixels preserved");
    // CPU-side allocation/initialization work only; no claim about game FPS.
    const auto measure_bind=[&](bool reuse){
        auto bp=std::make_shared<QuadScratchPool>();QuadArgumentEncoderCache ec;auto start=std::chrono::steady_clock::now();
        for(unsigned i=0;i<4000;++i)@autoreleasepool {
            auto l=reuse?std::make_shared<QuadScratchLease>(bp):nullptr;
            for(auto fn:{afn,vfn,afn}) {auto ae=reuse?ec.Get(fn):[fn newArgumentEncoderWithBufferIndex:0];auto make=[&](size_t n){return [dev newBufferWithLength:n options:MTLResourceStorageModeShared];};
                auto a=l?l->Acquire(ae.encodedLength,[&]{return make(ae.encodedLength);}):make(ae.encodedLength);auto flat=l?l->Acquire(4,[&]{return make(4);}):make(4);
                std::memset(a.contents,0,a.length);*static_cast<uint32_t*>(flat.contents)=i;[ae setArgumentBuffer:a offset:0];[ae setBuffer:flat offset:0 atIndex:0];[ae setBuffer:flat offset:0 atIndex:160];}
            if(l){l->Complete();l->Complete();}
        }
        auto st=bp->GetStats();std::printf("Binding CPU fixture reuse=%d draws=4000 wall_ms=%.3f buffer_hits=%llu buffer_misses=%llu encoder_hits=%llu encoder_misses=%llu\n",int(reuse),std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count(),(unsigned long long)st.hits,(unsigned long long)st.misses,(unsigned long long)ec.Hits(),(unsigned long long)ec.Misses());
    };
    measure_bind(false);measure_bind(true);measure_bind(false);

    constexpr unsigned n=4000;
    const auto measure=[&](bool reuse){
        auto local_pool=std::make_shared<QuadScratchPool>();auto start=std::chrono::steady_clock::now();
        for(unsigned i=0;i<n;++i)@autoreleasepool {
            auto l=reuse?std::make_shared<QuadScratchLease>(local_pool):nullptr;
            std::array<id<MTLBuffer>,7> values;
            for(unsigned j=0;j<7;++j){const auto size=256u*(1+(i%16)+j);auto make=[&]{return [dev newBufferWithLength:size options:MTLResourceStorageModeShared];};values[j]=l?l->Acquire(size,make):make();std::memset(values[j].contents,0,size);}
            if(l){l->Complete();l->Complete();}
        }
        const auto st=local_pool->GetStats();std::printf("Scratch CPU fixture reuse=%d draws=%u wall_ms=%.3f hits=%llu misses=%llu\n",int(reuse),n,std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count(),(unsigned long long)st.hits,(unsigned long long)st.misses);
    };
    measure(false);measure(true);measure(false);
}}
