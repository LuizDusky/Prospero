// Offline diagnostic for the first GT7 quad-patch shader triplet. The input
// MSL must come from shader_cfg_tests --tess-msl. All resource contents below
// are modeled, NOT captured game memory. Do not ship captured shader files.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include "graphics/host_gpu/metal/metalQuadTessellation.h"
#include "graphics/shader/recompiler/backend/msl/MslStageMetadata.h"
using namespace Libs::Graphics::Metal;

static void Check(bool ok,const char* msg){if(!ok){std::fprintf(stderr,"%s\n",msg);std::exit(1);}}
static uint32_t F(float x){return std::bit_cast<uint32_t>(x);}
static id<MTLLibrary> Library(id<MTLDevice> dev,NSString* code){NSError* err=nil;auto lib=[dev newLibraryWithSource:code options:nil error:&err];if(!lib)std::fprintf(stderr,"%s\n",err.localizedDescription.UTF8String);Check(lib!=nil,"Metal library compilation failed");return lib;}
static id<MTLComputePipelineState> Compute(id<MTLDevice> dev,id<MTLFunction> fn){NSError* err=nil;auto ps=[dev newComputePipelineStateWithFunction:fn error:&err];if(!ps)std::fprintf(stderr,"%s\n",err.localizedDescription.UTF8String);Check(ps!=nil,"Metal compute pipeline failed");return ps;}
static id<MTLBuffer> Buffer(id<MTLDevice> dev,size_t bytes,const void* data=nullptr){auto b=[dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];Check(b!=nil,"buffer allocation failed");if(data)std::memcpy(b.contents,data,bytes);else std::memset(b.contents,0,bytes);return b;}
struct Resources {
    id<MTLBuffer> ab, srt;
    std::array<id<MTLBuffer>,3> buffers{};
    uint32_t count=0;
    std::array<uint32_t,Libs::Graphics::ShaderRecompiler::Msl::TessStageMetadataWords> sizes{};
    void Init(id<MTLDevice> dev,id<MTLFunction> fn,std::initializer_list<id<MTLBuffer>> inputs,const uint32_t* flat){
        srt=Buffer(dev,32*4,flat);auto enc=[fn newArgumentEncoderWithBufferIndex:0];Check(enc!=nil,"argument encoder missing");
        ab=Buffer(dev,enc.encodedLength);[enc setArgumentBuffer:ab offset:0];
        for(auto b:inputs){buffers[count]=b;sizes[count]=static_cast<uint32_t>(b.length);[enc setBuffer:b offset:0 atIndex:count];++count;}
        [enc setBuffer:srt offset:0 atIndex:160];
    }
    void Bind(id<MTLComputeCommandEncoder> enc){uint32_t pc[32]{};[enc setBuffer:ab offset:0 atIndex:0];[enc setBytes:pc length:sizeof(pc) atIndex:1];[enc setBytes:sizes.data() length:sizeof(sizes) atIndex:25];for(uint32_t i=0;i<count;++i)[enc useResource:buffers[i] usage:MTLResourceUsageRead];[enc useResource:srt usage:MTLResourceUsageRead];}
    void Bind(id<MTLRenderCommandEncoder> enc){uint32_t pc[32]{};[enc setVertexBuffer:ab offset:0 atIndex:0];[enc setVertexBytes:pc length:sizeof(pc) atIndex:1];[enc setVertexBytes:sizes.data() length:sizeof(sizes) atIndex:25];for(uint32_t i=0;i<count;++i)[enc useResource:buffers[i] usage:MTLResourceUsageRead stages:MTLRenderStageVertex];[enc useResource:srt usage:MTLResourceUsageRead stages:MTLRenderStageVertex];}
};
static constexpr const char* helpers=R"MSL(
#include <metal_stdlib>
using namespace metal;
struct In { float4 param0 [[user(locn0)]]; float4 param2 [[user(locn2)]]; };
fragment float4 check_patch(In in [[stage_in]]) {
 if(!all(isfinite(in.param0)) || !isfinite(in.param2.x))return float4(0,0,1,1);
 return in.param2.x<1.5f?float4(1,0,0,1):float4(0,1,0,1);
}
)MSL";
int main(int argc,char** argv){@autoreleasepool{
 Check(argc==4,"usage: metalCapturedTessellationTests LS.metal HS.metal TES.metal");
 auto dev=MTLCreateSystemDefaultDevice();Check(dev!=nil,"missing Metal device");
 std::array<id<MTLFunction>,3> functions;
 for(int i=0;i<3;++i){NSError* err=nil;auto source=[NSString stringWithContentsOfFile:[NSString stringWithUTF8String:argv[i+1]] encoding:NSUTF8StringEncoding error:&err];Check(source!=nil,"missing generated MSL");functions[i]=[Library(dev,source) newFunctionWithName:@"main0"];Check(functions[i]!=nil,"main0 missing");}
 auto ls=Compute(dev,functions[0]);auto hs=Compute(dev,functions[1]);auto helper=Library(dev,[NSString stringWithUTF8String:helpers]);
 MTLRenderPipelineDescriptor* desc=[MTLRenderPipelineDescriptor new];desc.vertexFunction=functions[2];desc.fragmentFunction=[helper newFunctionWithName:@"check_patch"];
 desc.colorAttachments[0].pixelFormat=MTLPixelFormatRGBA8Unorm;Check(ConfigureQuadPipeline(desc,functions[2]),"shared quad pipeline configuration failed");
 NSError* err=nil;auto render=[dev newRenderPipelineStateWithDescriptor:desc error:&err];if(!render)std::fprintf(stderr,"%s\n",err.localizedDescription.UTF8String);Check(render!=nil,"TES render pipeline failed");
 constexpr uint32_t count=2, guard=0xdeadbeefu;
 uint32_t geometry[64]{};uint32_t material[32]{};uint32_t packed[32]{};
 std::array<std::array<uint32_t,40>,3> fixtures{};
 for(unsigned i=0;i<3;++i){std::string path=std::string(argv[i+1])+".fixture";auto* f=std::fopen(path.c_str(),"rb");Check(f!=nullptr,"materialized fixture missing");Check(std::fread(fixtures[i].data(),4,40,f)==40 && std::fgetc(f)==EOF,"invalid materialized fixture");std::fclose(f);}
 float corners[8];std::memcpy(corners,fixtures[1].data()+32,sizeof(corners));
 std::string plan_error;std::vector<QuadInvocation> invocations;
 const uint16_t input_indices[]={0,1};
 Check(BuildQuadInvocations(count,0,0,2,{reinterpret_cast<const uint8_t*>(input_indices),sizeof(input_indices)},invocations,plan_error),"indexed invocation plan failed");
 Check(invocations==std::vector<QuadInvocation>{{0,0},{1,0}},"indexed invocation order");
 std::vector<QuadInvocation> direct;
 Check(BuildQuadInvocations(2,7,3,0,{},direct,plan_error)&&direct==std::vector<QuadInvocation>{{7,3},{8,3}},"nonindexed offset plan");
 Check(!BuildQuadInvocations(2,-1,0,2,{reinterpret_cast<const uint8_t*>(input_indices),sizeof(input_indices)},direct,plan_error)&&direct.empty(),"negative index accepted");
 Check(!BuildQuadInvocations(2,UINT32_MAX,0,0,{},direct,plan_error),"overflow accepted");
 QuadScratchSizes scratch;
 Check(GetQuadScratchSizes(count,8,48,96,scratch)&&scratch.local==16&&scratch.control==384&&scratch.aux==192&&scratch.raw_factors==48&&scratch.faults==8,"scratch layout mismatch");
 Check(!GetQuadScratchSizes(MaxQuadPatches,32768,8192,32768,scratch),"scratch cap not enforced");
 Check(GetQuadScratchSizes(count,8,48,96,scratch),"scratch rebuild failed");
 for(unsigned p=0;p<count;++p){auto* v=geometry+p*32;float left=p==0?-0.95f:0.05f,right=left+0.9f;const float x[4]={right,left,left,right};const float y[4]={-0.9f,-0.9f,0.9f,0.9f};for(unsigned cp=0;cp<4;++cp){v[cp*4]=F(x[cp]);v[cp*4+1]=F(y[cp]);v[cp*4+2]=F(0.25f);}v[24]=F(0.0f);v[26]=F(0.0f);v[27]=F(float(p+1));v[28]=0;v[29]=F(1);v[30]=F(0);v[31]=F(0.5f);}
 material[5]=F(1);material[6]=F(0.25f);material[7]=F(0.75f);
 packed[0]=1u|(2u<<16);packed[1]=3u|(4u<<16);packed[2]=5u|(6u<<16);packed[3]=7u|(8u<<16);
 auto geom=Buffer(dev,sizeof(geometry),geometry),mat=Buffer(dev,sizeof(material),material),pk=Buffer(dev,sizeof(packed),packed),corner=Buffer(dev,sizeof(corners),corners);
 Resources lr,hr,er;lr.Init(dev,functions[0],{geom,mat},fixtures[0].data());hr.Init(dev,functions[1],{corner,geom,pk},fixtures[1].data());er.Init(dev,functions[2],{geom,mat},fixtures[2].data());
 auto inv=Buffer(dev,invocations.size()*sizeof(QuadInvocation),invocations.data());auto make_guarded=[&](size_t words){auto b=Buffer(dev,(words+4)*4);auto* data=static_cast<uint32_t*>(b.contents);for(size_t i=0;i<words+4;++i)data[i]=guard;return b;};
 auto local=make_guarded(scratch.local/4),control=make_guarded(scratch.control/4),aux=make_guarded(scratch.aux/4),raw=make_guarded(scratch.raw_factors/4),fault=Buffer(dev,scratch.faults);auto factors=Buffer(dev,count*sizeof(MTLQuadTessellationFactorsHalf));
 MTLTextureDescriptor* td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:64 height:32 mipmapped:NO];td.storageMode=MTLStorageModeShared;td.usage=MTLTextureUsageRenderTarget;auto rt=[dev newTextureWithDescriptor:td];Check(rt!=nil,"render target failed");
 auto queue=[dev newCommandQueue];auto cb=[queue commandBuffer];auto enc=[cb computeCommandEncoder];[enc setComputePipelineState:ls];lr.Bind(enc);[enc setBuffer:inv offset:0 atIndex:2];[enc setBuffer:local offset:0 atIndex:3];[enc setBytes:&count length:4 atIndex:7];[enc setBuffer:fault offset:0 atIndex:8];[enc dispatchThreads:MTLSizeMake(count,1,1) threadsPerThreadgroup:MTLSizeMake(count,1,1)];[enc endEncoding];
 enc=[cb computeCommandEncoder];[enc setComputePipelineState:hs];hr.Bind(enc);[enc setBuffer:local offset:0 atIndex:3];[enc setBuffer:control offset:0 atIndex:4];[enc setBuffer:aux offset:0 atIndex:5];[enc setBuffer:raw offset:0 atIndex:6];[enc setBytes:&count length:4 atIndex:7];[enc setBuffer:fault offset:0 atIndex:8];[enc dispatchThreadgroups:MTLSizeMake(count,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];[enc endEncoding];
 [cb commit];[cb waitUntilCompleted];Check(cb.status==MTLCommandBufferStatusCompleted,"quad preparation failed");
 Check(PackEqualQuadFactors({static_cast<const uint32_t*>(raw.contents),count*6},{static_cast<MTLQuadTessellationFactorsHalf*>(factors.contents),count},plan_error),"actual HS factors rejected");
 {std::array<uint32_t,6> bad{};bad.fill(F(1));bad[0]=F(2);MTLQuadTessellationFactorsHalf tmp{};
 Check(!PackEqualQuadFactors(bad,{&tmp,1},plan_error),"unequal factors accepted");
 bad.fill(F(65));Check(!PackEqualQuadFactors(bad,{&tmp,1},plan_error),"out-of-range factors accepted");
 bad.fill(F(0));Check(PackEqualQuadFactors(bad,{&tmp,1},plan_error)&&tmp.edgeTessellationFactor[0]==0,"zero factors not preserved");}
 cb=[queue commandBuffer];
 auto pass=[MTLRenderPassDescriptor renderPassDescriptor];pass.colorAttachments[0].texture=rt;pass.colorAttachments[0].loadAction=MTLLoadActionClear;pass.colorAttachments[0].clearColor=MTLClearColorMake(0,0,0,1);pass.colorAttachments[0].storeAction=MTLStoreActionStore;auto draw=[cb renderCommandEncoderWithDescriptor:pass];[draw setRenderPipelineState:render];[draw setCullMode:MTLCullModeNone];er.Bind(draw);[draw setVertexBuffer:control offset:0 atIndex:4];[draw setVertexBytes:&count length:4 atIndex:7];[draw setTessellationFactorBuffer:factors offset:0 instanceStride:0];[draw drawPatches:4 patchStart:0 patchCount:count patchIndexBuffer:nil patchIndexBufferOffset:0 instanceCount:1 baseInstance:0];[draw endEncoding];[cb commit];[cb waitUntilCompleted];if(cb.status!=MTLCommandBufferStatusCompleted)std::fprintf(stderr,"%s\n",cb.error.localizedDescription.UTF8String);Check(cb.status==MTLCommandBufferStatusCompleted,"captured patch dispatch failed");
 auto* l=static_cast<uint32_t*>(local.contents);auto* h=static_cast<uint32_t*>(control.contents);auto* a=static_cast<uint32_t*>(aux.contents);auto* f=static_cast<uint32_t*>(raw.contents);auto* faults=static_cast<uint32_t*>(fault.contents);
 for(unsigned p=0;p<count;++p){Check(faults[p]==0,"patch ABI bounds fault");Check(l[p*2]==F(float(p+1))&&l[p*2+1]==p,"captured LS output mismatch");for(unsigned cp=0;cp<4;++cp){auto* r=h+p*48+cp*12;auto* v=geometry+p*32+cp*4;const float u=corners[cp*2],w=corners[cp*2+1];const uint32_t expected[10]={v[0],v[1],v[2],F(1),F(1+3*u),F(2+4*w),F(5+7*u),F(6+8*w),F(float(p+1)),p};for(unsigned j=0;j<10;++j){if(r[j]!=expected[j])std::fprintf(stderr,"HS p=%u cp=%u word=%u actual=%08x expected=%08x\n",p,cp,j,r[j],expected[j]);Check(r[j]==expected[j],"captured HS record mismatch");}Check(r[10]==guard&&r[11]==guard,"control record padding overwritten");}for(unsigned j=0;j<24;++j)Check(a[p*24+j]==(j%4==0?F(1):guard),"captured auxiliary record mismatch");for(unsigned j=0;j<6;++j)Check(f[p*6+j]==F(1),"captured factor mismatch");}
 for(unsigned i=0;i<4;++i)Check(l[count*2+i]==guard&&h[count*48+i]==guard&&a[count*24+i]==guard&&f[count*6+i]==guard,"scratch buffer guard corrupted");
 std::puts("Captured LS/HS: 4 local DWORDs, 80 control DWORDs, 12 auxiliary writes, 12 factors; padding and guard words correct");
 uint8_t pixels[64*32*4];[rt getBytes:pixels bytesPerRow:64*4 fromRegion:MTLRegionMake2D(0,0,64,32) mipmapLevel:0];unsigned red=0,green=0,blue=0;for(unsigned i=0;i<64*32;++i){auto* px=pixels+4*i;red+=px[0]==255&&px[1]==0&&px[2]==0;green+=px[0]==0&&px[1]==255&&px[2]==0;blue+=px[2]==255;}std::printf("Captured TES: red=%u green=%u blue=%u pixels\n",red,green,blue);Check(red>600&&green>600&&blue==0,"captured TES output coverage invalid");const auto* left=pixels+(16*64+16)*4;const auto* right=pixels+(16*64+48)*4;Check(left[0]==255&&left[1]==0&&right[0]==0&&right[1]==255,"patch ID or TES position incorrect");
 std::puts("PASS: captured triplet executed end-to-end on Metal with modeled resources (not real circuit data)");
}}
