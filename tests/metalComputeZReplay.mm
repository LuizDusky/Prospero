// Execute the captured group-Z-indexed compute program with modeled SRT data.
// The three generated sources and their SRT files are produced by
// shader_cfg_tests --compute-z-replay; no captured game data is in this file.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static void Check(bool ok,const char* why){if(!ok){std::fprintf(stderr,"%s\n",why);std::exit(1);}}
static uint32_t F(float x){return std::bit_cast<uint32_t>(x);}
static id<MTLBuffer> Buffer(id<MTLDevice> dev,const void* data,size_t bytes) {
    auto b=[dev newBufferWithBytes:data length:bytes options:MTLResourceStorageModeShared];
    Check(b!=nil,"fixture buffer allocation failed");return b;
}
int main(int argc,char** argv){@autoreleasepool{
    Check(argc==2,"usage: metalComputeZReplay <generated MSL prefix>");
    auto dev=MTLCreateSystemDefaultDevice();Check(dev!=nil,"no Metal device");
    auto queue=[dev newCommandQueue];Check(queue!=nil,"no Metal queue");
    constexpr unsigned slabs=3,width=16,height=16,valid=8;
    std::array<id<MTLFunction>,slabs> fn;
    std::array<id<MTLComputePipelineState>,slabs> ps;
    std::array<std::array<uint32_t,33>,slabs> flat{};
    std::array<uint32_t,37*slabs> table;table.fill(F(1));
    for(unsigned z=0;z<slabs;++z) {
        const std::string path=std::string(argv[1])+"-"+std::to_string(z)+".metal";
        NSError* err=nil;auto src=[NSString stringWithContentsOfFile:[NSString stringWithUTF8String:path.c_str()] encoding:NSUTF8StringEncoding error:&err];
        Check(src!=nil,"missing generated MSL");
        auto lib=[dev newLibraryWithSource:src options:nil error:&err];
        if(!lib)std::fprintf(stderr,"%s\n",err.localizedDescription.UTF8String);Check(lib!=nil,"compute slab MSL failed");
        fn[z]=[lib newFunctionWithName:@"main0"];ps[z]=[dev newComputePipelineStateWithFunction:fn[z] error:&err];
        if(!ps[z])std::fprintf(stderr,"%s\n",err.localizedDescription.UTF8String);Check(ps[z]!=nil,"compute slab pipeline failed");
        auto* f=std::fopen((path+".srt").c_str(),"rb");Check(f!=nullptr,"missing materialized SRT");
        Check(std::fread(flat[z].data(),4,33,f)==33 && std::fgetc(f)==EOF,"invalid SRT fixture");std::fclose(f);
        // Same modeled 148-byte descriptor records used by the CPU materializer.
        std::copy_n(flat[z].data()+12,16,table.data()+z*37);
        std::copy_n(flat[z].data()+8,4,table.data()+z*37+16);
    }
    std::array<uint32_t,16> constants;constants.fill(F(1));
    auto tb=Buffer(dev,table.data(),sizeof(table)),cbuff=Buffer(dev,constants.data(),sizeof(constants));
    using Pixels=std::array<uint32_t,width*height*4>;
    std::array<std::array<Pixels,2>,slabs> reference{};
    constexpr uint32_t guard=0x42f68000u;
    for(unsigned trial=0;trial<2;++trial) for(unsigned step=0;step<slabs;++step) {
        const unsigned z=trial?slabs-1-step:step;
        std::array<uint32_t,64*16> input{};
        for(unsigned i=0;i<input.size();++i) input[i]=F((z+1.f)*(0.03125f+float(i%31)*0.00390625f));
        auto vb=Buffer(dev,input.data(),sizeof(input)),srt=Buffer(dev,flat[z].data(),sizeof(flat[z]));
        std::array<id<MTLTexture>,2> image;
        Pixels initial;initial.fill(guard);
        for(auto& tex:image) {
            auto desc=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float width:width height:height mipmapped:NO];
            desc.usage=MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite;desc.storageMode=MTLStorageModeShared;
            tex=[dev newTextureWithDescriptor:desc];Check(tex!=nil,"output image allocation failed");
            [tex replaceRegion:MTLRegionMake2D(0,0,width,height) mipmapLevel:0 withBytes:initial.data() bytesPerRow:width*16];
        }
        auto encoder=[fn[z] newArgumentEncoderWithBufferIndex:0];
        auto ab=[dev newBufferWithLength:encoder.encodedLength options:MTLResourceStorageModeShared];
        Check(ab!=nil,"argument buffer allocation failed");std::memset(ab.contents,0,ab.length);
        [encoder setArgumentBuffer:ab offset:0];[encoder setBuffer:tb offset:0 atIndex:0];
        [encoder setBuffer:cbuff offset:0 atIndex:1];[encoder setBuffer:vb offset:0 atIndex:2];
        [encoder setTexture:image[0] atIndex:64];[encoder setTexture:image[1] atIndex:65];[encoder setBuffer:srt offset:0 atIndex:160];
        uint32_t push[32]{};std::array<uint32_t,96> sizes{};sizes[0]=sizeof(table);sizes[1]=sizeof(constants);sizes[2]=sizeof(input);
        auto cmd=[queue commandBuffer];auto enc=[cmd computeCommandEncoder];
        [enc setComputePipelineState:ps[z]];[enc setBuffer:ab offset:0 atIndex:0];
        [enc setBytes:push length:sizeof(push) atIndex:1];[enc setBytes:sizes.data() length:sizeof(sizes) atIndex:25];
        for(auto b:{tb,cbuff,vb,srt})[enc useResource:b usage:MTLResourceUsageRead];
        for(auto tex:image)[enc useResource:tex usage:MTLResourceUsageRead|MTLResourceUsageWrite];
        // Model guest 8x8 wave64 as 32 host lanes; second X/Y groups must be
        // inactive for the 8x8 logical T# even though the host target is larger.
        [enc dispatchThreadgroups:MTLSizeMake(2,2,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        [enc endEncoding];[cmd commit];[cmd waitUntilCompleted];
        if(cmd.status!=MTLCommandBufferStatusCompleted)std::fprintf(stderr,"%s\n",cmd.error.localizedDescription.UTF8String);
        Check(cmd.status==MTLCommandBufferStatusCompleted,"compute slab GPU execution failed");
        for(unsigned i=0;i<2;++i){
            Pixels out{};
            [image[i] getBytes:out.data() bytesPerRow:width*16 fromRegion:MTLRegionMake2D(0,0,width,height) mipmapLevel:0];
            unsigned nonzero=0;
            for(unsigned y=0;y<height;++y)for(unsigned x=0;x<width;++x){
                const auto* px=out.data()+4*(y*width+x);
                if(x<valid && y<valid) {
                    Check(px[3]==0,"valid image pixel not written");
                    for(unsigned k=0;k<3;++k){
                        Check(std::isfinite(std::bit_cast<float>(px[k])),"nonfinite modeled output");
                        nonzero+=px[k]!=0;
                    }
                } else for(unsigned k=0;k<4;++k)Check(px[k]==guard,"out-of-bounds group wrote an image");
            }
            Check(nonzero>0,"empty image output");
            if(!trial)reference[z][i]=out;
            else Check(reference[z][i]==out,"slab results changed with dispatch order");
        }
        std::printf("Z=%u trial=%u: both images wrote 64 pixels, 192 untouched guards per image\n",z,trial);
    }
    Check(reference[0]!=reference[1] && reference[1]!=reference[2],"modeled slab inputs did not affect output");
    std::puts("PASS: three captured-code slabs; six real image outputs; order and bounds verified");
}}
