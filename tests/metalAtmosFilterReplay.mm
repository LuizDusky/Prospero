// Execute an exactly reconstructed captured spatial filter with modeled,
// bounded texture contents. Never materialize or distribute guest resources.
// The actual captured ABI and source are verified by shader_cfg_tests first.
#include <array>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

int main(int argc,char** argv) {
    if(argc!=2)return 1;
    @autoreleasepool {
        auto dev=MTLCreateSystemDefaultDevice();
        NSError* error=nil;
        auto source=[NSString stringWithContentsOfFile:[NSString stringWithUTF8String:argv[1]] encoding:NSUTF8StringEncoding error:&error];
        if(!source||!dev)return 2;
        auto opts=[MTLCompileOptions new];opts.languageVersion=MTLLanguageVersion3_0;
        opts.mathMode=MTLMathModeSafe;opts.mathFloatingPointFunctions=MTLMathFloatingPointFunctionsPrecise;
        auto lib=[dev newLibraryWithSource:source options:opts error:&error];
        if(!lib){std::fprintf(stderr,"%s\n",error.localizedDescription.UTF8String);return 3;}
        auto fn=[lib newFunctionWithName:@"main0"];
        auto pipeline=[dev newComputePipelineStateWithFunction:fn error:&error];
        if(!pipeline||pipeline.maxTotalThreadsPerThreadgroup<32)return 4;
        constexpr unsigned w=120,h=67,d=128;
        constexpr size_t count=size_t(w)*h*d;
        auto desc=[MTLTextureDescriptor new];desc.textureType=MTLTextureType3D;desc.width=w;desc.height=h;desc.depth=d;
        desc.mipmapLevelCount=1;desc.pixelFormat=MTLPixelFormatRG11B10Float;
        desc.storageMode=MTLStorageModeShared;desc.usage=MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite|MTLTextureUsagePixelFormatView;
        auto input=[dev newTextureWithDescriptor:desc],output=[dev newTextureWithDescriptor:desc];
        auto view=[input newTextureViewWithPixelFormat:input.pixelFormat textureType:MTLTextureType3D levels:NSMakeRange(0,1) slices:NSMakeRange(0,1)
            swizzle:MTLTextureSwizzleChannelsMake(MTLTextureSwizzleBlue,MTLTextureSwizzleGreen,MTLTextureSwizzleRed,MTLTextureSwizzleOne)];
        if(!input||!output||!view)return 5;
        // Unsigned float bits, exact powers of two. Guest view reverses
        // channels; generated storage write inverts the same mapping.
        constexpr uint32_t color=(13u<<6)|((14u<<6)<<11)|((15u<<5)<<22);
        constexpr uint32_t marker=(30u*64+62u)|((30u*64+62u)<<11)|((30u*32+31u)<<22);
        constexpr uint32_t guard=(15u<<6)|((15u<<6)<<11)|((15u<<5)<<22);
        std::vector<uint32_t> data(count),actual(count,guard);
        for(unsigned z=0;z<d;++z)std::fill_n(data.data()+size_t(z)*w*h,size_t(w)*h,(z%2)?marker:color);
        const auto region=MTLRegionMake3D(0,0,0,w,h,d);
        [input replaceRegion:region mipmapLevel:0 slice:0 withBytes:data.data() bytesPerRow:w*4 bytesPerImage:w*h*4];
        [output replaceRegion:region mipmapLevel:0 slice:0 withBytes:actual.data() bytesPerRow:w*4 bytesPerImage:w*h*4];
        auto args=[fn newArgumentEncoderWithBufferIndex:0];
        auto ab=[dev newBufferWithLength:args.encodedLength options:MTLResourceStorageModeShared];
        auto srt=[dev newBufferWithLength:19*4 options:MTLResourceStorageModeShared];
        if(!args||!ab||!srt)return 6;
        std::memset(srt.contents,0,srt.length);auto words=static_cast<uint32_t*>(srt.contents);words[16]=w;words[17]=h;words[18]=d;
        std::memset(ab.contents,0,ab.length);
        [args setArgumentBuffer:ab offset:0];[args setTexture:view atIndex:64];[args setTexture:output atIndex:65];[args setBuffer:srt offset:0 atIndex:160];
        const std::array<uint32_t,32> push{};const std::array<uint32_t,128> sizes{};
        auto queue=[dev newCommandQueue];auto cb=[queue commandBuffer];auto enc=[cb computeCommandEncoder];
        [enc setComputePipelineState:pipeline];[enc setBuffer:ab offset:0 atIndex:0];
        [enc setBytes:push.data() length:sizeof(push) atIndex:1];[enc setBytes:sizes.data() length:sizeof(sizes) atIndex:25];
        [enc useResource:view usage:MTLResourceUsageRead];[enc useResource:output usage:MTLResourceUsageWrite];[enc useResource:srt usage:MTLResourceUsageRead];
        [enc dispatchThreadgroups:MTLSizeMake(30,17,32) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        [enc endEncoding];[cb commit];[cb waitUntilCompleted];
        if(cb.status!=MTLCommandBufferStatusCompleted){std::fprintf(stderr,"GPU error %s\n",cb.error.localizedDescription.UTF8String);return 7;}
        [output getBytes:actual.data() bytesPerRow:w*4 bytesPerImage:w*h*4 fromRegion:region mipmapLevel:0 slice:0];
        size_t wrong=0;for(size_t i=0;i<count;++i) {
            const uint32_t expected=((i/(w*h))%2)?0:color;
            if(actual[i]!=expected) {if(wrong<8)std::fprintf(stderr,"mismatch x=%zu y=%zu z=%zu got=%08x expected=%08x\n",i%w,i/w%h,i/(w*h),actual[i],expected);++wrong;}
        }
        std::printf("Atmosphere spatial filter replay: %zu/%zu exact packed RGB voxels, %zu mismatches; alternating constant/marker slices, real 30x17x32 dispatch on 120x67x128 volume\n",count-wrong,count,wrong);
        return wrong?8:0;
    }
}
