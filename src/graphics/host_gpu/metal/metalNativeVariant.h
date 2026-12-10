#pragma once
#include "graphics/shader/recompiler/ShaderRecompiler.h"
#include "graphics/shader/shaderCompiler.h"
#include <xxhash.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <span>
#include <vector>

namespace Libs::Graphics::Metal {
// Offline analysis/replay records, NOT executable cache entries. Explicit
// little-endian u32 fields, no raw structs, host pointers, user SGPR values,
// or live descriptor addresses. Replay must reproduce the emitted source
// fingerprint and native function key before a candidate can be accepted.
struct NativeVariant {
    static constexpr uint32_t Magic=0x5659544bu,Version=1,MaxWords=16u*1024u*1024u;
    ShaderType stage=ShaderType::Unknown;
    uint64_t guest=0,base=0,native=0,source_lo=0,source_hi=0;
    uint32_t source_bytes=0,wave=0,user_base=0,user_count=0,opt=0,flags=0,push=0;
    std::vector<uint32_t> state,code,back;
    ShaderRecompiler::IR::ResourceSpecialization spec;
    static NativeVariant Make(const ShaderRecompiler::CompileOptions& options,std::span<const uint32_t> code,
        std::span<const uint32_t> state,const ShaderRecompiler::IR::ResourceSpecialization& spec,
        uint32_t push,uint64_t base,uint64_t native,std::string_view source) {
        NativeVariant v;v.stage=options.stage;v.guest=options.shader_hash;v.base=base;v.native=native;
        const auto digest=XXH3_128bits(source.data(),source.size());v.source_lo=digest.low64;v.source_hi=digest.high64;v.source_bytes=static_cast<uint32_t>(source.size());
        v.wave=options.wave_size;v.user_base=options.user_data_base;v.user_count=static_cast<uint32_t>(options.user_data.size());
        v.opt=static_cast<uint32_t>(options.optimization_type);v.flags=uint32_t(options.metal_guest_address_space)|uint32_t(options.metal_device_coherence)<<1;v.push=push;
        v.state.assign(state.begin(),state.end());v.code.assign(code.begin(),code.end());v.back.assign(options.back_code.begin(),options.back_code.end());v.spec=spec;return v;
    }
    bool MatchesSource(std::string_view s) const {
        const auto h=XXH3_128bits(s.data(),s.size());return s.size()==source_bytes && h.low64==source_lo && h.high64==source_hi;
    }
    std::vector<uint32_t> Encode() const {
        if(code.empty() || code.size()>MaxWords/2 || back.size()>MaxWords/2 || state.size()>1024 || spec.buffers.size()>4096 || spec.images.size()>4096)return {};
        std::vector<uint32_t> w{Magic,Version,static_cast<uint32_t>(stage)};
        auto u64=[&](uint64_t x){w.push_back(uint32_t(x));w.push_back(uint32_t(x>>32));};
        for(auto x:{guest,base,native,source_lo,source_hi})u64(x);
        w.insert(w.end(),{source_bytes,wave,user_base,user_count,opt,flags,push,uint32_t(state.size()),uint32_t(spec.buffers.size()),uint32_t(spec.images.size()),uint32_t(code.size()),uint32_t(back.size())});
        w.insert(w.end(),state.begin(),state.end());
        for(const auto& b:spec.buffers)w.insert(w.end(),{b.packed_stride,uint32_t(b.descriptor_format),b.descriptor_swizzle,uint32_t(b.zero_stride_oob)});
        for(const auto& i:spec.images)w.insert(w.end(),{uint32_t(i.numeric_class),uint32_t(i.dimension),i.mip_count,uint32_t(i.conversion_format),i.shader_swizzle,i.indirect_root,i.indirect_mapping_offset,i.indirect_search_iterations,uint32_t(i.cube),uint32_t(i.fmask)});
        w.insert(w.end(),code.begin(),code.end());w.insert(w.end(),back.begin(),back.end());
        if(w.size()>MaxWords-2)return {};
        const auto checksum=XXH3_64bits(w.data(),w.size()*4);u64(checksum);return w;
    }
    static bool Decode(std::span<const uint32_t> w,NativeVariant& out) {
        constexpr size_t header=25;
        if(w.size()<header+3 || w.size()>MaxWords || w[0]!=Magic || w[1]!=Version)return false;
        const auto check=uint64_t(w[w.size()-2])|(uint64_t(w.back())<<32);
        if(check!=XXH3_64bits(w.data(),(w.size()-2)*4))return false;
        NativeVariant v;size_t at=2;auto u32=[&](){return w[at++];};auto u64=[&](){auto a=u32();return uint64_t(a)|(uint64_t(u32())<<32);};
        v.stage=static_cast<ShaderType>(u32());v.guest=u64();v.base=u64();v.native=u64();v.source_lo=u64();v.source_hi=u64();
        v.source_bytes=u32();v.wave=u32();v.user_base=u32();v.user_count=u32();v.opt=u32();v.flags=u32();v.push=u32();
        const auto ns=u32(),nb=u32(),ni=u32(),nc=u32(),nk=u32();
        if(at!=header || v.stage==ShaderType::Unknown || uint32_t(v.stage)>uint32_t(ShaderType::TessellationEvaluation) || !v.native || !v.source_bytes || (v.wave!=32 && v.wave!=64) || v.user_base>128 || v.user_count>64 || v.opt>2 || v.flags>3 || ns>1024 || nb>4096 || ni>4096 || !nc || nc>MaxWords/2 || nk>MaxWords/2 || uint64_t(header)+ns+4ull*nb+10ull*ni+nc+nk+2!=w.size())return false;
        v.state.assign(w.begin()+at,w.begin()+at+ns);at+=ns;
        for(uint32_t n=0;n<nb;++n){ShaderRecompiler::IR::ResourceSpecialization::Buffer b;b.packed_stride=u32();b.descriptor_format=static_cast<Prospero::BufferFormat>(u32());b.descriptor_swizzle=u32();auto flag=u32();if(flag>1)return false;b.zero_stride_oob=flag;v.spec.buffers.push_back(b);}
        for(uint32_t n=0;n<ni;++n){ShaderRecompiler::IR::ResourceSpecialization::Image i;i.numeric_class=static_cast<Prospero::TextureNumericClass>(u32());i.dimension=static_cast<ShaderRecompiler::Decoder::ImageDimension>(u32());i.mip_count=u32();i.conversion_format=static_cast<Prospero::BufferFormat>(u32());i.shader_swizzle=u32();i.indirect_root=u32();i.indirect_mapping_offset=u32();i.indirect_search_iterations=u32();auto c=u32(),f=u32();if(c>1||f>1)return false;i.cube=c;i.fmask=f;v.spec.images.push_back(i);}
        v.code.assign(w.begin()+at,w.begin()+at+nc);at+=nc;v.back.assign(w.begin()+at,w.begin()+at+nk);out=std::move(v);return true;
    }
    // Current replay coverage is PS/CS. Vertex and patch records retain the
    // full static key and specialization for analysis, but are not replayed
    // until their embedded-fetch and tessellation ABI reconstruction exists.
    bool Restore(ShaderPixelInputInfo& ps,ShaderComputeInputInfo& cs,ShaderRecompiler::CompileOptions& opts,std::array<uint32_t,64>& users) const {
        opts={};opts.stage=stage;opts.shader_hash=guest;opts.wave_size=wave;opts.user_data_base=user_base;opts.user_data=std::span(users).first(user_count);opts.back_code=back;
        opts.optimization_type=static_cast<Config::ShaderOptimizationType>(opt);opts.metal_guest_address_space=flags&1;opts.metal_device_coherence=flags&2;opts.dump_ir=false;opts.early_dump=false;
        if(stage==ShaderType::Pixel) {
            if(state.size()<40 || state[1]>32 || state.size()!=40+state[1])return false;
            ps={};ps.scratch_size_dwords=state[0];ps.input_num=state[1];ps.wave_size=state[2];ps.ps_system_input_base=state[3];ps.custom_interpolation_mask=state[4];ps.ps_perspective_center_vgpr=state[5];ps.ps_perspective_centroid_vgpr=state[6];
            bool* bits[]={&ps.ps_pos_x,&ps.ps_pos_y,&ps.ps_pos_z,&ps.ps_pos_w,&ps.ps_front_face,&ps.ps_ancillary,&ps.ps_no_perspective,&ps.ps_pixel_kill_enable,&ps.ps_depth_export_enable,&ps.ps_sample_mask_export_enable,&ps.ps_early_z,&ps.ps_sample_shading,&ps.ps_execute_on_noop,&ps.dual_source_blending,&ps.alpha_blend_source_remap};
            for(size_t i=0;i<std::size(bits);++i){if(state[7+i]>1)return false;*bits[i]=state[7+i]!=0;}
            for(size_t i=0;i<8;++i){if(state[22+i]>255 || state[30+i]>255)return false;ps.target_output_mode[i]=uint8_t(state[22+i]);ps.target_integer[i]=uint8_t(state[30+i]);ps.target_export_mapping[i].packed=uint8_t(state[38+i/4]>>(8*(i%4)));}
            std::copy(state.begin()+40,state.end(),ps.interpolator_settings);opts.input_info.pixel=&ps;
            std::vector<uint32_t> exact;BuildStageStaticKey(ps,exact);return exact==state && ps.wave_size==wave;
        }
        if(stage==ShaderType::Compute) {
            if(state.size()!=16 || state[8]>1 || state[10]>1 || state[12]>1 || state[14]>1 || state[15]>1)return false;
            cs={};cs.workgroup_register=static_cast<int>(state[0]);cs.wave_size=state[1]&255;cs.float_mode=uint8_t(state[1]>>8);cs.host_subgroup_size=state[2];cs.thread_ids_num=static_cast<int>(state[3]);cs.lds_size_dwords=state[4];cs.metal_threadgroup_limit_dwords=state[5];cs.fixed_group_z=state[6];cs.scratch_size_dwords=state[7];cs.dispatch_thread_dimensions=state[8];
            for(size_t i=0;i<3;++i){cs.threads_num[i]=state[9+i*2];cs.group_id[i]=state[10+i*2];}cs.tg_size_en=state[15];opts.input_info.compute=&cs;
            std::vector<uint32_t> exact;BuildStageStaticKey(cs,exact);return exact==state && cs.wave_size==wave;
        }
        return false;
    }
};
inline void CaptureNativeVariant(const ShaderRecompiler::CompileOptions& options,std::span<const uint32_t> code,
    std::span<const uint32_t> state,const ShaderRecompiler::IR::ResourceSpecialization& spec,uint32_t push,uint64_t base,uint64_t native,std::string_view source) {
    const char* dir=std::getenv("KYTY_NATIVE_VARIANT_DIR");if(!dir || !*dir || std::getenv("KYTY_MSL_OVERRIDE_FILE") || source.empty() || source.size()>UINT32_MAX)return;
    auto words=NativeVariant::Make(options,code,state,spec,push,base,native,source).Encode();if(words.empty())return;
    std::error_code ec;std::filesystem::create_directories(dir,ec);if(ec)return;
    char name[64];std::snprintf(name,sizeof(name),"%016llx-%08x%08x.variant",(unsigned long long)native,words.back(),words[words.size()-2]);
    const auto path=std::filesystem::path(dir)/name;if(std::filesystem::exists(path,ec))return;
    static std::atomic<uint64_t> serial{0};auto temp=path;temp+="."+std::to_string(++serial)+".tmp";
    if(auto* f=std::fopen(temp.c_str(),"wb")){
        const bool written=std::fwrite(words.data(),4,words.size(),f)==words.size();const bool closed=std::fclose(f)==0;
        if(written&&closed){std::filesystem::rename(temp,path,ec);if(!ec)return;}
    }
    std::filesystem::remove(temp,ec);
}
} // namespace Libs::Graphics::Metal
