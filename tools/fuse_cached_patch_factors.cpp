// Prepare exact fused-HS source candidates offline. The runtime still
// checks the specialized source's SHA256 and OS/language/math profile;
// this tool creates no function aliases and never changes old libraries.
#include "graphics/shader/nativeTessellationFactorMsl.h"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
int main(int argc,char** argv) {
    if(argc!=3){std::cerr<<"usage: fuse_cached_patch_factors SOURCE_DIRECTORY OUTPUT_DIRECTORY\n";return 2;}
    namespace fs=std::filesystem;fs::create_directories(argv[2]);size_t scanned=0,created=0,rejected=0;
    for(const auto& entry:fs::directory_iterator(argv[1])){
        if(!entry.is_regular_file()||entry.path().extension()!=".metal")continue;
        ++scanned;std::ifstream in(entry.path(),std::ios::binary);std::string s((std::istreambuf_iterator<char>(in)),{});
        if(s.find("device ushort* tess_packed [[buffer(10)]]")!=std::string::npos)continue;
        const auto pos=s.find("\nkernel void main0(");if(pos==std::string::npos)continue;
        const auto end=s.find(") {",pos);if(end==std::string::npos)continue;
        const auto sig=std::string_view(s).substr(pos,end-pos);
        if(sig.find("device uint* tess_factors [[buffer(6)]]")==std::string_view::npos)continue;
        const bool quad=s.find("tess_factors[ulong(tess_patch) * 0x00000006u +")!=std::string::npos;
        const bool tri=s.find("tess_factors[ulong(tess_patch) * 0x00000004u +")!=std::string::npos;
        if(quad==tri||!Libs::Graphics::FuseNativePatchFactors(s,quad?6:4,sig.find("tess_phase [[buffer(9)]]")!=std::string_view::npos,sig.find("tess_simd_width [[threads_per_simdgroup]]")!=std::string_view::npos)) {++rejected;std::cerr<<"unmatched HS "<<entry.path().filename()<<'\n';continue;}
        const auto dst=fs::path(argv[2])/(entry.path().stem().string()+"-fused.metal");std::ofstream out(dst,std::ios::binary);out.write(s.data(),s.size());if(!out)return 1;++created;
    }
    std::cout<<"scanned="<<scanned<<" fused="<<created<<" unmatched="<<rejected<<'\n';return 0;
}
