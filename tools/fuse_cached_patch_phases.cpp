#include "graphics/shader/nativeTessellationPhaseMsl.h"
#include <fstream>
#include <iostream>
#include <iterator>
#include <cstdlib>
int main(int argc,char** argv){
    if(argc!=6){std::cerr<<"usage: fuse_cached_patch_phases LS.metal HS.metal CP readback OUT.metal\n";return 2;}
    auto read=[](const char* p){std::ifstream f(p,std::ios::binary);return std::string(std::istreambuf_iterator<char>(f),{});};
    std::string out;auto ls=read(argv[1]),hs=read(argv[2]);
    if(!Libs::Graphics::FuseNativePatchPhases(ls,hs,std::strtoul(argv[3],nullptr,10),std::string_view(argv[4])=="1",out)){std::cerr<<"ineligible ABI\n";return 1;}
    std::ofstream f(argv[5],std::ios::binary);f.write(out.data(),out.size());return f?0:1;
}
