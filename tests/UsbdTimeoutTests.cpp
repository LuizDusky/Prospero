#include "libs/libUsbd.h"
#include <cassert>
#include <cstdio>
#include <limits>
int main(){
    using Libs::Usbd::DecodeEventTimeout;
    uint64_t ns=0;
    if(!DecodeEventTimeout({0,0},ns)||ns!=0)return 1;
    if(!DecodeEventTimeout({1,234567},ns)||ns!=1234567000ull)return 2;
    if(!DecodeEventTimeout({0,999999},ns)||ns!=999999000ull)return 3;
    if(DecodeEventTimeout({0,1000000},ns)||DecodeEventTimeout({-1,0},ns)||
       DecodeEventTimeout({0,-1},ns)||DecodeEventTimeout({INT64_MAX,0},ns))return 4;
    puts("PASS: guest USB timeval zero/positive/range/overflow");
}
