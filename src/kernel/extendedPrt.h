#pragma once

#include <cstdint>

namespace Libs::LibKernel::Memory {
int ReserveExtendedPrt(uint64_t address, uint64_t size);
int UnmapToExtendedPrt(uint64_t address, uint64_t size);
int CommitExtendedPrt(uint64_t address, uint64_t size, int type, int prot);
}
