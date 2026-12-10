#pragma once

namespace Libs::Graphics {
// Called only on an exact source/permutation miss, before translation
// or driver compilation. The owning renderer decides whether it can submit
// preceding work; no GPU or renderer dependency is introduced in the cache.
struct ShaderProgramMissHook {
    void* context=nullptr;
    void (*on_miss)(void*)=nullptr;
    void Notify() const {if(on_miss)on_miss(context);}
};

} // namespace Libs::Graphics
