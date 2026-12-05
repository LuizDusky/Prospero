#pragma once
#include <cstdint>

namespace Libs::Graphics::Metal {
struct WaitSubmitState {
    bool ordered = false;
    bool prefix = false;
    bool open_work = false;
    bool normal_pending = false;
    bool scheduler_open = false;
    uint64_t current_tick = 0;
    bool priority_active = false;
    uint64_t active_tick = 0;
    bool priority_queued = false;
    uint64_t queued_tick = 0;
};
// A callback on an already submitted tick does not need a new submission. It
// still waits on real GPU completion in the priority worker. Normal callbacks
// remain conservative because they can chain DeferOperationAfterTicks.
constexpr bool WaitNeedsSubmit(const WaitSubmitState& state) {
    return !state.ordered || !state.prefix || state.open_work || state.normal_pending ||
           !state.scheduler_open ||
           (state.priority_active && state.active_tick >= state.current_tick) ||
           (state.priority_queued && state.queued_tick >= state.current_tick);
}
} // namespace Libs::Graphics::Metal
