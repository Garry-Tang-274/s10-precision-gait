// Test-only C ABI for the same C++ controller used by S10PolicyRunner.
#include "s10_precision_gait.hpp"
#if defined(_WIN32)
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif
static s10_precision::Gait gait;
API void reset_gait() {
    gait.reset();
}
API double tick_gait(const float* obs, double yaw, int tick, float* act) {
    return gait.apply(obs, yaw, tick, act);
}
