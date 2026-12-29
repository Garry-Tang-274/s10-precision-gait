// Offline, desktop-only ABI. Both policy runners use their original inference
// and scaling code. Only their names and Windows model paths are adapted.
#define ORT_API_MANUAL_INIT
#include <unordered_map>
#include <filesystem>
#include <io.h>
#include <cstdio>
#include <exception>
#include <limits.h>
#include <ctime>
#include <chrono>
#ifndef CLOCK_MONOTONIC
// Only referenced by unused SDK time helpers, not the policy or the gait.
#define CLOCK_MONOTONIC 1
static inline int clock_gettime(int, timespec* ts) {
    using namespace std::chrono;
    const auto ns = duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
    ts->tv_sec = static_cast<time_t>(ns / 1000000000);
    ts->tv_nsec = static_cast<long>(ns % 1000000000);
    return 0;
}
#endif

#ifdef S10_PRECISION_GAIT
#undef S10_PRECISION_GAIT
#endif
#define S10PolicyRunner StockS10Runner
#include "stock_runner.hpp"
#undef S10PolicyRunner
#define S10_PRECISION_GAIT 1
#include "candidate_runner.hpp"

#define CHECK_API extern "C" __declspec(dllexport)
namespace {
char error_text[1024]{};
void record_failure(const char* what) {
    std::snprintf(error_text, sizeof(error_text), "%s", what);
}
} // namespace

CHECK_API const char* runner_error() {
    return error_text;
}
CHECK_API const char* bind_runtime(const OrtApiBase* base) {
    if (!base)
        return nullptr;
    const OrtApi* api = base->GetApi(ORT_API_VERSION);
    if (!api)
        return nullptr;
    Ort::InitApi(api);
    return base->GetVersionString();
}
CHECK_API int runner_api_version() {
    return ORT_API_VERSION;
}

CHECK_API PolicyRunnerBase* open_runner(int candidate, const char* utf8_path) {
    try {
        std::unique_ptr<PolicyRunnerBase> runner;
        if (candidate)
            runner.reset(new S10PolicyRunner("s10_policy", utf8_path));
        else
            runner.reset(new StockS10Runner("s10_policy", utf8_path));
        runner->OnEnter();
        return runner.release();
    } catch (const std::exception& e) {
        record_failure(e.what());
        return nullptr;
    }
}
CHECK_API void close_runner(PolicyRunnerBase* r) {
    delete r;
}
CHECK_API void reset_runner(PolicyRunnerBase* r) {
    r->OnEnter();
}
CHECK_API int runner_decimation(PolicyRunnerBase* r) {
    return r->decimation_;
}

// Input layout: RPY (rad), body rates (rad/s), q (rad), qdot (rad/s),
// three normalized UserCommand fields. The SDK performs velocity scaling.
// Output layout: each 16 elements, kp, kd, goal position, goal rate, feed-forward.
CHECK_API int step_runner(PolicyRunnerBase* r, const float* x, float* y) {
    try {
        types::RobotBasicState ro;
        types::UserCommand uc{};
        ro.base_rpy = Eigen::Map<const types::Vec3f>(x);
        ro.base_rot_mat = RpyToRm(ro.base_rpy);
        ro.base_omega = Eigen::Map<const types::Vec3f>(x + 3);
        ro.joint_pos = Eigen::Map<const types::VecXf>(x + 6, 16);
        ro.joint_vel = Eigen::Map<const types::VecXf>(x + 22, 16);
        uc.forward_vel_scale = x[38];
        uc.side_vel_scale = x[39];
        uc.turnning_vel_scale = x[40];
        auto a = r->getRobotAction(ro, uc);
        const auto m = a.ConvertToMat();
        if (m.rows() != 16 || m.cols() != 5 || !m.allFinite()) {
            record_failure("non-finite or malformed action");
            return -1;
        }
        const int order[] = {0, 2, 1, 3, 4};
        for (int col = 0; col < 5; ++col)
            for (int i = 0; i < 16; ++i)
                y[col * 16 + i] = m(i, order[col]);
        return r->run_cnt_;
    } catch (const std::exception& e) {
        record_failure(e.what());
        return -1;
    }
}
