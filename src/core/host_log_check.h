/* Runtime compatibility checks for the device log port (core/host_log.h).
 * A finite test corpus is a compatibility check, not a proof over all doubles.
 * An unknown host log means the GPU path can't be verified, so the caller uses the CPU;
 * a device that disagrees with a known host log is an error.
 *
 * check_device sets this file's copy of device_mode (one per .cu file, see host_log.h),
 * so it and its probe kernel are static: each .cu file whose kernels call log() includes
 * this header and runs check_device itself.
 */
#pragma once
#include "core/host_log.h"
#include <cfenv>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

namespace ps { namespace matched_log {

inline std::vector<double> probe_inputs(size_t random_pairs = 1000000)
{
    std::vector<double> inputs;
    inputs.reserve(2 * random_pairs + 7000);
    std::mt19937_64 rng(0x534f5054);
    for (size_t i = 0; i < random_pairs;) {
        uint64_t u = rng() & 0x7fffffffffffffffULL;
        if (!u || u >= 0x7ff0000000000000ULL) continue;
        inputs.push_back(number(u));
        inputs.push_back(1.0 + (double)(int64_t)rng() * 0x1p-66);
        ++i;
    }
    for (int k = -1074; k <= 1023; ++k) {
        double x = std::ldexp(1., k);
        inputs.push_back(x);
        if (k > -1074) inputs.push_back(std::nextafter(x, 0.));
        inputs.push_back(std::nextafter(x, INFINITY));
    }
    for (int i = 0; i <= 128; ++i) {
        double x = number(0x3fe6000000000000ULL + ((uint64_t)i << 45));
        inputs.push_back(x);
        inputs.push_back(std::nextafter(x, 0.));
        inputs.push_back(std::nextafter(x, INFINITY));
    }
    return inputs;
}

struct Check {
    Mode mode = unsupported;
    size_t samples = 0, fused_mismatches = 0, unfused_mismatches = 0;
    std::vector<double> reference;
};

// Injectable reference keeps variant selection testable on either host variant.
template<class Reference> inline Check identify(const std::vector<double> &inputs, Reference reference)
{
    Check check;
    if (std::fegetround() != FE_TONEAREST) return check;
    check.reference.reserve(inputs.size());
    for (double x : inputs) {
        double ref = reference(x);
        check.reference.push_back(ref);
        check.fused_mismatches += bits(ref) != bits(eval<true>(x));
        check.unfused_mismatches += bits(ref) != bits(eval<false>(x));
    }
    check.samples = inputs.size();
    if (check.samples) {
        if (!check.fused_mismatches) check.mode = fused;
        else if (!check.unfused_mismatches) check.mode = unfused;
    }
    return check;
}

inline Check identify_host(const std::vector<double> &inputs)
{
#if defined(__GLIBC__) && defined(__x86_64__) && !defined(__FAST_MATH__)
    // Prevent a compiler builtin from replacing the library function under test.
    double (*volatile reference)(double) = ::log;
    return identify(inputs, [&](double x) { return reference(x); });
#else
    (void)inputs;
    return {};
#endif
}

#ifdef __CUDACC__
static __global__ void probe_kernel(const double *inputs, double *outputs, size_t count)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) outputs[i] = matched_log::log(inputs[i]);
}

enum DeviceCheck { device_ok, device_mismatch, device_cuda_error };

// On the current device: sets this file's device_mode from the host check, then runs
// the corpus through the device log. A CUDA failure (out of memory, say) is reported as
// such, not as a mismatch; either way, never a cached success. why says what failed.
static inline DeviceCheck check_device(const std::vector<double> &inputs, const Check &host, std::string &why)
{
    if (host.mode == unsupported || host.reference.size() != inputs.size() || inputs.empty()) {
        why = "no host reference to check against";
        return device_cuda_error;
    }
    double *in = nullptr, *out = nullptr;
    auto checked = [&](cudaError_t error, const char *what) {
        if (error == cudaSuccess) return true;
        why = std::string(what) + ": " + cudaGetErrorString(error);
        cudaGetLastError(); // clear a non-sticky error
        return false;
    };
    size_t bytes = inputs.size() * sizeof(double);
    int mode = host.mode;
    bool ok = checked(cudaMemcpyToSymbol(device_mode, &mode, sizeof(mode)), "cudaMemcpyToSymbol") &&
              checked(cudaMalloc(&in, bytes), "cudaMalloc") && checked(cudaMalloc(&out, bytes), "cudaMalloc");
    std::vector<double> values(inputs.size());
    if (ok) ok = checked(cudaMemcpy(in, inputs.data(), bytes, cudaMemcpyHostToDevice), "cudaMemcpy");
    if (ok) {
        probe_kernel<<<(inputs.size() + 255) / 256, 256>>>(in, out, inputs.size());
        ok = checked(cudaGetLastError(), "probe kernel") &&
             checked(cudaMemcpy(values.data(), out, bytes, cudaMemcpyDeviceToHost), "cudaMemcpy");
    }
    if (in) ok = checked(cudaFree(in), "cudaFree") && ok;
    if (out) ok = checked(cudaFree(out), "cudaFree") && ok;
    if (!ok) return device_cuda_error;
    for (size_t i = 0; i < inputs.size(); ++i) {
        if (bits(values[i]) != bits(host.reference[i])) {
            char buf[160];
            snprintf(buf, sizeof buf, "log(%a): host %a, device %a", inputs[i], host.reference[i], values[i]);
            why = buf;
            return device_mismatch;
        }
    }
    return device_ok;
}
#endif
} } // namespace ps::matched_log
