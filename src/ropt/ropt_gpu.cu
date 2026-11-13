/* The GPU side of root optimization (ropt/ropt_gpu.h), from msieve-s
 * stage23_gpu/tools/s23_ropt.cu (sieve_kernel, run_sieve), rsieve_cuda.h (the four-cell
 * kernel), rscreen_cuda.h (refinement) and murphy_cuda.h (MurphyE integrals).
 *
 * Sieve: one CUDA block per work block (a piece of one line) builds the line's 46
 * per-prime tables in shared memory, then each warp steps through 32 consecutive cells
 * at a time, 46 table lookups per cell, keeping its best k one per lane (a cell that
 * beats the warp's k-th is inserted with warp votes and shuffles); thread 0 merges the
 * warp lists, and the chosen cells' scores are summed again in the same order. Long
 * blocks use the four-cell kernel: tables expanded so one float4 lookup serves four
 * consecutive cells (about 76 KB of shared memory, 1024 threads), each cell still summed
 * in prime order. Both make exactly cpu_block's choice from the same floats.
 *
 * Refinement: rscreen.h's arithmetic, one thread per cell for the size, one block per
 * cell for alpha (a thread per prime, summed in prime order by thread 0). The norms take
 * the verified device log, so the check below runs in this file.
 *
 * MurphyE: CADO's integral over K angles, the angles' cos and sin from the host, a
 * partial sum per block (tree reduction) added on the host in block order. It keeps
 * CUDA's own log, as the reference GPU path did, so its values are the reference GPU's,
 * within about 1e-15 relative of the host's. */
#include "ropt/ropt_gpu.h"

#include <omp.h>

#include <algorithm>
#include <cstdio>
#include <map>
#include <mutex>
#include <stdexcept>

#include "core/host_log_check.h"
#include "ropt/rscreen.h"
#include "score/rho.h"

namespace ps { namespace ropt {

namespace {

constexpr int CPT = 32; /* cells per thread per chunk: a warp does 32 x CPT */
constexpr int NT = 256; /* threads per block */
constexpr int VEC_NT = 1024;
constexpr int VEC_CPT = 8; /* four cells per accumulator */
constexpr size_t MAX_BLOCKS = 1u << 16, MAX_ROWS = 1024;

[[noreturn]] void cuda_failed(cudaError_t e, int line)
{
    char buf[256];
    snprintf(buf, sizeof buf, "%s:%d: %s", __FILE__, line, cudaGetErrorString(e));
    throw std::runtime_error(buf);
}
/* a CUDA failure in the middle of a sieve is fatal to the job */
#define CUDA_CHECK(x)                                                                      \
    do {                                                                                   \
        const cudaError_t e = (x);                                                         \
        if (e != cudaSuccess)                                                              \
            cuda_failed(e, __LINE__);                                                      \
    } while (0)

/* inserts the warp's candidate cells (key, off) into its best k, one per lane: lane m < k
 * holds the m-th, (tk, to) the k-th, the bar a cell must pass */
__device__ __forceinline__ void warp_insert(bool pass, float key, uint32_t off, uint32_t len, int k, unsigned lane,
                                            float &ek, uint32_t &eo, float &tk, uint32_t &to)
{
    unsigned want = __ballot_sync(0xffffffffu, pass);
    while (want) { /* warp-uniform: insert the lowest lane's cell, then re-vote */
        const int src = __ffs(want) - 1;
        const float ck = __shfl_sync(0xffffffffu, key, src);
        const uint32_t co = __shfl_sync(0xffffffffu, off, src);
        const int pos = __popc(__ballot_sync(0xffffffffu, (int)lane < k && cell_before(ek, eo, ck, co)));
        const float uk = __shfl_up_sync(0xffffffffu, ek, 1);
        const uint32_t uo = __shfl_up_sync(0xffffffffu, eo, 1);
        if ((int)lane > pos) {
            ek = uk;
            eo = uo;
        } else if ((int)lane == pos) {
            ek = ck;
            eo = co;
        }
        tk = __shfl_sync(0xffffffffu, ek, k - 1);
        to = __shfl_sync(0xffffffffu, eo, k - 1);
        want &= want - 1;
        want &= __ballot_sync(0xffffffffu, off < len && cell_before(key, off, tk, to));
    }
}

/* the block's best k from the warps' sorted lists, by thread 0 */
template <int NW>
__device__ void merge_warps(float (*wkey)[K_MAX], uint32_t (*woff)[K_MAX], unsigned nwarps, int k, float *sel_key,
                            uint32_t *sel_off)
{
    int h[NW];
    for (unsigned w = 0; w < nwarps; w++)
        h[w] = 0;
    for (int kk = 0; kk < k; kk++) {
        unsigned bw = 0;
        for (unsigned w = 1; w < nwarps; w++)
            if (cell_before(wkey[w][h[w]], woff[w][h[w]], wkey[bw][h[bw]], woff[bw][h[bw]]))
                bw = w;
        sel_key[kk] = wkey[bw][h[bw]];
        sel_off[kk] = woff[bw][h[bw]];
        h[bw]++; /* never past k - 1: each round takes one entry in total */
    }
}

__global__ void __launch_bounds__(NT)
    sieve_kernel(const RsSeed *Sg, const float *PT, const Blk *blks, int k, float aw, Hit *out)
{
    extern __shared__ float T[];
    __shared__ uint32_t rmod[RS_NPRIMES];
    __shared__ float wkey[NT / 32][K_MAX], sel_key[K_MAX];
    __shared__ uint32_t woff[NT / 32][K_MAX], sel_off[K_MAX];
    const RsSeed &S = *Sg;
    const Blk B = blks[blockIdx.x];
    for (int i = threadIdx.x; i < RS_NPRIMES; i += blockDim.x) {
        const int64_t q = S.pr[i].qmax;
        rs_prime_table(T + S.pr[i].off, S, PT, i, (uint32_t)(((B.u % q) + q) % q));
        rmod[i] = (uint32_t)(((B.v0 % q) + q) % q);
    }
    __syncthreads();
    const unsigned lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nwarps = blockDim.x >> 5;
    float ek = -INFINITY, tk = -INFINITY;
    uint32_t eo = UINT32_MAX, to = UINT32_MAX;
    for (uint32_t c0 = warp * 32 * CPT; c0 < B.len; c0 += nwarps * 32 * CPT) {
        float acc[CPT];
#pragma unroll
        for (int j = 0; j < CPT; j++)
            acc[j] = 0.0f;
        const uint32_t o = c0 + lane; /* offset of this lane's first cell */
        for (int i = 0; i < RS_NPRIMES; i++) {
            const uint32_t q = S.pr[i].qmax;
            const uint32_t step = 32 % q;
            const float *Ti = T + S.pr[i].off;
            uint32_t idx = (rmod[i] + o % q) % q;
#pragma unroll
            for (int j = 0; j < CPT; j++) {
                acc[j] += Ti[idx];
                idx += step;
                if (idx >= q)
                    idx -= q;
            }
        }
#pragma unroll
        for (int j = 0; j < CPT; j++) {
            const uint32_t off = c0 + lane + 32 * j;
            const float key = aw * acc[j] - (B.L0 + B.dL * (float)off);
            warp_insert(off < B.len && cell_before(key, off, tk, to), key, off, B.len, k, lane, ek, eo, tk, to);
        }
    }
    if ((int)lane < k) {
        wkey[warp][lane] = ek;
        woff[warp][lane] = eo;
    }
    __syncthreads();
    if (threadIdx.x == 0)
        merge_warps<NT / 32>(wkey, woff, nwarps, k, sel_key, sel_off);
    __syncthreads();
    /* the chosen cells' scores, summed again in the sieve's order (bit-identical) */
    if ((int)threadIdx.x < k) {
        const float key = sel_key[threadIdx.x];
        const uint32_t off = sel_off[threadIdx.x];
        float a = -INFINITY;
        int64_t v = 0;
        if (key > -INFINITY) {
            a = 0.0f;
            for (int i = 0; i < RS_NPRIMES; i++) {
                const uint32_t q = S.pr[i].qmax;
                a += T[S.pr[i].off + (rmod[i] + off % q) % q];
            }
            v = B.v0 + (int64_t)off;
        }
        out[(size_t)blockIdx.x * k + threadIdx.x] = {a, key, B.u, v};
    }
}

/* the raw tables of each distinct line of a launch */
__global__ void vector_tables_kernel(const RsSeed *Sg, const float *PT, const int64_t *lines, float *tables)
{
    const RsSeed &S = *Sg;
    const int i = threadIdx.x;
    if (i < RS_NPRIMES) {
        const int64_t q = S.pr[i].qmax;
        const int64_t u = lines[blockIdx.x];
        rs_prime_table(tables + (size_t)blockIdx.x * S.ntab + S.pr[i].off, S, PT, i, (uint32_t)(((u % q) + q) % q));
    }
}

/* the four-cell kernel: entry j of a prime's expanded table holds the values of cells
 * 4j .. 4j+3 of the block (mod q), shifted to the block's v0 */
__global__ void __launch_bounds__(VEC_NT) vector_sieve_kernel(const RsSeed *Sg, const float *tables,
                                                              const uint32_t *rows, const Blk *blks, int k, float aw,
                                                              Hit *out)
{
    extern __shared__ float4 T4[];
    __shared__ float wkey[VEC_NT / 32][K_MAX], sel_key[K_MAX];
    __shared__ uint32_t woff[VEC_NT / 32][K_MAX], sel_off[K_MAX];
    const RsSeed &S = *Sg;
    const Blk B = blks[blockIdx.x];
    const float *line = tables + (size_t)rows[blockIdx.x] * S.ntab;
    for (unsigned i = 0; i < RS_NPRIMES; i++) {
        const uint32_t q = S.pr[i].qmax;
        const uint32_t start = (uint32_t)(((B.v0 % (int64_t)q) + q) % q);
        for (unsigned j = threadIdx.x; j < q; j += blockDim.x) {
            float4 v;
            v.x = line[S.pr[i].off + (start + 4 * j + 0) % q];
            v.y = line[S.pr[i].off + (start + 4 * j + 1) % q];
            v.z = line[S.pr[i].off + (start + 4 * j + 2) % q];
            v.w = line[S.pr[i].off + (start + 4 * j + 3) % q];
            T4[S.pr[i].off + j] = v;
        }
    }
    __syncthreads();
    const unsigned lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nwarps = blockDim.x >> 5;
    float ek = -INFINITY, tk = -INFINITY;
    uint32_t eo = UINT32_MAX, to = UINT32_MAX;
    for (uint32_t c0 = warp * 128 * VEC_CPT; c0 < B.len; c0 += nwarps * 128 * VEC_CPT) {
        float4 acc[VEC_CPT];
#pragma unroll
        for (int j = 0; j < VEC_CPT; j++)
            acc[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const uint32_t o = c0 / 4 + lane;
        for (int i = 0; i < RS_NPRIMES; i++) {
            const uint32_t q = S.pr[i].qmax;
            const uint32_t step = 32 % q;
            const float4 *Ti = T4 + S.pr[i].off;
            uint32_t idx = o % q;
#pragma unroll
            for (int j = 0; j < VEC_CPT; j++) {
                const float4 v = Ti[idx];
                acc[j].x += v.x;
                acc[j].y += v.y;
                acc[j].z += v.z;
                acc[j].w += v.w;
                idx += step;
                if (idx >= q)
                    idx -= q;
            }
        }
#pragma unroll
        for (int j = 0; j < VEC_CPT; j++) {
#pragma unroll
            for (int component = 0; component < 4; component++) {
                const uint32_t off = c0 + lane * 4 + 128 * j + component;
                const float value = component == 0   ? acc[j].x
                                    : component == 1 ? acc[j].y
                                    : component == 2 ? acc[j].z
                                                     : acc[j].w;
                const float key = aw * value - (B.L0 + B.dL * (float)off);
                warp_insert(off < B.len && cell_before(key, off, tk, to), key, off, B.len, k, lane, ek, eo, tk, to);
            }
        }
    }
    if ((int)lane < k) {
        wkey[warp][lane] = ek;
        woff[warp][lane] = eo;
    }
    __syncthreads();
    if (threadIdx.x == 0)
        merge_warps<VEC_NT / 32>(wkey, woff, nwarps, k, sel_key, sel_off);
    __syncthreads();
    if ((int)threadIdx.x < k) {
        const float key = sel_key[threadIdx.x];
        const uint32_t off = sel_off[threadIdx.x];
        float a = -INFINITY;
        int64_t v = 0;
        if (key > -INFINITY) {
            a = 0.0f;
            for (int i = 0; i < RS_NPRIMES; i++) {
                const uint32_t q = S.pr[i].qmax;
                const float4 value = T4[S.pr[i].off + ((off / 4) % q)];
                a += off % 4 == 0 ? value.x : off % 4 == 1 ? value.y : off % 4 == 2 ? value.z : value.w;
            }
            v = B.v0 + (int64_t)off;
        }
        out[(size_t)blockIdx.x * k + threadIdx.x] = {a, key, B.u, v};
    }
}

/* ---- refinement ---- */

struct ScreenCell {
    int64_t u, v, t;
    double L, A;
    unsigned failed;
    Int<RS_LP> f[6];
};

__global__ void screen_prepare_kernel(const RsizePoly<RS_LP> *r, ScreenCell *cells, int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    ScreenCell &c = cells[i];
    c.failed = !rs_screen_prepare(c.f, *r, c.u, c.v, c.t, c.L);
}

__global__ void screen_alpha_kernel(ScreenCell *cells, const uint32_t *primes, const double *logs, int np)
{
    ScreenCell &c = cells[blockIdx.x];
    if (c.failed)
        return;
    __shared__ double terms[RS_SCREEN_MAX_PRIMES];
    __shared__ unsigned failed;
    if (!threadIdx.x)
        failed = 0;
    __syncthreads();
    for (int j = threadIdx.x; j < np; j += blockDim.x) {
        bool ok = true;
        terms[j] = rs_screen_term(c.f, primes[j], logs[j], ok);
        if (!ok || !isfinite(terms[j]))
            atomicOr(&failed, 1u);
    }
    __syncthreads();
    if (!threadIdx.x) {
        double a = terms[0];
        for (int j = 1; j < np; ++j)
            a += terms[j];
        c.A = a;
        c.failed = failed;
    }
}

/* ---- MurphyE ---- */

/* CADO's homogeneous evaluation with its explicit fma (murphy_quadrature.h) */
__device__ double homogeneous(const double *f, int d, double x, double y)
{
    double value = f[d], py = y;
    for (int k = d; k--;) {
        value *= x;
        value = fma(py, f[k], value);
        if (k)
            py *= y;
    }
    return value;
}

/* The one deliberate exception to the matched_log rule: this kernel and homogeneous()
 * are msieve-s murphy_cuda.h's, with CUDA's own log, so the murphy step matches the
 * reference GPU path (its fixtures). The angle sums are a tree reduction, not CADO's
 * sequential sum, so matched_log alone wouldn't make the values the host's anyway: the
 * plan claims GPU MurphyE agrees with the host's to the audit's 2e-10, not bitwise. */
__global__ void murphy_kernel(const MurphyIntegralInput *inputs, const double2 *angles, double *partial)
{
    const MurphyIntegralInput &in = inputs[blockIdx.y];
    const double x = sqrt(in.area * in.skew), y = sqrt(in.area / in.skew);
    const double bf = 1.0 / ::log(in.Bf), bg = 1.0 / ::log(in.Bg);
    double sum = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < in.K; i += gridDim.x * blockDim.x) {
        const double xi = x * angles[i].x, yi = y * angles[i].y;
        const double f = (::log(fabs(homogeneous(in.f, in.degree, xi, yi))) + in.af) * bf;
        const double g = (::log(fabs(homogeneous(in.g, 1, xi, yi))) + in.ag) * bg;
        sum += dickman_rho(f) * dickman_rho(g);
    }
    __shared__ double sums[256];
    sums[threadIdx.x] = sum;
    __syncthreads();
    for (unsigned step = 128; step; step /= 2) {
        if (threadIdx.x < step)
            sums[threadIdx.x] += sums[threadIdx.x + step];
        __syncthreads();
    }
    if (!threadIdx.x)
        partial[blockIdx.y * gridDim.x + blockIdx.x] = sums[0];
}

constexpr double MURPHY_PI = 3.14159265358979324;

struct MurphyCuda final : MurphyGpuEvaluator {
    int device;
    bool check, unavailable = false;
    cudaStream_t stream = nullptr;
    MurphyIntegralInput *inputs = nullptr;
    double *partial = nullptr;
    double2 *angles[2]{};
    int orders[2]{};
    unsigned recent = 0;
    bool allocated = false;
    std::vector<double> host_partial;

    MurphyCuda(int dev, bool audit) : device(dev), check(audit) {}
    MurphyCuda(const MurphyCuda &) = delete;
    MurphyCuda &operator=(const MurphyCuda &) = delete;
    void clear_buffers()
    {
        if (stream || inputs || partial || angles[0] || angles[1]) {
            cudaSetDevice(device);
            if (stream)
                cudaStreamSynchronize(stream);
            cudaFree(inputs);
            cudaFree(partial);
            for (auto p : angles)
                cudaFree(p);
            if (stream)
                cudaStreamDestroy(stream);
        }
        stream = nullptr;
        inputs = nullptr;
        partial = nullptr;
        angles[0] = angles[1] = nullptr;
        orders[0] = orders[1] = 0;
        recent = 0;
        allocated = false;
    }
    ~MurphyCuda() override { clear_buffers(); }

    void begin_job(MurphyJobFlags &flags, FILE *diag) override
    {
        if (unavailable)
            clear_buffers(); /* retry a failed device next job */
        unavailable = false;
        MurphyGpuEvaluator::begin_job(flags, diag);
    }
    bool check_alpha(double supplied, double reference) override
    {
        if (!check)
            return true;
        const double error = fabs(supplied - reference);
        max_alpha_error = std::max(max_alpha_error, std::isfinite(error) ? error : INFINITY);
        if (!std::isfinite(supplied) || !std::isfinite(reference) || error > 1e-10) {
            fail_audit();
            fprintf(diag_, "polyselect ropt: GPU MurphyE alpha audit failed: CADO %.17g supplied %.17g\n", reference,
                    supplied);
            return false;
        }
        return true;
    }
    bool accept_integral(const MurphyIntegralInput &in, double value)
    {
        const bool valid = std::isfinite(value) && value >= 0;
        if (!check)
            return valid;
        const double reference = valid ? murphy_integral_reference(in) : NAN;
        const double relative = reference == value ? 0 : fabs(reference - value) / std::max(fabs(reference), 1e-300);
        max_relative_error = std::max(max_relative_error, std::isfinite(relative) ? relative : INFINITY);
        if (!valid || !std::isfinite(reference) || !std::isfinite(relative) || relative > 2e-10) {
            fail_audit();
            fprintf(diag_, "polyselect ropt: GPU MurphyE audit failed: CPU %.17g GPU %.17g K %d\n", reference, value,
                    in.K);
            return false;
        }
        return true;
    }
    bool good(cudaError_t error)
    {
        if (error == cudaSuccess)
            return true;
        if (!unavailable)
            fprintf(diag_, "polyselect ropt: GPU MurphyE failed (%s); the job's MurphyE goes to the CPU\n",
                    cudaGetErrorString(error));
        unavailable = true;
        fail_device();
        cudaGetLastError();
        return false;
    }
    bool evaluate(const MurphyIntegralInput *in, size_t n, double *out) override
    {
        if (unavailable || cancelled() || !n || n > 256)
            return false;
        const int K = in[0].K;
        if (K < 1 || K > 1048576)
            return false;
        for (size_t i = 0; i < n; ++i)
            if (in[i].K != K || in[i].degree < 1 || in[i].degree > 5 || !(in[i].skew > 0) ||
                !std::isfinite(in[i].skew))
                return false;
        if (!good(cudaSetDevice(device)))
            return false;
        if (!stream && !good(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking)))
            return false;
        if (!allocated) {
            if (!good(cudaMalloc(&inputs, 256 * sizeof(*inputs))) ||
                !good(cudaMalloc(&partial, 256 * 256 * sizeof(*partial))))
                return false;
            allocated = true;
            host_partial.resize(256 * 256);
        }
        int slot = -1;
        for (int j = 0; j < 2; ++j)
            if (orders[j] == K)
                slot = j;
        if (slot < 0) {
            slot = recent ^ 1;
            cudaFree(angles[slot]);
            angles[slot] = nullptr;
            orders[slot] = 0;
            std::vector<double2> xy(K);
            for (int i = 0; i < K; ++i) {
                const double t = MURPHY_PI / double(K) * (double(i) + .5);
                xy[i] = make_double2(cos(t), sin(t));
            }
            if (!good(cudaMalloc(&angles[slot], K * sizeof(double2))) ||
                !good(cudaMemcpyAsync(angles[slot], xy.data(), K * sizeof(double2), cudaMemcpyHostToDevice, stream)) ||
                !good(cudaStreamSynchronize(stream)))
                return false;
            orders[slot] = K;
            ++uploads;
        }
        recent = slot;
        const int blocks = std::min(256, (K + 1023) / 1024);
        if (!good(cudaMemcpyAsync(inputs, in, n * sizeof(*in), cudaMemcpyHostToDevice, stream)))
            return false;
        murphy_kernel<<<dim3(blocks, n), 256, 0, stream>>>(inputs, angles[slot], partial);
        if (!good(cudaGetLastError()) ||
            !good(cudaMemcpyAsync(host_partial.data(), partial, n * blocks * sizeof(double), cudaMemcpyDeviceToHost,
                                  stream)) ||
            !good(cudaStreamSynchronize(stream)))
            return false;
        ++calls;
        integrals += n;
        for (size_t i = 0; i < n; ++i) {
            double sum = 0;
            for (int b = 0; b < blocks; ++b)
                sum += host_partial[i * blocks + b];
            out[i] = sum / K;
            if (cancelled() || !accept_integral(in[i], out[i]))
                return false;
        }
        return true;
    }
};

/* ---- the device ---- */

/* The sessions' stack limit: the first to open raises the context's to 32 KB if it is
 * lower, the last to close puts it back (the driver reserves it for every resident
 * thread, and the pipeline's CPU-only steps run between search phases). */
std::mutex stack_mutex;
int stack_users = 0;
size_t stack_saved = 0;

class Gpu final : public RoptGpu {
  public:
    explicit Gpu(int dev) : dev_(dev) {}
    ~Gpu() override
    {
        cudaSetDevice(dev_);
        if (stack_counted_) {
            std::lock_guard<std::mutex> lock(stack_mutex);
            if (--stack_users == 0 && cudaDeviceSetLimit(cudaLimitStackSize, stack_saved) != cudaSuccess)
                cudaGetLastError();
        }
        cudaFree(Sg_);
        cudaFree(PTg_);
        cudaFree(bg_);
        cudaFree(out_);
        cudaFree(linesg_);
        cudaFree(rowsg_);
        cudaFree(tablesg_);
        cudaFree(rg_);
        cudaFree(cellsg_);
        cudaFree(primesg_);
        cudaFree(logsg_);
    }
    /* the fixed buffers; false (with why) on a CUDA failure */
    bool init(std::string &why)
    {
        auto ok = [&](cudaError_t e, const char *what) {
            if (e == cudaSuccess)
                return true;
            why = std::string(what) + ": " + cudaGetErrorString(e);
            cudaGetLastError();
            return false;
        };
        cudaDeviceProp prop;
        {
            std::lock_guard<std::mutex> lock(stack_mutex);
            size_t stack = 0;
            if (!ok(cudaDeviceGetLimit(&stack, cudaLimitStackSize), "cudaDeviceGetLimit"))
                return false;
            if (stack_users == 0)
                stack_saved = stack;
            if (stack < 32 * 1024 && !ok(cudaDeviceSetLimit(cudaLimitStackSize, 32 * 1024), "setting a 32 KB stack"))
                return false;
            stack_users++;
            stack_counted_ = true;
        }
        if (!ok(cudaGetDeviceProperties(&prop, dev_), "cudaGetDeviceProperties") ||
            !ok(cudaDeviceGetAttribute(&shared_limit_, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev_), "attributes"))
            return false;
        name_ = prop.name;
        sms_ = prop.multiProcessorCount;
        max_threads_ = prop.maxThreadsPerBlock;
        if (!ok(cudaMalloc(&Sg_, sizeof(RsSeed)), "cudaMalloc") ||
            !ok(cudaMalloc(&bg_, MAX_BLOCKS * sizeof(Blk)), "cudaMalloc") ||
            !ok(cudaMalloc(&out_, MAX_BLOCKS * K_MAX * sizeof(Hit)), "cudaMalloc") ||
            !ok(cudaMalloc(&rg_, sizeof(RsizePoly<RS_LP>)), "cudaMalloc") ||
            !ok(cudaMalloc(&primesg_, RS_SCREEN_MAX_PRIMES * sizeof(uint32_t)), "cudaMalloc") ||
            !ok(cudaMalloc(&logsg_, RS_SCREEN_MAX_PRIMES * sizeof(double)), "cudaMalloc"))
            return false;
        /* the four-cell kernel's tables (optional: without them, the scalar kernel) */
        if (cudaMalloc(&linesg_, MAX_ROWS * sizeof(int64_t)) != cudaSuccess ||
            cudaMalloc(&rowsg_, MAX_BLOCKS * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&tablesg_, MAX_ROWS * 8192 * sizeof(float)) != cudaSuccess) {
            cudaGetLastError();
            cudaFree(linesg_);
            cudaFree(rowsg_);
            cudaFree(tablesg_);
            linesg_ = nullptr;
            rowsg_ = nullptr;
            tablesg_ = nullptr;
        }
        return true;
    }
    std::string name() const override { return name_; }

    size_t sieve(const RsSeed &S, const std::vector<float> &PT, const std::vector<Seg> &segs, int seg_log, int k,
                 float aw, int launch_log2, const std::function<void(const Hit *, size_t)> &keep,
                 std::string &report) override
    {
        CUDA_CHECK(cudaSetDevice(dev_));
        BlockGen gen(segs, seg_log);
        Blk B;
        bool more = gen.next(B);
        const size_t shmem = S.ntab * sizeof(float);
        CUDA_CHECK(cudaMemcpy(Sg_, &S, sizeof S, cudaMemcpyHostToDevice));
        if (PT.size() > pt_capacity_) {
            CUDA_CHECK(cudaFree(PTg_));
            PTg_ = nullptr;
            CUDA_CHECK(cudaMalloc(&PTg_, PT.size() * sizeof(float)));
            pt_capacity_ = PT.size();
        }
        if (!PT.empty())
            CUDA_CHECK(cudaMemcpy(PTg_, PT.data(), PT.size() * sizeof(float), cudaMemcpyHostToDevice));
        /* a launch takes blocks until it holds about 2^launch_log2 cells, and at least four
         * waves' worth of blocks, so every SM has work; at most MAX_BLOCKS. Short launches
         * keep the Windows desktop responsive (under WSL2 it shares the GPU). */
        int per_sm = 1;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, sieve_kernel, NT, shmem));
        const size_t vector_shmem = S.ntab * sizeof(float4);
        cudaFuncAttributes vattr;
        CUDA_CHECK(cudaFuncGetAttributes(&vattr, vector_sieve_kernel));
        bool vector_ok = tablesg_ && S.ntab <= 8192 && max_threads_ >= VEC_NT &&
                         vector_shmem + vattr.sharedSizeBytes <= (size_t)shared_limit_;
        if (vector_ok) {
            CUDA_CHECK(cudaFuncSetAttribute(vector_sieve_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            (int)vector_shmem));
            int vector_blocks = 0;
            CUDA_CHECK(
                cudaOccupancyMaxActiveBlocksPerMultiprocessor(&vector_blocks, vector_sieve_kernel, VEC_NT, vector_shmem));
            vector_ok = vector_blocks > 0;
        }
        size_t vector_launches = 0, scalar_launches = 0;
        const size_t min_blocks = std::min(MAX_BLOCKS, (size_t)(4 * std::max(1, sms_) * std::max(1, per_sm)));
        const double launch_cells = ldexp(1.0, launch_log2);
        std::vector<Blk> batch;
        batch.reserve(MAX_BLOCKS);
        std::vector<Hit> part(MAX_BLOCKS * k);
        std::vector<int64_t> lines;
        std::vector<uint32_t> rows;
        std::map<int64_t, uint32_t> index;
        while (more) {
            batch.clear();
            double cells = 0;
            while (more && batch.size() < MAX_BLOCKS && (batch.size() < min_blocks || cells < launch_cells)) {
                batch.push_back(B);
                cells += B.len;
                more = gen.next(B);
            }
            const size_t nb = batch.size();
            CUDA_CHECK(cudaMemcpy(bg_, batch.data(), nb * sizeof(Blk), cudaMemcpyHostToDevice));
            /* long blocks: the four-cell kernel, if the launch's lines fit the table cache */
            bool vector = vector_ok && cells >= (double)nb * 65536;
            if (vector) {
                lines.clear();
                rows.clear();
                index.clear();
                for (const Blk &b : batch) {
                    auto row = index.find(b.u);
                    if (row == index.end()) {
                        if (lines.size() == MAX_ROWS) {
                            vector = false;
                            break;
                        }
                        row = index.emplace(b.u, (uint32_t)lines.size()).first;
                        lines.push_back(b.u);
                    }
                    rows.push_back(row->second);
                }
            }
            if (vector) {
                CUDA_CHECK(cudaMemcpy(linesg_, lines.data(), lines.size() * sizeof(int64_t), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(rowsg_, rows.data(), rows.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
                vector_tables_kernel<<<(unsigned)lines.size(), 64>>>(Sg_, PTg_, linesg_, tablesg_);
                CUDA_CHECK(cudaGetLastError());
                vector_sieve_kernel<<<(unsigned)nb, VEC_NT, vector_shmem>>>(Sg_, tablesg_, rowsg_, bg_, k, aw, out_);
                vector_launches++;
            } else {
                sieve_kernel<<<(unsigned)nb, NT, shmem>>>(Sg_, PTg_, bg_, k, aw, out_);
                scalar_launches++;
            }
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpy(part.data(), out_, nb * k * sizeof(Hit), cudaMemcpyDeviceToHost));
            keep(part.data(), nb * k);
        }
        char buf[160];
        snprintf(buf, sizeof buf, "# root sieve GPU: %zu vector launches, %zu scalar launches", vector_launches,
                 scalar_launches);
        report = buf;
        return gen.made;
    }

    bool refine(const RsizePoly<RS_LP> &r, std::vector<RsRefineCell> &cells, int bound, FILE *diag) override
    {
        auto good = [diag](cudaError_t e) {
            if (e == cudaSuccess)
                return true;
            fprintf(diag ? diag : stderr, "polyselect ropt: GPU refinement unavailable (%s); refining on the CPU\n",
                    cudaGetErrorString(e));
            cudaGetLastError();
            return false;
        };
        std::vector<uint32_t> primes;
        if (!rs_screen_primes(bound, primes))
            return false;
        if (cells.empty())
            return true;
        if (!good(cudaSetDevice(dev_)))
            return false;
        const size_t capacity = std::max<size_t>(2048, (size_t)sms_ * 4 * 64);
        if (!cellsg_) {
            if (!good(cudaMalloc(&cellsg_, capacity * sizeof(ScreenCell))))
                return false;
            host_cells_.resize(capacity);
        }
        if (bound_ != bound) {
            std::vector<double> logs;
            for (uint32_t p : primes)
                logs.push_back(log(double(p)));
            if (!good(cudaMemcpy(primesg_, primes.data(), primes.size() * sizeof(uint32_t), cudaMemcpyHostToDevice)) ||
                !good(cudaMemcpy(logsg_, logs.data(), logs.size() * sizeof(double), cudaMemcpyHostToDevice)))
                return false;
            bound_ = bound;
        }
        if (!good(cudaMemcpy(rg_, &r, sizeof r, cudaMemcpyHostToDevice)))
            return false;
        std::vector<RsRefineCell> done = cells; /* committed only if every batch succeeds */
        for (size_t start = 0; start < done.size(); start += capacity) {
            const int n = (int)std::min(capacity, done.size() - start);
            for (int j = 0; j < n; ++j) {
                host_cells_[j] = {};
                host_cells_[j].u = done[start + j].u;
                host_cells_[j].v = done[start + j].v;
                host_cells_[j].t = done[start + j].t;
            }
            if (!good(cudaMemcpy(cellsg_, host_cells_.data(), n * sizeof(ScreenCell), cudaMemcpyHostToDevice)))
                return false;
            screen_prepare_kernel<<<(n + 63) / 64, 64>>>(rg_, cellsg_, n);
            if (!good(cudaGetLastError()))
                return false;
            screen_alpha_kernel<<<n, 128>>>(cellsg_, primesg_, logsg_, (int)primes.size());
            if (!good(cudaGetLastError()) ||
                !good(cudaMemcpy(host_cells_.data(), cellsg_, n * sizeof(ScreenCell), cudaMemcpyDeviceToHost)))
                return false;
            for (int j = 0; j < n; ++j) {
                RsRefineCell &c = done[start + j];
                c.t = host_cells_[j].t;
                c.L = host_cells_[j].L;
                c.A = host_cells_[j].A;
                c.failed = host_cells_[j].failed != 0;
            }
        }
        cells.swap(done);
        return true;
    }

    std::vector<MurphyGpuEvaluator *> murphy_evaluators(size_t workers, bool check) override
    {
        if (murphy_.size() < workers)
            murphy_.resize(workers);
        std::vector<MurphyGpuEvaluator *> out;
        for (size_t i = 0; i < workers; i++) {
            if (!murphy_[i] || murphy_[i]->check != check)
                murphy_[i] = std::make_unique<MurphyCuda>(dev_, check);
            out.push_back(murphy_[i].get());
        }
        return out;
    }

  private:
    int dev_, sms_ = 1, max_threads_ = 0, shared_limit_ = 0, bound_ = 0;
    bool stack_counted_ = false;
    std::string name_;
    RsSeed *Sg_ = nullptr;
    float *PTg_ = nullptr;
    size_t pt_capacity_ = 0;
    Blk *bg_ = nullptr;
    Hit *out_ = nullptr;
    int64_t *linesg_ = nullptr;
    uint32_t *rowsg_ = nullptr;
    float *tablesg_ = nullptr;
    RsizePoly<RS_LP> *rg_ = nullptr;
    ScreenCell *cellsg_ = nullptr;
    uint32_t *primesg_ = nullptr;
    double *logsg_ = nullptr;
    std::vector<ScreenCell> host_cells_;
    std::vector<std::unique_ptr<MurphyCuda>> murphy_;
};

} // namespace

RoptGpuOpen RoptGpu::open(int dev)
{
    RoptGpuOpen r;
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || dev < 0 || count <= dev) {
        cudaGetLastError();
        r.why = "no CUDA device " + std::to_string(dev);
        return r;
    }
    if (const cudaError_t e = cudaSetDevice(dev); e != cudaSuccess) {
        cudaGetLastError();
        r.why = std::string("cudaSetDevice: ") + cudaGetErrorString(e);
        return r;
    }
    /* the refinement's norms take the device log, which must be the host's bit for bit */
    const auto inputs = matched_log::probe_inputs();
    const auto check = matched_log::identify_host(inputs);
    if (check.mode == matched_log::unsupported) {
        r.why = "unsupported host log or rounding environment";
        return r;
    }
    switch (matched_log::check_device(inputs, check, r.why)) {
    case matched_log::device_ok:
        break;
    case matched_log::device_mismatch:
        r.why = "the device log does not match the host's (" + r.why + ")";
        r.broken = true;
        return r;
    default:
        r.why = "device log check: " + r.why;
        return r;
    }
    std::unique_ptr<Gpu> g(new Gpu(dev));
    if (!g->init(r.why))
        return r;
    r.gpu = std::move(g);
    return r;
}

} } // namespace ps::ropt
