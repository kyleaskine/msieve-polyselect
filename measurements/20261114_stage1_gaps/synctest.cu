// How the CUDA context's schedule flag spends host CPU while cudaStreamSynchronize waits,
// and the gap it leaves between a kernel's end and the next kernel's start (README.md).
// Not part of the build:
//   nvcc -O2 -arch=sm_120 -o synctest synctest.cu
//   sh tests/gpu_free.sh && ./synctest MODE [ITERS] [KERNEL_MS]
// MODE: blocking, spin, yield, auto (the schedule flags), or pollN (blocking sync, but
// the host polls cudaEventQuery and sleeps N us between queries). SLACK_NS=n sets the
// thread's timer slack first.
#include <cuda_runtime.h>
#include <sys/resource.h>
#include <sys/time.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <time.h>
#include <sys/prctl.h>
__global__ void spin(long long cycles, unsigned long long *t) {
    long long s = clock64();
    while (clock64() - s < cycles) {}
    if (t) { unsigned long long g; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g)); t[blockIdx.x] = g; }
}
__global__ void stamp(unsigned long long *t) {
    unsigned long long g; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g)); *t = g;
}
static double wall() { timeval tv; gettimeofday(&tv, 0); return tv.tv_sec + tv.tv_usec * 1e-6; }
int main(int argc, char **argv) {
    const char *mode = argc > 1 ? argv[1] : "blocking";
    int iters = argc > 2 ? atoi(argv[2]) : 2000;
    double kernel_ms = argc > 3 ? atof(argv[3]) : 1.0;
    const bool poll = !strncmp(mode, "poll", 4);
    const long poll_us = poll ? atol(mode + 4) : 0;
    unsigned flag = poll ? cudaDeviceScheduleBlockingSync : !strcmp(mode, "spin") ? cudaDeviceScheduleSpin : !strcmp(mode, "yield") ? cudaDeviceScheduleYield : !strcmp(mode, "auto") ? cudaDeviceScheduleAuto : cudaDeviceScheduleBlockingSync;
    if (getenv("SLACK_NS")) prctl(PR_SET_TIMERSLACK, atol(getenv("SLACK_NS")), 0, 0, 0);
    cudaSetDeviceFlags(flag);
    cudaFree(0);
    int clk = 0; cudaDeviceGetAttribute(&clk, cudaDevAttrClockRate, 0); // kHz
    long long cycles = (long long)(kernel_ms * clk);
    cudaStream_t st; cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking);
    cudaEvent_t ev; cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
    unsigned long long *d; cudaMalloc(&d, 2 * iters * sizeof(unsigned long long));
    for (int i = 0; i < 20; i++) { spin<<<1, 1, 0, st>>>(cycles, nullptr); cudaStreamSynchronize(st); }
    rusage r0, r1; getrusage(RUSAGE_SELF, &r0); double w0 = wall();
    for (int i = 0; i < iters; i++) {
        spin<<<1, 1, 0, st>>>(cycles, d + 2 * i);      // records its end time
        if (poll) {
            cudaEventRecord(ev, st);
            timespec ts{0, poll_us * 1000};
            while (cudaEventQuery(ev) == cudaErrorNotReady) nanosleep(&ts, nullptr);
        } else {
            cudaStreamSynchronize(st);
        }
        stamp<<<1, 1, 0, st>>>(d + 2 * i + 1);        // the next kernel's start time
    }
    cudaStreamSynchronize(st);
    double w1 = wall(); getrusage(RUSAGE_SELF, &r1);
    unsigned long long *h = (unsigned long long *)malloc(2 * iters * sizeof(unsigned long long));
    cudaMemcpy(h, d, 2 * iters * sizeof(unsigned long long), cudaMemcpyDeviceToHost);
    double gap = 0; double gmax = 0;
    for (int i = 0; i < iters; i++) { double g = (h[2*i+1] - h[2*i]) * 1e-3; gap += g; if (g > gmax) gmax = g; }
    double u = (r1.ru_utime.tv_sec - r0.ru_utime.tv_sec) + (r1.ru_utime.tv_usec - r0.ru_utime.tv_usec) * 1e-6;
    double s = (r1.ru_stime.tv_sec - r0.ru_stime.tv_sec) + (r1.ru_stime.tv_usec - r0.ru_stime.tv_usec) * 1e-6;
    printf("%-8s %d x %.2f ms: wall %.3f s, user %.3f s, sys %.3f s (cpu %.0f%% of wall); kernel end -> next start %.1f us mean, %.1f us max; vol ctx sw %ld, invol %ld\n",
           mode, iters, kernel_ms, w1 - w0, u, s, 100 * (u + s) / (w1 - w0), gap / iters, gmax,
           r1.ru_nvcsw - r0.ru_nvcsw, r1.ru_nivcsw - r0.ru_nivcsw);
    return 0;
}
