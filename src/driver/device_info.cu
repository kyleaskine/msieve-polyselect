#include "driver/device_info.h"

#include <cuda_runtime.h>

void print_device_info(FILE *out)
{
    int runtime = 0, driver = 0;
    cudaRuntimeGetVersion(&runtime);
    cudaDriverGetVersion(&driver);
    fprintf(out, "cuda runtime %d.%d, driver supports %d.%d\n", runtime / 1000,
            runtime % 1000 / 10, driver / 1000, driver % 1000 / 10);

    int count = 0;
    const cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess) {
        fprintf(out, "no CUDA device: %s\n", cudaGetErrorString(err));
        return;
    }
    for (int i = 0; i < count; i++) {
        cudaDeviceProp p;
        if (cudaGetDeviceProperties(&p, i) != cudaSuccess)
            continue;
        fprintf(out, "device %d: %s, sm_%d%d, %.1f GiB\n", i, p.name, p.major, p.minor,
                p.totalGlobalMem / 1073741824.0);
    }
}
