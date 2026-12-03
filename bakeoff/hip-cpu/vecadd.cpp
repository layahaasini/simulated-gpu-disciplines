// Vector add in HIP C++, executed on CPU threads by the HIP-CPU runtime.
#include <hip/hip_runtime.h>

#include <cstdio>
#include <vector>

__global__ void vecadd(const float* a, const float* b, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}

int main() {
    const int n = 1'000'000;
    std::vector<float> a(n), b(n), out(n);
    for (int i = 0; i < n; ++i) { a[i] = float(i); b[i] = 2.0f * i; }

    float *da, *db, *dout;
    hipMalloc(&da, n * sizeof(float));
    hipMalloc(&db, n * sizeof(float));
    hipMalloc(&dout, n * sizeof(float));
    hipMemcpy(da, a.data(), n * sizeof(float), hipMemcpyHostToDevice);
    hipMemcpy(db, b.data(), n * sizeof(float), hipMemcpyHostToDevice);

    const int threads = 256;
    const int blocks = (n + threads - 1) / threads;
    hipLaunchKernelGGL(vecadd, dim3(blocks), dim3(threads), 0, nullptr,
                       da, db, dout, n);
    hipDeviceSynchronize();
    hipMemcpy(out.data(), dout, n * sizeof(float), hipMemcpyDeviceToHost);

    for (int i = 0; i < n; ++i)
        if (out[i] != 3.0f * i) { std::printf("FAIL at %d\n", i); return 1; }
    std::printf("OK: %d adds, %d blocks x %d threads (HIP on CPU)\n",
                n, blocks, threads);
    return 0;
}
