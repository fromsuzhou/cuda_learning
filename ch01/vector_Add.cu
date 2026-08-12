#include <cuda_runtime.h>
#include <stdio.h>
#include <cstdlib>

__global__ void add_kernel_v1(const float* a, const float* b, float* c, int N) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        c[idx] = a[idx] + b[idx];
    }
}

__global__ void add_kernel_v2(const float* a, const float* b, float* c, int N) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = blockDim.x * gridDim.x;
    for (size_t i = idx; i < N; i += stride) {
        c[i] = a[i] + b[i];
    }
}

__global__ void add_kernel_v3(const float* a, const float* b, float* c, int N) {
    const float4* a4 = reinterpret_cast<const float4*>(a);
    const float4* b4 = reinterpret_cast<const float4*>(b);
    float4* c4 = reinterpret_cast<float4*>(c);

    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = blockDim.x * gridDim.x;
    int N4 = N / 4;

    for (size_t i = idx; i < N4; i += stride) {
        float4 av = a4[i], bv = b4[i], cv;
        cv.x = av.x + bv.x;
        cv.y = av.y + bv.y;
        cv.z = av.z + bv.z;
        cv.w = av.w + bv.w;
        c4[i] = cv;
    }

    size_t remain = N4 * 4;
    for (size_t i = remain + idx; i < N; i += stride) {
        c[i] = a[i] + b[i];
    }
}

__global__ void add_kernel_v4(const float* a, const float* b, float* c, int N) {
    const float2* a2 = reinterpret_cast<const float2*>(a);
    const float2* b2 = reinterpret_cast<const float2*>(b);
    float2* c2 = reinterpret_cast<float2*>(c);

    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = blockDim.x * gridDim.x;
    int N2 = N / 2;

    for (size_t i = idx; i < N2; i += stride) {
        float2 av = a2[i], bv = b2[i];
        c2[i] = make_float2(av.x + bv.x, av.y + bv.y);
    }

    size_t remain = N2 * 2;
    for (size_t i = remain + idx; i < N; i += stride) {
        c[i] = a[i] + b[i];
    }
}

struct Data {
    long long N;
    float *ha, *hb, *hc;
    float *da, *db, *dc;
};

Data init(long long N) {
    Data ans;
    ans.N = N;
    size_t bytes = N * sizeof(float);

    ans.ha = (float*)malloc(bytes);
    ans.hb = (float*)malloc(bytes);
    ans.hc = (float*)malloc(bytes);

    for (long long i = 0; i < N; i++) {
        ans.ha[i] = static_cast<float>(i);
        ans.hb[i] = static_cast<float>(i * 2);
    }

    cudaMalloc(&ans.da, bytes);
    cudaMalloc(&ans.db, bytes);
    cudaMalloc(&ans.dc, bytes);

    cudaMemcpy(ans.da, ans.ha, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(ans.db, ans.hb, bytes, cudaMemcpyHostToDevice);

    return ans;
}

void cleanUp(Data& data) {
    free(data.ha);
    free(data.hb);
    free(data.hc);
    cudaFree(data.da);
    cudaFree(data.db);
    cudaFree(data.dc);
}

float launch(void (*kernel)(const float*, const float*, float*, int),
             const Data& data, int threads, int blocks, int iter = 100) {
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    for (int i = 0; i < iter; i++) {
        kernel<<<blocks, threads>>>(data.da, data.db, data.dc, static_cast<int>(data.N));
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms;
    cudaEventElapsedTime(&ms, start, stop);
    return ms / iter;
}

bool verify(const Data& data) {
    for (size_t i = 0; i < data.N; i++) {
        if (data.hc[i] != data.ha[i] + data.hb[i]) {
            return false;
        }
    }
    return true;
}

int main() {
    const long long N = 1LL << 26;  // 268,435,456 float
    const int threads = 256;

    const int blocks_v1 = (N + threads - 1) / threads;
    const int blocks_v2 = blocks_v1;
    const int blocks_v3 = ((N / 4) + threads - 1) / threads;
    const int blocks_v4 = ((N / 2) + threads - 1) / threads;

    auto data = init(N);

    float t1 = launch(add_kernel_v1, data, threads, blocks_v1);
    cudaMemcpy(data.hc, data.dc, N * sizeof(float), cudaMemcpyDeviceToHost);
    bool v1 = verify(data);

    float t2 = launch(add_kernel_v2, data, threads, blocks_v2);
    cudaMemcpy(data.hc, data.dc, N * sizeof(float), cudaMemcpyDeviceToHost);
    bool v2 = verify(data);

    float t3 = launch(add_kernel_v3, data, threads, blocks_v3);
    cudaMemcpy(data.hc, data.dc, N * sizeof(float), cudaMemcpyDeviceToHost);
    bool v3 = verify(data);

    float t4 = launch(add_kernel_v4, data, threads, blocks_v4);
    cudaMemcpy(data.hc, data.dc, N * sizeof(float), cudaMemcpyDeviceToHost);
    bool v4 = verify(data);

    auto print = [&](const char* name, float ms, bool ok) -> void {
        double bytes = 3.0 * N * sizeof(float);
        double bw = (bytes / 1e9) / (ms / 1000.0);
        printf("%s\t%.2f ms\t%.2f GB/s\t%s\n", name, ms, bw, ok ? "Yes" : "No");
    };

    print("Version 1", t1, v1);
    print("Version 2", t2, v2);
    print("Version 3", t3, v3);
    print("Version 4", t4, v4);

    cleanUp(data);
    return 0;
}