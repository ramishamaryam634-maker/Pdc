// Version 1 - NAIVE 5x5 box blur.
// One thread per output pixel; every thread reads all 25 neighbours straight from global
// memory (neighbouring threads re-read the same overlapping pixels), no other optimization.
//
// Build: nvcc -O3 -arch=sm_75 -Xptxas -v naive.cu -o naive
// Run:   ./naive image.raw 4096 out_naive.raw [iterations]
// Prints: KERNEL_MS=<average kernel time>  TOTAL_MS=<H2D + kernel + D2H>
#include "blur_common.h"

__global__ void blur_naive(const unsigned char *in, unsigned char *out, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    int sum = 0;
    for (int dy = -RADIUS; dy <= RADIUS; ++dy) {
        int yy = clampi(y + dy, 0, h - 1);
        for (int dx = -RADIUS; dx <= RADIUS; ++dx) {
            int xx = clampi(x + dx, 0, w - 1);
            sum += in[yy * w + xx];                    // global-memory read, 25 per thread
        }
    }
    out[y * w + x] = (unsigned char)((sum + KSIZE * KSIZE / 2) / (KSIZE * KSIZE));
}

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: %s image.raw size out.raw [iters]\n", argv[0]); return 1; }
    const int w = atoi(argv[2]), h = w, iters = argc > 4 ? atoi(argv[4]) : 20;
    const size_t n = (size_t)w * h;
    unsigned char *h_in = read_raw(argv[1], n), *h_out = (unsigned char *)malloc(n);

    unsigned char *d_in, *d_out;
    CUDA_CHECK(cudaMalloc(&d_in, n));
    CUDA_CHECK(cudaMalloc(&d_out, n));
    dim3 block(16, 16), grid((w + 15) / 16, (h + 15) / 16);

    cudaEvent_t t0, t1, t2, t3;
    cudaEventCreate(&t0); cudaEventCreate(&t1); cudaEventCreate(&t2); cudaEventCreate(&t3);

    // end-to-end single pass: copy in, blur, copy out
    cudaEventRecord(t0);
    CUDA_CHECK(cudaMemcpy(d_in, h_in, n, cudaMemcpyHostToDevice));
    blur_naive<<<grid, block>>>(d_in, d_out, w, h);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(h_out, d_out, n, cudaMemcpyDeviceToHost));
    cudaEventRecord(t1);
    cudaEventSynchronize(t1);
    float total_ms; cudaEventElapsedTime(&total_ms, t0, t1);

    // kernel-only timing, averaged over several launches (first launch above = warm-up)
    cudaEventRecord(t2);
    for (int i = 0; i < iters; ++i) blur_naive<<<grid, block>>>(d_in, d_out, w, h);
    cudaEventRecord(t3);
    CUDA_CHECK(cudaEventSynchronize(t3));
    float k_ms; cudaEventElapsedTime(&k_ms, t2, t3);
    k_ms /= iters;

    write_raw(argv[3], h_out, n);
    printf("VERSION=naive\nKERNEL_MS=%.4f\nTOTAL_MS=%.4f\n", k_ms, total_ms);
    cudaFree(d_in); cudaFree(d_out); free(h_in); free(h_out);
    return 0;
}
