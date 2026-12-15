// Version 2 - OPTIMIZED 5x5 box blur: same computation as naive.cu, but each block stages
// its input tile in __shared__ memory once (no repeated global reads of overlapping pixels)
// with coalesced loads and stores. Kernel: blur_tiled() in blur_tiled.cuh.
//
// Build: nvcc -O3 -arch=sm_75 -Xptxas -v optimized.cu -o optimized
//        (-Xptxas -v prints "... bytes smem" for blur_tiled = proof shared memory is used)
// Run:   ./optimized image.raw 4096 out_optimized.raw [iterations]
#include "blur_tiled.cuh"

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: %s image.raw size out.raw [iters]\n", argv[0]); return 1; }
    const int w = atoi(argv[2]), h = w, iters = argc > 4 ? atoi(argv[4]) : 20;
    const size_t n = (size_t)w * h;
    unsigned char *h_in = read_raw(argv[1], n), *h_out = (unsigned char *)malloc(n);

    unsigned char *d_in, *d_out;
    CUDA_CHECK(cudaMalloc(&d_in, n));
    CUDA_CHECK(cudaMalloc(&d_out, n));
    const dim3 grid = tiled_grid(w, h), block = tiled_block();

    cudaEvent_t t0, t1, t2, t3;
    cudaEventCreate(&t0); cudaEventCreate(&t1); cudaEventCreate(&t2); cudaEventCreate(&t3);

    cudaEventRecord(t0);
    CUDA_CHECK(cudaMemcpy(d_in, h_in, n, cudaMemcpyHostToDevice));
    blur_tiled<<<grid, block>>>(d_in, d_out, w, h, 0, h);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(h_out, d_out, n, cudaMemcpyDeviceToHost));
    cudaEventRecord(t1);
    cudaEventSynchronize(t1);
    float total_ms; cudaEventElapsedTime(&total_ms, t0, t1);

    cudaEventRecord(t2);
    for (int i = 0; i < iters; ++i) blur_tiled<<<grid, block>>>(d_in, d_out, w, h, 0, h);
    cudaEventRecord(t3);
    CUDA_CHECK(cudaEventSynchronize(t3));
    float k_ms; cudaEventElapsedTime(&k_ms, t2, t3);
    k_ms /= iters;

    write_raw(argv[3], h_out, n);
    printf("VERSION=optimized\nKERNEL_MS=%.4f\nTOTAL_MS=%.4f\n", k_ms, total_ms);
    cudaFree(d_in); cudaFree(d_out); free(h_in); free(h_out);
    return 0;
}
