// Version 3 - ASYNCHRONOUS 5x5 box blur with 4 CUDA streams.
// The image is split into 4 horizontal bands. Band b runs in stream b:
//     H2D copy of band b (+2 halo rows)  ->  blur_tiled on band b  ->  D2H copy of band b
// Because each band is in its own stream and the host buffers are pinned (cudaMallocHost),
// the copy engines move band b+1 while the SMs are still blurring band b -> transfer/compute
// overlap. For comparison the exact same work is also issued into ONE stream (no overlap).
//
// Build: nvcc -O3 -arch=sm_75 -Xptxas -v async.cu -o async
// Run:   ./async image.raw 4096 out_async.raw [iterations]
// Prints: KERNEL_MS = sum of the 4 band kernels (compute only)
//         ASYNC_MS  = whole 4-stream run incl. all transfers
//         SERIAL_MS = same work in a single stream (no overlap), for comparison
#include <cstring>
#include "blur_tiled.cuh"

#define NBANDS 4

struct Bufs { unsigned char *h_in, *h_out, *d_in, *d_out; int w, h; };

// Issues the 4 bands; streams[b % nstreams] is used, so nstreams=1 means fully serial.
static void issue(const Bufs &B, cudaStream_t *streams, int nstreams, cudaEvent_t *kb, cudaEvent_t *ke) {
    const int band = B.h / NBANDS;
    for (int b = 0; b < NBANDS; ++b) {
        cudaStream_t s = streams[b % nstreams];
        const int r0 = b * band, r1 = (b == NBANDS - 1) ? B.h : r0 + band;
        const int in0 = r0 - RADIUS < 0 ? 0 : r0 - RADIUS;              // halo rows above
        const int in1 = r1 + RADIUS > B.h ? B.h : r1 + RADIUS;          // halo rows below
        CUDA_CHECK(cudaMemcpyAsync(B.d_in + (size_t)in0 * B.w, B.h_in + (size_t)in0 * B.w,
                                   (size_t)(in1 - in0) * B.w, cudaMemcpyHostToDevice, s));
        cudaEventRecord(kb[b], s);
        blur_tiled<<<tiled_grid(B.w, r1 - r0), tiled_block(), 0, s>>>(B.d_in, B.d_out, B.w, B.h, r0, r1);
        cudaEventRecord(ke[b], s);
        CUDA_CHECK(cudaMemcpyAsync(B.h_out + (size_t)r0 * B.w, B.d_out + (size_t)r0 * B.w,
                                   (size_t)(r1 - r0) * B.w, cudaMemcpyDeviceToHost, s));
    }
}

// Runs one full pass, returns wall time (ms) and adds the band kernel times to *kernel_sum.
static float run(const Bufs &B, cudaStream_t *streams, int nstreams, float *kernel_sum) {
    cudaEvent_t start, stop, kb[NBANDS], ke[NBANDS];
    cudaEventCreate(&start); cudaEventCreate(&stop);
    for (int b = 0; b < NBANDS; ++b) { cudaEventCreate(&kb[b]); cudaEventCreate(&ke[b]); }
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaEventRecord(start, 0);              // legacy default stream: waits for nothing pending
    issue(B, streams, nstreams, kb, ke);
    cudaEventRecord(stop, 0);               // legacy default stream: completes after ALL streams
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaGetLastError());
    float ms; cudaEventElapsedTime(&ms, start, stop);
    float ks = 0;
    for (int b = 0; b < NBANDS; ++b) { float t; cudaEventElapsedTime(&t, kb[b], ke[b]); ks += t; }
    *kernel_sum += ks;
    for (int b = 0; b < NBANDS; ++b) { cudaEventDestroy(kb[b]); cudaEventDestroy(ke[b]); }
    cudaEventDestroy(start); cudaEventDestroy(stop);
    return ms;
}

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: %s image.raw size out.raw [iters]\n", argv[0]); return 1; }
    Bufs B;
    B.w = B.h = atoi(argv[2]);
    const int iters = argc > 4 ? atoi(argv[4]) : 20;
    const size_t n = (size_t)B.w * B.h;

    unsigned char *tmp = read_raw(argv[1], n);
    CUDA_CHECK(cudaMallocHost(&B.h_in, n));      // pinned memory: required for real async copies
    CUDA_CHECK(cudaMallocHost(&B.h_out, n));
    memcpy(B.h_in, tmp, n);
    free(tmp);
    CUDA_CHECK(cudaMalloc(&B.d_in, n));
    CUDA_CHECK(cudaMalloc(&B.d_out, n));

    cudaStream_t streams[NBANDS];
    for (int b = 0; b < NBANDS; ++b) CUDA_CHECK(cudaStreamCreate(&streams[b]));

    float dummy = 0;
    run(B, streams, NBANDS, &dummy);             // warm-up

    float async_ms = 0, serial_ms = 0, k_async = 0, k_serial = 0;
    for (int i = 0; i < iters; ++i) {
        async_ms += run(B, streams, NBANDS, &k_async);    // 4 streams -> overlap
        serial_ms += run(B, streams, 1, &k_serial);       // 1 stream  -> no overlap
    }
    async_ms /= iters; serial_ms /= iters; k_async /= iters;

    run(B, streams, NBANDS, &dummy);             // final pass whose output is saved
    write_raw(argv[3], B.h_out, n);
    printf("VERSION=async\nKERNEL_MS=%.4f\nASYNC_MS=%.4f\nSERIAL_MS=%.4f\n", k_async, async_ms, serial_ms);

    for (int b = 0; b < NBANDS; ++b) cudaStreamDestroy(streams[b]);
    cudaFree(B.d_in); cudaFree(B.d_out); cudaFreeHost(B.h_in); cudaFreeHost(B.h_out);
    return 0;
}
