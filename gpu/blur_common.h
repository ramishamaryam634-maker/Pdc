// Shared helpers for the three 5x5 box-blur versions (naive / optimized / async).
// Image: raw 8-bit grayscale, row-major, no header (from gen_image.py).
// Blur:  out(x,y) = round( sum_{dy,dx in -2..2} in(clamp(x+dx), clamp(y+dy)) / 25 )
//        borders are handled by clamping to the nearest edge pixel.
#pragma once
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define RADIUS 2
#define KSIZE (2 * RADIUS + 1)

#define CUDA_CHECK(call)                                                          \
    do {                                                                          \
        cudaError_t e_ = (call);                                                  \
        if (e_ != cudaSuccess) {                                                  \
            fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_),   \
                    __FILE__, __LINE__);                                          \
            exit(1);                                                              \
        }                                                                         \
    } while (0)

__host__ __device__ inline int clampi(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static unsigned char *read_raw(const char *path, size_t n) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    unsigned char *buf = (unsigned char *)malloc(n);
    if (fread(buf, 1, n, f) != n) { fprintf(stderr, "short read on %s\n", path); exit(1); }
    fclose(f);
    return buf;
}

static void write_raw(const char *path, const unsigned char *buf, size_t n) {
    FILE *f = fopen(path, "wb");
    if (!f) { perror(path); exit(1); }
    fwrite(buf, 1, n, f);
    fclose(f);
}
