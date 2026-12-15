// Shared-memory (tiled) 5x5 box blur kernel, used by optimized.cu and async.cu.
//
// Thread/block layout
//   block = 32 x 8 threads (256 threads, 8 warps); each block produces a 32 x 32 output tile,
//   so every thread computes 4 output pixels (rows ty, ty+8, ty+16, ty+24).
//   grid  = ceil(W/32) x ceil(rows/32)
// Memory
//   1. The block cooperatively copies its 36 x 36 input tile (32x32 + a 2-pixel halo on each
//      side) from global into __shared__ memory ONCE. Consecutive threads load consecutive
//      bytes of the same image row -> coalesced global loads.
//   2. __syncthreads(), then all 25 neighbour reads of every pixel come from shared memory.
//      Global reads per output pixel: 25 (naive)  ->  36*36/1024 = 1.27 (tiled).
//   3. Output writes: a warp writes 32 consecutive bytes of one row -> coalesced.
#pragma once
#include "blur_common.h"

#define TILE_W 32
#define TILE_H 32
#define BLOCK_Y 8
#define SH_W (TILE_W + 2 * RADIUS)   // 36
#define SH_H (TILE_H + 2 * RADIUS)   // 36
#define SH_PITCH 40                  // row pitch padded to a multiple of 4 bytes (bank aligned)

// Blurs image rows [row0, row_end) of a w x h image. Reads may touch rows row0-2 .. row_end+1
// (clamped to the image), so those rows must already be on the device.
__global__ void blur_tiled(const unsigned char *__restrict__ in, unsigned char *__restrict__ out,
                           int w, int h, int row0, int row_end) {
    __shared__ unsigned char tile[SH_H][SH_PITCH];

    const int bx = blockIdx.x * TILE_W;
    const int by = row0 + blockIdx.y * TILE_H;
    const int tid = threadIdx.y * TILE_W + threadIdx.x;
    // last input row this band may read: its own last row + halo (or the image's last row).
    // Tile rows past it are never used for an output row < row_end, so clamping there is safe
    // and keeps the async version from reading rows another stream has not copied yet.
    const int ylast = min(row_end + RADIUS, h) - 1;

    // 1) cooperative, coalesced load of the 36x36 tile (+halo) into shared memory
    for (int i = tid; i < SH_H * SH_W; i += TILE_W * BLOCK_Y) {
        const int r = i / SH_W, c = i % SH_W;
        const int gy = clampi(by - RADIUS + r, 0, ylast);
        const int gx = clampi(bx - RADIUS + c, 0, w - 1);
        tile[r][c] = in[gy * w + gx];
    }
    __syncthreads();

    // 2) every thread computes 4 output pixels from shared memory only
    const int x = bx + threadIdx.x;
    if (x >= w) return;
#pragma unroll
    for (int k = 0; k < TILE_H; k += BLOCK_Y) {
        const int ty = threadIdx.y + k;
        const int y = by + ty;
        if (y >= row_end) break;
        int sum = 0;
#pragma unroll
        for (int dy = 0; dy < KSIZE; ++dy)
#pragma unroll
            for (int dx = 0; dx < KSIZE; ++dx)
                sum += tile[ty + dy][threadIdx.x + dx];
        out[y * w + x] = (unsigned char)((sum + KSIZE * KSIZE / 2) / (KSIZE * KSIZE));
    }
}

inline dim3 tiled_grid(int w, int rows) {
    return dim3((w + TILE_W - 1) / TILE_W, (rows + TILE_H - 1) / TILE_H);
}
inline dim3 tiled_block() { return dim3(TILE_W, BLOCK_Y); }
