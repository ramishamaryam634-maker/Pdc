/* Part-IV program: CPU-only 5x5 box blur (same maths as the Part-III GPU kernels),
 * parallelised over image rows with OpenMP. Runs unchanged on the edge device (laptop /
 * lab PC) and on the cloud VM.
 *
 * Build: gcc -O2 -fopenmp blur_omp.c -o blur_omp
 * Run:   ./blur_omp image.raw 4096 out.raw <threads> [repeats]
 * Prints: THREADS=<t>  COMPUTE_S=<best of repeats>  CHECKSUM=<sum of output pixels>
 */
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>

static int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

static void blur(const unsigned char *in, unsigned char *out, int w, int h) {
    int y;
#pragma omp parallel for schedule(static)
    for (y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            int sum = 0;
            for (int dy = -2; dy <= 2; ++dy) {
                const unsigned char *row = in + (size_t)clampi(y + dy, 0, h - 1) * w;
                for (int dx = -2; dx <= 2; ++dx) sum += row[clampi(x + dx, 0, w - 1)];
            }
            out[(size_t)y * w + x] = (unsigned char)((sum + 12) / 25);
        }
    }
}

int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s image.raw size out.raw threads [repeats]\n", argv[0]);
        return 1;
    }
    const int w = atoi(argv[2]), h = w, threads = atoi(argv[4]);
    const int repeats = argc > 5 ? atoi(argv[5]) : 3;
    const size_t n = (size_t)w * h;
    unsigned char *in = malloc(n), *out = malloc(n);
    FILE *f = fopen(argv[1], "rb");
    if (!f || fread(in, 1, n, f) != n) { fprintf(stderr, "cannot read %s\n", argv[1]); return 1; }
    fclose(f);

    omp_set_num_threads(threads);
    double best = 1e30;
    for (int r = 0; r < repeats; ++r) {
        double t0 = omp_get_wtime();
        blur(in, out, w, h);
        double t = omp_get_wtime() - t0;
        if (t < best) best = t;
    }
    unsigned long long checksum = 0;
    for (size_t i = 0; i < n; ++i) checksum += out[i];
    f = fopen(argv[3], "wb");
    fwrite(out, 1, n, f);
    fclose(f);
    printf("THREADS=%d\nCOMPUTE_S=%.4f\nCHECKSUM=%llu\n", threads, best, checksum);
    free(in);
    free(out);
    return 0;
}
