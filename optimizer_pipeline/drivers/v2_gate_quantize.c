#include "TTDDMemoryBandwidth.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct { int rows; int cols; } Workload;

static const Workload kWorkloads[] = {
    {1, 16},
    {3, 48},
    {7, 512},
    {13, 3072},
};
static const int kNumWorkloads = (int)(sizeof(kWorkloads) / sizeof(kWorkloads[0]));

static uint64_t splitmix_next(uint64_t *state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1.0e6;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static double median_ms(double *values, int count) {
    qsort(values, (size_t)count, sizeof(double), cmp_double);
    if (count % 2 == 1) return values[count / 2];
    return 0.5 * (values[count / 2 - 1] + values[count / 2]);
}

static uint16_t f32_to_bf16(float value) {
    uint32_t bits = 0;
    memcpy(&bits, &value, sizeof(bits));
    uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return (uint16_t)(bits >> 16);
}

static float bf16_to_f32(uint16_t bits) {
    uint32_t value = (uint32_t)bits << 16;
    float out = 0.0f;
    memcpy(&out, &value, sizeof(out));
    return out;
}

static float boundary_value(int index, uint64_t *rng) {
    static const float specials[] = {
        0.0f, -0.0f, 1.0e-18f, -1.0e-18f, 1.0f, -1.0f,
        2.5f, -2.5f, 123.75f, -123.75f, 0.33333334f, -0.33333334f,
    };
    if (index < (int)(sizeof(specials) / sizeof(specials[0]))) return specials[index];
    uint64_t r = splitmix_next(rng);
    double unit = (double)(r >> 11) * (1.0 / 9007199254740992.0);
    return (float)((unit * 2.0 - 1.0) * 64.0);
}

static void fill_inputs(uint16_t *src, int rows, int cols, uint64_t *rng) {
    int n = rows * cols;
    for (int i = 0; i < n; ++i) {
        src[i] = f32_to_bf16(boundary_value(i, rng));
    }
}

static void fill_baseline(uint16_t *src, int rows, int cols) {
    uint64_t rng = 0xA24BAED4963EE407ULL;
    fill_inputs(src, rows, cols, &rng);
}

static int write_golden(const char *path, int8_t **qbufs, float **sbufs) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    const char magic[8] = {'G','O','L','D','Q','0','1','\0'};
    uint32_t nw = (uint32_t)kNumWorkloads;
    if (fwrite(magic, 1, 8, f) != 8 || fwrite(&nw, sizeof(nw), 1, f) != 1) { fclose(f); return -1; }
    for (int w = 0; w < kNumWorkloads; ++w) {
        uint32_t rows = (uint32_t)kWorkloads[w].rows;
        uint32_t cols = (uint32_t)kWorkloads[w].cols;
        fwrite(&rows, sizeof(rows), 1, f);
        fwrite(&cols, sizeof(cols), 1, f);
        fwrite(qbufs[w], 1, (size_t)rows * cols, f);
        fwrite(sbufs[w], sizeof(float), rows, f);
    }
    fclose(f);
    return 0;
}

static int read_golden(const char *path, int8_t **qbufs, float **sbufs) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    char magic[8] = {0};
    uint32_t nw = 0;
    if (fread(magic, 1, 8, f) != 8 || memcmp(magic, "GOLDQ01", 8) != 0) { fclose(f); return -2; }
    if (fread(&nw, sizeof(nw), 1, f) != 1 || nw != (uint32_t)kNumWorkloads) { fclose(f); return -3; }
    for (int w = 0; w < kNumWorkloads; ++w) {
        uint32_t rows = 0, cols = 0;
        if (fread(&rows, sizeof(rows), 1, f) != 1 || fread(&cols, sizeof(cols), 1, f) != 1) { fclose(f); return -4; }
        if ((int)rows != kWorkloads[w].rows || (int)cols != kWorkloads[w].cols) { fclose(f); return -5; }
        if (fread(qbufs[w], 1, (size_t)rows * cols, f) != (size_t)rows * cols) { fclose(f); return -6; }
        if (fread(sbufs[w], sizeof(float), rows, f) != rows) { fclose(f); return -7; }
    }
    fclose(f);
    return 0;
}

int main(int argc, char **argv) {
    const char *golden_path = NULL;
    const char *capture_path = NULL;
    int iterations = 20;
    int warmup = 3;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--golden") == 0 && i + 1 < argc) golden_path = argv[++i];
        else if (strcmp(argv[i], "--capture") == 0 && i + 1 < argc) capture_path = argv[++i];
        else if (strcmp(argv[i], "--iterations") == 0 && i + 1 < argc) iterations = atoi(argv[++i]);
        else if (strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) warmup = atoi(argv[++i]);
    }
    if (iterations < 1) iterations = 1;

    int8_t *qcur[8] = {0};
    float *scur[8] = {0};
    int8_t *qgold[8] = {0};
    float *sgold[8] = {0};
    uint16_t *inputs[8] = {0};
    for (int w = 0; w < kNumWorkloads; ++w) {
        size_t n = (size_t)kWorkloads[w].rows * (size_t)kWorkloads[w].cols;
        inputs[w] = (uint16_t *)malloc(n * sizeof(uint16_t));
        qcur[w] = (int8_t *)malloc(n);
        scur[w] = (float *)malloc((size_t)kWorkloads[w].rows * sizeof(float));
        qgold[w] = (int8_t *)malloc(n);
        sgold[w] = (float *)malloc((size_t)kWorkloads[w].rows * sizeof(float));
        if (!inputs[w] || !qcur[w] || !scur[w] || !qgold[w] || !sgold[w]) {
            printf("{\"correct\":false,\"error\":\"allocation failed\",\"workloads\":[]}\n");
            return 2;
        }
        fill_baseline(inputs[w], kWorkloads[w].rows, kWorkloads[w].cols);
    }

    if (capture_path) {
        for (int w = 0; w < kNumWorkloads; ++w) {
            ttdd_v2_quantize_bf16_to_q8_rows(inputs[w], kWorkloads[w].rows, kWorkloads[w].cols, qcur[w], scur[w]);
        }
        if (write_golden(capture_path, qcur, scur) != 0) {
            printf("{\"correct\":false,\"error\":\"could not write golden\",\"workloads\":[]}\n");
            return 3;
        }
    }

    int loaded = 0;
    if (golden_path) {
        loaded = read_golden(golden_path, qgold, sgold);
        if (loaded != 0) {
            printf("{\"correct\":false,\"error\":\"could not read golden (%d)\",\"workloads\":[]}\n", loaded);
            return 4;
        }
    }

    int all_ok = 1;
    double err_max_abs = 0.0;
    double err_max_rel = 0.0;
    printf("{\"correct\":%s,\"workloads\":[", loaded == 0 ? "true" : "false");
    for (int w = 0; w < kNumWorkloads; ++w) {
        int rows = kWorkloads[w].rows;
        int cols = kWorkloads[w].cols;
        size_t n = (size_t)rows * (size_t)cols;
        ttdd_v2_quantize_bf16_to_q8_rows(inputs[w], rows, cols, qcur[w], scur[w]);
        int ok = 1;
        double w_abs = 0.0, w_rel = 0.0;
        if (golden_path) {
            for (size_t i = 0; i < n; ++i) {
                if (qcur[w][i] != qgold[w][i]) { ok = 0; w_abs = fmax(w_abs, (double)abs((int)qcur[w][i] - (int)qgold[w][i])); }
            }
            for (int r = 0; r < rows; ++r) {
                float a = scur[w][r], b = sgold[w][r];
                if (!isfinite(a)) ok = 0;
                double diff = fabs((double)a - (double)b);
                double rel = diff / fmax(1e-12, fabs((double)b));
                w_abs = fmax(w_abs, diff);
                w_rel = fmax(w_rel, rel);
                if (diff > 1e-3 + 1e-4 * fabs((double)b)) ok = 0;
            }
        } else {
            for (int r = 0; r < rows; ++r) if (!isfinite(scur[w][r])) ok = 0;
        }
        if (!ok) all_ok = 0;
        err_max_abs = fmax(err_max_abs, w_abs);
        err_max_rel = fmax(err_max_rel, w_rel);

        double *times = (double *)malloc((size_t)iterations * sizeof(double));
        for (int it = 0; it < warmup; ++it) {
            fill_inputs(inputs[w], rows, cols, &(uint64_t){0xA24BAED4963EE407ULL});
            ttdd_v2_quantize_bf16_to_q8_rows(inputs[w], rows, cols, qcur[w], scur[w]);
        }
        fill_baseline(inputs[w], rows, cols);
        for (int it = 0; it < iterations; ++it) {
            double t0 = now_ms();
            ttdd_v2_quantize_bf16_to_q8_rows(inputs[w], rows, cols, qcur[w], scur[w]);
            double t1 = now_ms();
            times[it] = t1 - t0;
        }
        double med = median_ms(times, iterations);
        free(times);
        double bytes = (double)(n * (sizeof(uint16_t) + sizeof(int8_t)) + (size_t)rows * sizeof(float));
        double gbps = med > 0.0 ? bytes / (med * 1.0e6) : 0.0;
        printf("%s{\"rows\":%d,\"cols\":%d,\"median_ms\":%.6f,\"gbps\":%.4f,\"ok\":%s}",
               w == 0 ? "" : ",", rows, cols, med, gbps, ok ? "true" : "false");
    }
    printf("],\"max_abs_err\":%.9g,\"max_rel_err\":%.9g}\n", err_max_abs, err_max_rel);

    for (int w = 0; w < kNumWorkloads; ++w) {
        free(inputs[w]); free(qcur[w]); free(scur[w]); free(qgold[w]); free(sgold[w]);
    }
    return all_ok ? 0 : 1;
}
