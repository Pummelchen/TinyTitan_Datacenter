#include "TTDDMemoryBandwidth.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define GATE_ROWS 512
#define GATE_COLS 3072
#define MAX_SPINE 16

static const int kSpineWorkloads[] = {1, 2, 3, 4};
static const int kNumWorkloads = (int)(sizeof(kSpineWorkloads) / sizeof(kSpineWorkloads[0]));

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

static float rand_unit(uint64_t *rng) {
    uint64_t r = splitmix_next(rng);
    return (float)((double)(r >> 11) * (1.0 / 9007199254740992.0));
}

static void fill_tensors(int8_t *gate_i8, float *gate_scale, float *bias, uint16_t *x_bf16) {
    uint64_t rng = 0x123456789ABCDEF0ULL;
    for (int i = 0; i < GATE_ROWS * GATE_COLS; ++i) {
        gate_i8[i] = (int8_t)((int)(splitmix_next(&rng) % 255u) - 127);
    }
    for (int r = 0; r < GATE_ROWS; ++r) {
        gate_scale[r] = (0.01f + rand_unit(&rng) * 0.02f) / 127.0f;
        bias[r] = (rand_unit(&rng) * 2.0f - 1.0f) * 0.5f;
    }
    for (int i = 0; i < MAX_SPINE * GATE_COLS; ++i) {
        float v = (rand_unit(&rng) * 2.0f - 1.0f) * 8.0f;
        x_bf16[i] = f32_to_bf16(v);
    }
    /* Boundary rows: zeros, negatives, small values. */
    for (int c = 0; c < GATE_COLS; ++c) {
        x_bf16[c] = f32_to_bf16((c % 3 == 0) ? 0.0f : ((c % 3 == 1) ? -1.0f : 1.0e-4f));
    }
}

static int write_golden(const char *path, float *gold) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    const char magic[8] = {'G','O','L','D','P','0','1','\0'};
    uint32_t nw = (uint32_t)kNumWorkloads;
    if (fwrite(magic, 1, 8, f) != 8 || fwrite(&nw, sizeof(nw), 1, f) != 1) { fclose(f); return -1; }
    for (int w = 0; w < kNumWorkloads; ++w) {
        int spine = kSpineWorkloads[w];
        uint32_t s = (uint32_t)spine;
        fwrite(&s, sizeof(s), 1, f);
        fwrite(gold + (size_t)w * MAX_SPINE * GATE_ROWS, sizeof(float), (size_t)spine * GATE_ROWS, f);
    }
    fclose(f);
    return 0;
}

static int read_golden(const char *path, float *gold) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    char magic[8] = {0};
    uint32_t nw = 0;
    if (fread(magic, 1, 8, f) != 8 || memcmp(magic, "GOLDP01", 8) != 0) { fclose(f); return -2; }
    if (fread(&nw, sizeof(nw), 1, f) != 1 || nw != (uint32_t)kNumWorkloads) { fclose(f); return -3; }
    for (int w = 0; w < kNumWorkloads; ++w) {
        uint32_t s = 0;
        if (fread(&s, sizeof(s), 1, f) != 1 || (int)s != kSpineWorkloads[w]) { fclose(f); return -4; }
        if (fread(gold + (size_t)w * MAX_SPINE * GATE_ROWS, sizeof(float), (size_t)s * GATE_ROWS, f) != (size_t)s * GATE_ROWS) {
            fclose(f); return -5;
        }
    }
    fclose(f);
    return 0;
}

int main(int argc, char **argv) {
    const char *golden_path = NULL;
    const char *capture_path = NULL;
    int iterations = 8;
    int warmup = 2;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--golden") == 0 && i + 1 < argc) golden_path = argv[++i];
        else if (strcmp(argv[i], "--capture") == 0 && i + 1 < argc) capture_path = argv[++i];
        else if (strcmp(argv[i], "--iterations") == 0 && i + 1 < argc) iterations = atoi(argv[++i]);
        else if (strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) warmup = atoi(argv[++i]);
    }
    if (iterations < 1) iterations = 1;

    int8_t *gate_i8 = (int8_t *)malloc((size_t)GATE_ROWS * GATE_COLS);
    float *gate_scale = (float *)malloc(GATE_ROWS * sizeof(float));
    float *bias = (float *)malloc(GATE_ROWS * sizeof(float));
    uint16_t *x_bf16 = (uint16_t *)malloc((size_t)MAX_SPINE * GATE_COLS * sizeof(uint16_t));
    int8_t *x_i8 = (int8_t *)malloc((size_t)MAX_SPINE * GATE_COLS);
    float *x_scale = (float *)malloc(MAX_SPINE * sizeof(float));
    float *out = (float *)malloc((size_t)MAX_SPINE * GATE_ROWS * sizeof(float));
    float *gold = (float *)calloc((size_t)kNumWorkloads * MAX_SPINE * GATE_ROWS, sizeof(float));
    if (!gate_i8 || !gate_scale || !bias || !x_bf16 || !x_i8 || !x_scale || !out || !gold) {
        printf("{\"correct\":false,\"error\":\"allocation failed\",\"workloads\":[]}\n");
        return 2;
    }
    fill_tensors(gate_i8, gate_scale, bias, x_bf16);

    if (capture_path) {
        for (int w = 0; w < kNumWorkloads; ++w) {
            int spine = kSpineWorkloads[w];
            memset(out, 0, (size_t)spine * GATE_ROWS * sizeof(float));
            ttdd_v2_project_q8_gate_sdot(gate_i8, gate_scale, bias, x_bf16, spine, x_i8, x_scale, out);
            memcpy(gold + (size_t)w * MAX_SPINE * GATE_ROWS, out, (size_t)spine * GATE_ROWS * sizeof(float));
        }
        if (write_golden(capture_path, gold) != 0) {
            printf("{\"correct\":false,\"error\":\"could not write golden\",\"workloads\":[]}\n");
            return 3;
        }
    }

    int have_gold = 0;
    if (golden_path) {
        int rc = read_golden(golden_path, gold);
        if (rc != 0) {
            printf("{\"correct\":false,\"error\":\"could not read golden (%d)\",\"workloads\":[]}\n", rc);
            return 4;
        }
        have_gold = 1;
    }

    int all_ok = 1;
    double max_abs = 0.0, max_rel = 0.0;
    printf("{\"correct\":%s,\"workloads\":[", have_gold ? "true" : "false");
    for (int w = 0; w < kNumWorkloads; ++w) {
        int spine = kSpineWorkloads[w];
        int ok = 1;
        double w_abs = 0.0, w_rel = 0.0;
        double *times = (double *)malloc((size_t)iterations * sizeof(double));
        for (int it = 0; it < warmup; ++it) {
            ttdd_v2_project_q8_gate_sdot(gate_i8, gate_scale, bias, x_bf16, spine, x_i8, x_scale, out);
        }
        for (int it = 0; it < iterations; ++it) {
            double t0 = now_ms();
            ttdd_v2_project_q8_gate_sdot(gate_i8, gate_scale, bias, x_bf16, spine, x_i8, x_scale, out);
            double t1 = now_ms();
            times[it] = t1 - t0;
        }
        double med = median_ms(times, iterations);
        free(times);
        if (have_gold) {
            float *ref = gold + (size_t)w * MAX_SPINE * GATE_ROWS;
            for (int i = 0; i < spine * GATE_ROWS; ++i) {
                float a = out[i], b = ref[i];
                if (!isfinite(a)) { ok = 0; continue; }
                double diff = fabs((double)a - (double)b);
                double rel = diff / fmax(1e-9, fabs((double)b));
                w_abs = fmax(w_abs, diff);
                w_rel = fmax(w_rel, rel);
                if (diff > 2e-3 + 2e-4 * fabs((double)b)) ok = 0;
            }
        }
        if (!ok) all_ok = 0;
        max_abs = fmax(max_abs, w_abs);
        max_rel = fmax(max_rel, w_rel);
        printf("%s{\"spine_rows\":%d,\"median_ms\":%.6f,\"ok\":%s}", w == 0 ? "" : ",", spine, med, ok ? "true" : "false");
    }
    printf("],\"max_abs_err\":%.9g,\"max_rel_err\":%.9g}\n", max_abs, max_rel);
    free(gate_i8); free(gate_scale); free(bias); free(x_bf16); free(x_i8); free(x_scale); free(out); free(gold);
    return all_ok ? 0 : 1;
}
