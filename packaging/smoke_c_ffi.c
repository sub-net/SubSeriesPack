/*
 * C99 smoke test for libsub_seriespack.
 *
 * cc -std=c99 -Wall -Wextra -Werror -pedantic packaging/smoke_c_ffi.c \
 *    -Icrates/sub-seriespack-ffi/include -L<libdir> -Wl,-rpath,<libdir> -lsub_seriespack -lm
 *
 * Exercises both:
 *   1. Heap-free fixed-buffer streaming encoder/decoder
 *   2. Seekable SSP1 archive pack / info / verify / decode_range / decode_minmax_bins + error handling
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sub_seriespack.h"

static int bits_eq_f64(double a, double b) {
    uint64_t ua = 0;
    uint64_t ub = 0;
    memcpy(&ua, &a, sizeof(ua));
    memcpy(&ub, &b, sizeof(ub));
    return ua == ub;
}

static int test_streaming_api(void) {
    uint8_t stream_buf[4096];
    SubSeriesPackStreamEncoder enc;
    SubSeriesPackStreamDecoder dec;
    size_t written = 0;
    int32_t rc;
    size_t i;

    const int64_t ts_in[8] = {
        1700000000000LL,
        1700000060000LL,
        1700000120000LL,
        1700000180005LL,
        1700000240000LL,
        1700086640000LL, /* 24 h gap */
        1700086700000LL,
        1700086760000LL
    };
    double val_in[8];
    uint64_t neg_zero_bits = UINT64_C(0x8000000000000000);
    uint64_t nan_payload_bits = UINT64_C(0x7ff8000000005a5a);

    val_in[0] = 21.40;
    val_in[1] = 21.45;
    val_in[2] = 21.45; /* exact repeat */
    val_in[3] = 21.50;
    val_in[4] = 0.0;
    memcpy(&val_in[5], &neg_zero_bits, sizeof(double));
    val_in[6] = 101.325;
    memcpy(&val_in[7], &nan_payload_bits, sizeof(double));

    /* Error path: NULL buffer */
    rc = sub_seriespack_stream_init(&enc, NULL, sizeof(stream_buf));
    if (rc != SUB_SERIESPACK_ERR_NULL) {
        fprintf(stderr, "smoke: expected ERR_NULL from stream_init, got %d\n", rc);
        return 1;
    }

    /* Normal streaming encode */
    rc = sub_seriespack_stream_init(&enc, stream_buf, sizeof(stream_buf));
    if (rc != SUB_SERIESPACK_OK) {
        fprintf(stderr, "smoke: stream_init failed: %s\n", sub_seriespack_error());
        return 1;
    }
    for (i = 0; i < 8; ++i) {
        rc = sub_seriespack_stream_push(&enc, ts_in[i], val_in[i]);
        if (rc != SUB_SERIESPACK_OK) {
            fprintf(stderr, "smoke: stream_push[%zu] failed: %s\n", i, sub_seriespack_error());
            return 1;
        }
    }
    if (sub_seriespack_stream_sample_count(&enc) != 8) {
        fprintf(stderr, "smoke: stream_sample_count mismatch\n");
        return 1;
    }
    rc = sub_seriespack_stream_finish(&enc, &written);
    if (rc != SUB_SERIESPACK_OK || written == 0 || written > sizeof(stream_buf)) {
        fprintf(stderr, "smoke: stream_finish failed: %s\n", sub_seriespack_error());
        return 1;
    }
    printf("stream encoded 8 samples into %zu bytes\n", written);

    /* Normal streaming decode */
    rc = sub_seriespack_stream_dec_init(&dec, stream_buf, written);
    if (rc != SUB_SERIESPACK_OK) {
        fprintf(stderr, "smoke: stream_dec_init failed: %s\n", sub_seriespack_error());
        return 1;
    }
    for (i = 0; i < 8; ++i) {
        int64_t got_ts = 0;
        double got_v = 0.0;
        rc = sub_seriespack_stream_dec_next(&dec, &got_ts, &got_v);
        if (rc != SUB_SERIESPACK_OK) {
            fprintf(stderr, "smoke: stream_dec_next[%zu] failed: rc=%d (%s)\n",
                    i, rc, sub_seriespack_error());
            return 1;
        }
        if (got_ts != ts_in[i] || !bits_eq_f64(got_v, val_in[i])) {
            fprintf(stderr, "smoke: stream bit-exact mismatch at %zu\n", i);
            return 1;
        }
    }
    {
        int64_t got_ts = 0;
        double got_v = 0.0;
        rc = sub_seriespack_stream_dec_next(&dec, &got_ts, &got_v);
        if (rc != SUB_SERIESPACK_EOF) {
            fprintf(stderr, "smoke: expected SUB_SERIESPACK_EOF, got %d\n", rc);
            return 1;
        }
    }

    /* Buffer-too-small error path */
    {
        uint8_t tiny[4];
        SubSeriesPackStreamEncoder enc_tiny;
        rc = sub_seriespack_stream_init(&enc_tiny, tiny, sizeof(tiny));
        if (rc != SUB_SERIESPACK_OK) {
            fprintf(stderr, "smoke: tiny stream_init failed: %d\n", rc);
            return 1;
        }
        rc = sub_seriespack_stream_push(&enc_tiny, 1000, 12.34);
        if (rc != SUB_SERIESPACK_ERR_BUFFER) {
            fprintf(stderr, "smoke: expected ERR_BUFFER on tiny buffer, got %d\n", rc);
            return 1;
        }
    }

    return 0;
}

static int test_archive_api(void) {
    const size_t n = 300;
    const uint32_t channels = 2;
    int64_t *ts = (int64_t *)malloc(n * sizeof(int64_t));
    double *vals = (double *)malloc(n * channels * sizeof(double));
    uint8_t *ssp = NULL;
    size_t ssp_len = 0;
    SubSeriesPackArchiveInfo info;
    int64_t *r_ts = NULL;
    double *r_vals = NULL;
    size_t r_count = 0;
    SubSeriesPackMinMaxBin *bins = NULL;
    size_t bin_count = 0;
    uint64_t bin_samples = 0;
    int32_t rc;
    size_t i;

    if (!ts || !vals) {
        fprintf(stderr, "smoke: out of memory\n");
        free(ts);
        free(vals);
        return 1;
    }

    for (i = 0; i < n; ++i) {
        ts[i] = 1700000000000LL + (int64_t)i * 60000LL;
        /* Channel 0: temperature in deg C (0.01 precision) */
        vals[i] = 20.00 + (double)(i % 60) * 0.05;
        /* Channel 1: relative humidity in % (0.1 precision) */
        vals[n + i] = 50.0 + (double)(i % 40) * 0.2;
    }

    /* Error handling: NULL pointers */
    rc = sub_seriespack_pack_f64(NULL, vals, n, channels, 64, &ssp, &ssp_len);
    if (rc != SUB_SERIESPACK_ERR_NULL) {
        fprintf(stderr, "smoke: expected ERR_NULL from pack_f64, got %d\n", rc);
        free(ts);
        free(vals);
        return 1;
    }
    if (!sub_seriespack_error() || sub_seriespack_error()[0] == '\0') {
        fprintf(stderr, "smoke: expected non-empty error string\n");
        free(ts);
        free(vals);
        return 1;
    }

    /* Pack SSP1 archive across multiple blocks */
    rc = sub_seriespack_pack_f64(ts, vals, n, channels, 64, &ssp, &ssp_len);
    if (rc != SUB_SERIESPACK_OK || !ssp || ssp_len < 40) {
        fprintf(stderr, "smoke: pack_f64 failed: %s\n", sub_seriespack_error());
        free(ts);
        free(vals);
        return 1;
    }
    if (memcmp(ssp, "SSP1", 4) != 0) {
        fprintf(stderr, "smoke: packed archive magic is not SSP1\n");
        sub_seriespack_free(ssp, ssp_len);
        free(ts);
        free(vals);
        return 1;
    }
    printf("packed %zu x %u samples into %zu bytes SSP1\n", n, channels, ssp_len);

    /* Info + verify */
    rc = sub_seriespack_info(ssp, ssp_len, &info);
    if (rc != SUB_SERIESPACK_OK || info.channel_count != channels ||
        info.total_samples != (uint64_t)n || info.block_count != 5) {
        fprintf(stderr, "smoke: info mismatch (rc=%d, ch=%u, n=%llu, blocks=%u)\n",
                rc, info.channel_count, (unsigned long long)info.total_samples, info.block_count);
        sub_seriespack_free(ssp, ssp_len);
        free(ts);
        free(vals);
        return 1;
    }
    rc = sub_seriespack_verify(ssp, ssp_len);
    if (rc != SUB_SERIESPACK_OK) {
        fprintf(stderr, "smoke: verify failed: %s\n", sub_seriespack_error());
        sub_seriespack_free(ssp, ssp_len);
        free(ts);
        free(vals);
        return 1;
    }

    /* Range query across block boundaries on channel 1 */
    rc = sub_seriespack_decode_range_f64(
        ssp, ssp_len, ts[40], ts[199], 1, &r_ts, &r_vals, &r_count);
    if (rc != SUB_SERIESPACK_OK || r_count != 160 || !r_ts || !r_vals) {
        fprintf(stderr, "smoke: decode_range_f64 failed: rc=%d count=%zu (%s)\n",
                rc, r_count, sub_seriespack_error());
        sub_seriespack_free(ssp, ssp_len);
        free(ts);
        free(vals);
        return 1;
    }
    for (i = 0; i < r_count; ++i) {
        if (r_ts[i] != ts[40 + i] || !bits_eq_f64(r_vals[i], vals[n + 40 + i])) {
            fprintf(stderr, "smoke: decode_range mismatch at %zu\n", i);
            sub_seriespack_free_i64(r_ts, r_count);
            sub_seriespack_free_f64(r_vals, r_count);
            sub_seriespack_free(ssp, ssp_len);
            free(ts);
            free(vals);
            return 1;
        }
    }
    sub_seriespack_free_i64(r_ts, r_count);
    sub_seriespack_free_f64(r_vals, r_count);

    /* Min/max bins on channel 0 */
    rc = sub_seriespack_decode_minmax_bins(
        ssp, ssp_len, ts[0], ts[n - 1], 0, 3, &bins, &bin_count);
    if (rc != SUB_SERIESPACK_OK || bin_count == 0 || bin_count > 3 || !bins) {
        fprintf(stderr, "smoke: decode_minmax_bins failed: rc=%d count=%zu (%s)\n",
                rc, bin_count, sub_seriespack_error());
        sub_seriespack_free(ssp, ssp_len);
        free(ts);
        free(vals);
        return 1;
    }
    for (i = 0; i < bin_count; ++i) {
        if (bins[i].v_min > bins[i].v_max) {
            fprintf(stderr, "smoke: invalid minmax bin %zu\n", i);
            sub_seriespack_free_bins(bins, bin_count);
            sub_seriespack_free(ssp, ssp_len);
            free(ts);
            free(vals);
            return 1;
        }
        bin_samples += bins[i].sample_count;
    }
    if (bin_samples != (uint64_t)n) {
        fprintf(stderr, "smoke: minmax bin sample sum mismatch: %llu != %zu\n",
                (unsigned long long)bin_samples, n);
        sub_seriespack_free_bins(bins, bin_count);
        sub_seriespack_free(ssp, ssp_len);
        free(ts);
        free(vals);
        return 1;
    }
    sub_seriespack_free_bins(bins, bin_count);

    /* Out-of-range channel error path */
    rc = sub_seriespack_decode_range_f64(
        ssp, ssp_len, ts[0], ts[10], 9, &r_ts, &r_vals, &r_count);
    if (rc != SUB_SERIESPACK_ERR_ARG) {
        fprintf(stderr, "smoke: expected ERR_ARG for invalid channel, got %d\n", rc);
        sub_seriespack_free(ssp, ssp_len);
        free(ts);
        free(vals);
        return 1;
    }

    /* Corrupted archive error path */
    ssp[ssp_len - 1] ^= 0xff;
    rc = sub_seriespack_verify(ssp, ssp_len);
    if (rc != SUB_SERIESPACK_ERR_CODEC) {
        fprintf(stderr, "smoke: expected ERR_CODEC on corrupted archive, got %d\n", rc);
        sub_seriespack_free(ssp, ssp_len);
        free(ts);
        free(vals);
        return 1;
    }

    sub_seriespack_free(ssp, ssp_len);
    free(ts);
    free(vals);
    return 0;
}

static int test_bounded_api(void) {
    const size_t n = 256;
    int64_t *ts = (int64_t *)malloc(n * sizeof(int64_t));
    double *vals = (double *)malloc(n * sizeof(double));
    SubSeriesPackChannelBound bound;
    SubSeriesPackAlertRule rule;
    uint8_t *ssp = NULL;
    size_t ssp_len = 0;
    SubSeriesPackAlertRule *rules_out = NULL;
    size_t rules_count = 0;
    int32_t rc;
    size_t i;

    if (!ts || !vals) {
        free(ts);
        free(vals);
        return 1;
    }
    for (i = 0; i < n; ++i) {
        ts[i] = 1735689600000LL + (int64_t)i * 15000LL;
        vals[i] = (i >= 100 && i < 130) ? 85.0 : 25.0;
    }
    memset(&bound, 0, sizeof(bound));
    bound.mode = SUB_SERIESPACK_BOUND_ALERT;
    bound.has_max_err = 0;
    bound.max_abs_err = 0.0;

    memset(&rule, 0, sizeof(rule));
    rule.channel_idx = 0;
    rule.agg_kind = SUB_SERIESPACK_AGG_AVG_OVER_TIME;
    rule.cmp_op = SUB_SERIESPACK_OP_GT;
    rule.window_ms = 60000;
    rule.hold_ms = 30000;
    rule.threshold = 70.0;

    rc = sub_seriespack_pack_f64_bounded(
        ts, vals, n, 1, &bound, &rule, 1, 15000, 64, &ssp, &ssp_len);
    if (rc != SUB_SERIESPACK_OK || !ssp || ssp_len < 40) {
        fprintf(stderr, "smoke: pack_f64_bounded failed: %s\n", sub_seriespack_error());
        free(ts);
        free(vals);
        return 1;
    }
    rc = sub_seriespack_read_alert_rules(ssp, ssp_len, &rules_out, &rules_count);
    if (rc != SUB_SERIESPACK_OK || rules_count != 1 || !rules_out ||
        rules_out[0].threshold != 70.0) {
        fprintf(stderr, "smoke: read_alert_rules failed: %s\n", sub_seriespack_error());
        sub_seriespack_free_alert_rules(rules_out, rules_count);
        sub_seriespack_free(ssp, ssp_len);
        free(ts);
        free(vals);
        return 1;
    }
    sub_seriespack_free_alert_rules(rules_out, rules_count);

    rc = sub_seriespack_verify_alerts(ts, vals, n, 1, ssp, ssp_len, 15000);
    if (rc != SUB_SERIESPACK_OK) {
        fprintf(stderr, "smoke: verify_alerts failed: %s\n", sub_seriespack_error());
        sub_seriespack_free(ssp, ssp_len);
        free(ts);
        free(vals);
        return 1;
    }

    sub_seriespack_free(ssp, ssp_len);
    free(ts);
    free(vals);
    return 0;
}

int main(void) {
    const char *ver = sub_seriespack_version();
    if (!ver || strcmp(ver, SUB_SERIESPACK_VERSION_STRING) != 0) {
        fprintf(stderr, "smoke: version mismatch\n");
        return 1;
    }
    printf("version %s\n", ver);

    if (test_streaming_api() != 0) {
        return 1;
    }
    if (test_archive_api() != 0) {
        return 1;
    }
    if (test_bounded_api() != 0) {
        return 1;
    }

    /* Freeing NULL is always a safe no-op. */
    sub_seriespack_free(NULL, 0);
    sub_seriespack_free_i64(NULL, 0);
    sub_seriespack_free_f64(NULL, 0);
    sub_seriespack_free_bins(NULL, 0);
    sub_seriespack_free_alert_rules(NULL, 0);

    printf("smoke_c_ffi: PASS\n");
    return 0;
}
