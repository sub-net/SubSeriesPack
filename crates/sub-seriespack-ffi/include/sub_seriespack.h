/*
 * SubSeriesPack C99 API
 * Copyright (c) 2026 Sub-Net e.U. and SubSeriesPack contributors
 * SPDX-License-Identifier: LicenseRef-MITNC-1.1
 */

#ifndef SUB_SERIESPACK_H
#define SUB_SERIESPACK_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SUB_SERIESPACK_VERSION_MAJOR 0
#define SUB_SERIESPACK_VERSION_MINOR 5
#define SUB_SERIESPACK_VERSION_PATCH 0
#define SUB_SERIESPACK_VERSION_STRING "0.5.0"

/* Status codes returned by fallible API functions. */
#define SUB_SERIESPACK_OK          0
#define SUB_SERIESPACK_EOF         1
#define SUB_SERIESPACK_ERR_NULL   -1
#define SUB_SERIESPACK_ERR_ARG    -2
#define SUB_SERIESPACK_ERR_CODEC  -3
#define SUB_SERIESPACK_ERR_BUFFER -4
#define SUB_SERIESPACK_ERR_PANIC  -5

/* Value type identifiers in SSP1 archive headers. */
#define SUB_SERIESPACK_TYPE_F64 0
#define SUB_SERIESPACK_TYPE_F32 1

/* Bounded channel modes and alert rule constants (FLAG_BOUNDED_ALERT = 0x08). */
#define SUB_SERIESPACK_FLAG_BOUNDED_ALERT 0x08
#define SUB_SERIESPACK_BOUND_LOSSLESS     0
#define SUB_SERIESPACK_BOUND_ALERT        1
#define SUB_SERIESPACK_BOUND_UNIFORM      2

#define SUB_SERIESPACK_AGG_LAST           0
#define SUB_SERIESPACK_AGG_AVG_OVER_TIME  1
#define SUB_SERIESPACK_AGG_SUM_OVER_TIME  2
#define SUB_SERIESPACK_AGG_MIN_OVER_TIME  3
#define SUB_SERIESPACK_AGG_MAX_OVER_TIME  4
#define SUB_SERIESPACK_AGG_RATE           5

#define SUB_SERIESPACK_OP_GT              0
#define SUB_SERIESPACK_OP_GTE             1
#define SUB_SERIESPACK_OP_LT              2
#define SUB_SERIESPACK_OP_LTE             3

typedef struct SubSeriesPackChannelBound {
    uint8_t mode;        /* 0=lossless, 1=alert, 2=uniform */
    uint8_t has_max_err; /* 0=None (unbounded beyond alerts), 1=Some(max_abs_err) */
    uint8_t reserved[6];
    double  max_abs_err;
} SubSeriesPackChannelBound;

typedef struct SubSeriesPackAlertRule {
    uint32_t channel_idx;
    uint8_t  agg_kind;
    uint8_t  cmp_op;
    uint8_t  reserved[2];
    int64_t  window_ms;
    int64_t  hold_ms;
    double   threshold;
} SubSeriesPackAlertRule;

/* Fixed-size opaque state storage (128 bytes, 8-byte aligned) for zero-heap streaming. */
#define SUB_SERIESPACK_STREAM_STATE_WORDS 16

typedef struct SubSeriesPackStreamEncoder {
    uint64_t _opaque[SUB_SERIESPACK_STREAM_STATE_WORDS];
} SubSeriesPackStreamEncoder;

typedef struct SubSeriesPackStreamDecoder {
    uint64_t _opaque[SUB_SERIESPACK_STREAM_STATE_WORDS];
} SubSeriesPackStreamDecoder;

/* Aggregated min/max envelope bin returned by sub_seriespack_decode_minmax_bins(). */
typedef struct SubSeriesPackMinMaxBin {
    int64_t  t_start_ms;
    int64_t  t_end_ms;
    double   v_min;
    double   v_max;
    uint64_t sample_count;
} SubSeriesPackMinMaxBin;

/* Container-level metadata for an SSP1 archive. */
typedef struct SubSeriesPackArchiveInfo {
    uint8_t  version;
    uint8_t  value_type;
    uint8_t  flags;
    uint8_t  _reserved;
    uint32_t channel_count;
    uint32_t block_count;
    uint64_t total_samples;
    uint64_t index_offset;
    uint32_t index_byte_len;
    uint32_t header_crc32;
} SubSeriesPackArchiveInfo;

/* NUL-terminated crate version string. Does not modify the last error. */
const char *sub_seriespack_version(void);

/*
 * Thread-local NUL-terminated message from the last failed call on this thread,
 * or "" if the most recent fallible call succeeded.
 * Valid until the next fallible call on the same thread.
 */
const char *sub_seriespack_error(void);

/* Last integer status code recorded on this thread. */
int32_t sub_seriespack_error_code(void);

/* ============================================================================
 * 1. Heap-free fixed-buffer streaming API (O(1) stack/static state)
 * ============================================================================
 */

/*
 * Initialize a heap-free streaming DeXOR + DoD f64 encoder targeting caller-owned
 * `out_buf[0..out_cap]`. `out_buf` must remain valid until sub_seriespack_stream_finish().
 */
int32_t sub_seriespack_stream_init(
    SubSeriesPackStreamEncoder *enc,
    uint8_t *out_buf,
    size_t out_cap
);

/*
 * Encode one (timestamp_ms, value) sample into the encoder's fixed output buffer.
 * Performs zero heap allocations. Returns SUB_SERIESPACK_OK or negative error
 * (SUB_SERIESPACK_ERR_BUFFER if out_cap is exhausted).
 */
int32_t sub_seriespack_stream_push(
    SubSeriesPackStreamEncoder *enc,
    int64_t ts_ms,
    double val
);

/*
 * Write the end-of-stream marker and flush pending bits into the caller's output buffer.
 * If `out_bytes_written` is non-NULL, writes total encoded byte count.
 * Performs zero heap allocations.
 */
int32_t sub_seriespack_stream_finish(
    SubSeriesPackStreamEncoder *enc,
    size_t *out_bytes_written
);

/*
 * Return the number of samples pushed to an initialized `enc`.
 * Passing NULL or a zeroed/invalid-magic struct returns 0.
 */
uint64_t sub_seriespack_stream_sample_count(
    const SubSeriesPackStreamEncoder *enc
);

/*
 * Initialize a heap-free streaming DeXOR + DoD f64 decoder reading from caller-owned
 * `in_buf[0..in_len]`. `in_buf` must remain valid across all sub_seriespack_stream_dec_next() calls.
 */
int32_t sub_seriespack_stream_dec_init(
    SubSeriesPackStreamDecoder *dec,
    const uint8_t *in_buf,
    size_t in_len
);

/*
 * Decode the next (timestamp_ms, value) sample from the fixed input buffer.
 * Performs zero heap allocations.
 *
 * Returns:
 *   SUB_SERIESPACK_OK  (0)  if a sample was decoded into `*out_ts_ms` and `*out_val`
 *   SUB_SERIESPACK_EOF (1)  if the end-of-stream marker was reached cleanly
 *   negative SUB_SERIESPACK_ERR_* on error.
 */
int32_t sub_seriespack_stream_dec_next(
    SubSeriesPackStreamDecoder *dec,
    int64_t *out_ts_ms,
    double *out_val
);

/* ============================================================================
 * 2. Seekable SSP1 archive API
 * ============================================================================
 */

/*
 * Pack `sample_count` timestamps and `channel_count` channels of `f64` values
 * into a newly allocated SSP1 archive buffer.
 *
 * `values` is channel-major: channel `c` occupies
 * `values[c * sample_count .. (c + 1) * sample_count]`.
 * Pass `block_samples == 0` to use the default (1024), or a value in [64, 65536].
 *
 * On success, `*out` and `*out_len` describe a buffer that must be released
 * with sub_seriespack_free().
 */
int32_t sub_seriespack_pack_f64(
    const int64_t *timestamps_ms,
    const double *values,
    size_t sample_count,
    uint32_t channel_count,
    uint32_t block_samples,
    uint8_t **out,
    size_t *out_len
);

/*
 * Inspect SSP1 archive header metadata without decoding block payloads.
 */
int32_t sub_seriespack_info(
    const uint8_t *ssp,
    size_t ssp_len,
    SubSeriesPackArchiveInfo *out_info
);

/*
 * Verify SSP1 header CRC32C, block directory invariants, and every block payload CRC32C.
 */
int32_t sub_seriespack_verify(
    const uint8_t *ssp,
    size_t ssp_len
);

/*
 * Decode channel `channel_index` (0-based) for all samples with
 * `t_start_ms <= timestamp_ms <= t_end_ms`.
 *
 * On success:
 * - `*out_count` receives the number of matching samples (may be 0).
 * - `*out_timestamps_ms` receives a newly allocated array of `*out_count` int64_t
 *   values (or NULL when `*out_count == 0`), freed via sub_seriespack_free_i64().
 * - `*out_values` receives a newly allocated array of `*out_count` double values
 *   (or NULL when `*out_count == 0`), freed via sub_seriespack_free_f64().
 */
int32_t sub_seriespack_decode_range_f64(
    const uint8_t *ssp,
    size_t ssp_len,
    int64_t t_start_ms,
    int64_t t_end_ms,
    uint32_t channel_index,
    int64_t **out_timestamps_ms,
    double **out_values,
    size_t *out_count
);

/*
 * Compute up to `max_bins` min/max envelope bins for `channel_index` over
 * `[t_start_ms, t_end_ms]`, leveraging the SSP1 block directory to skip full
 * decompression of interior blocks.
 *
 * On success, `*out_bins` and `*out_bin_count` describe an array that must be
 * released with sub_seriespack_free_bins() (or NULL when `*out_bin_count == 0`).
 */
int32_t sub_seriespack_decode_minmax_bins(
    const uint8_t *ssp,
    size_t ssp_len,
    int64_t t_start_ms,
    int64_t t_end_ms,
    uint32_t channel_index,
    uint32_t max_bins,
    SubSeriesPackMinMaxBin **out_bins,
    size_t *out_bin_count
);

/* Release a byte buffer returned by sub_seriespack_pack_f64(). NULL is ignored. */
void sub_seriespack_free(uint8_t *buf, size_t len);

/* Release an int64_t buffer returned by sub_seriespack_decode_range_f64(). NULL is ignored. */
void sub_seriespack_free_i64(int64_t *buf, size_t len);

/* Release a double buffer returned by sub_seriespack_decode_range_f64(). NULL is ignored. */
void sub_seriespack_free_f64(double *buf, size_t len);

/* Release a bin array returned by sub_seriespack_decode_minmax_bins(). NULL is ignored. */
void sub_seriespack_free_bins(SubSeriesPackMinMaxBin *buf, size_t len);

/*
 * Pack columnar `f64` series into an SSP1 v1 archive with FLAG_BOUNDED_ALERT and a trailing
 * ALRT v1 manifest guaranteeing zero false-negative and zero false-positive alert crossings.
 *
 * `values` is channel-major (`values[c * sample_count .. (c + 1) * sample_count]`).
 * `bounds` must have length `channel_count`. `rules` may be NULL only when `rule_count == 0`.
 * On success, caller owns `*out` (`*out_len` bytes) and frees it via sub_seriespack_free().
 */
int32_t sub_seriespack_pack_f64_bounded(
    const int64_t *timestamps_ms,
    const double *values,
    size_t sample_count,
    uint32_t channel_count,
    const SubSeriesPackChannelBound *bounds,
    const SubSeriesPackAlertRule *rules,
    size_t rule_count,
    int64_t eval_step_ms,
    uint32_t block_samples,
    uint8_t **out,
    size_t *out_len
);

/*
 * Read the trailing ALRT v1 rule list from a FLAG_BOUNDED_ALERT archive.
 * On success, caller owns `*out_rules` (`*out_rule_count` entries, or NULL when 0) and
 * frees it via sub_seriespack_free_alert_rules().
 */
int32_t sub_seriespack_read_alert_rules(
    const uint8_t *ssp,
    size_t ssp_len,
    SubSeriesPackAlertRule **out_rules,
    size_t *out_rule_count
);

/* Release a rule array returned by sub_seriespack_read_alert_rules(). NULL is ignored. */
void sub_seriespack_free_alert_rules(SubSeriesPackAlertRule *buf, size_t len);

/*
 * Verify that every alert rule in a FLAG_BOUNDED_ALERT archive yields identical states on
 * raw and reconstructed samples at `eval_step_ms` and half-phase offset `eval_step_ms / 2`.
 */
int32_t sub_seriespack_verify_alerts(
    const int64_t *timestamps_ms,
    const double *values,
    size_t sample_count,
    uint32_t channel_count,
    const uint8_t *ssp,
    size_t ssp_len,
    int64_t eval_step_ms
);

#ifdef __cplusplus
}
#endif

#endif /* SUB_SERIESPACK_H */
