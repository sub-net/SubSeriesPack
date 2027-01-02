//! WebAssembly (`wasm-bindgen`) encoder and decoder for SubSeriesPack (`SSP1`).
//!
//! Backs browser time-series charts with `#![no_std]` + `alloc` DeXOR compression,
//! `O(log B)` time-range seeking, and zero-decode min/max envelope downsampling.

#![forbid(unsafe_code)]

use js_sys::{Array, Float64Array, Object, Reflect};
use sub_seriespack_core::{
    flatten_minmax_bins, pack_f64, read_alert_manifest, SeriesError, SspArchive, ValueType,
    CHANNEL_MODE_ALERT, CHANNEL_MODE_UNIFORM, DEFAULT_BLOCK_SAMPLES, MAX_CHANNELS,
};
use wasm_bindgen::prelude::*;

/// Maximum exact integer magnitude representable in a JavaScript IEEE-754 `Number` (`2^53 - 1`).
const JS_MAX_SAFE_INT: f64 = 9_007_199_254_740_991.0;
const JS_MAX_SAFE_I64: i64 = 9_007_199_254_740_991;

/// Return the `sub-seriespack-wasm` crate version string.
#[wasm_bindgen]
pub fn version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

#[inline]
fn to_js_error(msg: impl AsRef<str>) -> JsValue {
    JsValue::from_str(msg.as_ref())
}

#[inline]
fn f64_to_ts_ms(ts: f64) -> Result<i64, String> {
    if !ts.is_finite() {
        return Err("timestamp must be a finite number".into());
    }
    if !(-JS_MAX_SAFE_INT..=JS_MAX_SAFE_INT).contains(&ts) {
        return Err("timestamp exceeds JavaScript safe integer range".into());
    }
    Ok(ts.trunc() as i64)
}

#[inline]
fn i64_to_js_safe_f64(ts: i64) -> Result<f64, String> {
    if !(-JS_MAX_SAFE_I64..=JS_MAX_SAFE_I64).contains(&ts) {
        return Err(format!(
            "timestamp {ts} exceeds JavaScript Number exact safe integer range (±(2^53 - 1))"
        ));
    }
    Ok(ts as f64)
}

#[inline]
fn resolve_block_samples(block_samples: u32) -> u32 {
    if block_samples == 0 {
        DEFAULT_BLOCK_SAMPLES
    } else {
        block_samples
    }
}

/// Pure-Rust inner implementation of [`encode_f64`] (testable on native hosts).
pub fn encode_f64_inner(
    timestamps: &[f64],
    values: &[f64],
    block_samples: u32,
) -> Result<Vec<u8>, String> {
    if timestamps.len() != values.len() {
        return Err(format!(
            "timestamps length ({}) does not match values length ({})",
            timestamps.len(),
            values.len()
        ));
    }
    let mut ts_i64 = Vec::with_capacity(timestamps.len());
    for &t in timestamps {
        ts_i64.push(f64_to_ts_ms(t)?);
    }
    pack_f64(&ts_i64, &[values], resolve_block_samples(block_samples))
        .map_err(|e: SeriesError| e.to_string())
}

/// Pure-Rust inner implementation of [`encode_multichannel_f64`] (column-major layout).
pub fn encode_multichannel_f64_inner(
    timestamps: &[f64],
    values_flat: &[f64],
    channel_count: u32,
    block_samples: u32,
) -> Result<Vec<u8>, String> {
    if channel_count == 0 {
        return Err("channel_count must be >= 1".into());
    }
    if channel_count > MAX_CHANNELS {
        return Err(format!("channel_count exceeds MAX_CHANNELS ({MAX_CHANNELS})"));
    }
    let n = timestamps.len();
    let ch_count = channel_count as usize;
    let expected = n
        .checked_mul(ch_count)
        .ok_or_else(|| "values_flat length overflow".to_string())?;
    if values_flat.len() != expected {
        return Err(format!(
            "values_flat length ({}) must equal channel_count * timestamps.len() ({expected})",
            values_flat.len()
        ));
    }
    let mut ts_i64 = Vec::with_capacity(n);
    for &t in timestamps {
        ts_i64.push(f64_to_ts_ms(t)?);
    }
    let mut slices: Vec<&[f64]> = Vec::with_capacity(ch_count);
    for c in 0..ch_count {
        let start = c * n;
        slices.push(&values_flat[start..start + n]);
    }
    pack_f64(&ts_i64, &slices, resolve_block_samples(block_samples))
        .map_err(|e: SeriesError| e.to_string())
}

/// Decoded range result in pure Rust for native testing and JS conversion.
#[derive(Debug, Clone, PartialEq)]
pub struct DecodedRangeHost {
    pub timestamps: Vec<f64>,
    pub channels: Vec<Vec<f64>>,
}

/// Pure-Rust inner implementation of [`decode_range_f64`].
pub fn decode_range_f64_inner(
    ssp: &[u8],
    t_start_ms: f64,
    t_end_ms: f64,
) -> Result<DecodedRangeHost, String> {
    let t0 = f64_to_ts_ms(t_start_ms)?;
    let t1 = f64_to_ts_ms(t_end_ms)?;
    let archive = SspArchive::open(ssp).map_err(|e| e.to_string())?;
    match archive.header().value_type {
        ValueType::F64 => {
            let decoded = archive
                .decode_range_f64(t0, t1)
                .map_err(|e| e.to_string())?;
            let timestamps = decoded
                .timestamps
                .into_iter()
                .map(i64_to_js_safe_f64)
                .collect::<Result<Vec<f64>, _>>()?;
            Ok(DecodedRangeHost {
                timestamps,
                channels: decoded.channels,
            })
        }
        ValueType::F32 => {
            let decoded = archive
                .decode_range_f32(t0, t1)
                .map_err(|e| e.to_string())?;
            let timestamps = decoded
                .timestamps
                .into_iter()
                .map(i64_to_js_safe_f64)
                .collect::<Result<Vec<f64>, _>>()?;
            let channels = decoded
                .channels
                .into_iter()
                .map(|ch| ch.into_iter().map(f64::from).collect())
                .collect();
            Ok(DecodedRangeHost {
                timestamps,
                channels,
            })
        }
    }
}

/// Pure-Rust inner implementation of [`decode_range_channel_f64`].
pub fn decode_range_channel_f64_inner(
    ssp: &[u8],
    t_start_ms: f64,
    t_end_ms: f64,
    channel: u32,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    let t0 = f64_to_ts_ms(t_start_ms)?;
    let t1 = f64_to_ts_ms(t_end_ms)?;
    let archive = SspArchive::open(ssp).map_err(|e| e.to_string())?;
    let (ts, vals) = archive
        .decode_range_channel_f64(t0, t1, channel as usize)
        .map_err(|e| e.to_string())?;
    let ts_f64 = ts
        .into_iter()
        .map(i64_to_js_safe_f64)
        .collect::<Result<Vec<f64>, _>>()?;
    Ok((ts_f64, vals))
}

/// Pure-Rust inner implementation of [`decode_minmax_bins`] and [`decode_minmax_bins_channel`].
///
/// Returns flattened 4-tuples `[t_start_ms, t_end_ms, v_min, v_max, ...]`.
pub fn decode_minmax_bins_inner(
    ssp: &[u8],
    t_start_ms: f64,
    t_end_ms: f64,
    channel: u32,
    max_bins: u32,
) -> Result<Vec<f64>, String> {
    let t0 = f64_to_ts_ms(t_start_ms)?;
    let t1 = f64_to_ts_ms(t_end_ms)?;
    let archive = SspArchive::open(ssp).map_err(|e| e.to_string())?;
    let bins = archive
        .decode_minmax_bins(t0, t1, channel as usize, max_bins)
        .map_err(|e| e.to_string())?;
    Ok(flatten_minmax_bins(&bins))
}

/// Host-testable summary metadata for an `SSP1` archive.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArchiveInfoHost {
    pub version: u8,
    pub value_type: &'static str,
    pub channel_count: u32,
    pub block_count: u32,
    pub total_samples: u64,
    pub is_monotonic: bool,
    pub t_first_ms: Option<i64>,
    pub t_last_ms: Option<i64>,
}

/// Pure-Rust inner implementation of [`archive_info`].
pub fn archive_info_inner(ssp: &[u8]) -> Result<ArchiveInfoHost, String> {
    let archive = SspArchive::open(ssp).map_err(|e| e.to_string())?;
    let hdr = archive.header();
    let blocks = archive.block_metas();
    let t_first_ms = blocks.iter().map(|b| b.t_first_ms).min();
    let t_last_ms = blocks.iter().map(|b| b.t_last_ms).max();
    let value_type = match hdr.value_type {
        ValueType::F64 => "f64",
        ValueType::F32 => "f32",
    };
    Ok(ArchiveInfoHost {
        version: hdr.version,
        value_type,
        channel_count: hdr.channel_count,
        block_count: hdr.block_count,
        total_samples: hdr.total_samples,
        is_monotonic: archive.is_monotonic(),
        t_first_ms,
        t_last_ms,
    })
}

/// Pack a single-channel `f64` series into a seekable `SSP1` byte buffer.
///
/// Pass `block_samples = 0` to use the default (`1024`).
#[wasm_bindgen]
pub fn encode_f64(
    timestamps: &[f64],
    values: &[f64],
    block_samples: u32,
) -> Result<Vec<u8>, JsValue> {
    encode_f64_inner(timestamps, values, block_samples).map_err(to_js_error)
}

/// Pack a column-major multi-channel `f64` series into a seekable `SSP1` byte buffer.
///
/// `values_flat` must contain `channel_count * timestamps.len()` elements arranged as
/// `[ch0_s0, ch0_s1, ..., ch1_s0, ch1_s1, ...]`.
#[wasm_bindgen]
pub fn encode_multichannel_f64(
    timestamps: &[f64],
    values_flat: &[f64],
    channel_count: u32,
    block_samples: u32,
) -> Result<Vec<u8>, JsValue> {
    encode_multichannel_f64_inner(timestamps, values_flat, channel_count, block_samples)
        .map_err(to_js_error)
}

/// Seek and decode samples with timestamps in `[t_start_ms, t_end_ms]` (inclusive).
///
/// Returns a JS object:
/// `{ timestamps: Float64Array, values: Float64Array, channels: Float64Array[], channel_count: number }`
/// where `values` aliases channel 0 for single-channel ergonomics.
#[wasm_bindgen]
pub fn decode_range_f64(ssp: &[u8], t_start_ms: f64, t_end_ms: f64) -> Result<JsValue, JsValue> {
    let decoded = decode_range_f64_inner(ssp, t_start_ms, t_end_ms).map_err(to_js_error)?;
    let obj = Object::new();
    let ts_arr = Float64Array::from(decoded.timestamps.as_slice());
    let ch0_arr = decoded
        .channels
        .first()
        .map(|v| Float64Array::from(v.as_slice()))
        .unwrap_or_else(|| Float64Array::new_with_length(0));

    let channels_arr = Array::new_with_length(decoded.channels.len() as u32);
    for (idx, ch) in decoded.channels.iter().enumerate() {
        let arr = if idx == 0 {
            ch0_arr.clone()
        } else {
            Float64Array::from(ch.as_slice())
        };
        channels_arr.set(idx as u32, arr.into());
    }

    Reflect::set(&obj, &JsValue::from_str("timestamps"), &ts_arr.into())?;
    Reflect::set(&obj, &JsValue::from_str("values"), &ch0_arr.into())?;
    Reflect::set(&obj, &JsValue::from_str("channels"), &channels_arr.into())?;
    Reflect::set(
        &obj,
        &JsValue::from_str("channel_count"),
        &JsValue::from_f64(decoded.channels.len() as f64),
    )?;
    Ok(obj.into())
}

/// Seek and decode a single `channel` within `[t_start_ms, t_end_ms]`, skipping other channels.
///
/// Returns `{ timestamps: Float64Array, values: Float64Array }`.
#[wasm_bindgen]
pub fn decode_range_channel_f64(
    ssp: &[u8],
    t_start_ms: f64,
    t_end_ms: f64,
    channel: u32,
) -> Result<JsValue, JsValue> {
    let (ts, vals) =
        decode_range_channel_f64_inner(ssp, t_start_ms, t_end_ms, channel).map_err(to_js_error)?;
    let obj = Object::new();
    let ts_arr = Float64Array::from(ts.as_slice());
    let val_arr = Float64Array::from(vals.as_slice());
    Reflect::set(&obj, &JsValue::from_str("timestamps"), &ts_arr.into())?;
    Reflect::set(&obj, &JsValue::from_str("values"), &val_arr.into())?;
    Ok(obj.into())
}

/// Compute up to `max_bins` min/max envelope bins for channel 0 over `[t_start_ms, t_end_ms]`
/// directly from the `SSP1` block directory when zoomed out.
///
/// Returns a flat `Float64Array` of 4-tuples `[t_start_ms, t_end_ms, v_min, v_max, ...]`.
#[wasm_bindgen]
pub fn decode_minmax_bins(
    ssp: &[u8],
    t_start_ms: f64,
    t_end_ms: f64,
    max_bins: u32,
) -> Result<Float64Array, JsValue> {
    let flat =
        decode_minmax_bins_inner(ssp, t_start_ms, t_end_ms, 0, max_bins).map_err(to_js_error)?;
    Ok(Float64Array::from(flat.as_slice()))
}

/// Compute up to `max_bins` min/max envelope bins for any `channel` over `[t_start_ms, t_end_ms]`.
///
/// Returns a flat `Float64Array` of 4-tuples `[t_start_ms, t_end_ms, v_min, v_max, ...]`.
#[wasm_bindgen]
pub fn decode_minmax_bins_channel(
    ssp: &[u8],
    t_start_ms: f64,
    t_end_ms: f64,
    channel: u32,
    max_bins: u32,
) -> Result<Float64Array, JsValue> {
    let flat = decode_minmax_bins_inner(ssp, t_start_ms, t_end_ms, channel, max_bins)
        .map_err(to_js_error)?;
    Ok(Float64Array::from(flat.as_slice()))
}

/// Inspect `SSP1` archive header and block bounds without decoding sample payloads.
///
/// `t_first_ms` and `t_last_ms` are returned as exact JavaScript `Number`s (valid for all UTC
/// millisecond timestamps within `±(2^53 - 1)` / ±285,000 years); archives with out-of-range
/// `i64` timestamps return an error rather than silently losing millisecond precision.
#[wasm_bindgen]
pub fn archive_info(ssp: &[u8]) -> Result<JsValue, JsValue> {
    let info = archive_info_inner(ssp).map_err(to_js_error)?;
    let t_first_js = match info.t_first_ms {
        Some(t) => JsValue::from_f64(i64_to_js_safe_f64(t).map_err(to_js_error)?),
        None => JsValue::NULL,
    };
    let t_last_js = match info.t_last_ms {
        Some(t) => JsValue::from_f64(i64_to_js_safe_f64(t).map_err(to_js_error)?),
        None => JsValue::NULL,
    };
    let obj = Object::new();
    Reflect::set(
        &obj,
        &JsValue::from_str("version"),
        &JsValue::from_f64(f64::from(info.version)),
    )?;
    Reflect::set(
        &obj,
        &JsValue::from_str("value_type"),
        &JsValue::from_str(info.value_type),
    )?;
    Reflect::set(
        &obj,
        &JsValue::from_str("channel_count"),
        &JsValue::from_f64(f64::from(info.channel_count)),
    )?;
    Reflect::set(
        &obj,
        &JsValue::from_str("block_count"),
        &JsValue::from_f64(f64::from(info.block_count)),
    )?;
    Reflect::set(
        &obj,
        &JsValue::from_str("total_samples"),
        &JsValue::from_f64(info.total_samples as f64),
    )?;
    Reflect::set(
        &obj,
        &JsValue::from_str("is_monotonic"),
        &JsValue::from_bool(info.is_monotonic),
    )?;
    Reflect::set(&obj, &JsValue::from_str("t_first_ms"), &t_first_js)?;
    Reflect::set(&obj, &JsValue::from_str("t_last_ms"), &t_last_js)?;
    Ok(obj.into())
}

/// Pure-Rust inner implementation of [`read_alert_manifest_json`].
pub fn read_alert_manifest_json_inner(ssp: &[u8]) -> Result<String, String> {
    let manifest = read_alert_manifest(ssp).map_err(|e| e.to_string())?;
    let mut channels_json = String::from("[");
    for (i, ch) in manifest.channel_specs.iter().enumerate() {
        if i > 0 {
            channels_json.push(',');
        }
        let mode_str = match ch.mode {
            CHANNEL_MODE_ALERT => "alert",
            CHANNEL_MODE_UNIFORM => "uniform",
            _ => "lossless",
        };
        channels_json.push_str(&format!(
            "{{\"mode\":\"{mode_str}\",\"max_abs_err\":{}}}",
            ch.max_abs_err
        ));
    }
    channels_json.push(']');

    let mut rules_json = String::from("[");
    for (i, r) in manifest.rules.iter().enumerate() {
        if i > 0 {
            rules_json.push(',');
        }
        rules_json.push_str(&format!(
            "{{\"channel_idx\":{},\"agg\":\"{}\",\"op\":\"{}\",\"window_ms\":{},\"hold_ms\":{},\"threshold\":{}}}",
            r.channel_idx,
            r.agg.as_str(),
            r.op.as_str(),
            r.window_ms,
            r.hold_ms,
            r.threshold
        ));
    }
    rules_json.push(']');

    Ok(format!(
        "{{\"channel_count\":{},\"rule_count\":{},\"channels\":{channels_json},\"rules\":{rules_json}}}",
        manifest.channel_specs.len(),
        manifest.rules.len()
    ))
}

/// Return active channel bounds and alert rules from a `FLAG_BOUNDED_ALERT` archive as JSON.
#[wasm_bindgen]
pub fn read_alert_manifest_json(ssp: &[u8]) -> Result<String, JsValue> {
    read_alert_manifest_json_inner(ssp).map_err(to_js_error)
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    #[test]
    fn wasm_inner_single_channel_roundtrip_and_range() {
        let start_ms = 1_735_689_600_000.0;
        let n = 4096usize;
        let timestamps: Vec<f64> = (0..n).map(|i| start_ms + (i as f64) * 60_000.0).collect();
        let values: Vec<f64> = (0..n)
            .map(|i| ((20.0 + ((i % 200) as f64) * 0.05) * 100.0).round() / 100.0)
            .collect();

        let ssp = encode_f64_inner(&timestamps, &values, 256).unwrap();
        let info = archive_info_inner(&ssp).unwrap();
        assert_eq!(info.version, 1);
        assert_eq!(info.value_type, "f64");
        assert_eq!(info.channel_count, 1);
        assert_eq!(info.block_count, 16);
        assert_eq!(info.total_samples, n as u64);
        assert!(info.is_monotonic);
        assert_eq!(info.t_first_ms, Some(start_ms as i64));

        // Cross-block range query.
        let q0 = start_ms + 300.0 * 60_000.0;
        let q1 = start_ms + 1100.0 * 60_000.0;
        let range = decode_range_f64_inner(&ssp, q0, q1).unwrap();
        assert_eq!(range.timestamps.len(), 801);
        assert_eq!(range.channels.len(), 1);
        for (k, (&ts, &val)) in range
            .timestamps
            .iter()
            .zip(range.channels[0].iter())
            .enumerate()
        {
            let orig_idx = 300 + k;
            assert_eq!(ts, timestamps[orig_idx]);
            assert_eq!(val.to_bits(), values[orig_idx].to_bits());
        }

        // Min-max overview bins.
        let flat = decode_minmax_bins_inner(&ssp, timestamps[0], timestamps[n - 1], 0, 8).unwrap();
        assert!(!flat.is_empty());
        assert_eq!(flat.len() % 4, 0);
        assert!(flat.len() / 4 <= 8);
        for bin in flat.chunks_exact(4) {
            assert!(bin[0] <= bin[1]); // t_start <= t_end
            assert!(bin[2] <= bin[3]); // v_min <= v_max
        }
    }

    #[test]
    fn wasm_inner_multichannel_and_channel_query() {
        let start_ms = 1_735_689_600_000.0;
        let n = 512usize;
        let timestamps: Vec<f64> = (0..n).map(|i| start_ms + (i as f64) * 10_000.0).collect();
        let ch0: Vec<f64> = (0..n).map(|i| 21.0 + (i as f64) * 0.01).collect();
        let ch1: Vec<f64> = (0..n).map(|i| 6.200 + ((i % 20) as f64) * 0.001).collect();
        let mut flat = Vec::with_capacity(2 * n);
        flat.extend_from_slice(&ch0);
        flat.extend_from_slice(&ch1);

        let ssp = encode_multichannel_f64_inner(&timestamps, &flat, 2, 128).unwrap();
        let info = archive_info_inner(&ssp).unwrap();
        assert_eq!(info.channel_count, 2);
        assert_eq!(info.block_count, 4);

        let (q_ts, q_ch1) =
            decode_range_channel_f64_inner(&ssp, timestamps[100], timestamps[350], 1).unwrap();
        assert_eq!(q_ts.len(), 251);
        for (k, &v) in q_ch1.iter().enumerate() {
            assert_eq!(v.to_bits(), ch1[100 + k].to_bits());
        }

        let bins = decode_minmax_bins_inner(&ssp, timestamps[0], timestamps[n - 1], 1, 4).unwrap();
        assert_eq!(bins.len(), 16);
    }

    #[test]
    fn wasm_inner_rejects_invalid_inputs() {
        assert!(encode_f64_inner(&[1.0, 2.0], &[10.0], 64).is_err());
        assert!(encode_f64_inner(&[f64::NAN], &[10.0], 64).is_err());
        assert!(encode_f64_inner(&[1e20], &[10.0], 64).is_err());
        assert!(decode_range_f64_inner(b"BAD!", 0.0, 100.0).is_err());
        assert!(decode_minmax_bins_inner(b"BAD!", 0.0, 100.0, 0, 16).is_err());
        assert!(i64_to_js_safe_f64(JS_MAX_SAFE_I64).is_ok());
        assert!(i64_to_js_safe_f64(-JS_MAX_SAFE_I64).is_ok());
        assert!(i64_to_js_safe_f64(JS_MAX_SAFE_I64 + 1).is_err());
        assert!(i64_to_js_safe_f64(i64::MAX).is_err());
        assert_eq!(version(), env!("CARGO_PKG_VERSION"));
    }

    #[test]
    fn wasm_inner_reads_alert_manifest_json() {
        use sub_seriespack_core::{pack_f64_bounded, AggKind, AlertRule, ChannelBound, CmpOp};
        let n = 128usize;
        let ts: Vec<i64> = (0..n)
            .map(|i| 1_735_689_600_000 + (i as i64) * 15_000)
            .collect();
        let vals = vec![20.0f64; n];
        let rule = AlertRule {
            channel_idx: 0,
            agg: AggKind::AvgOverTime,
            op: CmpOp::Gt,
            window_ms: 60_000,
            hold_ms: 30_000,
            threshold: 55.0,
        };
        let ssp = pack_f64_bounded(
            &ts,
            &[&vals],
            &[ChannelBound::AlertPreserving { max_abs_err: None }],
            &[rule],
            15_000,
            64,
        )
        .unwrap();
        let json = read_alert_manifest_json_inner(&ssp).unwrap();
        assert!(json.contains("\"mode\":\"alert\""));
        assert!(json.contains("\"agg\":\"avg_over_time\""));
        assert!(json.contains("\"threshold\":55"));
        let decoded = decode_range_f64_inner(&ssp, ts[0] as f64, ts[n - 1] as f64).unwrap();
        assert_eq!(decoded.timestamps.len(), n);
    }
}
