//! Alert-threshold-preserving and uniform error-bounded block mode (`FLAG_BOUNDED_ALERT`)
//! with trailing `ALRT` v1 manifest.
//!
//! Available under the `alloc` feature. Zero-`alloc` MCU streaming (`DeXorEncoderF64`,
//! `DeXorDecoderF64`, and friends) remains untouched.

use alloc::collections::VecDeque;
use alloc::vec;
use alloc::vec::Vec;

use crate::archive::{encode_timestamps_into, SspArchive};
use crate::bits::{BitWriter, VecBitWriter};
use crate::crc32::crc32c;
use crate::dexor::{encode_binary_xor_f64_block, DeXorValueStateF64};
use crate::error::SeriesError;
use crate::wire::{
    BlockIndexEntry, SspHeader, ValueType, CODEC_ALERT_BOUNDED, CODEC_BINARY_XOR, CODEC_DEXOR,
    CODEC_UNIFORM_BOUNDED, FLAG_ADAPTIVE_XOR, FLAG_BOUNDED_ALERT, FLAG_HAS_FOOTER_INDEX,
    FLAG_MULTI_CHANNEL, MAX_BLOCK_SAMPLES, MAX_CHANNELS, MIN_BLOCK_SAMPLES, SSP1_HEADER_LEN,
    SSP1_VERSION,
};

/// Fixed 4-byte trailing manifest magic.
pub const ALRT_MAGIC: [u8; 4] = *b"ALRT";
/// Supported trailing manifest version.
pub const ALRT_VERSION: u8 = 1;
/// Fixed manifest header size in bytes (excluding trailing 4-byte CRC-32C).
pub const ALRT_HEADER_LEN: usize = 20;
/// Fixed per-channel specification size in bytes.
pub const ALRT_CHANNEL_SPEC_LEN: usize = 12;
/// Fixed per-rule record size in bytes.
pub const ALRT_RULE_LEN: usize = 32;
/// Safety cap on alert rules stored in an `ALRT` v1 manifest.
pub const MAX_ALERT_RULES: usize = 1024;
/// Maximum decode-verify-repair passes before falling back to lossless `CODEC_DEXOR`.
pub const MAX_REPAIR_PASSES: usize = 8;

/// Channel mode byte stored in `ALRT` v1 channel specs.
pub const CHANNEL_MODE_LOSSLESS: u8 = 0;
/// Channel mode byte: alert-preserving lossy encoding (`CODEC_ALERT_BOUNDED`).
pub const CHANNEL_MODE_ALERT: u8 = 1;
/// Channel mode byte: uniform absolute error bound (`CODEC_UNIFORM_BOUNDED`).
pub const CHANNEL_MODE_UNIFORM: u8 = 2;

const ENCODER_MODE_LAZY_DELTA: u8 = 0;
const ENCODER_MODE_LAZY_LINEAR: u8 = 1;
const BOUNDED_PAYLOAD_HDR_LEN: usize = 17;
const MAX_QUANT_STEP_ABS: i64 = 63;

const RC_TOP: u32 = 1u32 << 24;
const RC_BOT: u32 = 1u32 << 16;

/// Trailing window aggregation function supported by [`AlertRule`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum AggKind {
    /// Latest sample in window.
    Last = 0,
    /// Arithmetic mean over samples in window.
    AvgOverTime = 1,
    /// Sum over samples in window.
    SumOverTime = 2,
    /// Minimum over samples in window.
    MinOverTime = 3,
    /// Maximum over samples in window.
    MaxOverTime = 4,
    /// Extrapolated per-second rate with counter-reset awareness.
    Rate = 5,
}

impl AggKind {
    /// Decode a wire `u8` aggregate identifier.
    pub const fn from_u8(v: u8) -> Result<Self, SeriesError> {
        match v {
            0 => Ok(Self::Last),
            1 => Ok(Self::AvgOverTime),
            2 => Ok(Self::SumOverTime),
            3 => Ok(Self::MinOverTime),
            4 => Ok(Self::MaxOverTime),
            5 => Ok(Self::Rate),
            _ => Err(SeriesError::CorruptedStream("invalid ALRT agg_kind")),
        }
    }

    /// Short string label for JSON and CLI output.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Last => "last",
            Self::AvgOverTime => "avg_over_time",
            Self::SumOverTime => "sum_over_time",
            Self::MinOverTime => "min_over_time",
            Self::MaxOverTime => "max_over_time",
            Self::Rate => "rate",
        }
    }
}

/// Comparison operator used in [`AlertRule`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum CmpOp {
    /// Strictly greater than (`>`).
    Gt = 0,
    /// Greater than or equal (`>=`).
    Gte = 1,
    /// Strictly less than (`<`).
    Lt = 2,
    /// Less than or equal (`<=`).
    Lte = 3,
}

impl CmpOp {
    /// Decode a wire `u8` comparison operator.
    pub const fn from_u8(v: u8) -> Result<Self, SeriesError> {
        match v {
            0 => Ok(Self::Gt),
            1 => Ok(Self::Gte),
            2 => Ok(Self::Lt),
            3 => Ok(Self::Lte),
            _ => Err(SeriesError::CorruptedStream("invalid ALRT cmp_op")),
        }
    }

    /// Short string label for JSON and CLI output.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Gt => "gt",
            Self::Gte => "gte",
            Self::Lt => "lt",
            Self::Lte => "lte",
        }
    }

    #[inline]
    fn eval(self, lhs: f64, rhs: f64) -> bool {
        match self {
            Self::Gt => lhs > rhs,
            Self::Gte => lhs >= rhs,
            Self::Lt => lhs < rhs,
            Self::Lte => lhs <= rhs,
        }
    }
}

/// Alert state machine output at an evaluation tick.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum AlertState {
    /// Predicate evaluated `false`.
    Inactive = 0,
    /// Predicate evaluated `true` for less than `hold_ms`.
    Pending = 1,
    /// Predicate remained `true` continuously for at least `hold_ms`.
    Firing = 2,
}

/// Monitoring alert rule bound to one channel.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AlertRule {
    pub channel_idx: u32,
    pub agg: AggKind,
    pub op: CmpOp,
    pub window_ms: i64,
    pub hold_ms: i64,
    pub threshold: f64,
}

impl AlertRule {
    /// Validate rule bounds and threshold finiteness.
    pub fn validate(&self, channel_count: u32) -> Result<(), SeriesError> {
        if self.channel_idx >= channel_count {
            return Err(SeriesError::InvalidChannelCount);
        }
        if self.window_ms < 0 {
            return Err(SeriesError::CorruptedStream("negative alert window_ms"));
        }
        if self.hold_ms < 0 {
            return Err(SeriesError::CorruptedStream("negative alert hold_ms"));
        }
        if !self.threshold.is_finite() {
            return Err(SeriesError::CorruptedStream("non-finite alert threshold"));
        }
        Ok(())
    }
}

/// Per-channel encoding bound requested for [`pack_f64_bounded`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ChannelBound {
    /// Bit-exact lossless (`CODEC_DEXOR` / `CODEC_BINARY_XOR`).
    Lossless,
    /// Alert-preserving bounded mode (`CODEC_ALERT_BOUNDED`), optionally capped by `max_abs_err`.
    AlertPreserving { max_abs_err: Option<f64> },
    /// Uniform absolute error bound (`CODEC_UNIFORM_BOUNDED`, `|x - x_hat| <= max_abs_err`).
    UniformAbs { max_abs_err: f64 },
}

/// Serialized per-channel error-mode entry inside the `ALRT` v1 manifest.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChannelSpec {
    /// `0 = lossless`, `1 = alert`, `2 = uniform`.
    pub mode: u8,
    /// Optional absolute error cap (`0.0` means unbounded beyond alerts or lossless).
    pub max_abs_err: f64,
}

/// Parsed trailing `ALRT` v1 manifest.
#[derive(Debug, Clone, PartialEq)]
pub struct AlertManifest {
    pub channel_specs: Vec<ChannelSpec>,
    pub rules: Vec<AlertRule>,
}

impl AlertManifest {
    /// Encode this manifest (header, channel specs, rules, and CRC-32C) into bytes.
    pub fn encode_into(&self, out: &mut Vec<u8>) -> Result<(), SeriesError> {
        if self.channel_specs.is_empty() || self.channel_specs.len() > MAX_CHANNELS as usize {
            return Err(SeriesError::InvalidChannelCount);
        }
        if self.rules.len() > MAX_ALERT_RULES {
            return Err(SeriesError::CorruptedStream(
                "rule_count exceeds MAX_ALERT_RULES",
            ));
        }
        let ch_count = self.channel_specs.len() as u32;
        let rule_count = self.rules.len() as u32;
        let body_len = (ch_count as usize)
            .checked_mul(ALRT_CHANNEL_SPEC_LEN)
            .and_then(|v| v.checked_add((rule_count as usize).checked_mul(ALRT_RULE_LEN)?))
            .ok_or(SeriesError::Overflow)?;
        let body_len_u32 = u32::try_from(body_len).map_err(|_| SeriesError::Overflow)?;

        let start = out.len();
        out.reserve(ALRT_HEADER_LEN + body_len + 4);
        out.extend_from_slice(&ALRT_MAGIC);
        out.push(ALRT_VERSION);
        out.push(0); // flags
        out.extend_from_slice(&0u16.to_le_bytes()); // reserved
        out.extend_from_slice(&ch_count.to_le_bytes());
        out.extend_from_slice(&rule_count.to_le_bytes());
        out.extend_from_slice(&body_len_u32.to_le_bytes());

        for spec in &self.channel_specs {
            if spec.mode > CHANNEL_MODE_UNIFORM
                || !spec.max_abs_err.is_finite()
                || spec.max_abs_err < 0.0
            {
                return Err(SeriesError::CorruptedStream("invalid ALRT channel spec"));
            }
            out.push(spec.mode);
            out.extend_from_slice(&[0u8; 3]);
            out.extend_from_slice(&spec.max_abs_err.to_le_bytes());
        }
        for rule in &self.rules {
            rule.validate(ch_count)?;
            out.extend_from_slice(&rule.channel_idx.to_le_bytes());
            out.push(rule.agg as u8);
            out.push(rule.op as u8);
            out.push(0); // flags
            out.push(0); // reserved
            out.extend_from_slice(&rule.window_ms.to_le_bytes());
            out.extend_from_slice(&rule.hold_ms.to_le_bytes());
            out.extend_from_slice(&rule.threshold.to_le_bytes());
        }
        let crc = crc32c(&out[start..]);
        out.extend_from_slice(&crc.to_le_bytes());
        Ok(())
    }

    /// Parse and validate an `ALRT` v1 manifest consuming the exact slice `bytes`.
    pub fn decode(bytes: &[u8], expected_channels: u32) -> Result<Self, SeriesError> {
        if bytes.len() < ALRT_HEADER_LEN + 4 {
            return Err(SeriesError::UnexpectedEof);
        }
        if bytes[0..4] != ALRT_MAGIC {
            return Err(SeriesError::CorruptedStream("bad ALRT manifest magic"));
        }
        if bytes[4] != ALRT_VERSION {
            return Err(SeriesError::CorruptedStream(
                "unsupported ALRT manifest version",
            ));
        }
        if bytes[5] != 0 || bytes[6] != 0 || bytes[7] != 0 {
            return Err(SeriesError::CorruptedStream(
                "non-zero ALRT reserved fields",
            ));
        }
        let crc_off = bytes.len() - 4;
        let stored_crc = u32::from_le_bytes([
            bytes[crc_off],
            bytes[crc_off + 1],
            bytes[crc_off + 2],
            bytes[crc_off + 3],
        ]);
        let actual_crc = crc32c(&bytes[0..crc_off]);
        if stored_crc != actual_crc {
            return Err(SeriesError::CrcMismatch {
                expected: stored_crc,
                actual: actual_crc,
            });
        }
        let channel_count = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        let rule_count = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
        let body_len = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);

        if channel_count == 0 || channel_count > MAX_CHANNELS || channel_count != expected_channels
        {
            return Err(SeriesError::CorruptedStream(
                "ALRT channel_count does not match archive header",
            ));
        }
        if rule_count as usize > MAX_ALERT_RULES {
            return Err(SeriesError::CorruptedStream("ALRT rule_count exceeds cap"));
        }
        let expected_body = (channel_count as u64)
            .checked_mul(ALRT_CHANNEL_SPEC_LEN as u64)
            .and_then(|v| v.checked_add((rule_count as u64).checked_mul(ALRT_RULE_LEN as u64)?))
            .ok_or(SeriesError::Overflow)?;
        if expected_body != body_len as u64 {
            return Err(SeriesError::CorruptedStream(
                "ALRT manifest_body_len mismatch",
            ));
        }
        let total_expected = (ALRT_HEADER_LEN as u64)
            .checked_add(expected_body)
            .and_then(|v| v.checked_add(4))
            .ok_or(SeriesError::Overflow)?;
        if total_expected != bytes.len() as u64 {
            return Err(SeriesError::CorruptedStream("ALRT manifest trailing bytes"));
        }

        let mut pos = ALRT_HEADER_LEN;
        let mut channel_specs = Vec::with_capacity(channel_count as usize);
        for _ in 0..channel_count {
            let mode = bytes[pos];
            if mode > CHANNEL_MODE_UNIFORM {
                return Err(SeriesError::CorruptedStream("invalid ALRT channel mode"));
            }
            if bytes[pos + 1] != 0 || bytes[pos + 2] != 0 || bytes[pos + 3] != 0 {
                return Err(SeriesError::CorruptedStream(
                    "non-zero ALRT channel reserved bytes",
                ));
            }
            let max_abs_err = f64::from_bits(u64::from_le_bytes([
                bytes[pos + 4],
                bytes[pos + 5],
                bytes[pos + 6],
                bytes[pos + 7],
                bytes[pos + 8],
                bytes[pos + 9],
                bytes[pos + 10],
                bytes[pos + 11],
            ]));
            if !max_abs_err.is_finite() || max_abs_err < 0.0 {
                return Err(SeriesError::CorruptedStream("invalid ALRT max_abs_err"));
            }
            channel_specs.push(ChannelSpec { mode, max_abs_err });
            pos += ALRT_CHANNEL_SPEC_LEN;
        }

        let mut rules = Vec::with_capacity(rule_count as usize);
        for _ in 0..rule_count {
            let channel_idx =
                u32::from_le_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]]);
            let agg = AggKind::from_u8(bytes[pos + 4])?;
            let op = CmpOp::from_u8(bytes[pos + 5])?;
            if bytes[pos + 6] != 0 || bytes[pos + 7] != 0 {
                return Err(SeriesError::CorruptedStream(
                    "non-zero ALRT rule reserved bytes",
                ));
            }
            let window_ms = i64::from_le_bytes([
                bytes[pos + 8],
                bytes[pos + 9],
                bytes[pos + 10],
                bytes[pos + 11],
                bytes[pos + 12],
                bytes[pos + 13],
                bytes[pos + 14],
                bytes[pos + 15],
            ]);
            let hold_ms = i64::from_le_bytes([
                bytes[pos + 16],
                bytes[pos + 17],
                bytes[pos + 18],
                bytes[pos + 19],
                bytes[pos + 20],
                bytes[pos + 21],
                bytes[pos + 22],
                bytes[pos + 23],
            ]);
            let threshold = f64::from_bits(u64::from_le_bytes([
                bytes[pos + 24],
                bytes[pos + 25],
                bytes[pos + 26],
                bytes[pos + 27],
                bytes[pos + 28],
                bytes[pos + 29],
                bytes[pos + 30],
                bytes[pos + 31],
            ]));
            let rule = AlertRule {
                channel_idx,
                agg,
                op,
                window_ms,
                hold_ms,
                threshold,
            };
            rule.validate(channel_count)?;
            rules.push(rule);
            pos += ALRT_RULE_LEN;
        }
        Ok(Self {
            channel_specs,
            rules,
        })
    }
}

/// Read and validate the trailing `ALRT` v1 manifest from an `SSP1` archive with `FLAG_BOUNDED_ALERT`.
pub fn read_alert_manifest(ssp_bytes: &[u8]) -> Result<AlertManifest, SeriesError> {
    let hdr = SspHeader::decode(ssp_bytes)?;
    if (hdr.flags & FLAG_BOUNDED_ALERT) == 0 {
        return Err(SeriesError::CorruptedStream(
            "archive does not set FLAG_BOUNDED_ALERT",
        ));
    }
    let idx_end = hdr
        .index_offset
        .checked_add(hdr.index_byte_len as u64)
        .ok_or(SeriesError::Overflow)?;
    let start = usize::try_from(idx_end).map_err(|_| SeriesError::Overflow)?;
    if start > ssp_bytes.len() {
        return Err(SeriesError::UnexpectedEof);
    }
    AlertManifest::decode(&ssp_bytes[start..], hdr.channel_count)
}

/* ============================================================================
 * Pure-Rust `#![no_std]` carryless 32-bit binary range coder
 * ============================================================================
 */

struct RangeEncoder {
    low: u32,
    range: u32,
    out: Vec<u8>,
}

impl RangeEncoder {
    fn with_capacity(cap: usize) -> Self {
        Self {
            low: 0,
            range: u32::MAX,
            out: Vec::with_capacity(cap),
        }
    }

    #[inline]
    fn normalize(&mut self) {
        loop {
            let cross = (self.low ^ self.low.wrapping_add(self.range)) >= RC_TOP;
            if cross && self.range >= RC_BOT {
                break;
            }
            if cross && self.range < RC_BOT {
                self.range = (0u32.wrapping_sub(self.low)) & (RC_BOT - 1);
            }
            self.out.push((self.low >> 24) as u8);
            self.low <<= 8;
            self.range <<= 8;
        }
    }

    #[inline]
    fn encode_bit(&mut self, bit: u8, p0: &mut u16) {
        // Both adaptation steps move at most 1/16 of the distance to
        // an endpoint, so a valid model probability stays in 1..=4095.
        debug_assert!((1..=4095).contains(p0));
        let prob = u32::from(*p0);
        let old = self.range;
        let bound = (old >> 12) * prob;
        if bit == 0 {
            self.range = bound;
            *p0 += (4095 - *p0) >> 4;
        } else {
            self.low = self.low.wrapping_add(bound);
            self.range = old - bound;
            *p0 -= *p0 >> 4;
        }
        self.normalize();
    }

    fn finish(mut self) -> Vec<u8> {
        for _ in 0..4 {
            self.out.push((self.low >> 24) as u8);
            self.low <<= 8;
        }
        self.out
    }
}

struct RangeDecoder<'a> {
    low: u32,
    range: u32,
    code: u32,
    data: &'a [u8],
    pos: usize,
    zero_pad_reads: usize,
}

impl<'a> RangeDecoder<'a> {
    fn new(data: &'a [u8]) -> Result<Self, SeriesError> {
        if data.len() < 4 {
            return Err(SeriesError::UnexpectedEof);
        }
        let code = u32::from_be_bytes([data[0], data[1], data[2], data[3]]);
        Ok(Self {
            low: 0,
            range: u32::MAX,
            code,
            data,
            pos: 4,
            zero_pad_reads: 0,
        })
    }

    #[inline]
    fn next_byte(&mut self) -> Result<u8, SeriesError> {
        if self.pos < self.data.len() {
            let b = self.data[self.pos];
            self.pos += 1;
            Ok(b)
        } else if self.zero_pad_reads < 4 {
            self.zero_pad_reads += 1;
            Ok(0)
        } else {
            Err(SeriesError::UnexpectedEof)
        }
    }

    #[inline]
    fn normalize(&mut self) -> Result<(), SeriesError> {
        loop {
            let cross = (self.low ^ self.low.wrapping_add(self.range)) >= RC_TOP;
            if cross && self.range >= RC_BOT {
                break;
            }
            if cross && self.range < RC_BOT {
                self.range = (0u32.wrapping_sub(self.low)) & (RC_BOT - 1);
            }
            let b = self.next_byte()? as u32;
            self.code = (self.code << 8) | b;
            self.low <<= 8;
            self.range <<= 8;
        }
        Ok(())
    }

    /// Once the zero probability has converged, four more holds leave
    /// the model and low endpoint unchanged. The nested ranges can skip
    /// normalization only if all four still span a high-byte boundary.
    #[inline]
    fn try_four_holds(&mut self) -> bool {
        let hold = |r: u32| (r >> 12) * 4080;
        let range = hold(hold(hold(hold(self.range))));
        // The first step already removes at least 1/256 of the full
        // interval. Thus each range in this batch lies between 2^24
        // and 2^32 - 2^24, even across a wrapping upper endpoint.
        if range >= RC_TOP && self.code.wrapping_sub(self.low) < range {
            self.range = range;
            true
        } else {
            false
        }
    }

    #[inline]
    fn decode_bit(&mut self, p0: &mut u16) -> Result<u8, SeriesError> {
        // Both adaptation steps move at most 1/16 of the distance to
        // an endpoint, so a valid model probability stays in 1..=4095.
        debug_assert!((1..=4095).contains(p0));
        let prob = u32::from(*p0);
        let old = self.range;
        let bound = (old >> 12) * prob;
        let bit = if self.code.wrapping_sub(self.low) < bound {
            self.range = bound;
            *p0 += (4095 - *p0) >> 4;
            0u8
        } else {
            self.low = self.low.wrapping_add(bound);
            self.range = old - bound;
            *p0 -= *p0 >> 4;
            1u8
        };
        self.normalize()?;
        Ok(bit)
    }
}

struct SymbolProbs {
    p_zero: [u16; 2],
    p_esc: u16,
    p_sign: u16,
    p_unary: [u16; 8],
}

impl SymbolProbs {
    const fn new() -> Self {
        Self {
            p_zero: [3072, 3584],
            p_esc: 3072,
            p_sign: 2048,
            p_unary: [2560, 2304, 2048, 2048, 2048, 2048, 2048, 2048],
        }
    }
}

#[inline]
fn predict_sample(mode: u8, prev1: f64, prev2: f64, idx: usize) -> f64 {
    if mode == ENCODER_MODE_LAZY_LINEAR && idx >= 2 && prev1.is_finite() && prev2.is_finite() {
        let p = 2.0 * prev1 - prev2;
        if p.is_finite() {
            return p;
        }
    }
    if prev1.is_finite() {
        prev1
    } else {
        0.0
    }
}

#[inline]
fn encode_step_symbol(
    enc: &mut RangeEncoder,
    probs: &mut SymbolProbs,
    prev_zero: &mut usize,
    q: i64,
) {
    if q == 0 {
        enc.encode_bit(0, &mut probs.p_zero[*prev_zero]);
        *prev_zero = 1;
        return;
    }
    enc.encode_bit(1, &mut probs.p_zero[*prev_zero]);
    *prev_zero = 0;
    enc.encode_bit(0, &mut probs.p_esc);
    enc.encode_bit(if q < 0 { 1 } else { 0 }, &mut probs.p_sign);
    let mag = q.unsigned_abs() as usize; // 1..=63
    let unary = mag - 1;
    for k in 0..unary {
        enc.encode_bit(1, &mut probs.p_unary[k.min(7)]);
    }
    if mag < MAX_QUANT_STEP_ABS as usize {
        enc.encode_bit(0, &mut probs.p_unary[unary.min(7)]);
    }
}

#[inline]
fn encode_escape_symbol(enc: &mut RangeEncoder, probs: &mut SymbolProbs, prev_zero: &mut usize) {
    enc.encode_bit(1, &mut probs.p_zero[*prev_zero]);
    *prev_zero = 0;
    enc.encode_bit(1, &mut probs.p_esc);
}

#[inline]
fn floor_i64_small(x: f64) -> Option<i64> {
    if !x.is_finite() || x.abs() > 1e12 {
        return None;
    }
    let t = x as i64;
    Some(if (t as f64) > x { t - 1 } else { t })
}

#[inline]
fn ceil_i64_small(x: f64) -> Option<i64> {
    if !x.is_finite() || x.abs() > 1e12 {
        return None;
    }
    let t = x as i64;
    Some(if (t as f64) < x { t + 1 } else { t })
}

fn pick_step_in_interval(p: f64, lo: f64, hi: f64, step: f64) -> Option<i64> {
    if !p.is_finite() || step <= 0.0 || !step.is_finite() {
        return None;
    }
    let min_q = ceil_i64_small((lo - p) / step)?;
    let max_q = floor_i64_small((hi - p) / step)?;
    if min_q > max_q {
        return None;
    }
    if min_q <= 0 && max_q >= 0 {
        return Some(0);
    }
    let qi = if min_q > 0 { min_q } else { max_q };
    if qi.unsigned_abs() > MAX_QUANT_STEP_ABS as u64 {
        return None;
    }
    let cand = p + (qi as f64) * step;
    if cand.is_finite() && cand >= lo && cand <= hi {
        Some(qi)
    } else {
        None
    }
}

fn encode_bounded_payload(
    values: &[f64],
    b_lo: &[f64],
    b_hi: &[f64],
    mode: u8,
    step: f64,
) -> Vec<u8> {
    let n = values.len();
    let mut prev1 = values[0];
    let mut prev2 = prev1;
    if n == 1 {
        return Vec::new();
    }

    let mut enc = RangeEncoder::with_capacity(n / 2 + 16);
    let mut probs = SymbolProbs::new();
    let mut prev_zero = 1usize;
    let mut escapes: Vec<u64> = Vec::new();

    for i in 1..n {
        let v = values[i];
        let lo_b = b_lo[i].max(0.0);
        let hi_b = b_hi[i].max(0.0);
        let pred = predict_sample(mode, prev1, prev2, i);
        prev2 = prev1;

        if !v.is_finite() || (lo_b == 0.0 && hi_b == 0.0) {
            encode_escape_symbol(&mut enc, &mut probs, &mut prev_zero);
            escapes.push(v.to_bits());
            prev1 = v;
            continue;
        }

        let lo = if lo_b.is_infinite() {
            f64::NEG_INFINITY
        } else {
            v - lo_b
        };
        let hi = if hi_b.is_infinite() {
            f64::INFINITY
        } else {
            v + hi_b
        };

        // Lazy hold: emit symbol 0 whenever prediction stays strictly within budget.
        if pred.is_finite() && pred >= lo && pred <= hi {
            encode_step_symbol(&mut enc, &mut probs, &mut prev_zero, 0);
            prev1 = pred;
            continue;
        }

        if let Some(q) = pick_step_in_interval(pred, lo, hi, step) {
            let cand = if q == 0 {
                pred
            } else {
                pred + (q as f64) * step
            };
            if cand.is_finite() && cand >= lo && cand <= hi {
                encode_step_symbol(&mut enc, &mut probs, &mut prev_zero, q);
                prev1 = cand;
                continue;
            }
        }

        encode_escape_symbol(&mut enc, &mut probs, &mut prev_zero);
        escapes.push(v.to_bits());
        prev1 = v;
    }

    let rc_bytes = enc.finish();
    let esc_count = escapes.len() as u32;
    let rc_len = rc_bytes.len() as u32;
    let mut payload =
        Vec::with_capacity(BOUNDED_PAYLOAD_HDR_LEN + rc_bytes.len() + escapes.len() * 8);
    payload.push(mode);
    payload.extend_from_slice(&step.to_bits().to_le_bytes());
    payload.extend_from_slice(&esc_count.to_le_bytes());
    payload.extend_from_slice(&rc_len.to_le_bytes());
    payload.extend_from_slice(&rc_bytes);
    for eb in escapes {
        payload.extend_from_slice(&eb.to_le_bytes());
    }
    payload
}

/// Decode one `CODEC_ALERT_BOUNDED` or `CODEC_UNIFORM_BOUNDED` `f64` channel payload into `dst`.
pub(crate) fn decode_bounded_f64_into_slice(
    first_bits: u64,
    payload: &[u8],
    dst: &mut [f64],
) -> Result<(), SeriesError> {
    if dst.is_empty() {
        return Err(SeriesError::CorruptedStream("empty bounded output slice"));
    }
    dst[0] = f64::from_bits(first_bits);
    if dst.len() == 1 {
        if !payload.is_empty() {
            return Err(SeriesError::CorruptedStream(
                "non-zero bounded payload for single-sample block",
            ));
        }
        return Ok(());
    }
    if payload.len() < BOUNDED_PAYLOAD_HDR_LEN {
        return Err(SeriesError::UnexpectedEof);
    }
    let mode = payload[0];
    if mode > ENCODER_MODE_LAZY_LINEAR {
        return Err(SeriesError::CorruptedStream("invalid bounded encoder mode"));
    }
    let step = f64::from_bits(u64::from_le_bytes([
        payload[1], payload[2], payload[3], payload[4], payload[5], payload[6], payload[7],
        payload[8],
    ]));
    if !step.is_finite() || step < 0.0 {
        return Err(SeriesError::CorruptedStream(
            "invalid bounded step parameter",
        ));
    }
    let escape_count =
        u32::from_le_bytes([payload[9], payload[10], payload[11], payload[12]]) as usize;
    if escape_count >= dst.len() {
        return Err(SeriesError::CorruptedStream(
            "ALRT escape_count exceeds block_samples",
        ));
    }
    let rc_len = u32::from_le_bytes([payload[13], payload[14], payload[15], payload[16]]) as usize;
    let esc_bytes = escape_count.checked_mul(8).ok_or(SeriesError::Overflow)?;
    let rc_end = BOUNDED_PAYLOAD_HDR_LEN
        .checked_add(rc_len)
        .ok_or(SeriesError::Overflow)?;
    let total_expected = rc_end.checked_add(esc_bytes).ok_or(SeriesError::Overflow)?;
    if total_expected != payload.len() {
        return Err(SeriesError::CorruptedStream(
            "bounded channel payload length mismatch",
        ));
    }

    let mut dec = RangeDecoder::new(&payload[BOUNDED_PAYLOAD_HDR_LEN..rc_end])?;
    let escapes = &payload[rc_end..total_expected];
    let mut esc_idx = 0usize;
    let mut probs = SymbolProbs::new();
    let mut prev_zero = 1usize;

    let mut i = 1;
    while i < dst.len() {
        let prev1 = dst[i - 1];
        let prev2 = if i >= 2 { dst[i - 2] } else { prev1 };
        let pred = predict_sample(mode, prev1, prev2, i);

        let is_nonzero = dec.decode_bit(&mut probs.p_zero[prev_zero])?;
        if is_nonzero == 0 {
            prev_zero = 1;
            dst[i] = pred;
            i += 1;
            // A delta hold predicts the same finite value indefinitely.
            if mode == ENCODER_MODE_LAZY_DELTA && probs.p_zero[1] == 4080 {
                while dst.len() - i >= 4 && dec.try_four_holds() {
                    dst[i..i + 4].fill(pred);
                    i += 4;
                }
            }
            continue;
        }
        prev_zero = 0;
        let is_escape = dec.decode_bit(&mut probs.p_esc)?;
        if is_escape == 1 {
            if esc_idx >= escape_count {
                return Err(SeriesError::CorruptedStream(
                    "bounded stream references more escapes than header count",
                ));
            }
            let off = esc_idx * 8;
            let bits = u64::from_le_bytes([
                escapes[off],
                escapes[off + 1],
                escapes[off + 2],
                escapes[off + 3],
                escapes[off + 4],
                escapes[off + 5],
                escapes[off + 6],
                escapes[off + 7],
            ]);
            esc_idx += 1;
            dst[i] = f64::from_bits(bits);
            i += 1;
            continue;
        }

        let sign = dec.decode_bit(&mut probs.p_sign)?;
        let mut mag = 1usize;
        while mag < MAX_QUANT_STEP_ABS as usize {
            let cont = dec.decode_bit(&mut probs.p_unary[(mag - 1).min(7)])?;
            if cont == 0 {
                break;
            }
            mag += 1;
        }
        let q = if sign == 1 { -(mag as i64) } else { mag as i64 };
        dst[i] = pred + (q as f64) * step;
        i += 1;
    }
    if esc_idx != escape_count {
        return Err(SeriesError::CorruptedStream(
            "unused escape values in bounded channel payload",
        ));
    }
    Ok(())
}

/* ============================================================================
 * Linear-time window aggregate evaluation & asymmetric error budgeting
 * ============================================================================
 */

fn compute_window_agg(ts: &[i64], vals: &[f64], lo: usize, hi: usize, agg: AggKind) -> Option<f64> {
    if lo > hi {
        return None;
    }
    match agg {
        AggKind::Last => Some(vals[hi]),
        AggKind::AvgOverTime => {
            let mut sum = 0.0f64;
            for &v in &vals[lo..=hi] {
                sum += v;
            }
            Some(sum / ((hi - lo + 1) as f64))
        }
        AggKind::SumOverTime => {
            let mut sum = 0.0f64;
            for &v in &vals[lo..=hi] {
                sum += v;
            }
            Some(sum)
        }
        AggKind::MinOverTime => {
            let mut m = vals[lo];
            for &v in &vals[lo + 1..=hi] {
                if v.is_nan() {
                    return Some(f64::NAN);
                }
                if v < m {
                    m = v;
                }
            }
            Some(m)
        }
        AggKind::MaxOverTime => {
            let mut m = vals[lo];
            for &v in &vals[lo + 1..=hi] {
                if v.is_nan() {
                    return Some(f64::NAN);
                }
                if v > m {
                    m = v;
                }
            }
            Some(m)
        }
        AggKind::Rate => {
            if lo == hi {
                return None;
            }
            let dt_ms = ts[hi].saturating_sub(ts[lo]);
            if dt_ms <= 0 {
                return None;
            }
            let mut inc = 0.0f64;
            let mut prev = vals[lo];
            if !prev.is_finite() {
                return Some(f64::NAN);
            }
            for &v in &vals[lo + 1..=hi] {
                if !v.is_finite() {
                    return Some(f64::NAN);
                }
                if v < prev {
                    inc += prev;
                }
                prev = v;
            }
            inc += prev - vals[lo];
            Some(inc / ((dt_ms as f64) / 1000.0))
        }
    }
}

fn eval_ticks_with_phase(
    timestamps: &[i64],
    values: &[f64],
    rule: &AlertRule,
    eval_step_ms: i64,
    phase_ms: i64,
    mut on_tick: impl FnMut(AlertState),
) -> Result<(), SeriesError> {
    if timestamps.len() != values.len() {
        return Err(SeriesError::LengthMismatch);
    }
    if eval_step_ms <= 0 {
        return Err(SeriesError::CorruptedStream("eval_step_ms must be > 0"));
    }
    if timestamps.windows(2).any(|w| w[1] < w[0]) {
        return Err(SeriesError::CorruptedStream(
            "timestamps must be non-decreasing for alert evaluation",
        ));
    }
    if rule.window_ms < 0 || rule.hold_ms < 0 || !rule.threshold.is_finite() {
        return Err(SeriesError::CorruptedStream("invalid alert rule"));
    }
    if timestamps.is_empty() {
        return Ok(());
    }

    let mut pending_since = None;
    for_each_window(timestamps, rule, eval_step_ms, phase_ms, |t, window| {
        let Some((lo, hi)) = window else {
            pending_since = None;
            on_tick(AlertState::Inactive);
            return;
        };
        let active = window_active(timestamps, values, lo, hi, rule);
        let state = if !active {
            pending_since = None;
            AlertState::Inactive
        } else {
            let start = *pending_since.get_or_insert(t);
            if t.saturating_sub(start) >= rule.hold_ms {
                AlertState::Firing
            } else {
                AlertState::Pending
            }
        };
        on_tick(state);
    });
    Ok(())
}

#[inline]
fn window_active(ts: &[i64], values: &[f64], lo: usize, hi: usize, rule: &AlertRule) -> bool {
    compute_window_agg(ts, values, lo, hi, rule.agg)
        .is_some_and(|v| !v.is_nan() && rule.op.eval(v, rule.threshold))
}

// Callers have validated the rule, positive step and matching data lengths.
fn for_each_window(
    timestamps: &[i64],
    rule: &AlertRule,
    eval_step_ms: i64,
    phase_ms: i64,
    mut on_window: impl FnMut(i64, Option<(usize, usize)>),
) {
    if timestamps.is_empty() {
        return;
    }
    let n = timestamps.len();
    let t0 = timestamps[0].saturating_add(phase_ms.clamp(0, eval_step_ms - 1));
    let t_end = timestamps[n - 1];
    let mut t = t0;
    let mut lo = 0usize;
    let mut hi_excl = 0usize;

    while t <= t_end {
        while hi_excl < n && timestamps[hi_excl] <= t {
            hi_excl += 1;
        }
        let win_lo_ts = t.saturating_sub(rule.window_ms);
        while lo < hi_excl && timestamps[lo] < win_lo_ts {
            lo += 1;
        }

        if lo >= hi_excl {
            on_window(t, None);
            // Jump safely across long empty gaps without iterating billions of empty ticks.
            if hi_excl < n {
                let next_ts = timestamps[hi_excl];
                if next_ts > t {
                    let delta = (next_ts as i128 - t as i128) as u128;
                    let steps = delta.div_ceil(eval_step_ms as u128).max(1);
                    let adv = i64::try_from(steps.saturating_mul(eval_step_ms as u128))
                        .unwrap_or(i64::MAX);
                    t = t.saturating_add(adv);
                    continue;
                }
            } else {
                break;
            }
        }

        on_window(t, Some((lo, hi_excl - 1)));
        let next = t.saturating_add(eval_step_ms);
        if next <= t {
            break;
        }
        t = next;
    }
}

/// Evaluate an [`AlertRule`] across `timestamps`/`values` at `eval_step_ms` intervals.
pub fn evaluate_alert_states(
    timestamps: &[i64],
    values: &[f64],
    rule: &AlertRule,
    eval_step_ms: i64,
) -> Result<Vec<AlertState>, SeriesError> {
    let mut states = Vec::new();
    eval_ticks_with_phase(timestamps, values, rule, eval_step_ms, 0, |st| {
        states.push(st);
    })?;
    Ok(states)
}

#[inline]
fn tighten_lo(b_lo: &mut [f64], i: usize, cap: f64) {
    let c = cap.max(0.0);
    if c < b_lo[i] {
        b_lo[i] = c;
    }
}

#[inline]
fn tighten_hi(b_hi: &mut [f64], i: usize, cap: f64) {
    let c = cap.max(0.0);
    if c < b_hi[i] {
        b_hi[i] = c;
    }
}

#[inline]
fn safe_margin(slack: f64, scale: f64) -> f64 {
    if slack <= 0.0 || !slack.is_finite() {
        return 0.0;
    }
    let eps_fp = 8.0 * f64::EPSILON * scale.max(1.0);
    (slack * (1.0 - 1e-6) - eps_fp).max(0.0)
}

/// Apply monotonic range budget for one rule across sample-aligned windows and evaluation tick
/// windows at `phase = 0` and `phase = eval_step_ms / 2` in linear time.
fn apply_rule_budget(
    timestamps: &[i64],
    values: &[f64],
    rule: &AlertRule,
    eval_step_ms: i64,
    b_lo: &mut [f64],
    b_hi: &mut [f64],
) {
    let n = values.len();
    if n == 0 {
        return;
    }
    // Non-finite samples must stay exact so missing data markers never perturb windows.
    for (i, &v) in values.iter().enumerate() {
        if !v.is_finite() {
            b_lo[i] = 0.0;
            b_hi[i] = 0.0;
        }
    }

    let thr = rule.threshold;
    let thr_scale = thr.abs().max(1.0);

    // First tighten sample-aligned windows `[ts[hi] - window_ms, ts[hi]]`.
    apply_sample_aligned_budget(timestamps, values, rule, thr, thr_scale, b_lo, b_hi);

    // Also tighten exact evaluation-tick windows at `phase = 0` and `phase = eval_step_ms / 2`
    // (half-phase windows can exclude an older sample and flip the sign relative to `threshold`).
    if eval_step_ms > 0 && rule.window_ms > 0 {
        for phase in [0i64, (eval_step_ms / 2).max(0)] {
            if phase >= eval_step_ms {
                continue;
            }
            for_each_window(timestamps, rule, eval_step_ms, phase, |_, window| {
                // Preserve the v1 budget at gap ticks.
                let (lo, hi) = window.unwrap_or((0, 0));
                let Some(agg_val) = compute_window_agg(timestamps, values, lo, hi, rule.agg) else {
                    return;
                };
                if !agg_val.is_finite() {
                    for k in lo..=hi {
                        b_lo[k] = 0.0;
                        b_hi[k] = 0.0;
                    }
                    return;
                }
                let nw = (hi - lo + 1) as f64;
                let scale = thr_scale.max(agg_val.abs());
                match rule.agg {
                    AggKind::Last => {}
                    AggKind::AvgOverTime => {
                        let s = scale.max((agg_val * nw).abs());
                        if agg_val < thr {
                            let c = safe_margin(thr - agg_val, s);
                            for k in lo..=hi {
                                tighten_hi(b_hi, k, c);
                            }
                        } else if agg_val > thr {
                            let c = safe_margin(agg_val - thr, s);
                            for k in lo..=hi {
                                tighten_lo(b_lo, k, c);
                            }
                        } else {
                            for k in lo..=hi {
                                b_lo[k] = 0.0;
                                b_hi[k] = 0.0;
                            }
                        }
                    }
                    AggKind::SumOverTime => {
                        if agg_val < thr {
                            let c = safe_margin((thr - agg_val) / nw, scale);
                            for k in lo..=hi {
                                tighten_hi(b_hi, k, c);
                            }
                        } else if agg_val > thr {
                            let c = safe_margin((agg_val - thr) / nw, scale);
                            for k in lo..=hi {
                                tighten_lo(b_lo, k, c);
                            }
                        } else {
                            for k in lo..=hi {
                                b_lo[k] = 0.0;
                                b_hi[k] = 0.0;
                            }
                        }
                    }
                    AggKind::MinOverTime => {
                        if agg_val < thr {
                            if let Some((mi, _)) = values[lo..=hi]
                                .iter()
                                .enumerate()
                                .min_by(|a, b| a.1.total_cmp(b.1))
                            {
                                tighten_hi(b_hi, lo + mi, safe_margin(thr - agg_val, scale));
                            }
                        } else if agg_val > thr {
                            let c = safe_margin(agg_val - thr, scale);
                            for k in lo..=hi {
                                tighten_lo(b_lo, k, c);
                            }
                        } else {
                            for k in lo..=hi {
                                b_lo[k] = 0.0;
                                b_hi[k] = 0.0;
                            }
                        }
                    }
                    AggKind::MaxOverTime => {
                        if agg_val > thr {
                            if let Some((mi, _)) = values[lo..=hi]
                                .iter()
                                .enumerate()
                                .max_by(|a, b| a.1.total_cmp(b.1))
                            {
                                tighten_lo(b_lo, lo + mi, safe_margin(agg_val - thr, scale));
                            }
                        } else if agg_val < thr {
                            let c = safe_margin(thr - agg_val, scale);
                            for k in lo..=hi {
                                tighten_hi(b_hi, k, c);
                            }
                        } else {
                            for k in lo..=hi {
                                b_lo[k] = 0.0;
                                b_hi[k] = 0.0;
                            }
                        }
                    }
                    AggKind::Rate => {
                        let dt_ms = timestamps[hi].saturating_sub(timestamps[lo]);
                        if dt_ms > 0 {
                            let dt_sec = (dt_ms as f64) / 1000.0;
                            let s = scale.max(values[lo].abs()).max(values[hi].abs());
                            if agg_val < thr {
                                let c = safe_margin((thr - agg_val) * dt_sec * 0.5, s);
                                tighten_hi(b_hi, hi, c);
                                tighten_lo(b_lo, lo, c);
                            } else if agg_val > thr {
                                let c = safe_margin((agg_val - thr) * dt_sec * 0.5, s);
                                tighten_lo(b_lo, hi, c);
                                tighten_hi(b_hi, lo, c);
                            } else {
                                b_lo[lo] = 0.0;
                                b_hi[lo] = 0.0;
                                b_lo[hi] = 0.0;
                                b_hi[hi] = 0.0;
                            }
                        }
                    }
                }
            });
        }
    }
}

fn apply_sample_aligned_budget(
    timestamps: &[i64],
    values: &[f64],
    rule: &AlertRule,
    thr: f64,
    thr_scale: f64,
    b_lo: &mut [f64],
    b_hi: &mut [f64],
) {
    let n = values.len();

    // Every sample `i` participates in windows ending at `j >= i` with `ts[j] - ts[i] <= window_ms`.
    // Compute exact window aggregates with O(N) sliding window for Last/Avg/Sum/Min/Max/Rate.
    match rule.agg {
        AggKind::Last => {
            for (i, &v) in values.iter().enumerate() {
                if !v.is_finite() {
                    continue;
                }
                let scale = thr_scale.max(v.abs());
                if v < thr {
                    tighten_hi(b_hi, i, safe_margin(thr - v, scale));
                } else if v > thr {
                    tighten_lo(b_lo, i, safe_margin(v - thr, scale));
                } else {
                    b_lo[i] = 0.0;
                    b_hi[i] = 0.0;
                }
            }
        }
        AggKind::MinOverTime => {
            let mut dq: VecDeque<usize> = VecDeque::new();
            let mut win_lo_cap = vec![f64::INFINITY; n];
            let mut win_lo_start = vec![0usize; n];
            let mut lo = 0usize;
            for hi in 0..n {
                let win_lo_ts = timestamps[hi].saturating_sub(rule.window_ms);
                while lo <= hi && timestamps[lo] < win_lo_ts {
                    lo += 1;
                }
                win_lo_start[hi] = lo;
                while let Some(&front) = dq.front() {
                    if front < lo {
                        dq.pop_front();
                    } else {
                        break;
                    }
                }
                if values[hi].is_finite() {
                    while let Some(&back) = dq.back() {
                        if values[back] >= values[hi] {
                            dq.pop_back();
                        } else {
                            break;
                        }
                    }
                    dq.push_back(hi);
                }
                if let Some(&min_idx) = dq.front() {
                    let mv = values[min_idx];
                    let scale = thr_scale.max(mv.abs());
                    if mv < thr {
                        tighten_hi(b_hi, min_idx, safe_margin(thr - mv, scale));
                    } else if mv > thr {
                        win_lo_cap[hi] = safe_margin(mv - thr, scale);
                    } else {
                        b_lo[min_idx] = 0.0;
                        b_hi[min_idx] = 0.0;
                    }
                }
            }
            let mut cap_lo_dq: VecDeque<(usize, f64)> = VecDeque::new();
            let mut hi_ptr = n;
            for i in (0..n).rev() {
                while hi_ptr > 0 && win_lo_start[hi_ptr - 1] <= i {
                    let h = hi_ptr - 1;
                    hi_ptr = h;
                    while let Some(&(_, c)) = cap_lo_dq.back() {
                        if c >= win_lo_cap[h] {
                            cap_lo_dq.pop_back();
                        } else {
                            break;
                        }
                    }
                    cap_lo_dq.push_back((h, win_lo_cap[h]));
                }
                while let Some(&(h, _)) = cap_lo_dq.front() {
                    if h < i {
                        cap_lo_dq.pop_front();
                    } else {
                        break;
                    }
                }
                if let Some(&(_, c)) = cap_lo_dq.front() {
                    tighten_lo(b_lo, i, c);
                }
            }
        }
        AggKind::MaxOverTime => {
            let mut dq: VecDeque<usize> = VecDeque::new();
            let mut win_hi_cap = vec![f64::INFINITY; n];
            let mut win_lo_start = vec![0usize; n];
            let mut lo = 0usize;
            for hi in 0..n {
                let win_lo_ts = timestamps[hi].saturating_sub(rule.window_ms);
                while lo <= hi && timestamps[lo] < win_lo_ts {
                    lo += 1;
                }
                win_lo_start[hi] = lo;
                while let Some(&front) = dq.front() {
                    if front < lo {
                        dq.pop_front();
                    } else {
                        break;
                    }
                }
                if values[hi].is_finite() {
                    while let Some(&back) = dq.back() {
                        if values[back] <= values[hi] {
                            dq.pop_back();
                        } else {
                            break;
                        }
                    }
                    dq.push_back(hi);
                }
                if let Some(&max_idx) = dq.front() {
                    let mv = values[max_idx];
                    let scale = thr_scale.max(mv.abs());
                    if mv > thr {
                        tighten_lo(b_lo, max_idx, safe_margin(mv - thr, scale));
                    } else if mv < thr {
                        win_hi_cap[hi] = safe_margin(thr - mv, scale);
                    } else {
                        b_lo[max_idx] = 0.0;
                        b_hi[max_idx] = 0.0;
                    }
                }
            }
            let mut cap_hi_dq: VecDeque<(usize, f64)> = VecDeque::new();
            let mut hi_ptr = n;
            for i in (0..n).rev() {
                while hi_ptr > 0 && win_lo_start[hi_ptr - 1] <= i {
                    let h = hi_ptr - 1;
                    hi_ptr = h;
                    while let Some(&(_, c)) = cap_hi_dq.back() {
                        if c >= win_hi_cap[h] {
                            cap_hi_dq.pop_back();
                        } else {
                            break;
                        }
                    }
                    cap_hi_dq.push_back((h, win_hi_cap[h]));
                }
                while let Some(&(h, _)) = cap_hi_dq.front() {
                    if h < i {
                        cap_hi_dq.pop_front();
                    } else {
                        break;
                    }
                }
                if let Some(&(_, c)) = cap_hi_dq.front() {
                    tighten_hi(b_hi, i, c);
                }
            }
        }
        AggKind::AvgOverTime | AggKind::SumOverTime => {
            // Sliding-window cap propagation with monotonic deque gives O(N) runtime even on huge windows.
            let mut cap_lo_dq: VecDeque<(usize, f64)> = VecDeque::new();
            let mut cap_hi_dq: VecDeque<(usize, f64)> = VecDeque::new();
            let mut lo = 0usize;
            let mut sum = 0.0f64;
            let mut non_finite_in_win = 0usize;
            let mut win_lo_cap = vec![f64::INFINITY; n];
            let mut win_hi_cap = vec![f64::INFINITY; n];
            let mut win_lo_start = vec![0usize; n];

            for hi in 0..n {
                if values[hi].is_finite() {
                    sum += values[hi];
                } else {
                    non_finite_in_win += 1;
                }
                let win_lo_ts = timestamps[hi].saturating_sub(rule.window_ms);
                while lo <= hi && timestamps[lo] < win_lo_ts {
                    if values[lo].is_finite() {
                        sum -= values[lo];
                    } else {
                        non_finite_in_win -= 1;
                    }
                    lo += 1;
                }
                win_lo_start[hi] = lo;
                if non_finite_in_win > 0 {
                    win_lo_cap[hi] = 0.0;
                    win_hi_cap[hi] = 0.0;
                    continue;
                }
                let nw = (hi - lo + 1) as f64;
                let agg_val = if rule.agg == AggKind::AvgOverTime {
                    sum / nw
                } else {
                    sum
                };
                let scale = thr_scale.max(agg_val.abs()).max(sum.abs());
                let div = if rule.agg == AggKind::AvgOverTime {
                    1.0
                } else {
                    nw
                };
                if agg_val < thr {
                    win_hi_cap[hi] = safe_margin((thr - agg_val) / div, scale);
                } else if agg_val > thr {
                    win_lo_cap[hi] = safe_margin((agg_val - thr) / div, scale);
                } else {
                    win_lo_cap[hi] = 0.0;
                    win_hi_cap[hi] = 0.0;
                }
            }

            // Sweep right-to-left: each sample `i` belongs to windows `[i..r]` where `win_lo_start[hi] <= i`.
            let mut hi_ptr = n;
            for i in (0..n).rev() {
                while hi_ptr > 0 && win_lo_start[hi_ptr - 1] <= i {
                    let h = hi_ptr - 1;
                    hi_ptr = h;
                    while let Some(&(_, c)) = cap_lo_dq.back() {
                        if c >= win_lo_cap[h] {
                            cap_lo_dq.pop_back();
                        } else {
                            break;
                        }
                    }
                    cap_lo_dq.push_back((h, win_lo_cap[h]));
                    while let Some(&(_, c)) = cap_hi_dq.back() {
                        if c >= win_hi_cap[h] {
                            cap_hi_dq.pop_back();
                        } else {
                            break;
                        }
                    }
                    cap_hi_dq.push_back((h, win_hi_cap[h]));
                }
                while let Some(&(h, _)) = cap_lo_dq.front() {
                    if h < i {
                        cap_lo_dq.pop_front();
                    } else {
                        break;
                    }
                }
                while let Some(&(h, _)) = cap_hi_dq.front() {
                    if h < i {
                        cap_hi_dq.pop_front();
                    } else {
                        break;
                    }
                }
                if let Some(&(_, c)) = cap_lo_dq.front() {
                    tighten_lo(b_lo, i, c);
                }
                if let Some(&(_, c)) = cap_hi_dq.front() {
                    tighten_hi(b_hi, i, c);
                }
            }
        }
        AggKind::Rate => {
            // Order-preserving endpoint budgeting: keep counter-reset pairs exact and constrain
            // window endpoints `lo` and `hi` via Lipschitz `1 / dt_sec`.
            let mut reset_prefix = vec![0.0f64; n];
            let mut non_finite_prefix = vec![0usize; n + 1];
            for i in 0..n {
                non_finite_prefix[i + 1] =
                    non_finite_prefix[i] + usize::from(!values[i].is_finite());
                if i > 0 {
                    reset_prefix[i] = reset_prefix[i - 1];
                    if values[i].is_finite()
                        && values[i - 1].is_finite()
                        && values[i] < values[i - 1]
                    {
                        reset_prefix[i] += values[i - 1];
                        b_lo[i - 1] = 0.0;
                        b_hi[i - 1] = 0.0;
                        b_lo[i] = 0.0;
                        b_hi[i] = 0.0;
                    }
                }
            }
            let mut lo = 0usize;
            for hi in 1..n {
                let win_lo_ts = timestamps[hi].saturating_sub(rule.window_ms);
                while lo < hi && timestamps[lo] < win_lo_ts {
                    lo += 1;
                }
                if lo >= hi || non_finite_prefix[hi + 1] != non_finite_prefix[lo] {
                    continue;
                }
                let dt_ms = timestamps[hi].saturating_sub(timestamps[lo]);
                if dt_ms <= 0 {
                    continue;
                }
                let dt_sec = (dt_ms as f64) / 1000.0;
                let inc = (values[hi] - values[lo]) + (reset_prefix[hi] - reset_prefix[lo]);
                let rate = inc / dt_sec;
                let scale = thr_scale
                    .max(rate.abs())
                    .max(values[hi].abs())
                    .max(values[lo].abs());
                if rate < thr {
                    let cap = safe_margin((thr - rate) * dt_sec * 0.5, scale);
                    tighten_hi(b_hi, hi, cap);
                    tighten_lo(b_lo, lo, cap);
                } else if rate > thr {
                    let cap = safe_margin((rate - thr) * dt_sec * 0.5, scale);
                    tighten_lo(b_lo, hi, cap);
                    tighten_hi(b_hi, lo, cap);
                } else {
                    b_lo[lo] = 0.0;
                    b_hi[lo] = 0.0;
                    b_lo[hi] = 0.0;
                    b_hi[hi] = 0.0;
                }
            }
            // Enforce monotonicity preservation on consecutive non-reset counter samples.
            for i in 1..n {
                if values[i].is_finite() && values[i - 1].is_finite() && values[i] >= values[i - 1]
                {
                    let half_gap =
                        safe_margin((values[i] - values[i - 1]) * 0.5, values[i].abs().max(1.0));
                    tighten_hi(b_hi, i - 1, half_gap);
                    tighten_lo(b_lo, i, half_gap);
                }
            }
        }
    }
}

fn choose_block_step(b_lo: &[f64], b_hi: &[f64], finite_budgets: &mut Vec<f64>) -> f64 {
    finite_budgets.clear();
    for i in 1..b_lo.len() {
        let lo = b_lo[i];
        let hi = b_hi[i];
        if lo == 0.0 && hi == 0.0 {
            continue;
        }
        let cand = match (lo.is_finite(), hi.is_finite()) {
            (true, true) => lo.min(hi),
            (true, false) => lo,
            (false, true) => hi,
            (false, false) => continue,
        };
        if cand > 0.0 {
            finite_budgets.push(cand);
        }
    }
    if finite_budgets.is_empty() {
        return 0.0;
    }
    // Pick a lower-quartile step so most non-zero deviations stay inside 1..=63 steps.
    let q_idx = finite_budgets.len() / 4;
    let (_, q, _) = finite_budgets.select_nth_unstable_by(q_idx, f64::total_cmp);
    (*q * 0.99).max(f64::MIN_POSITIVE)
}

fn verify_block_rules(
    ts: &[i64],
    raw: &[f64],
    recon: &[f64],
    global_t0: i64,
    blk_offset_in_slice: usize,
    rules: &[AlertRule],
    eval_step_ms: i64,
) -> Option<(usize, usize)> {
    if rules.is_empty() {
        return None;
    }
    let slice_t0 = ts[0];
    for rule in rules {
        for phase_off in [0i64, (eval_step_ms / 2).max(0)] {
            if phase_off >= eval_step_ms {
                continue;
            }
            // Align local evaluation phase with the global `t0 + phase_off` tick grid.
            let target_first = global_t0.saturating_add(phase_off);
            let local_phase = (i128::from(target_first) - i128::from(slice_t0))
                .rem_euclid(i128::from(eval_step_ms)) as i64;

            // Identical activity on the same tick grid implies identical
            // pending/firing state by induction, including resets on empty ticks.
            let mut mismatch = None;
            for_each_window(ts, rule, eval_step_ms, local_phase, |_, window| {
                if let Some((lo, hi)) = window {
                    if mismatch.is_none()
                        && window_active(ts, raw, lo, hi, rule)
                            != window_active(ts, recon, lo, hi, rule)
                    {
                        mismatch = Some((
                            lo.saturating_sub(blk_offset_in_slice),
                            hi.saturating_sub(blk_offset_in_slice),
                        ));
                    }
                }
            });
            if mismatch.is_some() {
                return mismatch;
            }
        }
    }
    None
}

fn encode_dexor_fallback<'a>(
    slice: &[f64],
    bit_scratch: &'a mut VecBitWriter,
    xor_scratch: &'a mut VecBitWriter,
) -> Result<(u8, &'a [u8], u32), SeriesError> {
    bit_scratch.clear();
    let first_bits = slice[0].to_bits();
    let mut chosen_codec = CODEC_DEXOR;
    if slice.len() > 1 {
        let mut state = DeXorValueStateF64::new();
        state.init_first_encoder(first_bits);
        state.encode_block_slice(&slice[1..], bit_scratch)?;
        bit_scratch.flush()?;
        let dexor_bits = bit_scratch.bits_written();
        if dexor_bits > ((slice.len() - 1) as u64).saturating_mul(44) {
            xor_scratch.clear();
            encode_binary_xor_f64_block(first_bits, &slice[1..], xor_scratch)?;
            xor_scratch.flush()?;
            if xor_scratch.bits_written() < dexor_bits {
                chosen_codec = CODEC_BINARY_XOR;
            }
        }
    }
    let active = if chosen_codec == CODEC_BINARY_XOR {
        xor_scratch
    } else {
        bit_scratch
    };
    let bit_len = u32::try_from(active.bits_written()).map_err(|_| SeriesError::Overflow)?;
    Ok((chosen_codec, active.as_bytes(), bit_len))
}

#[inline]
fn compute_minmax_f64(slice: &[f64]) -> (f64, f64) {
    let mut lo = f64::NAN;
    let mut hi = f64::NAN;
    let mut has_valid = false;
    for &v in slice {
        if !v.is_nan() {
            if !has_valid {
                lo = v;
                hi = v;
                has_valid = true;
            } else {
                if v < lo {
                    lo = v;
                }
                if v > hi {
                    hi = v;
                }
            }
        }
    }
    (lo, hi)
}

/// Pack columnar `f64` series into an `SSP1` v1 archive with `FLAG_BOUNDED_ALERT` and a trailing
/// `ALRT` v1 manifest guaranteeing zero false-negative and zero false-positive alert crossings.
pub fn pack_f64_bounded(
    timestamps: &[i64],
    channels: &[&[f64]],
    bounds: &[ChannelBound],
    rules: &[AlertRule],
    eval_step_ms: i64,
    block_samples: u32,
) -> Result<Vec<u8>, SeriesError> {
    let channel_count =
        u32::try_from(channels.len()).map_err(|_| SeriesError::InvalidChannelCount)?;
    if channel_count == 0 || channel_count > MAX_CHANNELS {
        return Err(SeriesError::InvalidChannelCount);
    }
    if bounds.len() != channels.len() {
        return Err(SeriesError::LengthMismatch);
    }
    if !(MIN_BLOCK_SAMPLES..=MAX_BLOCK_SAMPLES).contains(&block_samples) {
        return Err(SeriesError::InvalidBlockSamples);
    }
    if eval_step_ms <= 0 {
        return Err(SeriesError::CorruptedStream("eval_step_ms must be > 0"));
    }
    if rules.len() > MAX_ALERT_RULES {
        return Err(SeriesError::CorruptedStream(
            "rule_count exceeds MAX_ALERT_RULES",
        ));
    }

    let n = timestamps.len();
    if timestamps.windows(2).any(|w| w[1] < w[0]) {
        return Err(SeriesError::CorruptedStream(
            "timestamps must be non-decreasing for bounded packing",
        ));
    }
    for ch in channels {
        if ch.len() != n {
            return Err(SeriesError::LengthMismatch);
        }
    }

    let mut channel_specs = Vec::with_capacity(channels.len());
    for b in bounds {
        match *b {
            ChannelBound::Lossless => channel_specs.push(ChannelSpec {
                mode: CHANNEL_MODE_LOSSLESS,
                max_abs_err: 0.0,
            }),
            ChannelBound::AlertPreserving { max_abs_err } => {
                let cap = max_abs_err.unwrap_or(0.0);
                if !cap.is_finite() || cap < 0.0 {
                    return Err(SeriesError::CorruptedStream("invalid max_abs_err"));
                }
                channel_specs.push(ChannelSpec {
                    mode: CHANNEL_MODE_ALERT,
                    max_abs_err: cap,
                });
            }
            ChannelBound::UniformAbs { max_abs_err } => {
                if !max_abs_err.is_finite() || max_abs_err < 0.0 {
                    return Err(SeriesError::CorruptedStream("invalid uniform max_abs_err"));
                }
                channel_specs.push(ChannelSpec {
                    mode: CHANNEL_MODE_UNIFORM,
                    max_abs_err,
                });
            }
        }
    }

    let mut per_ch_rules: Vec<Vec<AlertRule>> = vec![Vec::new(); channels.len()];
    for r in rules {
        r.validate(channel_count)?;
        per_ch_rules[r.channel_idx as usize].push(*r);
    }

    // Precompute per-channel asymmetric error budgets across the entire channel once in O(N).
    let mut ch_b_lo: Vec<Vec<f64>> = Vec::with_capacity(channels.len());
    let mut ch_b_hi: Vec<Vec<f64>> = Vec::with_capacity(channels.len());
    let mut max_win_ms = 0i64;
    for r in rules {
        if r.window_ms > max_win_ms {
            max_win_ms = r.window_ms;
        }
    }

    for (c, &bound) in bounds.iter().enumerate() {
        match bound {
            ChannelBound::Lossless => {
                ch_b_lo.push(Vec::new());
                ch_b_hi.push(Vec::new());
            }
            ChannelBound::UniformAbs { max_abs_err } => {
                let mut lo = vec![max_abs_err; n];
                let mut hi = vec![max_abs_err; n];
                for r in &per_ch_rules[c] {
                    apply_rule_budget(timestamps, channels[c], r, eval_step_ms, &mut lo, &mut hi);
                }
                ch_b_lo.push(lo);
                ch_b_hi.push(hi);
            }
            ChannelBound::AlertPreserving { max_abs_err } => {
                let init = max_abs_err.unwrap_or(f64::INFINITY);
                let mut lo = vec![init; n];
                let mut hi = vec![init; n];
                for r in &per_ch_rules[c] {
                    apply_rule_budget(timestamps, channels[c], r, eval_step_ms, &mut lo, &mut hi);
                }
                ch_b_lo.push(lo);
                ch_b_hi.push(hi);
            }
        }
    }

    let mut payload = Vec::with_capacity(SSP1_HEADER_LEN + n * channels.len());
    payload.resize(SSP1_HEADER_LEN, 0);
    let mut blocks = Vec::new();
    let mut bit_scratch = VecBitWriter::with_capacity(block_samples as usize * 4);
    let mut xor_scratch = VecBitWriter::new();
    let mut lower_budget = Vec::with_capacity(block_samples as usize);
    let mut quartile = Vec::with_capacity(block_samples as usize);

    let bs = block_samples as usize;
    let global_t0 = timestamps.first().copied().unwrap_or(0);
    let mut start = 0usize;

    while start < n {
        let end = (start + bs).min(n);
        let ts_blk = &timestamps[start..end];
        let block_offset = u64::try_from(payload.len()).map_err(|_| SeriesError::Overflow)?;
        let (t_first_ms, t_last_ms) =
            encode_timestamps_into(ts_blk, &mut payload, &mut bit_scratch)?;

        let mut channel_minmax = Vec::with_capacity(channels.len());
        let halo_start = if max_win_ms > 0 && start > 0 {
            let cut_ts = timestamps[start].saturating_sub(max_win_ms);
            timestamps[..start].partition_point(|&t| t < cut_ts)
        } else {
            start
        };

        for c in 0..channels.len() {
            let raw_blk = &channels[c][start..end];
            let first_bits = raw_blk[0].to_bits();

            match bounds[c] {
                ChannelBound::Lossless => {
                    let (codec_id, bytes, bit_len) =
                        encode_dexor_fallback(raw_blk, &mut bit_scratch, &mut xor_scratch)?;
                    payload.push(codec_id);
                    payload.extend_from_slice(&first_bits.to_le_bytes());
                    payload.extend_from_slice(&bit_len.to_le_bytes());
                    payload.extend_from_slice(bytes);
                    channel_minmax.push(compute_minmax_f64(raw_blk));
                }
                ChannelBound::AlertPreserving { .. } | ChannelBound::UniformAbs { .. } => {
                    let target_codec = match bounds[c] {
                        ChannelBound::UniformAbs { .. } => CODEC_UNIFORM_BOUNDED,
                        _ => CODEC_ALERT_BOUNDED,
                    };
                    // Reuse consumed lower budgets for reconstructed history.
                    // Copy just this block's budget so repair can retry in place.
                    let history = &mut ch_b_lo[c];
                    lower_budget.clear();
                    lower_budget.extend_from_slice(&history[start..end]);
                    let b_lo = lower_budget.as_mut_slice();
                    let b_hi = &mut ch_b_hi[c][start..end];
                    let mut chosen = None;

                    for _pass in 0..MAX_REPAIR_PASSES {
                        let step = choose_block_step(b_lo, b_hi, &mut quartile);
                        let p0 = encode_bounded_payload(
                            raw_blk,
                            b_lo,
                            b_hi,
                            ENCODER_MODE_LAZY_DELTA,
                            step,
                        );
                        let p1 = encode_bounded_payload(
                            raw_blk,
                            b_lo,
                            b_hi,
                            ENCODER_MODE_LAZY_LINEAR,
                            step,
                        );
                        let best_payload = if p1.len() < p0.len() { p1 } else { p0 };

                        // Mandatory decode-verify-repair pass on decoded values + finalized halo.
                        decode_bounded_f64_into_slice(
                            first_bits,
                            &best_payload,
                            &mut history[start..end],
                        )?;
                        let mismatch = verify_block_rules(
                            &timestamps[halo_start..end],
                            &channels[c][halo_start..end],
                            &history[halo_start..end],
                            global_t0,
                            start - halo_start,
                            &per_ch_rules[c],
                            eval_step_ms,
                        );
                        if let Some((bad_lo, bad_hi)) = mismatch {
                            let mut tightened = false;
                            for k in bad_lo..=bad_hi {
                                if b_lo[k] != 0.0 || b_hi[k] != 0.0 {
                                    b_lo[k] = 0.0;
                                    b_hi[k] = 0.0;
                                    tightened = true;
                                }
                            }
                            if !tightened {
                                break;
                            }
                            continue;
                        }

                        let bit_len = u32::try_from(best_payload.len())
                            .ok()
                            .and_then(|l| l.checked_mul(8))
                            .ok_or(SeriesError::Overflow)?;
                        chosen = Some((best_payload, bit_len));
                        break;
                    }

                    // Both lossless codecs require at least one bit after the
                    // first sample for every value, including exact repeats.
                    // On ties we still run the trial and prefer lossless.
                    let min_bytes = (raw_blk.len() - 1).div_ceil(8);
                    let lossless = if chosen
                        .as_ref()
                        .is_some_and(|(bytes, _)| bytes.len() < min_bytes)
                    {
                        None
                    } else {
                        Some(encode_dexor_fallback(
                            raw_blk,
                            &mut bit_scratch,
                            &mut xor_scratch,
                        )?)
                    };
                    let (final_codec, final_bytes, final_bits) = match lossless {
                        Some((codec, bytes, bits))
                            if chosen
                                .as_ref()
                                .is_none_or(|(bounded, _)| bytes.len() <= bounded.len()) =>
                        {
                            history[start..end].copy_from_slice(raw_blk);
                            (codec, bytes, bits)
                        }
                        _ => {
                            let (bytes, bits) =
                                chosen.as_ref().expect("verified bounded candidate");
                            (target_codec, bytes.as_slice(), *bits)
                        }
                    };

                    payload.push(final_codec);
                    payload.extend_from_slice(&first_bits.to_le_bytes());
                    payload.extend_from_slice(&final_bits.to_le_bytes());
                    payload.extend_from_slice(final_bytes);
                    channel_minmax.push(compute_minmax_f64(&history[start..end]));
                }
            }
        }

        let block_bytes = &payload[(block_offset as usize)..];
        let byte_len = u32::try_from(block_bytes.len()).map_err(|_| SeriesError::Overflow)?;
        let block_crc32 = crc32c(block_bytes);
        blocks.push(BlockIndexEntry {
            t_first_ms,
            t_last_ms,
            byte_offset: block_offset,
            byte_len,
            sample_count: ts_blk.len() as u32,
            channel_minmax,
            block_crc32,
        });
        start = end;
    }

    let index_offset = u64::try_from(payload.len()).map_err(|_| SeriesError::Overflow)?;
    for entry in &blocks {
        entry.encode_into(&mut payload);
    }
    let index_byte_len = u32::try_from(payload.len() - (index_offset as usize))
        .map_err(|_| SeriesError::Overflow)?;

    let manifest = AlertManifest {
        channel_specs,
        rules: rules.to_vec(),
    };
    manifest.encode_into(&mut payload)?;

    let mut flags = FLAG_HAS_FOOTER_INDEX | FLAG_ADAPTIVE_XOR | FLAG_BOUNDED_ALERT;
    if channel_count > 1 {
        flags |= FLAG_MULTI_CHANNEL;
    }
    let header = SspHeader {
        version: SSP1_VERSION,
        value_type: ValueType::F64,
        flags,
        channel_count,
        block_count: blocks.len() as u32,
        total_samples: n as u64,
        index_offset,
        index_byte_len,
        header_crc32: 0,
    };
    payload[0..SSP1_HEADER_LEN].copy_from_slice(&header.encode());
    Ok(payload)
}

/// Verify that every rule in the archive's `ALRT` v1 manifest produces identical alert states
/// (`Inactive`, `Pending`, `Firing`) on the raw input and reconstructed archive at both
/// `phase = 0` and `phase = eval_step_ms / 2`.
pub fn verify_archive_alerts(
    raw_timestamps: &[i64],
    raw_channels: &[&[f64]],
    ssp_bytes: &[u8],
    eval_step_ms: i64,
) -> Result<(), SeriesError> {
    if eval_step_ms <= 0 {
        return Err(SeriesError::CorruptedStream("eval_step_ms must be > 0"));
    }
    if raw_timestamps.windows(2).any(|w| w[1] < w[0]) {
        return Err(SeriesError::CorruptedStream(
            "raw timestamps must be non-decreasing for alert verification",
        ));
    }
    let archive = SspArchive::open(ssp_bytes)?;
    let manifest = archive
        .alert_manifest()
        .ok_or(SeriesError::CorruptedStream(
            "archive missing ALRT manifest",
        ))?;
    if raw_channels.len() != archive.header().channel_count as usize {
        return Err(SeriesError::InvalidChannelCount);
    }
    for ch in raw_channels {
        if ch.len() != raw_timestamps.len() {
            return Err(SeriesError::LengthMismatch);
        }
    }

    let decoded = archive.decode_all_f64()?;
    if decoded.timestamps != raw_timestamps {
        return Err(SeriesError::CorruptedStream(
            "decoded timestamps differ from raw timestamps",
        ));
    }
    for (c, spec) in manifest.channel_specs.iter().enumerate() {
        if spec.mode == CHANNEL_MODE_LOSSLESS {
            for (a, b) in raw_channels[c].iter().zip(decoded.channels[c].iter()) {
                if a.to_bits() != b.to_bits() {
                    return Err(SeriesError::CorruptedStream(
                        "lossless channel mismatch in bounded archive",
                    ));
                }
            }
        } else if spec.mode == CHANNEL_MODE_UNIFORM || spec.max_abs_err > 0.0 {
            let eb = spec.max_abs_err;
            for (a, b) in raw_channels[c].iter().zip(decoded.channels[c].iter()) {
                if !a.is_finite() {
                    if a.to_bits() != b.to_bits() {
                        return Err(SeriesError::CorruptedStream(
                            "non-finite sample not preserved verbatim",
                        ));
                    }
                } else if !b.is_finite()
                    || (a - b).abs() > eb + 8.0 * f64::EPSILON * a.abs().max(1.0)
                {
                    return Err(SeriesError::CorruptedStream(
                        "reconstructed sample exceeds max_abs_err bound",
                    ));
                }
            }
        }
    }

    for rule in &manifest.rules {
        let ch_idx = rule.channel_idx as usize;
        for phase in [0i64, (eval_step_ms / 2).max(0)] {
            if phase >= eval_step_ms {
                continue;
            }
            let mut orig_states = Vec::new();
            eval_ticks_with_phase(
                raw_timestamps,
                raw_channels[ch_idx],
                rule,
                eval_step_ms,
                phase,
                |st| orig_states.push(st),
            )?;
            let mut rec_states = Vec::new();
            eval_ticks_with_phase(
                &decoded.timestamps,
                &decoded.channels[ch_idx],
                rule,
                eval_step_ms,
                phase,
                |st| rec_states.push(st),
            )?;
            if orig_states != rec_states {
                return Err(SeriesError::CorruptedStream(
                    "alert state mismatch between raw and reconstructed archive",
                ));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn four_holds_match_scalar_at_range_and_code_boundaries() {
        for low in [0u32, 0x12ff_ffff, 0xffff_fffe] {
            for range in [RC_TOP, 2 * RC_TOP, u32::MAX] {
                for distance in [0, range / 2, range - 1] {
                    let make = || RangeDecoder {
                        low,
                        range,
                        code: low.wrapping_add(distance),
                        data: &[],
                        pos: 0,
                        zero_pad_reads: 0,
                    };
                    let mut fast = make();
                    if fast.try_four_holds() {
                        let mut scalar = make();
                        let mut p = 4080;
                        for _ in 0..4 {
                            assert_eq!(scalar.decode_bit(&mut p).unwrap(), 0);
                        }
                        assert_eq!(
                            (fast.low, fast.range, fast.code),
                            (scalar.low, scalar.range, scalar.code)
                        );
                        assert_eq!(scalar.zero_pad_reads, 0);
                        assert_eq!(p, 4080);
                    } else {
                        assert_eq!((fast.low, fast.range), (low, range));
                    }
                }
            }
        }
    }

    fn make_step_trace(n: usize, step_ms: i64) -> (Vec<i64>, Vec<f64>) {
        let mut ts = Vec::with_capacity(n);
        let mut vals = Vec::with_capacity(n);
        let t0 = 1_735_689_600_000i64;
        for i in 0..n {
            ts.push(t0 + (i as i64) * step_ms);
            // Flat baseline well below threshold + two excursions crossing 80.0 + grazing ripples.
            let v = if (200..260).contains(&i) {
                85.0 + ((i % 7) as f64) * 0.2
            } else if (600..650).contains(&i) {
                79.999999 + ((i % 2) as f64) * 0.000002 // grazes threshold 80.0!
            } else if (900..940).contains(&i) {
                91.0 - ((i - 900) as f64) * 0.05
            } else {
                25.0 + ((i as f64) * 0.02).sin() * 4.0
            };
            vals.push(v);
        }
        (ts, vals)
    }

    #[test]
    fn bounded_zero_alert_errors_all_aggregates_and_ops() {
        let n = 1024usize;
        let step_ms = 15_000i64;
        let (ts, mut vals) = make_step_trace(n, step_ms);
        vals[400] = f64::NAN;
        vals[401] = f64::INFINITY;
        vals[402] = f64::NEG_INFINITY;

        // Monotonic counter channel with resets for Rate test.
        let mut counter = Vec::with_capacity(n);
        let mut acc = 100.0;
        for i in 0..n {
            if i == 300 || i == 700 {
                acc = 5.0; // reset
            } else if (150..210).contains(&i) || (800..850).contains(&i) {
                acc += 12.0; // high rate spike
            } else {
                acc += 0.5;
            }
            counter.push(acc);
        }

        let rules = [
            AlertRule {
                channel_idx: 0,
                agg: AggKind::Last,
                op: CmpOp::Gt,
                window_ms: 0,
                hold_ms: 0,
                threshold: 80.0,
            },
            AlertRule {
                channel_idx: 0,
                agg: AggKind::Last,
                op: CmpOp::Gte,
                window_ms: 0,
                hold_ms: 60_000,
                threshold: 80.0,
            },
            AlertRule {
                channel_idx: 0,
                agg: AggKind::AvgOverTime,
                op: CmpOp::Gt,
                window_ms: 60_000,
                hold_ms: 30_000,
                threshold: 70.0,
            },
            AlertRule {
                channel_idx: 0,
                agg: AggKind::SumOverTime,
                op: CmpOp::Gte,
                window_ms: 60_000,
                hold_ms: 0,
                threshold: 300.0,
            },
            AlertRule {
                channel_idx: 0,
                agg: AggKind::MinOverTime,
                op: CmpOp::Lt,
                window_ms: 60_000,
                hold_ms: 300_000,
                threshold: 23.0,
            },
            AlertRule {
                channel_idx: 0,
                agg: AggKind::MaxOverTime,
                op: CmpOp::Lte,
                window_ms: 90_000,
                hold_ms: 60_000,
                threshold: 82.0,
            },
            AlertRule {
                channel_idx: 1,
                agg: AggKind::Rate,
                op: CmpOp::Gt,
                window_ms: 60_000,
                hold_ms: 30_000,
                threshold: 0.4,
            },
        ];
        let bounds = [
            ChannelBound::AlertPreserving { max_abs_err: None },
            ChannelBound::AlertPreserving { max_abs_err: None },
            ChannelBound::Lossless,
        ];
        let exact_ch: Vec<f64> = (0..n).map(|i| 1.25 + (i % 9) as f64 * 0.1).collect();
        let ssp = pack_f64_bounded(
            &ts,
            &[&vals, &counter, &exact_ch],
            &bounds,
            &rules,
            step_ms,
            256,
        )
        .unwrap();

        verify_archive_alerts(&ts, &[&vals, &counter, &exact_ch], &ssp, step_ms).unwrap();

        // Check Block Directory minmax matches reconstructed decoded values.
        let arch = SspArchive::open(&ssp).unwrap();
        let dec = arch.decode_all_f64().unwrap();
        let bins = arch.decode_minmax_bins(ts[0], ts[n - 1], 0, 16).unwrap();
        assert!(!bins.is_empty());
        for (b_idx, meta) in arch.block_metas().iter().enumerate() {
            let s = b_idx * 256;
            let e = (s + 256).min(n);
            assert_eq!(meta.sample_count as usize, e - s);
            let (exp_min, exp_max) = compute_minmax_f64(&dec.channels[0][s..e]);
            let (got_min, got_max) = arch.block_channel_minmax(b_idx, 0).unwrap();
            assert_eq!(got_min.to_bits(), exp_min.to_bits());
            assert_eq!(got_max.to_bits(), exp_max.to_bits());
        }
        // Check non-finite preservation verbatim.
        assert!(dec.channels[0][400].is_nan());
        assert_eq!(dec.channels[0][401], f64::INFINITY);
        assert_eq!(dec.channels[0][402], f64::NEG_INFINITY);
    }

    #[test]
    fn uniform_bounded_error_and_compression() {
        let n = 1024usize;
        let ts: Vec<i64> = (0..n)
            .map(|i| 1_735_689_600_000 + (i as i64) * 15_000)
            .collect();
        let mut vals: Vec<f64> = (0..n)
            .map(|i| 20.0 + 0.05 * ((i as f64) * 0.03).sin())
            .collect();
        vals[10] = f64::NAN;
        vals[20] = f64::NEG_INFINITY;
        let eb = 0.02;
        let ssp = pack_f64_bounded(
            &ts,
            &[&vals],
            &[ChannelBound::UniformAbs { max_abs_err: eb }],
            &[],
            15_000,
            256,
        )
        .unwrap();
        let arch = SspArchive::open(&ssp).unwrap();
        let dec = arch.decode_all_f64().unwrap();
        for (&a, &b) in vals.iter().zip(dec.channels[0].iter()) {
            if !a.is_finite() {
                assert_eq!(a.to_bits(), b.to_bits());
            } else {
                assert!((a - b).abs() <= eb + 1e-12, "err {} > {eb}", (a - b).abs());
            }
        }
    }

    #[test]
    fn adversarial_alrt_manifests_and_payloads_rejected() {
        let n = 128usize;
        let ts: Vec<i64> = (0..n)
            .map(|i| 1_735_689_600_000 + (i as i64) * 15_000)
            .collect();
        let vals = vec![10.0f64; n];
        let rule = AlertRule {
            channel_idx: 0,
            agg: AggKind::Last,
            op: CmpOp::Gt,
            window_ms: 0,
            hold_ms: 0,
            threshold: 50.0,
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
        let hdr = SspHeader::decode(&ssp).unwrap();
        let m_start = (hdr.index_offset + hdr.index_byte_len as u64) as usize;

        // Missing ALRT trailer
        assert!(SspArchive::open(&ssp[..m_start]).is_err());
        // Trailing garbage
        let mut extra = ssp.clone();
        extra.push(0);
        assert!(SspArchive::open(&extra).is_err());
        // Bad ALRT magic
        let mut bad_magic = ssp.clone();
        bad_magic[m_start] = b'X';
        assert!(SspArchive::open(&bad_magic).is_err());
        // Bad ALRT CRC
        let mut bad_crc = ssp.clone();
        let last = bad_crc.len() - 1;
        bad_crc[last] ^= 0xFF;
        assert!(SspArchive::open(&bad_crc).is_err());
        // rule_count > MAX_ALERT_RULES
        let mut bad_rules = ssp.clone();
        bad_rules[m_start + 12..m_start + 16]
            .copy_from_slice(&((MAX_ALERT_RULES + 1) as u32).to_le_bytes());
        let end = bad_rules.len() - 4;
        let crc = crc32c(&bad_rules[m_start..end]);
        bad_rules[end..].copy_from_slice(&crc.to_le_bytes());
        assert!(SspArchive::open(&bad_rules).is_err());
        // Negative window/hold & non-finite threshold rejected by encoder
        let mut bad_r = rule;
        bad_r.window_ms = -1;
        assert!(pack_f64_bounded(
            &ts,
            &[&vals],
            &[ChannelBound::Lossless],
            &[bad_r],
            15_000,
            64
        )
        .is_err());
        bad_r.window_ms = 0;
        bad_r.hold_ms = -1;
        assert!(pack_f64_bounded(
            &ts,
            &[&vals],
            &[ChannelBound::Lossless],
            &[bad_r],
            15_000,
            64
        )
        .is_err());
        bad_r.hold_ms = 0;
        bad_r.threshold = f64::NAN;
        assert!(pack_f64_bounded(
            &ts,
            &[&vals],
            &[ChannelBound::Lossless],
            &[bad_r],
            15_000,
            64
        )
        .is_err());
        // Direct bounded decoder rejects escape_count >= block_samples and truncation
        assert!(decode_bounded_f64_into_slice(0, &[0u8; 4], &mut [0.0; 8]).is_err());
        let mut bad_esc = vec![0u8; BOUNDED_PAYLOAD_HDR_LEN];
        bad_esc[9..13].copy_from_slice(&8u32.to_le_bytes());
        assert!(decode_bounded_f64_into_slice(0, &bad_esc, &mut [0.0; 8]).is_err());
    }
}
