//! Panic-safe C99 ABI for SubSeriesPack:
//! 1. Heap-free fixed-buffer streaming DeXOR + DoD f64 encoder/decoder.
//! 2. Seekable `SSP1` archive pack, verify, info, time-range decode, and min/max bin rollup.

use std::cell::RefCell;
use std::ffi::{c_char, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::slice;

use sub_seriespack_core::{
    pack_f64, pack_f64_bounded, read_alert_manifest, verify_archive_alerts, AggKind, AlertRule,
    ChannelBound, CmpOp, FixedBufDecodeStateF64, FixedBufStreamStateF64, SeriesError, SspArchive,
    CHANNEL_MODE_ALERT, CHANNEL_MODE_LOSSLESS, CHANNEL_MODE_UNIFORM, DEFAULT_BLOCK_SAMPLES,
    MAX_ALERT_RULES, MAX_CHANNELS,
};

pub const SUB_SERIESPACK_OK: i32 = 0;
pub const SUB_SERIESPACK_EOF: i32 = 1;
pub const SUB_SERIESPACK_ERR_NULL: i32 = -1;
pub const SUB_SERIESPACK_ERR_ARG: i32 = -2;
pub const SUB_SERIESPACK_ERR_CODEC: i32 = -3;
pub const SUB_SERIESPACK_ERR_BUFFER: i32 = -4;
pub const SUB_SERIESPACK_ERR_PANIC: i32 = -5;

const VERSION_CSTR: &[u8] = concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes();
const EMPTY_CSTR: &[u8] = b"\0";
const PANIC_CSTR: &[u8] = b"internal panic\0";

const STREAM_ENC_MAGIC: u32 = 0x5350_454E; // "SPEN"
const STREAM_DEC_MAGIC: u32 = 0x5350_4445; // "SPDE"

/// Opaque 128-byte, 8-byte-aligned C storage for a heap-free streaming encoder.
#[repr(C)]
pub struct SubSeriesPackStreamEncoder {
    _opaque: [u64; 16],
}

/// Opaque 128-byte, 8-byte-aligned C storage for a heap-free streaming decoder.
#[repr(C)]
pub struct SubSeriesPackStreamDecoder {
    _opaque: [u64; 16],
}

#[repr(C)]
struct StreamEncInner {
    magic: u32,
    out_buf: *mut u8,
    out_cap: usize,
    state: FixedBufStreamStateF64,
}

#[repr(C)]
struct StreamDecInner {
    magic: u32,
    in_buf: *const u8,
    in_len: usize,
    state: FixedBufDecodeStateF64,
}

const _: () = assert!(
    core::mem::size_of::<StreamEncInner>() <= core::mem::size_of::<SubSeriesPackStreamEncoder>()
);
const _: () = assert!(
    core::mem::align_of::<StreamEncInner>() <= core::mem::align_of::<SubSeriesPackStreamEncoder>()
);
const _: () = assert!(
    core::mem::size_of::<StreamDecInner>() <= core::mem::size_of::<SubSeriesPackStreamDecoder>()
);
const _: () = assert!(
    core::mem::align_of::<StreamDecInner>() <= core::mem::align_of::<SubSeriesPackStreamDecoder>()
);

/// C99 min/max envelope bin returned by `sub_seriespack_decode_minmax_bins`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SubSeriesPackMinMaxBin {
    pub t_start_ms: i64,
    pub t_end_ms: i64,
    pub v_min: f64,
    pub v_max: f64,
    pub sample_count: u64,
}

/// C99 container-level header summary returned by `sub_seriespack_info`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SubSeriesPackArchiveInfo {
    pub version: u8,
    pub value_type: u8,
    pub flags: u8,
    pub _reserved: u8,
    pub channel_count: u32,
    pub block_count: u32,
    pub total_samples: u64,
    pub index_offset: u64,
    pub index_byte_len: u32,
    pub header_crc32: u32,
}

enum Slot {
    Empty,
    Static(&'static [u8]),
    Owned(CString),
}

thread_local! {
    static LAST_ERROR: RefCell<Slot> = const { RefCell::new(Slot::Empty) };
    static LAST_CODE: RefCell<i32> = const { RefCell::new(0) };
}

fn clear_error() {
    let _ = LAST_ERROR.try_with(|slot| {
        if let Ok(mut g) = slot.try_borrow_mut() {
            *g = Slot::Empty;
        }
    });
    set_code(SUB_SERIESPACK_OK);
}

fn set_code(code: i32) {
    let _ = LAST_CODE.try_with(|slot| {
        if let Ok(mut g) = slot.try_borrow_mut() {
            *g = code;
        }
    });
}

fn set_static_error(code: i32, msg: &'static [u8]) -> i32 {
    set_code(code);
    let _ = LAST_ERROR.try_with(|slot| {
        if let Ok(mut g) = slot.try_borrow_mut() {
            *g = Slot::Static(msg);
        }
    });
    code
}

fn set_error(code: i32, msg: impl Into<String>) -> i32 {
    set_code(code);
    let mut text = msg.into();
    if text.as_bytes().contains(&0) {
        text = text.replace('\0', " ");
    }
    let slot = match CString::new(text) {
        Ok(c) => Slot::Owned(c),
        Err(_) => Slot::Static(b"codec error\0"),
    };
    let _ = LAST_ERROR.try_with(|cell| {
        if let Ok(mut g) = cell.try_borrow_mut() {
            *g = slot;
        }
    });
    code
}

fn record_panic(payload: Box<dyn std::any::Any + Send>) {
    set_static_error(SUB_SERIESPACK_ERR_PANIC, PANIC_CSTR);
    let _ = catch_unwind(AssertUnwindSafe(move || {
        let msg = if let Some(s) = payload.downcast_ref::<&str>() {
            format!("internal panic: {s}")
        } else if let Some(s) = payload.downcast_ref::<String>() {
            format!("internal panic: {s}")
        } else {
            "internal panic".to_string()
        };
        let _ = set_error(SUB_SERIESPACK_ERR_PANIC, msg);
        drop(payload);
    }));
}

fn series_err_code(err: &SeriesError) -> i32 {
    match err {
        SeriesError::BufferTooSmall => SUB_SERIESPACK_ERR_BUFFER,
        SeriesError::InvalidChannelCount
        | SeriesError::InvalidBlockSamples
        | SeriesError::LengthMismatch => SUB_SERIESPACK_ERR_ARG,
        _ => SUB_SERIESPACK_ERR_CODEC,
    }
}

fn series_err_static_msg(err: &SeriesError) -> &'static [u8] {
    match err {
        SeriesError::BufferTooSmall => b"output buffer too small\0",
        SeriesError::UnexpectedEof => b"unexpected end of stream\0",
        SeriesError::AlreadyFinished => b"stream already finished\0",
        SeriesError::Overflow => b"integer overflow\0",
        SeriesError::CorruptedStream(_) => b"corrupted stream\0",
        _ => b"codec error\0",
    }
}

fn guard_ffi<F: FnOnce() -> i32>(f: F) -> i32 {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(code) => code,
        Err(payload) => {
            record_panic(payload);
            SUB_SERIESPACK_ERR_PANIC
        }
    }
}

fn leak_vec<T>(v: Vec<T>) -> (*mut T, usize) {
    if v.is_empty() {
        return (ptr::null_mut(), 0);
    }
    let mut boxed = v.into_boxed_slice();
    let len = boxed.len();
    let ptr = boxed.as_mut_ptr();
    core::mem::forget(boxed);
    (ptr, len)
}

unsafe fn slice_from_raw_checked<'a, T>(
    ptr: *const T,
    len: usize,
    allow_empty_null: bool,
) -> Result<&'a [T], (i32, &'static [u8])> {
    if len == 0 {
        if ptr.is_null() && !allow_empty_null {
            return Err((SUB_SERIESPACK_ERR_NULL, b"null input pointer\0"));
        }
        return Ok(&[]);
    }
    if ptr.is_null() {
        return Err((SUB_SERIESPACK_ERR_NULL, b"null input pointer\0"));
    }
    let byte_len = len.checked_mul(core::mem::size_of::<T>()).ok_or((
        SUB_SERIESPACK_ERR_ARG,
        b"input length overflow\0".as_slice(),
    ))?;
    if byte_len > isize::MAX as usize {
        return Err((SUB_SERIESPACK_ERR_ARG, b"input length too large\0"));
    }
    Ok(unsafe { slice::from_raw_parts(ptr, len) })
}

#[no_mangle]
pub extern "C" fn sub_seriespack_version() -> *const c_char {
    VERSION_CSTR.as_ptr().cast::<c_char>()
}

#[no_mangle]
pub extern "C" fn sub_seriespack_error() -> *const c_char {
    let res = catch_unwind(|| {
        LAST_ERROR
            .try_with(|slot| match slot.try_borrow() {
                Ok(g) => match &*g {
                    Slot::Empty => EMPTY_CSTR.as_ptr().cast::<c_char>(),
                    Slot::Static(b) => b.as_ptr().cast::<c_char>(),
                    Slot::Owned(c) => c.as_ptr(),
                },
                Err(_) => EMPTY_CSTR.as_ptr().cast::<c_char>(),
            })
            .unwrap_or_else(|_| EMPTY_CSTR.as_ptr().cast::<c_char>())
    });
    match res {
        Ok(p) => p,
        Err(payload) => {
            record_panic(payload);
            PANIC_CSTR.as_ptr().cast::<c_char>()
        }
    }
}

#[no_mangle]
pub extern "C" fn sub_seriespack_error_code() -> i32 {
    LAST_CODE
        .try_with(|slot| {
            slot.try_borrow()
                .map(|g| *g)
                .unwrap_or(SUB_SERIESPACK_ERR_PANIC)
        })
        .unwrap_or(SUB_SERIESPACK_ERR_PANIC)
}

/* ============================================================================
 * 1. Heap-free fixed-buffer streaming API
 * ============================================================================
 */

/// # Safety
/// `enc` must point to writable storage for `SubSeriesPackStreamEncoder`.
/// `out_buf` must be writable for `out_cap` bytes and remain valid until
/// `sub_seriespack_stream_finish` returns.
#[no_mangle]
pub unsafe extern "C" fn sub_seriespack_stream_init(
    enc: *mut SubSeriesPackStreamEncoder,
    out_buf: *mut u8,
    out_cap: usize,
) -> i32 {
    guard_ffi(|| {
        clear_error();
        if enc.is_null() || out_buf.is_null() {
            return set_static_error(SUB_SERIESPACK_ERR_NULL, b"null pointer argument\0");
        }
        if out_cap == 0 || out_cap > isize::MAX as usize {
            return set_static_error(SUB_SERIESPACK_ERR_ARG, b"invalid output buffer capacity\0");
        }
        let inner = StreamEncInner {
            magic: STREAM_ENC_MAGIC,
            out_buf,
            out_cap,
            state: FixedBufStreamStateF64::new(),
        };
        unsafe {
            ptr::write_bytes(out_buf, 0, out_cap);
            ptr::write(enc.cast::<StreamEncInner>(), inner);
        }
        SUB_SERIESPACK_OK
    })
}

/// # Safety
/// `enc` must have been initialized by `sub_seriespack_stream_init` and its
/// backing output buffer must remain valid and exclusively accessible.
#[no_mangle]
pub unsafe extern "C" fn sub_seriespack_stream_push(
    enc: *mut SubSeriesPackStreamEncoder,
    ts_ms: i64,
    val: f64,
) -> i32 {
    guard_ffi(|| {
        clear_error();
        if enc.is_null() {
            return set_static_error(SUB_SERIESPACK_ERR_NULL, b"null encoder pointer\0");
        }
        let raw = enc.cast::<StreamEncInner>();
        let magic = unsafe { ptr::read_unaligned(ptr::addr_of!((*raw).magic)) };
        if magic != STREAM_ENC_MAGIC {
            return set_static_error(SUB_SERIESPACK_ERR_ARG, b"uninitialized stream encoder\0");
        }
        let inner = unsafe { &mut *raw };
        if inner.out_buf.is_null() {
            return set_static_error(SUB_SERIESPACK_ERR_ARG, b"uninitialized stream encoder\0");
        }
        let out_slice = unsafe { slice::from_raw_parts_mut(inner.out_buf, inner.out_cap) };
        match inner.state.push(ts_ms, val, out_slice) {
            Ok(()) => SUB_SERIESPACK_OK,
            Err(e) => set_static_error(series_err_code(&e), series_err_static_msg(&e)),
        }
    })
}

/// # Safety
/// `enc` must have been initialized by `sub_seriespack_stream_init` and its
/// backing output buffer must remain valid. If `out_bytes_written` is non-NULL,
/// it must be writable.
#[no_mangle]
pub unsafe extern "C" fn sub_seriespack_stream_finish(
    enc: *mut SubSeriesPackStreamEncoder,
    out_bytes_written: *mut usize,
) -> i32 {
    guard_ffi(|| {
        clear_error();
        if enc.is_null() {
            return set_static_error(SUB_SERIESPACK_ERR_NULL, b"null encoder pointer\0");
        }
        let raw = enc.cast::<StreamEncInner>();
        let magic = unsafe { ptr::read_unaligned(ptr::addr_of!((*raw).magic)) };
        if magic != STREAM_ENC_MAGIC {
            return set_static_error(SUB_SERIESPACK_ERR_ARG, b"uninitialized stream encoder\0");
        }
        let inner = unsafe { &mut *raw };
        if inner.out_buf.is_null() {
            return set_static_error(SUB_SERIESPACK_ERR_ARG, b"uninitialized stream encoder\0");
        }
        let out_slice = unsafe { slice::from_raw_parts_mut(inner.out_buf, inner.out_cap) };
        match inner.state.finish(out_slice) {
            Ok(written) => {
                if !out_bytes_written.is_null() {
                    unsafe { out_bytes_written.write(written) };
                }
                SUB_SERIESPACK_OK
            }
            Err(e) => set_static_error(series_err_code(&e), series_err_static_msg(&e)),
        }
    })
}

/// # Safety
/// `enc` must be NULL or point to an initialized `SubSeriesPackStreamEncoder`.
#[no_mangle]
pub unsafe extern "C" fn sub_seriespack_stream_sample_count(
    enc: *const SubSeriesPackStreamEncoder,
) -> u64 {
    if enc.is_null() {
        return 0;
    }
    let raw = enc.cast::<StreamEncInner>();
    let magic = unsafe { ptr::read_unaligned(ptr::addr_of!((*raw).magic)) };
    if magic != STREAM_ENC_MAGIC {
        return 0;
    }
    let inner = unsafe { &*raw };
    inner.state.sample_count()
}

/// # Safety
/// `dec` must point to writable storage for `SubSeriesPackStreamDecoder`.
/// `in_buf` must be readable for `in_len` bytes and remain valid across all
/// subsequent `sub_seriespack_stream_dec_next` calls.
#[no_mangle]
pub unsafe extern "C" fn sub_seriespack_stream_dec_init(
    dec: *mut SubSeriesPackStreamDecoder,
    in_buf: *const u8,
    in_len: usize,
) -> i32 {
    guard_ffi(|| {
        clear_error();
        if dec.is_null() || in_buf.is_null() {
            return set_static_error(SUB_SERIESPACK_ERR_NULL, b"null pointer argument\0");
        }
        if in_len == 0 || in_len > isize::MAX as usize {
            return set_static_error(SUB_SERIESPACK_ERR_ARG, b"invalid input buffer length\0");
        }
        let inner = StreamDecInner {
            magic: STREAM_DEC_MAGIC,
            in_buf,
            in_len,
            state: FixedBufDecodeStateF64::new(),
        };
        unsafe {
            ptr::write(dec.cast::<StreamDecInner>(), inner);
        }
        SUB_SERIESPACK_OK
    })
}

/// # Safety
/// `dec` must have been initialized by `sub_seriespack_stream_dec_init` and its
/// backing input buffer must remain valid. `out_ts_ms` and `out_val` must be writable.
#[no_mangle]
pub unsafe extern "C" fn sub_seriespack_stream_dec_next(
    dec: *mut SubSeriesPackStreamDecoder,
    out_ts_ms: *mut i64,
    out_val: *mut f64,
) -> i32 {
    guard_ffi(|| {
        clear_error();
        if dec.is_null() || out_ts_ms.is_null() || out_val.is_null() {
            return set_static_error(SUB_SERIESPACK_ERR_NULL, b"null pointer argument\0");
        }
        let raw = dec.cast::<StreamDecInner>();
        let magic = unsafe { ptr::read_unaligned(ptr::addr_of!((*raw).magic)) };
        if magic != STREAM_DEC_MAGIC {
            return set_static_error(SUB_SERIESPACK_ERR_ARG, b"uninitialized stream decoder\0");
        }
        let inner = unsafe { &mut *raw };
        if inner.in_buf.is_null() {
            return set_static_error(SUB_SERIESPACK_ERR_ARG, b"uninitialized stream decoder\0");
        }
        let in_slice = unsafe { slice::from_raw_parts(inner.in_buf, inner.in_len) };
        match inner.state.next(in_slice) {
            Ok(Some((ts, v))) => {
                unsafe {
                    out_ts_ms.write(ts);
                    out_val.write(v);
                }
                SUB_SERIESPACK_OK
            }
            Ok(None) => SUB_SERIESPACK_EOF,
            Err(e) => set_static_error(series_err_code(&e), series_err_static_msg(&e)),
        }
    })
}

/* ============================================================================
 * 2. Seekable SSP1 archive API
 * ============================================================================
 */

/// # Safety
/// `timestamps_ms` must be readable for `sample_count` elements and `values`
/// must be readable for `sample_count * channel_count` elements (channel-major).
/// `out` and `out_len` must be writable.
#[no_mangle]
pub unsafe extern "C" fn sub_seriespack_pack_f64(
    timestamps_ms: *const i64,
    values: *const f64,
    sample_count: usize,
    channel_count: u32,
    block_samples: u32,
    out: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    guard_ffi(|| {
        clear_error();
        if out.is_null() || out_len.is_null() {
            return set_static_error(SUB_SERIESPACK_ERR_NULL, b"null output pointer\0");
        }
        unsafe {
            out.write(ptr::null_mut());
            out_len.write(0);
        }
        if channel_count == 0 {
            return set_static_error(SUB_SERIESPACK_ERR_ARG, b"channel_count must be >= 1\0");
        }
        if channel_count > MAX_CHANNELS {
            return set_static_error(
                SUB_SERIESPACK_ERR_ARG,
                b"channel_count exceeds MAX_CHANNELS\0",
            );
        }
        let ch_count = channel_count as usize;
        let total_vals = match sample_count.checked_mul(ch_count) {
            Some(n) => n,
            None => return set_static_error(SUB_SERIESPACK_ERR_ARG, b"sample count overflow\0"),
        };

        let ts_slice = match unsafe { slice_from_raw_checked(timestamps_ms, sample_count, true) } {
            Ok(s) => s,
            Err((code, msg)) => return set_static_error(code, msg),
        };
        let val_slice = match unsafe { slice_from_raw_checked(values, total_vals, true) } {
            Ok(s) => s,
            Err((code, msg)) => return set_static_error(code, msg),
        };

        let mut ch_slices: Vec<&[f64]> = Vec::with_capacity(ch_count);
        for c in 0..ch_count {
            let start = c * sample_count;
            ch_slices.push(&val_slice[start..start + sample_count]);
        }
        let bs = if block_samples == 0 {
            DEFAULT_BLOCK_SAMPLES
        } else {
            block_samples
        };

        match pack_f64(ts_slice, &ch_slices, bs) {
            Ok(bytes) => {
                let (ptr, len) = leak_vec(bytes);
                unsafe {
                    out.write(ptr);
                    out_len.write(len);
                }
                SUB_SERIESPACK_OK
            }
            Err(e) => set_error(series_err_code(&e), e.to_string()),
        }
    })
}

/// # Safety
/// `ssp` must be readable for `ssp_len` bytes. `out_info` must be writable.
#[no_mangle]
pub unsafe extern "C" fn sub_seriespack_info(
    ssp: *const u8,
    ssp_len: usize,
    out_info: *mut SubSeriesPackArchiveInfo,
) -> i32 {
    guard_ffi(|| {
        clear_error();
        if out_info.is_null() {
            return set_static_error(SUB_SERIESPACK_ERR_NULL, b"null output pointer\0");
        }
        let bytes = match unsafe { slice_from_raw_checked(ssp, ssp_len, false) } {
            Ok(s) if !s.is_empty() => s,
            Ok(_) => return set_static_error(SUB_SERIESPACK_ERR_ARG, b"empty input\0"),
            Err((code, msg)) => return set_static_error(code, msg),
        };
        match SspArchive::open(bytes) {
            Ok(archive) => {
                let h = archive.header();
                unsafe {
                    out_info.write(SubSeriesPackArchiveInfo {
                        version: h.version,
                        value_type: h.value_type as u8,
                        flags: h.flags,
                        _reserved: 0,
                        channel_count: h.channel_count,
                        block_count: h.block_count,
                        total_samples: h.total_samples,
                        index_offset: h.index_offset,
                        index_byte_len: h.index_byte_len,
                        header_crc32: h.header_crc32,
                    });
                }
                SUB_SERIESPACK_OK
            }
            Err(e) => set_error(series_err_code(&e), e.to_string()),
        }
    })
}

/// # Safety
/// `ssp` must be readable for `ssp_len` bytes.
#[no_mangle]
pub unsafe extern "C" fn sub_seriespack_verify(ssp: *const u8, ssp_len: usize) -> i32 {
    guard_ffi(|| {
        clear_error();
        let bytes = match unsafe { slice_from_raw_checked(ssp, ssp_len, false) } {
            Ok(s) if !s.is_empty() => s,
            Ok(_) => return set_static_error(SUB_SERIESPACK_ERR_ARG, b"empty input\0"),
            Err((code, msg)) => return set_static_error(code, msg),
        };
        match SspArchive::open(bytes).and_then(|a| a.verify()) {
            Ok(()) => SUB_SERIESPACK_OK,
            Err(e) => set_error(series_err_code(&e), e.to_string()),
        }
    })
}

/// # Safety
/// `ssp` must be readable for `ssp_len` bytes. `out_timestamps_ms`, `out_values`,
/// and `out_count` must be writable.
#[no_mangle]
pub unsafe extern "C" fn sub_seriespack_decode_range_f64(
    ssp: *const u8,
    ssp_len: usize,
    t_start_ms: i64,
    t_end_ms: i64,
    channel_index: u32,
    out_timestamps_ms: *mut *mut i64,
    out_values: *mut *mut f64,
    out_count: *mut usize,
) -> i32 {
    guard_ffi(|| {
        clear_error();
        if out_timestamps_ms.is_null() || out_values.is_null() || out_count.is_null() {
            return set_static_error(SUB_SERIESPACK_ERR_NULL, b"null output pointer\0");
        }
        unsafe {
            out_timestamps_ms.write(ptr::null_mut());
            out_values.write(ptr::null_mut());
            out_count.write(0);
        }
        let bytes = match unsafe { slice_from_raw_checked(ssp, ssp_len, false) } {
            Ok(s) if !s.is_empty() => s,
            Ok(_) => return set_static_error(SUB_SERIESPACK_ERR_ARG, b"empty input\0"),
            Err((code, msg)) => return set_static_error(code, msg),
        };
        let archive = match SspArchive::open(bytes) {
            Ok(a) => a,
            Err(e) => return set_error(series_err_code(&e), e.to_string()),
        };
        if channel_index >= archive.header().channel_count {
            return set_static_error(SUB_SERIESPACK_ERR_ARG, b"channel_index out of range\0");
        }
        match archive.decode_range_channel_f64(t_start_ms, t_end_ms, channel_index as usize) {
            Ok((ts, vals)) => {
                let count = ts.len();
                let (ts_ptr, _) = leak_vec(ts);
                let (val_ptr, _) = leak_vec(vals);
                unsafe {
                    out_timestamps_ms.write(ts_ptr);
                    out_values.write(val_ptr);
                    out_count.write(count);
                }
                SUB_SERIESPACK_OK
            }
            Err(e) => set_error(series_err_code(&e), e.to_string()),
        }
    })
}

/// # Safety
/// `ssp` must be readable for `ssp_len` bytes. `out_bins` and `out_bin_count` must be writable.
#[no_mangle]
pub unsafe extern "C" fn sub_seriespack_decode_minmax_bins(
    ssp: *const u8,
    ssp_len: usize,
    t_start_ms: i64,
    t_end_ms: i64,
    channel_index: u32,
    max_bins: u32,
    out_bins: *mut *mut SubSeriesPackMinMaxBin,
    out_bin_count: *mut usize,
) -> i32 {
    guard_ffi(|| {
        clear_error();
        if out_bins.is_null() || out_bin_count.is_null() {
            return set_static_error(SUB_SERIESPACK_ERR_NULL, b"null output pointer\0");
        }
        unsafe {
            out_bins.write(ptr::null_mut());
            out_bin_count.write(0);
        }
        if max_bins == 0 {
            return set_static_error(SUB_SERIESPACK_ERR_ARG, b"max_bins must be >= 1\0");
        }
        let bytes = match unsafe { slice_from_raw_checked(ssp, ssp_len, false) } {
            Ok(s) if !s.is_empty() => s,
            Ok(_) => return set_static_error(SUB_SERIESPACK_ERR_ARG, b"empty input\0"),
            Err((code, msg)) => return set_static_error(code, msg),
        };
        let archive = match SspArchive::open(bytes) {
            Ok(a) => a,
            Err(e) => return set_error(series_err_code(&e), e.to_string()),
        };
        if channel_index >= archive.header().channel_count {
            return set_static_error(SUB_SERIESPACK_ERR_ARG, b"channel_index out of range\0");
        }
        match archive.decode_minmax_bins(t_start_ms, t_end_ms, channel_index as usize, max_bins) {
            Ok(bins) => {
                let c_bins: Vec<SubSeriesPackMinMaxBin> = bins
                    .into_iter()
                    .map(|b| SubSeriesPackMinMaxBin {
                        t_start_ms: b.t_start_ms,
                        t_end_ms: b.t_end_ms,
                        v_min: b.v_min,
                        v_max: b.v_max,
                        sample_count: b.sample_count,
                    })
                    .collect();
                let (ptr, len) = leak_vec(c_bins);
                unsafe {
                    out_bins.write(ptr);
                    out_bin_count.write(len);
                }
                SUB_SERIESPACK_OK
            }
            Err(e) => set_error(series_err_code(&e), e.to_string()),
        }
    })
}

/// # Safety
/// If `buf` is non-NULL, it must have been returned by `sub_seriespack_pack_f64`
/// with the same `len`, and must not be used after this call.
#[no_mangle]
pub unsafe extern "C" fn sub_seriespack_free(buf: *mut u8, len: usize) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if buf.is_null() || len == 0 {
            return;
        }
        unsafe {
            drop(Box::from_raw(ptr::slice_from_raw_parts_mut(buf, len)));
        }
    }));
}

/// # Safety
/// If `buf` is non-NULL, it must have been returned by `sub_seriespack_decode_range_f64`
/// with the same `len`, and must not be used after this call.
#[no_mangle]
pub unsafe extern "C" fn sub_seriespack_free_i64(buf: *mut i64, len: usize) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if buf.is_null() || len == 0 {
            return;
        }
        unsafe {
            drop(Box::from_raw(ptr::slice_from_raw_parts_mut(buf, len)));
        }
    }));
}

/// # Safety
/// If `buf` is non-NULL, it must have been returned by `sub_seriespack_decode_range_f64`
/// with the same `len`, and must not be used after this call.
#[no_mangle]
pub unsafe extern "C" fn sub_seriespack_free_f64(buf: *mut f64, len: usize) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if buf.is_null() || len == 0 {
            return;
        }
        unsafe {
            drop(Box::from_raw(ptr::slice_from_raw_parts_mut(buf, len)));
        }
    }));
}

/// # Safety
/// If `buf` is non-NULL, it must have been returned by `sub_seriespack_decode_minmax_bins`
/// with the same `len`, and must not be used after this call.
#[no_mangle]
pub unsafe extern "C" fn sub_seriespack_free_bins(buf: *mut SubSeriesPackMinMaxBin, len: usize) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if buf.is_null() || len == 0 {
            return;
        }
        unsafe {
            drop(Box::from_raw(ptr::slice_from_raw_parts_mut(buf, len)));
        }
    }));
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SubSeriesPackChannelBound {
    pub mode: u8,
    pub has_max_err: u8,
    pub reserved: [u8; 6],
    pub max_abs_err: f64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SubSeriesPackAlertRule {
    pub channel_idx: u32,
    pub agg_kind: u8,
    pub cmp_op: u8,
    pub reserved: [u8; 2],
    pub window_ms: i64,
    pub hold_ms: i64,
    pub threshold: f64,
}

/// # Safety
/// - `timestamps_ms` must be readable for `sample_count` elements.
/// - `values` must be readable for `sample_count * channel_count` elements (channel-major).
/// - `bounds` must be readable for `channel_count` elements.
/// - `rules` may be NULL when `rule_count == 0`, otherwise readable for `rule_count` elements.
/// - `out` and `out_len` must be writable and disjoint from inputs.
/// - On `SUB_SERIESPACK_OK`, release `*out` exactly once via `sub_seriespack_free(*out, *out_len)`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn sub_seriespack_pack_f64_bounded(
    timestamps_ms: *const i64,
    values: *const f64,
    sample_count: usize,
    channel_count: u32,
    bounds: *const SubSeriesPackChannelBound,
    rules: *const SubSeriesPackAlertRule,
    rule_count: usize,
    eval_step_ms: i64,
    block_samples: u32,
    out: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    guard_ffi(|| {
        clear_error();
        if out.is_null() || out_len.is_null() {
            return set_static_error(SUB_SERIESPACK_ERR_NULL, b"null output pointer\0");
        }
        unsafe {
            out.write(ptr::null_mut());
            out_len.write(0);
        }
        if channel_count == 0 {
            return set_static_error(SUB_SERIESPACK_ERR_ARG, b"channel_count must be >= 1\0");
        }
        if channel_count > MAX_CHANNELS {
            return set_static_error(
                SUB_SERIESPACK_ERR_ARG,
                b"channel_count exceeds MAX_CHANNELS\0",
            );
        }
        if rule_count > MAX_ALERT_RULES {
            return set_static_error(
                SUB_SERIESPACK_ERR_ARG,
                b"rule_count exceeds MAX_ALERT_RULES\0",
            );
        }
        let ch_count = channel_count as usize;
        let total_vals = match sample_count.checked_mul(ch_count) {
            Some(n) => n,
            None => return set_static_error(SUB_SERIESPACK_ERR_ARG, b"sample count overflow\0"),
        };
        let ts_slice = match unsafe { slice_from_raw_checked(timestamps_ms, sample_count, true) } {
            Ok(s) => s,
            Err((code, msg)) => return set_static_error(code, msg),
        };
        let val_slice = match unsafe { slice_from_raw_checked(values, total_vals, true) } {
            Ok(s) => s,
            Err((code, msg)) => return set_static_error(code, msg),
        };
        let raw_bounds = match unsafe { slice_from_raw_checked(bounds, ch_count, false) } {
            Ok(s) => s,
            Err((code, msg)) => return set_static_error(code, msg),
        };
        let raw_rules = match unsafe { slice_from_raw_checked(rules, rule_count, true) } {
            Ok(s) => s,
            Err((code, msg)) => return set_static_error(code, msg),
        };

        let mut rust_bounds = Vec::with_capacity(ch_count);
        for rb in raw_bounds {
            if rb.reserved != [0u8; 6] {
                return set_static_error(
                    SUB_SERIESPACK_ERR_ARG,
                    b"non-zero reserved bytes in channel bound\0",
                );
            }
            let b = match rb.mode {
                CHANNEL_MODE_LOSSLESS => ChannelBound::Lossless,
                CHANNEL_MODE_ALERT => ChannelBound::AlertPreserving {
                    max_abs_err: if rb.has_max_err != 0 {
                        Some(rb.max_abs_err)
                    } else {
                        None
                    },
                },
                CHANNEL_MODE_UNIFORM => ChannelBound::UniformAbs {
                    max_abs_err: rb.max_abs_err,
                },
                _ => {
                    return set_static_error(
                        SUB_SERIESPACK_ERR_ARG,
                        b"invalid channel bound mode\0",
                    );
                }
            };
            rust_bounds.push(b);
        }

        let mut rust_rules = Vec::with_capacity(rule_count);
        for rr in raw_rules {
            if rr.reserved != [0u8; 2] {
                return set_static_error(
                    SUB_SERIESPACK_ERR_ARG,
                    b"non-zero reserved bytes in alert rule\0",
                );
            }
            let agg = match AggKind::from_u8(rr.agg_kind) {
                Ok(a) => a,
                Err(e) => return set_error(SUB_SERIESPACK_ERR_ARG, e.to_string()),
            };
            let op = match CmpOp::from_u8(rr.cmp_op) {
                Ok(o) => o,
                Err(e) => return set_error(SUB_SERIESPACK_ERR_ARG, e.to_string()),
            };
            rust_rules.push(AlertRule {
                channel_idx: rr.channel_idx,
                agg,
                op,
                window_ms: rr.window_ms,
                hold_ms: rr.hold_ms,
                threshold: rr.threshold,
            });
        }

        let mut ch_slices: Vec<&[f64]> = Vec::with_capacity(ch_count);
        for c in 0..ch_count {
            let s = c * sample_count;
            ch_slices.push(&val_slice[s..s + sample_count]);
        }
        let bs = if block_samples == 0 {
            DEFAULT_BLOCK_SAMPLES
        } else {
            block_samples
        };
        match pack_f64_bounded(
            ts_slice,
            &ch_slices,
            &rust_bounds,
            &rust_rules,
            eval_step_ms,
            bs,
        ) {
            Ok(bytes) => {
                let (ptr, len) = leak_vec(bytes);
                unsafe {
                    out.write(ptr);
                    out_len.write(len);
                }
                SUB_SERIESPACK_OK
            }
            Err(e) => set_error(series_err_code(&e), e.to_string()),
        }
    })
}

/// # Safety
/// - `ssp` must be readable for `ssp_len` bytes.
/// - `out_rules` and `out_rule_count` must be writable.
/// - On `SUB_SERIESPACK_OK`, release `*out_rules` via `sub_seriespack_free_alert_rules`.
#[no_mangle]
pub unsafe extern "C" fn sub_seriespack_read_alert_rules(
    ssp: *const u8,
    ssp_len: usize,
    out_rules: *mut *mut SubSeriesPackAlertRule,
    out_rule_count: *mut usize,
) -> i32 {
    guard_ffi(|| {
        clear_error();
        if out_rules.is_null() || out_rule_count.is_null() {
            return set_static_error(SUB_SERIESPACK_ERR_NULL, b"null output pointer\0");
        }
        unsafe {
            out_rules.write(ptr::null_mut());
            out_rule_count.write(0);
        }
        let bytes = match unsafe { slice_from_raw_checked(ssp, ssp_len, false) } {
            Ok(s) if !s.is_empty() => s,
            Ok(_) => return set_static_error(SUB_SERIESPACK_ERR_ARG, b"empty input\0"),
            Err((code, msg)) => return set_static_error(code, msg),
        };
        match read_alert_manifest(bytes) {
            Ok(manifest) => {
                let c_rules: Vec<SubSeriesPackAlertRule> = manifest
                    .rules
                    .into_iter()
                    .map(|r| SubSeriesPackAlertRule {
                        channel_idx: r.channel_idx,
                        agg_kind: r.agg as u8,
                        cmp_op: r.op as u8,
                        reserved: [0u8; 2],
                        window_ms: r.window_ms,
                        hold_ms: r.hold_ms,
                        threshold: r.threshold,
                    })
                    .collect();
                let (ptr, len) = leak_vec(c_rules);
                unsafe {
                    out_rules.write(ptr);
                    out_rule_count.write(len);
                }
                SUB_SERIESPACK_OK
            }
            Err(e) => set_error(series_err_code(&e), e.to_string()),
        }
    })
}

/// # Safety
/// If `buf` is non-NULL, it must have been returned by `sub_seriespack_read_alert_rules`
/// with the same `len`, and must not be used after this call.
#[no_mangle]
pub unsafe extern "C" fn sub_seriespack_free_alert_rules(
    buf: *mut SubSeriesPackAlertRule,
    len: usize,
) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if buf.is_null() || len == 0 {
            return;
        }
        unsafe {
            drop(Box::from_raw(ptr::slice_from_raw_parts_mut(buf, len)));
        }
    }));
}

/// # Safety
/// - `timestamps_ms` must be readable for `sample_count` elements.
/// - `values` must be readable for `sample_count * channel_count` elements (channel-major).
/// - `ssp` must be readable for `ssp_len` bytes.
#[no_mangle]
pub unsafe extern "C" fn sub_seriespack_verify_alerts(
    timestamps_ms: *const i64,
    values: *const f64,
    sample_count: usize,
    channel_count: u32,
    ssp: *const u8,
    ssp_len: usize,
    eval_step_ms: i64,
) -> i32 {
    guard_ffi(|| {
        clear_error();
        if channel_count == 0 {
            return set_static_error(SUB_SERIESPACK_ERR_ARG, b"channel_count must be >= 1\0");
        }
        if channel_count > MAX_CHANNELS {
            return set_static_error(
                SUB_SERIESPACK_ERR_ARG,
                b"channel_count exceeds MAX_CHANNELS\0",
            );
        }
        let ch_count = channel_count as usize;
        let total_vals = match sample_count.checked_mul(ch_count) {
            Some(n) => n,
            None => return set_static_error(SUB_SERIESPACK_ERR_ARG, b"sample count overflow\0"),
        };
        let ts_slice = match unsafe { slice_from_raw_checked(timestamps_ms, sample_count, true) } {
            Ok(s) => s,
            Err((code, msg)) => return set_static_error(code, msg),
        };
        let val_slice = match unsafe { slice_from_raw_checked(values, total_vals, true) } {
            Ok(s) => s,
            Err((code, msg)) => return set_static_error(code, msg),
        };
        let bytes = match unsafe { slice_from_raw_checked(ssp, ssp_len, false) } {
            Ok(s) if !s.is_empty() => s,
            Ok(_) => return set_static_error(SUB_SERIESPACK_ERR_ARG, b"empty input\0"),
            Err((code, msg)) => return set_static_error(code, msg),
        };
        let mut ch_slices: Vec<&[f64]> = Vec::with_capacity(ch_count);
        for c in 0..ch_count {
            let s = c * sample_count;
            ch_slices.push(&val_slice[s..s + sample_count]);
        }
        match verify_archive_alerts(ts_slice, &ch_slices, bytes, eval_step_ms) {
            Ok(()) => SUB_SERIESPACK_OK,
            Err(e) => set_error(series_err_code(&e), e.to_string()),
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CStr;
    use std::mem::MaybeUninit;

    #[test]
    fn ffi_streaming_roundtrip_and_buffer_errors() {
        let mut buf = [0u8; 4096];
        let mut enc = MaybeUninit::<SubSeriesPackStreamEncoder>::uninit();
        let rc =
            unsafe { sub_seriespack_stream_init(enc.as_mut_ptr(), buf.as_mut_ptr(), buf.len()) };
        assert_eq!(rc, SUB_SERIESPACK_OK);
        let enc = unsafe { enc.assume_init_mut() };

        let samples: &[(i64, f64)] = &[
            (1_700_000_000_000, 21.40),
            (1_700_000_060_000, 21.45),
            (1_700_000_120_000, 21.45),
            (1_700_000_180_000, -0.0),
            (1_700_000_240_000, f64::INFINITY),
            (1_700_000_300_000, f64::from_bits(0x7ff8_0000_0000_1234)),
        ];
        for &(ts, v) in samples {
            assert_eq!(
                unsafe { sub_seriespack_stream_push(enc, ts, v) },
                SUB_SERIESPACK_OK
            );
        }
        assert_eq!(
            unsafe { sub_seriespack_stream_sample_count(enc) },
            samples.len() as u64
        );

        let mut written = 0usize;
        assert_eq!(
            unsafe { sub_seriespack_stream_finish(enc, &mut written) },
            SUB_SERIESPACK_OK
        );
        assert!(written > 0 && written <= buf.len());

        // Second finish fails cleanly.
        assert_eq!(
            unsafe { sub_seriespack_stream_finish(enc, &mut written) },
            SUB_SERIESPACK_ERR_CODEC
        );

        let mut dec = MaybeUninit::<SubSeriesPackStreamDecoder>::uninit();
        assert_eq!(
            unsafe { sub_seriespack_stream_dec_init(dec.as_mut_ptr(), buf.as_ptr(), written) },
            SUB_SERIESPACK_OK
        );
        let dec = unsafe { dec.assume_init_mut() };

        for &(exp_ts, exp_v) in samples {
            let mut ts = 0i64;
            let mut v = 0.0f64;
            assert_eq!(
                unsafe { sub_seriespack_stream_dec_next(dec, &mut ts, &mut v) },
                SUB_SERIESPACK_OK
            );
            assert_eq!(ts, exp_ts);
            assert_eq!(v.to_bits(), exp_v.to_bits());
        }
        let mut ts = 0i64;
        let mut v = 0.0f64;
        assert_eq!(
            unsafe { sub_seriespack_stream_dec_next(dec, &mut ts, &mut v) },
            SUB_SERIESPACK_EOF
        );

        // Buffer too small error path.
        let mut tiny = [0u8; 4];
        let mut enc2 = MaybeUninit::<SubSeriesPackStreamEncoder>::uninit();
        assert_eq!(
            unsafe { sub_seriespack_stream_init(enc2.as_mut_ptr(), tiny.as_mut_ptr(), tiny.len()) },
            SUB_SERIESPACK_OK
        );
        let enc2 = unsafe { enc2.assume_init_mut() };
        assert_eq!(
            unsafe { sub_seriespack_stream_push(enc2, 1000, 22.5) },
            SUB_SERIESPACK_ERR_BUFFER
        );

        // Invalid-magic structs (including non-0/1 bytes at bool offsets) must fail cleanly.
        let mut bogus_enc = SubSeriesPackStreamEncoder {
            _opaque: [0x5555_5555_5555_5555; 16],
        };
        assert_eq!(unsafe { sub_seriespack_stream_sample_count(&bogus_enc) }, 0);
        assert_eq!(
            unsafe { sub_seriespack_stream_push(&mut bogus_enc, 1000, 1.0) },
            SUB_SERIESPACK_ERR_ARG
        );
        assert_eq!(
            unsafe { sub_seriespack_stream_finish(&mut bogus_enc, &mut written) },
            SUB_SERIESPACK_ERR_ARG
        );

        let mut bogus_dec = SubSeriesPackStreamDecoder {
            _opaque: [0x5555_5555_5555_5555; 16],
        };
        assert_eq!(
            unsafe { sub_seriespack_stream_dec_next(&mut bogus_dec, &mut ts, &mut v) },
            SUB_SERIESPACK_ERR_ARG
        );
    }

    #[test]
    fn ffi_archive_pack_query_minmax_and_errors() {
        let ver = unsafe { CStr::from_ptr(sub_seriespack_version()) }
            .to_str()
            .unwrap();
        assert_eq!(ver, env!("CARGO_PKG_VERSION"));

        // Null pointer error path.
        let mut out_ptr: *mut u8 = ptr::null_mut();
        let mut out_len: usize = 0;
        let rc = unsafe {
            sub_seriespack_pack_f64(
                ptr::null(),
                ptr::null(),
                10,
                1,
                0,
                &mut out_ptr,
                &mut out_len,
            )
        };
        assert_eq!(rc, SUB_SERIESPACK_ERR_NULL);
        assert_eq!(sub_seriespack_error_code(), SUB_SERIESPACK_ERR_NULL);
        assert!(!unsafe { CStr::from_ptr(sub_seriespack_error()) }
            .to_bytes()
            .is_empty());

        // Pack 2 channels x 256 samples across 4 blocks (block_samples=64).
        let n = 256usize;
        let ts: Vec<i64> = (0..n)
            .map(|i| 1_700_000_000_000 + (i as i64) * 60_000)
            .collect();
        let mut vals = Vec::with_capacity(n * 2);
        for i in 0..n {
            vals.push(20.0 + (i % 50) as f64 * 0.1);
        }
        for i in 0..n {
            vals.push(55.0 + (i % 20) as f64 * 0.25);
        }

        assert_eq!(
            unsafe {
                sub_seriespack_pack_f64(
                    ts.as_ptr(),
                    vals.as_ptr(),
                    n,
                    2,
                    64,
                    &mut out_ptr,
                    &mut out_len,
                )
            },
            SUB_SERIESPACK_OK
        );
        assert!(!out_ptr.is_null() && out_len >= 40);

        // Info & verify.
        let mut info = MaybeUninit::<SubSeriesPackArchiveInfo>::uninit();
        assert_eq!(
            unsafe { sub_seriespack_info(out_ptr, out_len, info.as_mut_ptr()) },
            SUB_SERIESPACK_OK
        );
        let info = unsafe { info.assume_init() };
        assert_eq!(info.channel_count, 2);
        assert_eq!(info.block_count, 4);
        assert_eq!(info.total_samples, n as u64);
        assert_eq!(
            unsafe { sub_seriespack_verify(out_ptr, out_len) },
            SUB_SERIESPACK_OK
        );

        // Range decode on channel 1 across block boundaries [50..=150].
        let mut r_ts: *mut i64 = ptr::null_mut();
        let mut r_vals: *mut f64 = ptr::null_mut();
        let mut r_cnt: usize = 0;
        assert_eq!(
            unsafe {
                sub_seriespack_decode_range_f64(
                    out_ptr,
                    out_len,
                    ts[50],
                    ts[150],
                    1,
                    &mut r_ts,
                    &mut r_vals,
                    &mut r_cnt,
                )
            },
            SUB_SERIESPACK_OK
        );
        assert_eq!(r_cnt, 101);
        let got_ts = unsafe { slice::from_raw_parts(r_ts, r_cnt) };
        let got_vals = unsafe { slice::from_raw_parts(r_vals, r_cnt) };
        for i in 0..r_cnt {
            assert_eq!(got_ts[i], ts[50 + i]);
            assert_eq!(got_vals[i].to_bits(), vals[n + 50 + i].to_bits());
        }
        unsafe {
            sub_seriespack_free_i64(r_ts, r_cnt);
            sub_seriespack_free_f64(r_vals, r_cnt);
        }

        // Min/max bins on channel 0.
        let mut bins_ptr: *mut SubSeriesPackMinMaxBin = ptr::null_mut();
        let mut bin_cnt: usize = 0;
        assert_eq!(
            unsafe {
                sub_seriespack_decode_minmax_bins(
                    out_ptr,
                    out_len,
                    ts[0],
                    ts[n - 1],
                    0,
                    2,
                    &mut bins_ptr,
                    &mut bin_cnt,
                )
            },
            SUB_SERIESPACK_OK
        );
        assert!((1..=2).contains(&bin_cnt));
        let bins = unsafe { slice::from_raw_parts(bins_ptr, bin_cnt) };
        let total_binned: u64 = bins.iter().map(|b| b.sample_count).sum();
        assert_eq!(total_binned, n as u64);
        unsafe {
            sub_seriespack_free_bins(bins_ptr, bin_cnt);
            sub_seriespack_free(out_ptr, out_len);
        }
    }
}
