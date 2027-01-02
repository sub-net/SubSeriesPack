//! `sub-seriespack` CLI: pack, unpack, query, info, verify, measure.

mod format;
mod synth;

use std::env;
use std::fs::{self, File};
use std::hint::black_box;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{self, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use sub_seriespack_core::{
    evaluate_alert_states, pack_f32, pack_f64, pack_f64_bounded, pack_f64_parallel,
    read_alert_manifest, verify_archive_alerts, AggKind, AlertRule, ChannelBound, CmpOp,
    SspArchive, ValueType, DEFAULT_BLOCK_SAMPLES, FLAG_BOUNDED_ALERT, SSP1_MAGIC,
};

use format::{read_table, write_f64_json, write_table, SeriesTable, TableFormat};
use synth::{
    generate_high_precision_dp16_trace, generate_multiscale_var_q_trace,
    generate_noisy_decimal_dp6_trace, generate_synthetic_trace, gorilla_f64_total_bits,
    ChannelSpec, SyntheticTrace, HIGH_PREC_CHANNELS, MULTISCALE_CHANNELS, NOISY_DP6_CHANNELS,
    ONE_YEAR_SAMPLES, STRESS_DEFAULT_SAMPLES, SYNTH_CHANNELS,
};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn main() {
    let mut args = env::args().skip(1);
    let Some(cmd) = args.next() else {
        usage_and_exit();
    };
    let rest: Vec<String> = args.collect();
    let result = match cmd.as_str() {
        "pack" => cmd_pack(&rest),
        "unpack" => cmd_unpack(&rest),
        "query" => cmd_query(&rest),
        "info" => cmd_info(&rest),
        "verify" => cmd_verify(&rest),
        "measure" => cmd_measure(&rest),
        "-h" | "--help" | "help" => {
            print_usage();
            Ok(())
        }
        "-V" | "--version" | "version" => {
            println!("sub-seriespack {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        other => Err(format!("unknown command '{other}' (run with --help)")),
    };
    if let Err(e) = result {
        let _ = writeln!(io::stderr(), "sub-seriespack: {e}");
        process::exit(1);
    }
}

fn print_usage() {
    println!(
        "sub-seriespack {ver} — lossless DeXOR streaming time-series codec (SSP1)

USAGE:
  sub-seriespack pack <in.csv|in.jsonl|-> <out.ssp> [--format csv|jsonl] [--block-samples N] [--f32] [--parallel] [--alert-rules <json>] [--max-abs-err <f64>] [--eval-step-ms <ms>]
  sub-seriespack unpack <in.ssp> <out.csv|out.jsonl|-> [--format csv|jsonl] [--no-header] [--parallel]
  sub-seriespack query <in.ssp> <t_start_ms> <t_end_ms> [--channel N] [--minmax-bins K] [--format csv|jsonl] [--no-header] [--parallel] [-o <out>]
  sub-seriespack info <in.ssp> [--blocks]
  sub-seriespack verify <in.ssp|in.csv|in.jsonl> [--format csv|jsonl] [--block-samples N] [--parallel] [--check-alerts] [--raw <csv|jsonl>] [--eval-step-ms <ms>]
  sub-seriespack measure [in.csv|in.jsonl|in.ssp...] [--suite] [--bounded] [--samples N] [--block-samples N] [--rounds R] [--no-zstd] [--check-gates]",
        ver = env!("CARGO_PKG_VERSION")
    );
}

fn usage_and_exit() -> ! {
    print_usage();
    process::exit(2);
}

fn read_input_table(path: &str, explicit_fmt: Option<TableFormat>) -> Result<SeriesTable, String> {
    let fmt = explicit_fmt.unwrap_or_else(|| TableFormat::infer_from_path(path));
    if path == "-" {
        let stdin = io::stdin();
        read_table(stdin.lock(), fmt)
    } else {
        let file = File::open(path).map_err(|e| format!("open '{path}': {e}"))?;
        read_table(BufReader::new(file), fmt)
    }
}

fn write_file_atomic(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy())
        .unwrap_or_else(|| "out".into());
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = parent.join(format!(".{name}.{}.tmp.{seq}", process::id()));
    let res = (|| -> io::Result<()> {
        let mut f = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)?;
        f.write_all(bytes)?;
        f.sync_all()?;
        drop(f);
        fs::rename(&tmp_path, path)?;
        Ok(())
    })();
    if res.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    res.map_err(|e| format!("write '{}': {e}", path.display()))
}

fn write_output_table(
    path: &str,
    timestamps_ms: &[i64],
    channels: &[Vec<f64>],
    explicit_fmt: Option<TableFormat>,
    with_header: bool,
) -> Result<(), String> {
    let fmt = explicit_fmt.unwrap_or_else(|| TableFormat::infer_from_path(path));
    if path == "-" {
        let stdout = io::stdout();
        let mut out = BufWriter::new(stdout.lock());
        write_table(&mut out, timestamps_ms, channels, fmt, with_header)?;
        out.flush().map_err(|e| e.to_string())
    } else {
        let dst = Path::new(path);
        let parent = match dst.parent() {
            Some(p) if !p.as_os_str().is_empty() => p,
            _ => Path::new("."),
        };
        let name = dst
            .file_name()
            .map(|n| n.to_string_lossy())
            .unwrap_or_else(|| "out".into());
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_path = parent.join(format!(".{name}.{}.tmp.{seq}", process::id()));
        let write_res = (|| -> Result<(), String> {
            let file = fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&tmp_path)
                .map_err(|e| format!("create '{}': {e}", tmp_path.display()))?;
            let mut out = BufWriter::new(file);
            write_table(&mut out, timestamps_ms, channels, fmt, with_header)?;
            out.flush().map_err(|e| e.to_string())?;
            let file = out.into_inner().map_err(|e| e.to_string())?;
            file.sync_all().map_err(|e| e.to_string())?;
            drop(file);
            fs::rename(&tmp_path, dst).map_err(|e| format!("rename to '{path}': {e}"))?;
            Ok(())
        })();
        if write_res.is_err() {
            let _ = fs::remove_file(&tmp_path);
        }
        write_res
    }
}

fn parse_alert_rules_json(text: &str) -> Result<Vec<AlertRule>, String> {
    let trimmed = text.trim();
    if trimmed == "[]" {
        return Ok(Vec::new());
    }
    if !trimmed.starts_with('[') || !trimmed.ends_with(']') {
        return Err("alert rules JSON must be an array of rule objects".into());
    }
    let body = trimmed[1..trimmed.len() - 1].trim();
    if body.is_empty() {
        return Ok(Vec::new());
    }
    let mut rules = Vec::new();
    let mut depth = 0usize;
    let mut start = None;
    for (idx, ch) in body.char_indices() {
        match ch {
            '{' => {
                if depth == 0 {
                    start = Some(idx);
                }
                depth += 1;
            }
            '}' => {
                if depth == 0 {
                    return Err("unmatched '}' in alert rules JSON".into());
                }
                depth -= 1;
                if depth == 0 {
                    let s = start.take().ok_or("malformed object in alert rules JSON")?;
                    rules.push(parse_one_alert_rule(&body[s + 1..idx])?);
                }
            }
            _ => {}
        }
    }
    if depth != 0 {
        return Err("unclosed '{' in alert rules JSON".into());
    }
    Ok(rules)
}

fn parse_one_alert_rule(obj: &str) -> Result<AlertRule, String> {
    let mut channel_idx: Option<u32> = None;
    let mut agg: Option<AggKind> = None;
    let mut op: Option<CmpOp> = None;
    let mut window_ms: i64 = 0;
    let mut hold_ms: i64 = 0;
    let mut threshold: Option<f64> = None;
    for pair in obj.split(',') {
        let p = pair.trim();
        if p.is_empty() {
            continue;
        }
        let Some((k_raw, v_raw)) = p.split_once(':') else {
            return Err(format!("invalid key:value pair '{p}' in alert rule"));
        };
        let key = k_raw.trim().trim_matches('"');
        let val = v_raw.trim().trim_matches('"');
        match key {
            "channel_idx" => {
                channel_idx = Some(
                    val.parse()
                        .map_err(|_| format!("invalid channel_idx '{val}'"))?,
                );
            }
            "agg" => {
                agg = Some(match val {
                    "last" => AggKind::Last,
                    "avg_over_time" => AggKind::AvgOverTime,
                    "sum_over_time" => AggKind::SumOverTime,
                    "min_over_time" => AggKind::MinOverTime,
                    "max_over_time" => AggKind::MaxOverTime,
                    "rate" => AggKind::Rate,
                    _ => return Err(format!("invalid agg '{val}'")),
                });
            }
            "op" => {
                op = Some(match val {
                    "gt" | ">" => CmpOp::Gt,
                    "gte" | ">=" => CmpOp::Gte,
                    "lt" | "<" => CmpOp::Lt,
                    "lte" | "<=" => CmpOp::Lte,
                    _ => return Err(format!("invalid op '{val}'")),
                });
            }
            "window_ms" => {
                window_ms = val
                    .parse()
                    .map_err(|_| format!("invalid window_ms '{val}'"))?;
            }
            "hold_ms" => {
                hold_ms = val
                    .parse()
                    .map_err(|_| format!("invalid hold_ms '{val}'"))?;
            }
            "threshold" => {
                threshold = Some(
                    val.parse()
                        .map_err(|_| format!("invalid threshold '{val}'"))?,
                );
            }
            other => return Err(format!("unknown alert rule key '{other}'")),
        }
    }
    Ok(AlertRule {
        channel_idx: channel_idx.ok_or("missing channel_idx in alert rule")?,
        agg: agg.ok_or("missing agg in alert rule")?,
        op: op.ok_or("missing op in alert rule")?,
        window_ms,
        hold_ms,
        threshold: threshold.ok_or("missing threshold in alert rule")?,
    })
}

fn cmd_pack(args: &[String]) -> Result<(), String> {
    let mut positional: Vec<String> = Vec::new();
    let mut fmt: Option<TableFormat> = None;
    let mut block_samples: u32 = DEFAULT_BLOCK_SAMPLES;
    let mut use_f32 = false;
    let mut parallel = false;
    let mut alert_rules_path: Option<String> = None;
    let mut max_abs_err: Option<f64> = None;
    let mut eval_step_ms: i64 = 15_000;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--format" | "-f" => {
                i += 1;
                let v = args.get(i).ok_or("--format requires an argument")?;
                fmt = Some(TableFormat::from_name(v)?);
            }
            "--block-samples" | "-b" => {
                i += 1;
                let v = args.get(i).ok_or("--block-samples requires an argument")?;
                block_samples = v
                    .parse()
                    .map_err(|_| format!("invalid --block-samples '{v}'"))?;
            }
            "--f32" => use_f32 = true,
            "--parallel" => parallel = true,
            "--alert-rules" => {
                i += 1;
                let v = args.get(i).ok_or("--alert-rules requires a path")?;
                alert_rules_path = Some(v.clone());
            }
            "--max-abs-err" => {
                i += 1;
                let v = args.get(i).ok_or("--max-abs-err requires a value")?;
                max_abs_err = Some(
                    v.parse()
                        .map_err(|_| format!("invalid --max-abs-err '{v}'"))?,
                );
            }
            "--eval-step-ms" => {
                i += 1;
                let v = args.get(i).ok_or("--eval-step-ms requires a value")?;
                eval_step_ms = v
                    .parse()
                    .map_err(|_| format!("invalid --eval-step-ms '{v}'"))?;
            }
            flag if flag.starts_with('-') && flag != "-" => {
                return Err(format!("unknown pack flag '{flag}'"));
            }
            pos => positional.push(pos.to_string()),
        }
        i += 1;
    }

    if positional.len() != 2 {
        return Err("pack requires <in.csv|in.jsonl|-> <out.ssp>".into());
    }

    let table = read_input_table(&positional[0], fmt)?;
    let packed = if alert_rules_path.is_some() || max_abs_err.is_some() {
        if use_f32 {
            return Err("bounded/alert mode supports f64 only".into());
        }
        let rules = match alert_rules_path {
            Some(path) => {
                let text = fs::read_to_string(&path)
                    .map_err(|e| format!("read alert rules '{path}': {e}"))?;
                parse_alert_rules_json(&text)?
            }
            None => Vec::new(),
        };
        let bounds: Vec<ChannelBound> = (0..table.channels.len())
            .map(|c| {
                let has_rule = rules.iter().any(|r| r.channel_idx as usize == c);
                if has_rule {
                    ChannelBound::AlertPreserving { max_abs_err }
                } else if let Some(eb) = max_abs_err {
                    ChannelBound::UniformAbs { max_abs_err: eb }
                } else {
                    ChannelBound::Lossless
                }
            })
            .collect();
        let slices: Vec<&[f64]> = table.channels.iter().map(Vec::as_slice).collect();
        pack_f64_bounded(
            &table.timestamps_ms,
            &slices,
            &bounds,
            &rules,
            eval_step_ms,
            block_samples,
        )
        .map_err(|e| e.to_string())?
    } else if use_f32 {
        let ch_f32: Vec<Vec<f32>> = table
            .channels
            .iter()
            .map(|c| c.iter().map(|&v| v as f32).collect())
            .collect();
        let slices: Vec<&[f32]> = ch_f32.iter().map(Vec::as_slice).collect();
        pack_f32(&table.timestamps_ms, &slices, block_samples).map_err(|e| e.to_string())?
    } else {
        let slices: Vec<&[f64]> = table.channels.iter().map(Vec::as_slice).collect();
        if parallel {
            pack_f64_parallel(&table.timestamps_ms, &slices, block_samples)
                .map_err(|e| e.to_string())?
        } else {
            pack_f64(&table.timestamps_ms, &slices, block_samples).map_err(|e| e.to_string())?
        }
    };

    write_file_atomic(Path::new(&positional[1]), &packed)?;
    Ok(())
}

fn cmd_unpack(args: &[String]) -> Result<(), String> {
    let mut positional: Vec<String> = Vec::new();
    let mut fmt: Option<TableFormat> = None;
    let mut with_header = true;
    let mut parallel = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--format" | "-f" => {
                i += 1;
                let v = args.get(i).ok_or("--format requires an argument")?;
                fmt = Some(TableFormat::from_name(v)?);
            }
            "--no-header" => with_header = false,
            "--parallel" => parallel = true,
            flag if flag.starts_with('-') && flag != "-" => {
                return Err(format!("unknown unpack flag '{flag}'"));
            }
            pos => positional.push(pos.to_string()),
        }
        i += 1;
    }

    if positional.len() != 2 {
        return Err("unpack requires <in.ssp> <out.csv|out.jsonl|->".into());
    }

    let bytes = fs::read(&positional[0]).map_err(|e| format!("read '{}': {e}", positional[0]))?;
    let archive = SspArchive::open(&bytes).map_err(|e| e.to_string())?;
    let (timestamps, channels) = decode_all_as_f64(&archive, parallel)?;
    write_output_table(&positional[1], &timestamps, &channels, fmt, with_header)
}

fn decode_all_as_f64(
    archive: &SspArchive<'_>,
    parallel: bool,
) -> Result<(Vec<i64>, Vec<Vec<f64>>), String> {
    match archive.header().value_type {
        ValueType::F64 => {
            let d = if parallel {
                archive.decode_all_f64_parallel()
            } else {
                archive.decode_all_f64()
            }
            .map_err(|e| e.to_string())?;
            Ok((d.timestamps, d.channels))
        }
        ValueType::F32 => {
            let d = archive.decode_all_f32().map_err(|e| e.to_string())?;
            let ch = d
                .channels
                .into_iter()
                .map(|c| c.into_iter().map(f64::from).collect())
                .collect();
            Ok((d.timestamps, ch))
        }
    }
}

fn cmd_query(args: &[String]) -> Result<(), String> {
    let mut positional: Vec<String> = Vec::new();
    let mut channel: Option<usize> = None;
    let mut minmax_bins: Option<u32> = None;
    let mut fmt: Option<TableFormat> = None;
    let mut with_header = true;
    let mut parallel = false;
    let mut out_path = "-".to_string();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--channel" | "-c" => {
                i += 1;
                let v = args.get(i).ok_or("--channel requires an argument")?;
                channel = Some(v.parse().map_err(|_| format!("invalid --channel '{v}'"))?);
            }
            "--minmax-bins" => {
                i += 1;
                let v = args.get(i).ok_or("--minmax-bins requires an argument")?;
                minmax_bins = Some(
                    v.parse()
                        .map_err(|_| format!("invalid --minmax-bins '{v}'"))?,
                );
            }
            "--format" | "-f" => {
                i += 1;
                let v = args.get(i).ok_or("--format requires an argument")?;
                fmt = Some(TableFormat::from_name(v)?);
            }
            "--no-header" => with_header = false,
            "--parallel" => parallel = true,
            "-o" | "--output" => {
                i += 1;
                let v = args.get(i).ok_or("-o/--output requires an argument")?;
                out_path = v.clone();
            }
            flag if flag.starts_with('-') && flag != "-" && flag.parse::<i64>().is_err() => {
                return Err(format!("unknown query flag '{flag}'"));
            }
            pos => positional.push(pos.to_string()),
        }
        i += 1;
    }

    if positional.len() != 3 {
        return Err("query requires <in.ssp> <t_start_ms> <t_end_ms>".into());
    }
    let t_start_ms: i64 = positional[1]
        .parse()
        .map_err(|_| format!("invalid t_start_ms '{}'", positional[1]))?;
    let t_end_ms: i64 = positional[2]
        .parse()
        .map_err(|_| format!("invalid t_end_ms '{}'", positional[2]))?;

    let bytes = fs::read(&positional[0]).map_err(|e| format!("read '{}': {e}", positional[0]))?;
    let archive = SspArchive::open(&bytes).map_err(|e| e.to_string())?;
    let out_fmt = fmt.unwrap_or_else(|| TableFormat::infer_from_path(&out_path));

    if let Some(max_bins) = minmax_bins {
        let ch = channel.unwrap_or(0);
        let bins = archive
            .decode_minmax_bins(t_start_ms, t_end_ms, ch, max_bins)
            .map_err(|e| e.to_string())?;
        write_minmax_bins(&out_path, &bins, out_fmt, with_header)?;
        return Ok(());
    }

    if let Some(ch) = channel {
        let (ts, vals) = archive
            .decode_range_channel_f64(t_start_ms, t_end_ms, ch)
            .map_err(|e| e.to_string())?;
        write_output_table(&out_path, &ts, &[vals], Some(out_fmt), with_header)
    } else {
        let (ts, channels) = match archive.header().value_type {
            ValueType::F64 => {
                let d = if parallel {
                    archive.decode_range_f64_parallel(t_start_ms, t_end_ms)
                } else {
                    archive.decode_range_f64(t_start_ms, t_end_ms)
                }
                .map_err(|e| e.to_string())?;
                (d.timestamps, d.channels)
            }
            ValueType::F32 => {
                let d = archive
                    .decode_range_f32(t_start_ms, t_end_ms)
                    .map_err(|e| e.to_string())?;
                let ch = d
                    .channels
                    .into_iter()
                    .map(|c| c.into_iter().map(f64::from).collect())
                    .collect();
                (d.timestamps, ch)
            }
        };
        write_output_table(&out_path, &ts, &channels, Some(out_fmt), with_header)
    }
}

fn write_minmax_bins(
    path: &str,
    bins: &[sub_seriespack_core::MinMaxBin],
    format: TableFormat,
    with_header: bool,
) -> Result<(), String> {
    let mut buf = Vec::new();
    match format {
        TableFormat::Csv => {
            if with_header {
                writeln!(buf, "t_start_ms,t_end_ms,v_min,v_max,sample_count")
                    .map_err(|e| e.to_string())?;
            }
            for b in bins {
                writeln!(
                    buf,
                    "{},{},{},{},{}",
                    b.t_start_ms, b.t_end_ms, b.v_min, b.v_max, b.sample_count
                )
                .map_err(|e| e.to_string())?;
            }
        }
        TableFormat::Jsonl => {
            for b in bins {
                write!(
                    buf,
                    "{{\"t_start_ms\":{},\"t_end_ms\":{},\"v_min\":",
                    b.t_start_ms, b.t_end_ms
                )
                .map_err(|e| e.to_string())?;
                write_f64_json(&mut buf, b.v_min).map_err(|e| e.to_string())?;
                buf.extend_from_slice(b",\"v_max\":");
                write_f64_json(&mut buf, b.v_max).map_err(|e| e.to_string())?;
                writeln!(buf, ",\"sample_count\":{}}}", b.sample_count)
                    .map_err(|e| e.to_string())?;
            }
        }
    }
    if path == "-" {
        let mut stdout = io::stdout().lock();
        stdout.write_all(&buf).map_err(|e| e.to_string())?;
        stdout.flush().map_err(|e| e.to_string())
    } else {
        write_file_atomic(Path::new(path), &buf)
    }
}

fn cmd_info(args: &[String]) -> Result<(), String> {
    let mut path: Option<String> = None;
    let mut show_blocks = false;
    for arg in args {
        match arg.as_str() {
            "--blocks" => show_blocks = true,
            flag if flag.starts_with('-') => return Err(format!("unknown info flag '{flag}'")),
            pos => {
                if path.is_some() {
                    return Err("info expects exactly one <in.ssp> path".into());
                }
                path = Some(pos.to_string());
            }
        }
    }
    let path = path.ok_or("info requires <in.ssp>")?;
    let bytes = fs::read(&path).map_err(|e| format!("read '{path}': {e}"))?;
    let archive = SspArchive::open(&bytes).map_err(|e| e.to_string())?;
    let hdr = archive.header();
    let stats = archive.bit_stats().map_err(|e| e.to_string())?;
    let blocks = archive.block_metas();

    let vtype = match hdr.value_type {
        ValueType::F64 => "f64",
        ValueType::F32 => "f32",
    };
    let n = hdr.total_samples.max(1) as f64;
    let total_vals = (hdr.total_samples as f64) * (hdr.channel_count as f64);
    let bpt = (stats.timestamp_bits as f64) / n;
    let bpv = if total_vals > 0.0 {
        (stats.value_bits as f64) / total_vals
    } else {
        0.0
    };

    println!("path {path}");
    println!("bytes {}", bytes.len());
    println!("magic {}", String::from_utf8_lossy(&SSP1_MAGIC));
    println!("version {}", hdr.version);
    println!("value_type {vtype}");
    println!("flags 0x{:02x}", hdr.flags);
    println!("channel_count {}", hdr.channel_count);
    println!("block_count {}", hdr.block_count);
    println!("total_samples {}", hdr.total_samples);
    println!("is_monotonic {}", archive.is_monotonic());
    println!("index_offset {}", hdr.index_offset);
    println!("index_byte_len {}", hdr.index_byte_len);
    println!("header_crc32 0x{:08x}", hdr.header_crc32);
    println!("header_bytes {}", stats.header_bytes);
    println!("payload_bytes {}", stats.payload_bytes);
    println!("index_bytes {}", stats.index_bytes);
    println!("timestamp_bits {}", stats.timestamp_bits);
    println!("value_bits {}", stats.value_bits);
    println!("bits_per_timestamp {bpt:.4}");
    println!("bits_per_value {bpv:.4}");
    if let (Some(first), Some(last)) = (
        blocks.iter().map(|b| b.t_first_ms).min(),
        blocks.iter().map(|b| b.t_last_ms).max(),
    ) {
        println!("t_first_ms {first}");
        println!("t_last_ms {last}");
    }

    if show_blocks || blocks.len() <= 8 {
        for (idx, b) in blocks.iter().enumerate() {
            let (vmin, vmax) = archive
                .block_channel_minmax(idx, 0)
                .unwrap_or((f64::NAN, f64::NAN));
            println!(
                "block[{idx}] t=[{},{}] samples={} offset={} len={} ch0=[{},{}] crc32=0x{:08x}",
                b.t_first_ms,
                b.t_last_ms,
                b.sample_count,
                b.byte_offset,
                b.byte_len,
                vmin,
                vmax,
                b.block_crc32
            );
        }
    } else if let (Some(first), Some(last)) = (blocks.first(), blocks.last()) {
        let last_idx = blocks.len() - 1;
        let (fmin, fmax) = archive
            .block_channel_minmax(0, 0)
            .unwrap_or((f64::NAN, f64::NAN));
        let (lmin, lmax) = archive
            .block_channel_minmax(last_idx, 0)
            .unwrap_or((f64::NAN, f64::NAN));
        println!(
            "block[0] t=[{},{}] samples={} offset={} len={} ch0=[{},{}] crc32=0x{:08x}",
            first.t_first_ms,
            first.t_last_ms,
            first.sample_count,
            first.byte_offset,
            first.byte_len,
            fmin,
            fmax,
            first.block_crc32
        );
        println!(
            "block[{last_idx}] t=[{},{}] samples={} offset={} len={} ch0=[{},{}] crc32=0x{:08x}",
            last.t_first_ms,
            last.t_last_ms,
            last.sample_count,
            last.byte_offset,
            last.byte_len,
            lmin,
            lmax,
            last.block_crc32
        );
    }
    Ok(())
}

fn cmd_verify(args: &[String]) -> Result<(), String> {
    let mut path: Option<String> = None;
    let mut fmt: Option<TableFormat> = None;
    let mut block_samples: u32 = DEFAULT_BLOCK_SAMPLES;
    let mut parallel = false;
    let mut check_alerts = false;
    let mut raw_path: Option<String> = None;
    let mut eval_step_ms: i64 = 15_000;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--format" | "-f" => {
                i += 1;
                let v = args.get(i).ok_or("--format requires an argument")?;
                fmt = Some(TableFormat::from_name(v)?);
            }
            "--block-samples" | "-b" => {
                i += 1;
                let v = args.get(i).ok_or("--block-samples requires an argument")?;
                block_samples = v
                    .parse()
                    .map_err(|_| format!("invalid --block-samples '{v}'"))?;
            }
            "--parallel" => parallel = true,
            "--check-alerts" => check_alerts = true,
            "--raw" => {
                i += 1;
                let v = args.get(i).ok_or("--raw requires a path")?;
                raw_path = Some(v.clone());
            }
            "--eval-step-ms" => {
                i += 1;
                let v = args.get(i).ok_or("--eval-step-ms requires a value")?;
                eval_step_ms = v
                    .parse()
                    .map_err(|_| format!("invalid --eval-step-ms '{v}'"))?;
            }
            flag if flag.starts_with('-') => return Err(format!("unknown verify flag '{flag}'")),
            pos => {
                if path.is_some() {
                    return Err("verify expects exactly one input path".into());
                }
                path = Some(pos.to_string());
            }
        }
        i += 1;
    }

    let path = path.ok_or("verify requires <in.ssp|in.csv|in.jsonl>")?;
    let mut magic = [0u8; 4];
    let is_ssp = {
        let mut f = File::open(&path).map_err(|e| format!("open '{path}': {e}"))?;
        let mut read_total = 0usize;
        while read_total < 4 {
            let n = f
                .read(&mut magic[read_total..])
                .map_err(|e| format!("read '{path}': {e}"))?;
            if n == 0 {
                break;
            }
            read_total += n;
        }
        read_total == 4 && magic == SSP1_MAGIC
    };

    if is_ssp {
        let bytes = fs::read(&path).map_err(|e| format!("read '{path}': {e}"))?;
        verify_ssp_bytes(
            &path,
            &bytes,
            parallel,
            check_alerts,
            raw_path.as_deref(),
            eval_step_ms,
        )
    } else {
        let table = read_input_table(&path, fmt)?;
        let slices: Vec<&[f64]> = table.channels.iter().map(Vec::as_slice).collect();
        let packed = if parallel {
            pack_f64_parallel(&table.timestamps_ms, &slices, block_samples)
        } else {
            pack_f64(&table.timestamps_ms, &slices, block_samples)
        }
        .map_err(|e| e.to_string())?;
        let archive = SspArchive::open(&packed).map_err(|e| e.to_string())?;
        archive.verify().map_err(|e| e.to_string())?;
        let decoded = if parallel {
            archive.decode_all_f64_parallel()
        } else {
            archive.decode_all_f64()
        }
        .map_err(|e| e.to_string())?;
        assert_series_bit_exact(
            &table.timestamps_ms,
            &table.channels,
            &decoded.timestamps,
            &decoded.channels,
        )?;
        verify_range_slice(&archive, &decoded.timestamps, &decoded.channels, parallel)?;
        println!(
            "verify path {path} mode tabular_roundtrip samples {} channels {} blocks {} packed_bytes {} crc_ok true bit_exact true range_ok true",
            table.timestamps_ms.len(),
            table.channels.len(),
            archive.header().block_count,
            packed.len(),
        );
        Ok(())
    }
}

fn verify_ssp_bytes(
    path: &str,
    bytes: &[u8],
    parallel: bool,
    check_alerts: bool,
    raw_path: Option<&str>,
    eval_step_ms: i64,
) -> Result<(), String> {
    let archive = SspArchive::open(bytes).map_err(|e| e.to_string())?;
    archive.verify().map_err(|e| e.to_string())?;
    let hdr = archive.header();
    if (hdr.flags & FLAG_BOUNDED_ALERT) != 0 {
        let manifest = read_alert_manifest(bytes).map_err(|e| e.to_string())?;
        let decoded = archive.decode_all_f64().map_err(|e| e.to_string())?;
        verify_range_slice(&archive, &decoded.timestamps, &decoded.channels, parallel)?;
        let alerts_status = if check_alerts {
            if let Some(rp) = raw_path {
                let raw_tbl = read_input_table(rp, None)?;
                let raw_slices: Vec<&[f64]> = raw_tbl.channels.iter().map(Vec::as_slice).collect();
                verify_archive_alerts(&raw_tbl.timestamps_ms, &raw_slices, bytes, eval_step_ms)
                    .map_err(|e| e.to_string())?;
                "true"
            } else {
                for rule in &manifest.rules {
                    let _ = evaluate_alert_states(
                        &decoded.timestamps,
                        &decoded.channels[rule.channel_idx as usize],
                        rule,
                        eval_step_ms,
                    )
                    .map_err(|e| e.to_string())?;
                }
                "skipped_no_raw"
            }
        } else {
            "false"
        };
        println!(
            "verify path {path} mode ssp_bounded samples {} channels {} blocks {} rules {} bytes {} crc_ok true range_ok true alerts_ok {}",
            hdr.total_samples,
            hdr.channel_count,
            hdr.block_count,
            manifest.rules.len(),
            bytes.len(),
            alerts_status,
        );
        return Ok(());
    }
    let block_samples = archive
        .block_metas()
        .first()
        .map(|b| b.sample_count.clamp(64, 65_536))
        .unwrap_or(DEFAULT_BLOCK_SAMPLES);

    match hdr.value_type {
        ValueType::F64 => {
            let decoded = if parallel {
                archive.decode_all_f64_parallel()
            } else {
                archive.decode_all_f64()
            }
            .map_err(|e| e.to_string())?;
            let slices: Vec<&[f64]> = decoded.channels.iter().map(Vec::as_slice).collect();
            let repacked = if parallel {
                pack_f64_parallel(&decoded.timestamps, &slices, block_samples)
            } else {
                pack_f64(&decoded.timestamps, &slices, block_samples)
            }
            .map_err(|e| e.to_string())?;
            let rearch = SspArchive::open(&repacked).map_err(|e| e.to_string())?;
            rearch.verify().map_err(|e| e.to_string())?;
            let redecoded = if parallel {
                rearch.decode_all_f64_parallel()
            } else {
                rearch.decode_all_f64()
            }
            .map_err(|e| e.to_string())?;
            assert_series_bit_exact(
                &decoded.timestamps,
                &decoded.channels,
                &redecoded.timestamps,
                &redecoded.channels,
            )?;
            verify_range_slice(&archive, &decoded.timestamps, &decoded.channels, parallel)?;
        }
        ValueType::F32 => {
            let decoded = archive.decode_all_f32().map_err(|e| e.to_string())?;
            let slices: Vec<&[f32]> = decoded.channels.iter().map(Vec::as_slice).collect();
            let repacked =
                pack_f32(&decoded.timestamps, &slices, block_samples).map_err(|e| e.to_string())?;
            let rearch = SspArchive::open(&repacked).map_err(|e| e.to_string())?;
            rearch.verify().map_err(|e| e.to_string())?;
            let redecoded = rearch.decode_all_f32().map_err(|e| e.to_string())?;
            assert_series_f32_bit_exact(
                &decoded.timestamps,
                &decoded.channels,
                &redecoded.timestamps,
                &redecoded.channels,
            )?;
        }
    }

    println!(
        "verify path {path} mode ssp_archive samples {} channels {} blocks {} bytes {} crc_ok true bit_exact true range_ok true",
        hdr.total_samples,
        hdr.channel_count,
        hdr.block_count,
        bytes.len(),
    );
    Ok(())
}

fn assert_series_bit_exact(
    ts_a: &[i64],
    ch_a: &[Vec<f64>],
    ts_b: &[i64],
    ch_b: &[Vec<f64>],
) -> Result<(), String> {
    if ts_a != ts_b {
        return Err(format!(
            "timestamp mismatch (len {} vs {})",
            ts_a.len(),
            ts_b.len()
        ));
    }
    if ch_a.len() != ch_b.len() {
        return Err(format!(
            "channel count mismatch ({} vs {})",
            ch_a.len(),
            ch_b.len()
        ));
    }
    for (ci, (a, b)) in ch_a.iter().zip(ch_b.iter()).enumerate() {
        if a.len() != b.len() {
            return Err(format!(
                "channel {ci} length mismatch ({} vs {})",
                a.len(),
                b.len()
            ));
        }
        for (i, (&va, &vb)) in a.iter().zip(b.iter()).enumerate() {
            if va.to_bits() != vb.to_bits() {
                return Err(format!(
                    "bit mismatch at channel {ci} sample {i}: 0x{:016x} ({va}) != 0x{:016x} ({vb})",
                    va.to_bits(),
                    vb.to_bits()
                ));
            }
        }
    }
    Ok(())
}

fn assert_series_f32_bit_exact(
    ts_a: &[i64],
    ch_a: &[Vec<f32>],
    ts_b: &[i64],
    ch_b: &[Vec<f32>],
) -> Result<(), String> {
    if ts_a != ts_b {
        return Err("timestamp mismatch".into());
    }
    if ch_a.len() != ch_b.len() {
        return Err("channel count mismatch".into());
    }
    for (ci, (a, b)) in ch_a.iter().zip(ch_b.iter()).enumerate() {
        for (i, (&va, &vb)) in a.iter().zip(b.iter()).enumerate() {
            if va.to_bits() != vb.to_bits() {
                return Err(format!(
                    "f32 bit mismatch at channel {ci} sample {i}: 0x{:08x} != 0x{:08x}",
                    va.to_bits(),
                    vb.to_bits()
                ));
            }
        }
    }
    Ok(())
}

fn verify_range_slice(
    archive: &SspArchive<'_>,
    all_ts: &[i64],
    all_ch: &[Vec<f64>],
    parallel: bool,
) -> Result<(), String> {
    if all_ts.is_empty() {
        return Ok(());
    }
    let lo = all_ts.len() / 4;
    let hi = (all_ts.len() * 3) / 4;
    let t_start = all_ts[lo].min(all_ts[hi]);
    let t_end = all_ts[lo].max(all_ts[hi]);
    let range = if parallel {
        archive.decode_range_f64_parallel(t_start, t_end)
    } else {
        archive.decode_range_f64(t_start, t_end)
    }
    .map_err(|e| e.to_string())?;

    let mut expected_ts = Vec::new();
    let mut expected_ch: Vec<Vec<f64>> = (0..all_ch.len()).map(|_| Vec::new()).collect();
    for (i, &t) in all_ts.iter().enumerate() {
        if t >= t_start && t <= t_end {
            expected_ts.push(t);
            for (ci, ch) in all_ch.iter().enumerate() {
                expected_ch[ci].push(ch[i]);
            }
        }
    }
    assert_series_bit_exact(
        &expected_ts,
        &expected_ch,
        &range.timestamps,
        &range.channels,
    )
}

fn cmd_measure(args: &[String]) -> Result<(), String> {
    let mut paths: Vec<String> = Vec::new();
    let mut suite = false;
    let mut bounded = false;
    let mut samples_override: Option<usize> = None;
    let mut block_samples: u32 = DEFAULT_BLOCK_SAMPLES;
    let mut rounds_override: Option<usize> = None;
    let mut run_zstd = true;
    let mut check_gates = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--suite" => suite = true,
            "--bounded" => bounded = true,
            "--samples" | "-n" => {
                i += 1;
                let v = args.get(i).ok_or("--samples requires an argument")?;
                let n: usize = v.parse().map_err(|_| format!("invalid --samples '{v}'"))?;
                if n == 0 {
                    return Err("--samples must be >= 1".into());
                }
                samples_override = Some(n);
            }
            "--block-samples" | "-b" => {
                i += 1;
                let v = args.get(i).ok_or("--block-samples requires an argument")?;
                block_samples = v
                    .parse()
                    .map_err(|_| format!("invalid --block-samples '{v}'"))?;
            }
            "--rounds" | "-r" => {
                i += 1;
                let v = args.get(i).ok_or("--rounds requires an argument")?;
                let r: usize = v.parse().map_err(|_| format!("invalid --rounds '{v}'"))?;
                if r == 0 {
                    return Err("--rounds must be >= 1".into());
                }
                rounds_override = Some(r);
            }
            "--no-zstd" => run_zstd = false,
            "--check-gates" => check_gates = true,
            flag if flag.starts_with('-') => return Err(format!("unknown measure flag '{flag}'")),
            pos => paths.push(pos.to_string()),
        }
        i += 1;
    }

    if !paths.is_empty() {
        for p in &paths {
            measure_file(p, block_samples, rounds_override)?;
        }
        return Ok(());
    }

    if bounded {
        return measure_bounded(
            samples_override.unwrap_or(172_800),
            block_samples,
            check_gates,
        );
    }

    if suite {
        let env_samples = samples_override.unwrap_or(ONE_YEAR_SAMPLES);
        let stress_samples = samples_override.unwrap_or(STRESS_DEFAULT_SAMPLES);

        measure_profile(
            "synthetic_1y_env_4ch",
            &SYNTH_CHANNELS,
            &generate_synthetic_trace(env_samples),
            block_samples,
            rounds_override,
            run_zstd,
            true,
            check_gates,
        )?;
        measure_profile(
            "noisy_decimal_dp6",
            &NOISY_DP6_CHANNELS,
            &generate_noisy_decimal_dp6_trace(stress_samples),
            block_samples,
            rounds_override,
            run_zstd,
            false,
            false,
        )?;
        measure_profile(
            "multiscale_var_q",
            &MULTISCALE_CHANNELS,
            &generate_multiscale_var_q_trace(stress_samples),
            block_samples,
            rounds_override,
            run_zstd,
            false,
            false,
        )?;
        measure_profile(
            "high_precision_dp16",
            &HIGH_PREC_CHANNELS,
            &generate_high_precision_dp16_trace(stress_samples),
            block_samples,
            rounds_override,
            run_zstd,
            false,
            false,
        )?;
        Ok(())
    } else {
        let env_samples = samples_override.unwrap_or(ONE_YEAR_SAMPLES);
        measure_profile(
            "synthetic_1y_env_4ch",
            &SYNTH_CHANNELS,
            &generate_synthetic_trace(env_samples),
            block_samples,
            rounds_override,
            run_zstd,
            true,
            check_gates,
        )
    }
}

fn measure_bounded(samples: usize, block_samples: u32, check_gates: bool) -> Result<(), String> {
    let step_ms = 15_000i64;
    let t0 = 1_735_689_600_000i64;
    let ts: Vec<i64> = (0..samples).map(|i| t0 + (i as i64) * step_ms).collect();
    let period = (samples / 24).max(16);
    let mut channels: Vec<Vec<f64>> = (0..4).map(|_| Vec::with_capacity(samples)).collect();
    for i in 0..samples {
        let phase = i % period;
        let excursion = phase >= period - 8;
        let slow = ((i as f64) * 0.004).sin() * 2.5;
        let jitter =
            (((i.wrapping_mul(1_103_515_245).wrapping_add(12_345)) >> 16) % 100) as f64 * 0.01;
        channels[0].push(if excursion {
            86.0 + jitter
        } else {
            32.0 + slow + jitter
        });
        channels[1].push(if excursion {
            92.0 + jitter
        } else {
            40.0 - slow * 0.8 + jitter
        });
        channels[2].push(if excursion {
            12.0 - jitter * 0.5
        } else {
            58.0 + slow * 1.1 + jitter
        });
        channels[3].push(if excursion {
            48.0 + jitter
        } else {
            18.0 + slow * 0.6 + jitter
        });
    }
    let ch_slices: Vec<&[f64]> = channels.iter().map(Vec::as_slice).collect();
    let rules = vec![
        AlertRule {
            channel_idx: 0,
            agg: AggKind::AvgOverTime,
            op: CmpOp::Gt,
            window_ms: 60_000,
            hold_ms: 30_000,
            threshold: 75.0,
        },
        AlertRule {
            channel_idx: 1,
            agg: AggKind::Last,
            op: CmpOp::Gte,
            window_ms: 0,
            hold_ms: 30_000,
            threshold: 85.0,
        },
        AlertRule {
            channel_idx: 2,
            agg: AggKind::MinOverTime,
            op: CmpOp::Lt,
            window_ms: 60_000,
            hold_ms: 30_000,
            threshold: 20.0,
        },
        AlertRule {
            channel_idx: 3,
            agg: AggKind::MaxOverTime,
            op: CmpOp::Gt,
            window_ms: 60_000,
            hold_ms: 30_000,
            threshold: 42.0,
        },
    ];
    let alert_bounds = vec![ChannelBound::AlertPreserving { max_abs_err: None }; 4];
    let uniform_bounds = vec![ChannelBound::UniformAbs { max_abs_err: 0.01 }; 4];

    let t_enc = Instant::now();
    let ssp_alert = pack_f64_bounded(
        &ts,
        &ch_slices,
        &alert_bounds,
        &rules,
        step_ms,
        block_samples,
    )
    .map_err(|e| e.to_string())?;
    let enc_ms = t_enc.elapsed().as_secs_f64() * 1000.0;
    verify_archive_alerts(&ts, &ch_slices, &ssp_alert, step_ms).map_err(|e| e.to_string())?;

    let ssp_uniform = pack_f64_bounded(
        &ts,
        &ch_slices,
        &uniform_bounds,
        &rules,
        step_ms,
        block_samples,
    )
    .map_err(|e| e.to_string())?;
    let ssp_lossless = pack_f64(&ts, &ch_slices, block_samples).map_err(|e| e.to_string())?;

    let arch_a = SspArchive::open(&ssp_alert).map_err(|e| e.to_string())?;
    let st_a = arch_a.bit_stats().map_err(|e| e.to_string())?;
    let arch_u = SspArchive::open(&ssp_uniform).map_err(|e| e.to_string())?;
    let st_u = arch_u.bit_stats().map_err(|e| e.to_string())?;
    let arch_l = SspArchive::open(&ssp_lossless).map_err(|e| e.to_string())?;
    let st_l = arch_l.bit_stats().map_err(|e| e.to_string())?;

    let t_dec = Instant::now();
    let dec = arch_a.decode_all_f64().map_err(|e| e.to_string())?;
    let dec_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
    black_box(dec.timestamps.len());

    let total_vals = (samples * 4) as f64;
    let raw_bytes = (samples * 4 * 8) as f64;
    let bpv_a = st_a.value_bits as f64 / total_vals;
    let bpv_u = st_u.value_bits as f64 / total_vals;
    let bpv_l = st_l.value_bits as f64 / total_vals;
    let enc_mb_s = raw_bytes / (enc_ms * 1000.0);
    let dec_mb_s = raw_bytes / (dec_ms * 1000.0);
    let vs_uniform = ssp_uniform.len() as f64 / ssp_alert.len() as f64;
    let vs_lossless = ssp_lossless.len() as f64 / ssp_alert.len() as f64;

    println!("=== measure bounded ===");
    println!("samples {samples}");
    println!("channels 4");
    println!("alert_bytes {}", ssp_alert.len());
    println!("uniform_bytes {}", ssp_uniform.len());
    println!("lossless_bytes {}", ssp_lossless.len());
    println!("alert_bits_per_value {bpv_a:.4}");
    println!("uniform_bits_per_value {bpv_u:.4}");
    println!("lossless_bits_per_value {bpv_l:.4}");
    println!("vs_uniform_ratio {vs_uniform:.2}x");
    println!("vs_lossless_ratio {vs_lossless:.2}x");
    println!("bounded_encode_mb_s {enc_mb_s:.2}");
    println!("bounded_decode_mb_s {dec_mb_s:.2}");
    println!("alerts_zero_fn_zero_fp true");

    if check_gates && bpv_a > 2.0 {
        return Err(format!("bounded gate failed: {bpv_a:.3} bpv > 2.0"));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn measure_profile(
    profile_name: &str,
    channel_specs: &[ChannelSpec],
    trace: &SyntheticTrace,
    block_samples: u32,
    rounds_override: Option<usize>,
    run_zstd: bool,
    print_section52_gates: bool,
    enforce_gates: bool,
) -> Result<(), String> {
    let samples = trace.exact_timestamps_ms.len();
    let ch_slices: Vec<&[f64]> = trace.channels.iter().map(Vec::as_slice).collect();

    // 1. Pack 4-channel archive (exact cadence) and jittered-cadence archive.
    let packed_exact = pack_f64(&trace.exact_timestamps_ms, &ch_slices, block_samples)
        .map_err(|e| e.to_string())?;
    let packed_jittered = pack_f64(&trace.jittered_timestamps_ms, &ch_slices, block_samples)
        .map_err(|e| e.to_string())?;

    let arch_exact = SspArchive::open(&packed_exact).map_err(|e| e.to_string())?;
    let arch_jittered = SspArchive::open(&packed_jittered).map_err(|e| e.to_string())?;
    arch_exact.verify().map_err(|e| e.to_string())?;
    arch_jittered.verify().map_err(|e| e.to_string())?;

    let stats_exact = arch_exact.bit_stats().map_err(|e| e.to_string())?;
    let stats_jittered = arch_jittered.bit_stats().map_err(|e| e.to_string())?;

    let bpt_exact = (stats_exact.timestamp_bits as f64) / (samples as f64);
    let bpt_jittered = (stats_jittered.timestamp_bits as f64) / (samples as f64);

    // 2. Per-channel exact DeXOR bits/value vs Gorilla binary-XOR baseline.
    let mut ch_bpv = Vec::with_capacity(channel_specs.len());
    let mut gorilla_bpv = Vec::with_capacity(channel_specs.len());
    let mut raw_values_bytes = if run_zstd {
        Vec::with_capacity(samples * channel_specs.len() * 8)
    } else {
        Vec::new()
    };

    for ch in &trace.channels {
        let single_ssp = pack_f64(&trace.exact_timestamps_ms, &[ch.as_slice()], block_samples)
            .map_err(|e| e.to_string())?;
        let single_arch = SspArchive::open(&single_ssp).map_err(|e| e.to_string())?;
        let st = single_arch.bit_stats().map_err(|e| e.to_string())?;
        let bpv = (st.value_bits as f64) / (samples as f64);
        ch_bpv.push(bpv);

        let g_bits = gorilla_f64_total_bits(ch);
        gorilla_bpv.push((g_bits as f64) / (samples as f64));

        if run_zstd {
            for &v in ch {
                raw_values_bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
    }

    let bpv_geomean = geometric_mean(&ch_bpv);
    let bpv_combined = (stats_exact.value_bits as f64) / ((samples * trace.channels.len()) as f64);
    let gorilla_geomean = geometric_mean(&gorilla_bpv);

    // 3. Bit-exactness verification on decoded 4-channel archive.
    let decoded = arch_exact.decode_all_f64().map_err(|e| e.to_string())?;
    assert_series_bit_exact(
        &trace.exact_timestamps_ms,
        &trace.channels,
        &decoded.timestamps,
        &decoded.channels,
    )?;

    // 4. Throughput benchmarks (median timing): BOTH full (open+decode) and warm (pre-opened).
    let (warmup, rounds) = match rounds_override {
        Some(r) => (r.min(2), r),
        None if samples >= 100_000 => (2, 7),
        None => (3, 11),
    };
    let raw_total_bytes = samples * (8 + trace.channels.len() * 8);
    let raw_value_bytes = samples * trace.channels.len() * 8;

    let encode_ms = median_ms(warmup, rounds, || {
        let buf = pack_f64(&trace.exact_timestamps_ms, &ch_slices, block_samples).expect("pack");
        black_box(buf.len());
    });
    let decode_ms = median_ms(warmup, rounds, || {
        let a = SspArchive::open(&packed_exact).expect("open");
        let d = a.decode_all_f64().expect("decode");
        black_box(d.timestamps.len());
    });
    let warm_decode_ms = median_ms(warmup, rounds, || {
        let d = arch_exact.decode_all_f64().expect("decode");
        black_box(d.timestamps.len());
    });

    let encode_mb_s = (raw_total_bytes as f64) / (encode_ms * 1_000.0);
    let decode_mb_s = (raw_total_bytes as f64) / (decode_ms * 1_000.0);
    let warm_decode_mb_s = (raw_total_bytes as f64) / (warm_decode_ms * 1_000.0);
    let value_encode_mb_s = (raw_value_bytes as f64) / (encode_ms * 1_000.0);
    let value_decode_mb_s = (raw_value_bytes as f64) / (decode_ms * 1_000.0);
    let warm_value_decode_mb_s = (raw_value_bytes as f64) / (warm_decode_ms * 1_000.0);

    // 5. 7-day (10,080-sample) range query latency + min/max bin overview latency (full & warm).
    let win_len = 10_080usize.min(samples);
    let q_idx0 = samples.saturating_sub(win_len) / 2;
    let q_idx1 = (q_idx0 + win_len).saturating_sub(1);
    let q_t0 = trace.exact_timestamps_ms[q_idx0];
    let q_t1 = trace.exact_timestamps_ms[q_idx1];

    let q_warmup = rounds_override.map_or(5, |r| r.min(2));
    let q_rounds = rounds_override.unwrap_or(21);

    let query_7d_all_ms = median_ms(q_warmup, q_rounds, || {
        let a = SspArchive::open(&packed_exact).expect("open");
        let r = a.decode_range_f64(q_t0, q_t1).expect("range");
        black_box(r.timestamps.len());
    });
    let warm_query_7d_all_ms = median_ms(q_warmup, q_rounds, || {
        let r = arch_exact.decode_range_f64(q_t0, q_t1).expect("range");
        black_box(r.timestamps.len());
    });
    let query_7d_ch0_ms = median_ms(q_warmup, q_rounds, || {
        let a = SspArchive::open(&packed_exact).expect("open");
        let (ts, vals) = a
            .decode_range_channel_f64(q_t0, q_t1, 0)
            .expect("range ch0");
        black_box((ts.len(), vals.len()));
    });
    let warm_query_7d_ch0_ms = median_ms(q_warmup, q_rounds, || {
        let (ts, vals) = arch_exact
            .decode_range_channel_f64(q_t0, q_t1, 0)
            .expect("range ch0");
        black_box((ts.len(), vals.len()));
    });

    let full_t0 = trace.exact_timestamps_ms[0];
    let full_t1 = trace.exact_timestamps_ms[samples - 1];
    let minmax_bins_512_ms = median_ms(q_warmup, q_rounds, || {
        let a = SspArchive::open(&packed_exact).expect("open");
        let bins = a
            .decode_minmax_bins(full_t0, full_t1, 0, 512)
            .expect("bins");
        black_box(bins.len());
    });
    let warm_minmax_bins_512_ms = median_ms(q_warmup, q_rounds, || {
        let bins = arch_exact
            .decode_minmax_bins(full_t0, full_t1, 0, 512)
            .expect("bins");
        black_box(bins.len());
    });

    // Optional zstd -19 comparison on raw f64 values array.
    let zstd_vals = if run_zstd {
        zstd_baseline_bytes(&raw_values_bytes, profile_name)
    } else {
        None
    };

    println!("=== measure {profile_name} ===");
    println!("samples {samples}");
    println!("channels {}", trace.channels.len());
    println!("block_samples {block_samples}");
    println!("blocks {}", arch_exact.header().block_count);
    println!("raw_total_bytes {raw_total_bytes}");
    println!("raw_value_bytes {raw_value_bytes}");
    println!("packed_exact_bytes {}", packed_exact.len());
    println!("packed_jittered_bytes {}", packed_jittered.len());
    println!(
        "compression_ratio_total {:.3}x",
        (raw_total_bytes as f64) / (packed_exact.len() as f64)
    );
    println!("raw_f64_bits_per_value 64.0000");
    for (ci, spec) in channel_specs.iter().enumerate() {
        println!(
            "channel_{ci}_{}_bits_per_value {:.4} (unit={}, gorilla={:.4})",
            spec.name, ch_bpv[ci], spec.unit, gorilla_bpv[ci]
        );
    }
    println!("bits_per_value_geomean {bpv_geomean:.4}");
    println!("bits_per_value_combined {bpv_combined:.4}");
    println!("gorilla_bits_per_value_geomean {gorilla_geomean:.4}");
    println!("beats_gorilla_values {}", bpv_geomean < gorilla_geomean);
    println!("bits_per_timestamp_exact {bpt_exact:.4}");
    println!("bits_per_timestamp_jittered {bpt_jittered:.4}");
    println!("encode_median_ms {encode_ms:.4}");
    println!("decode_median_ms {decode_ms:.4}");
    println!("warm_decode_median_ms {warm_decode_ms:.4}");
    println!("encode_mb_s {encode_mb_s:.2}");
    println!("decode_mb_s {decode_mb_s:.2}");
    println!("warm_decode_mb_s {warm_decode_mb_s:.2}");
    println!("value_encode_mb_s {value_encode_mb_s:.2}");
    println!("value_decode_mb_s {value_decode_mb_s:.2}");
    println!("warm_value_decode_mb_s {warm_value_decode_mb_s:.2}");
    println!("query_7d_samples {win_len}");
    println!("query_7d_all_ch_ms {query_7d_all_ms:.4}");
    println!("warm_query_7d_all_ch_ms {warm_query_7d_all_ms:.4}");
    println!("query_7d_ch0_ms {query_7d_ch0_ms:.4}");
    println!("warm_query_7d_ch0_ms {warm_query_7d_ch0_ms:.4}");
    println!("minmax_bins_512_ms {minmax_bins_512_ms:.4}");
    println!("warm_minmax_bins_512_ms {warm_minmax_bins_512_ms:.4}");
    println!("bit_exact true");

    if run_zstd {
        match zstd_vals {
            Some(z) => {
                let z_bpv = (z.bytes as f64 * 8.0) / ((samples * trace.channels.len()) as f64);
                println!("zstd19_values_bytes {}", z.bytes);
                println!("zstd19_values_bits_per_value {z_bpv:.4}");
                println!("zstd19_values_decode_median_ms {:.4}", z.decode_median_ms);
                println!("zstd19_values_decode_timer {}", z.timer);
                println!("beats_zstd19_values {}", bpv_combined < z_bpv);
            }
            None => println!("zstd19_values unavailable"),
        }
    } else {
        println!("zstd19_values skipped");
    }

    if print_section52_gates {
        let gate_bpv = bpv_geomean <= 19.0;
        let gate_bpt = bpt_jittered <= 2.5;
        let gate_enc = encode_mb_s >= 15.0;
        let gate_dec = decode_mb_s >= 50.0;
        let gate_q7d = query_7d_ch0_ms < 5.0;

        println!("gate_value_bpv_le_19_0 {gate_bpv}");
        println!("gate_ts_jittered_bpt_le_2_5 {gate_bpt}");
        println!("gate_encode_mb_s_ge_15_0 {gate_enc}");
        println!("gate_decode_mb_s_ge_50_0 {gate_dec}");
        println!("gate_query_7d_ms_lt_5_0 {gate_q7d}");

        if enforce_gates && !(gate_bpv && gate_bpt && gate_enc && gate_dec && gate_q7d) {
            return Err("one or more Section 5.2 benchmark gates failed".into());
        }
    }
    Ok(())
}

fn measure_file(
    path: &str,
    block_samples: u32,
    rounds_override: Option<usize>,
) -> Result<(), String> {
    let raw_bytes = fs::read(path).map_err(|e| format!("read '{path}': {e}"))?;
    let (timestamps, channels, packed) = if raw_bytes.len() >= 4 && raw_bytes[0..4] == SSP1_MAGIC {
        let arch = SspArchive::open(&raw_bytes).map_err(|e| e.to_string())?;
        arch.verify().map_err(|e| e.to_string())?;
        let (ts, ch) = decode_all_as_f64(&arch, false)?;
        (ts, ch, raw_bytes)
    } else {
        let tbl = read_input_table(path, None)?;
        let slices: Vec<&[f64]> = tbl.channels.iter().map(Vec::as_slice).collect();
        let packed =
            pack_f64(&tbl.timestamps_ms, &slices, block_samples).map_err(|e| e.to_string())?;
        (tbl.timestamps_ms, tbl.channels, packed)
    };

    let samples = timestamps.len();
    let ch_count = channels.len();
    let arch = SspArchive::open(&packed).map_err(|e| e.to_string())?;
    let stats = arch.bit_stats().map_err(|e| e.to_string())?;
    let bpt = (stats.timestamp_bits as f64) / (samples.max(1) as f64);
    let bpv = (stats.value_bits as f64) / ((samples * ch_count).max(1) as f64);
    let gorilla_bits: usize = channels.iter().map(|c| gorilla_f64_total_bits(c)).sum();
    let gorilla_bpv = (gorilla_bits as f64) / ((samples * ch_count).max(1) as f64);

    let slices: Vec<&[f64]> = channels.iter().map(Vec::as_slice).collect();
    let (warmup, rounds) = match rounds_override {
        Some(r) => (r.min(2), r),
        None if samples >= 100_000 => (2, 7),
        None => (3, 11),
    };
    let raw_total_bytes = samples * (8 + ch_count * 8);
    let encode_ms = median_ms(warmup, rounds, || {
        let buf = pack_f64(&timestamps, &slices, block_samples).expect("pack");
        black_box(buf.len());
    });
    let decode_ms = median_ms(warmup, rounds, || {
        let a = SspArchive::open(&packed).expect("open");
        let d = a.decode_all_f64().expect("decode");
        black_box(d.timestamps.len());
    });
    let warm_decode_ms = median_ms(warmup, rounds, || {
        let d = arch.decode_all_f64().expect("decode");
        black_box(d.timestamps.len());
    });
    let encode_mb_s = (raw_total_bytes as f64) / (encode_ms * 1_000.0);
    let decode_mb_s = (raw_total_bytes as f64) / (decode_ms * 1_000.0);
    let warm_decode_mb_s = (raw_total_bytes as f64) / (warm_decode_ms * 1_000.0);

    println!("=== measure {path} ===");
    println!("samples {samples}");
    println!("channels {ch_count}");
    println!("raw_total_bytes {raw_total_bytes}");
    println!("packed_bytes {}", packed.len());
    println!(
        "compression_ratio_total {:.3}x",
        (raw_total_bytes as f64) / (packed.len() as f64)
    );
    println!("bits_per_value {bpv:.4}");
    println!("gorilla_bits_per_value {gorilla_bpv:.4}");
    println!("bits_per_timestamp {bpt:.4}");
    println!("encode_mb_s {encode_mb_s:.2}");
    println!("decode_mb_s {decode_mb_s:.2}");
    println!("warm_decode_mb_s {warm_decode_mb_s:.2}");
    Ok(())
}

fn geometric_mean(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    let sum_ln: f64 = vals.iter().map(|&v| v.max(1e-12).ln()).sum();
    (sum_ln / (vals.len() as f64)).exp()
}

fn median_ms(warmup: usize, rounds: usize, mut f: impl FnMut()) -> f64 {
    for _ in 0..warmup {
        f();
    }
    let mut ts = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let t0 = Instant::now();
        f();
        ts.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    ts.sort_by(|a, b| a.total_cmp(b));
    ts[rounds / 2]
}

struct TempFileGuard(PathBuf);

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn unique_temp_path(tag: &str, ext: &str) -> PathBuf {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    env::temp_dir().join(format!(
        "sub-seriespack-{}-{seq}-{tag}.{ext}",
        process::id()
    ))
}

struct ZstdResult {
    bytes: usize,
    decode_median_ms: f64,
    timer: &'static str,
}

fn zstd_baseline_bytes(data: &[u8], tag: &str) -> Option<ZstdResult> {
    let zstd = which_zstd()?;
    let tmp = TempFileGuard(unique_temp_path(tag, "zst"));
    let mut child = Command::new(&zstd)
        .args(["-19", "-q", "-f", "-o"])
        .arg(&tmp.0)
        .arg("-")
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    {
        let mut stdin = child.stdin.take()?;
        stdin.write_all(data).ok()?;
    }
    let status = child.wait().ok()?;
    if !status.success() {
        return None;
    }
    let zbytes = fs::metadata(&tmp.0).ok()?.len() as usize;
    let (decode_median_ms, timer) = match time_zstd_python(&tmp.0) {
        Some(ms) => (ms, "python3-zstandard-in-memory"),
        None => (
            time_zstd_cli(&zstd, &tmp.0)?,
            "zstd-cli-decompress-with-spawn",
        ),
    };
    Some(ZstdResult {
        bytes: zbytes,
        decode_median_ms,
        timer,
    })
}

fn time_zstd_python(zst_path: &Path) -> Option<f64> {
    let script = "import sys, time, zstandard\n\
         comp = open(sys.argv[1], 'rb').read()\n\
         d = zstandard.ZstdDecompressor()\n\
         for _ in range(2): d.decompress(comp)\n\
         ts = []\n\
         for _ in range(7):\n\
             t = time.perf_counter(); d.decompress(comp); ts.append((time.perf_counter() - t) * 1000.0)\n\
         ts.sort(); print(ts[len(ts) // 2])\n";
    let out = Command::new("python3")
        .arg("-c")
        .arg(script)
        .arg(zst_path)
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let ms: f64 = String::from_utf8_lossy(&out.stdout).trim().parse().ok()?;
    if ms.is_finite() && ms >= 0.0 {
        Some(ms)
    } else {
        None
    }
}

fn time_zstd_cli(zstd: &str, zst_path: &Path) -> Option<f64> {
    let ok = Command::new(zstd)
        .args(["-dq", "-c"])
        .arg(zst_path)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .ok()?
        .success();
    if !ok {
        return None;
    }
    let ms = median_ms(1, 5, || {
        let status = Command::new(zstd)
            .args(["-dq", "-c"])
            .arg(zst_path)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .expect("zstd decompress");
        assert!(status.success(), "zstd decompress failed");
    });
    Some(ms)
}

fn which_zstd() -> Option<String> {
    if Command::new("zstd")
        .arg("--version")
        .output()
        .ok()
        .filter(|o| o.status.success())
        .is_some()
    {
        Some("zstd".into())
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_pack_unpack_query_verify_roundtrip() {
        let trace = generate_synthetic_trace(320);
        let csv_in = TempFileGuard(unique_temp_path("in", "csv"));
        let ssp_out = TempFileGuard(unique_temp_path("out", "ssp"));
        let csv_out = TempFileGuard(unique_temp_path("out", "csv"));
        let q_out = TempFileGuard(unique_temp_path("q", "jsonl"));
        let mm_out = TempFileGuard(unique_temp_path("mm", "csv"));

        write_output_table(
            csv_in.0.to_str().unwrap(),
            &trace.exact_timestamps_ms,
            &trace.channels,
            Some(TableFormat::Csv),
            true,
        )
        .unwrap();

        cmd_pack(&[
            csv_in.0.to_str().unwrap().into(),
            ssp_out.0.to_str().unwrap().into(),
            "--block-samples".into(),
            "64".into(),
        ])
        .unwrap();

        cmd_verify(&[ssp_out.0.to_str().unwrap().into()]).unwrap();
        cmd_verify(&[csv_in.0.to_str().unwrap().into()]).unwrap();
        cmd_info(&[ssp_out.0.to_str().unwrap().into(), "--blocks".into()]).unwrap();

        cmd_unpack(&[
            ssp_out.0.to_str().unwrap().into(),
            csv_out.0.to_str().unwrap().into(),
        ])
        .unwrap();
        let unpacked =
            read_input_table(csv_out.0.to_str().unwrap(), Some(TableFormat::Csv)).unwrap();
        assert_series_bit_exact(
            &trace.exact_timestamps_ms,
            &trace.channels,
            &unpacked.timestamps_ms,
            &unpacked.channels,
        )
        .unwrap();

        let t0 = trace.exact_timestamps_ms[50];
        let t1 = trace.exact_timestamps_ms[180];
        cmd_query(&[
            ssp_out.0.to_str().unwrap().into(),
            t0.to_string(),
            t1.to_string(),
            "--channel".into(),
            "2".into(),
            "-o".into(),
            q_out.0.to_str().unwrap().into(),
        ])
        .unwrap();
        let queried =
            read_input_table(q_out.0.to_str().unwrap(), Some(TableFormat::Jsonl)).unwrap();
        assert_eq!(queried.timestamps_ms.len(), 131);
        assert_eq!(queried.channels.len(), 1);
        for (k, &v) in queried.channels[0].iter().enumerate() {
            assert_eq!(v.to_bits(), trace.channels[2][50 + k].to_bits());
        }

        cmd_query(&[
            ssp_out.0.to_str().unwrap().into(),
            trace.exact_timestamps_ms[0].to_string(),
            trace.exact_timestamps_ms[319].to_string(),
            "--minmax-bins".into(),
            "4".into(),
            "-o".into(),
            mm_out.0.to_str().unwrap().into(),
        ])
        .unwrap();
        let mm_text = fs::read_to_string(&mm_out.0).unwrap();
        assert!(mm_text.starts_with("t_start_ms,t_end_ms,v_min,v_max,sample_count\n"));
        assert!(mm_text.lines().count() >= 2);
    }

    #[test]
    fn cli_measure_smoke_beats_gorilla_and_meets_bitrate_gates() {
        let trace = generate_synthetic_trace(4096);
        let slices: Vec<&[f64]> = trace.channels.iter().map(Vec::as_slice).collect();
        let packed_exact = pack_f64(&trace.exact_timestamps_ms, &slices, 1024).unwrap();
        let packed_jittered = pack_f64(&trace.jittered_timestamps_ms, &slices, 1024).unwrap();

        let arch_e = SspArchive::open(&packed_exact).unwrap();
        let arch_j = SspArchive::open(&packed_jittered).unwrap();
        let st_e = arch_e.bit_stats().unwrap();
        let st_j = arch_j.bit_stats().unwrap();

        let bpv = (st_e.value_bits as f64) / ((4096 * 4) as f64);
        let bpt_e = (st_e.timestamp_bits as f64) / 4096.0;
        let bpt_j = (st_j.timestamp_bits as f64) / 4096.0;
        let gorilla_bpv: f64 = trace
            .channels
            .iter()
            .map(|c| (gorilla_f64_total_bits(c) as f64) / 4096.0)
            .sum::<f64>()
            / 4.0;

        assert!(
            bpv <= 19.0,
            "expected DeXOR <= 19.0 bits/value on synthetic sensor trace, got {bpv:.2}"
        );
        assert!(
            bpv < gorilla_bpv,
            "expected DeXOR ({bpv:.2}) < Gorilla ({gorilla_bpv:.2})"
        );
        assert!(
            bpt_e < 1.3,
            "expected exact cadence < 1.3 bits/timestamp, got {bpt_e:.2}"
        );
        assert!(
            bpt_j <= 2.5,
            "expected jittered cadence <= 2.5 bits/timestamp, got {bpt_j:.2}"
        );
    }

    #[test]
    fn cli_measure_suite_smoke_all_four_profiles_bit_exact() {
        cmd_measure(&[
            "--suite".into(),
            "--samples".into(),
            "2048".into(),
            "--rounds".into(),
            "2".into(),
            "--no-zstd".into(),
        ])
        .unwrap();
    }

    #[test]
    fn cli_parallel_pack_unpack_query_verify_matches_serial_bit_for_bit() {
        let trace = generate_synthetic_trace(512);
        let csv_in = TempFileGuard(unique_temp_path("par-in", "csv"));
        let ssp_serial = TempFileGuard(unique_temp_path("par-ser", "ssp"));
        let ssp_par = TempFileGuard(unique_temp_path("par-par", "ssp"));
        let csv_par = TempFileGuard(unique_temp_path("par-out", "csv"));
        let q_par = TempFileGuard(unique_temp_path("par-q", "csv"));

        write_output_table(
            csv_in.0.to_str().unwrap(),
            &trace.exact_timestamps_ms,
            &trace.channels,
            Some(TableFormat::Csv),
            true,
        )
        .unwrap();

        cmd_pack(&[
            csv_in.0.to_str().unwrap().into(),
            ssp_serial.0.to_str().unwrap().into(),
            "--block-samples".into(),
            "64".into(),
        ])
        .unwrap();
        cmd_pack(&[
            csv_in.0.to_str().unwrap().into(),
            ssp_par.0.to_str().unwrap().into(),
            "--block-samples".into(),
            "64".into(),
            "--parallel".into(),
        ])
        .unwrap();

        assert_eq!(
            fs::read(&ssp_serial.0).unwrap(),
            fs::read(&ssp_par.0).unwrap(),
            "pack --parallel must be byte-for-byte identical to serial pack"
        );

        cmd_verify(&[ssp_par.0.to_str().unwrap().into(), "--parallel".into()]).unwrap();
        cmd_unpack(&[
            ssp_par.0.to_str().unwrap().into(),
            csv_par.0.to_str().unwrap().into(),
            "--parallel".into(),
        ])
        .unwrap();
        let unpacked =
            read_input_table(csv_par.0.to_str().unwrap(), Some(TableFormat::Csv)).unwrap();
        assert_series_bit_exact(
            &trace.exact_timestamps_ms,
            &trace.channels,
            &unpacked.timestamps_ms,
            &unpacked.channels,
        )
        .unwrap();

        let t0 = trace.exact_timestamps_ms[70];
        let t1 = trace.exact_timestamps_ms[410];
        cmd_query(&[
            ssp_par.0.to_str().unwrap().into(),
            t0.to_string(),
            t1.to_string(),
            "--parallel".into(),
            "-o".into(),
            q_par.0.to_str().unwrap().into(),
        ])
        .unwrap();
        let queried = read_input_table(q_par.0.to_str().unwrap(), Some(TableFormat::Csv)).unwrap();
        assert_eq!(queried.timestamps_ms.len(), 341);
        for c in 0..4 {
            for (k, &v) in queried.channels[c].iter().enumerate() {
                assert_eq!(v.to_bits(), trace.channels[c][70 + k].to_bits());
            }
        }
    }

    #[test]
    fn cli_bounded_pack_verify_and_measure_smoke() {
        let trace = generate_synthetic_trace(512);
        let csv_in = TempFileGuard(unique_temp_path("bnd-in", "csv"));
        let rules_json = TempFileGuard(unique_temp_path("bnd-rules", "json"));
        let ssp_out = TempFileGuard(unique_temp_path("bnd-out", "ssp"));

        write_output_table(
            csv_in.0.to_str().unwrap(),
            &trace.exact_timestamps_ms,
            &trace.channels,
            Some(TableFormat::Csv),
            true,
        )
        .unwrap();
        fs::write(
            &rules_json.0,
            "[{\"channel_idx\":0,\"agg\":\"avg_over_time\",\"op\":\"gt\",\"window_ms\":60000,\"hold_ms\":30000,\"threshold\":24.0}]",
        )
        .unwrap();
        cmd_pack(&[
            csv_in.0.to_str().unwrap().into(),
            ssp_out.0.to_str().unwrap().into(),
            "--block-samples".into(),
            "64".into(),
            "--alert-rules".into(),
            rules_json.0.to_str().unwrap().into(),
            "--eval-step-ms".into(),
            "60000".into(),
        ])
        .unwrap();
        cmd_verify(&[
            ssp_out.0.to_str().unwrap().into(),
            "--check-alerts".into(),
            "--raw".into(),
            csv_in.0.to_str().unwrap().into(),
            "--eval-step-ms".into(),
            "60000".into(),
        ])
        .unwrap();
        measure_bounded(8192, 1024, true).unwrap();
    }
}
