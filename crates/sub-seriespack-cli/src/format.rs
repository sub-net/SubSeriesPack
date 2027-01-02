//! CSV and JSONL tabular readers and writers for `sub-seriespack` CLI.

use std::io::{BufRead, Write};

/// Tabular input/output format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TableFormat {
    Csv,
    Jsonl,
}

impl TableFormat {
    pub fn from_name(name: &str) -> Result<Self, String> {
        match name.to_ascii_lowercase().as_str() {
            "csv" => Ok(Self::Csv),
            "jsonl" | "ndjson" => Ok(Self::Jsonl),
            other => Err(format!(
                "unsupported format '{other}' (expected 'csv' or 'jsonl')"
            )),
        }
    }

    pub fn infer_from_path(path: &str) -> Self {
        let lower = path.to_ascii_lowercase();
        if lower.ends_with(".jsonl") || lower.ends_with(".ndjson") {
            Self::Jsonl
        } else {
            Self::Csv
        }
    }
}

/// Column-major parsed time-series table.
#[derive(Debug, Clone)]
pub struct SeriesTable {
    pub timestamps_ms: Vec<i64>,
    pub channels: Vec<Vec<f64>>,
}

/// Parse a CSV or JSONL stream into a column-major [`SeriesTable`].
///
/// - CSV format: optional header line (`timestamp_ms,ch0,ch1,...`), followed by rows of
///   `<i64_utc_ms>,<f64>[,<f64>...]`.
/// - JSONL format: one JSON object per line, supporting:
///   - `{"timestamp_ms": 1735689600000, "values": [21.4, 55.2]}`
///   - `{"ts": 1735689600000, "values": [21.4, 55.2]}`
///   - `{"timestamp_ms": 1735689600000, "value": 21.4}` (or `"v"`)
pub fn read_table<R: BufRead>(reader: R, format: TableFormat) -> Result<SeriesTable, String> {
    match format {
        TableFormat::Csv => read_csv(reader),
        TableFormat::Jsonl => read_jsonl(reader),
    }
}

/// Write a column-major [`SeriesTable`] as CSV or JSONL.
pub fn write_table<W: Write>(
    mut writer: W,
    timestamps_ms: &[i64],
    channels: &[Vec<f64>],
    format: TableFormat,
    with_header: bool,
) -> Result<(), String> {
    if channels.is_empty() {
        return Err("cannot write table with 0 channels".into());
    }
    let n = timestamps_ms.len();
    for (ci, ch) in channels.iter().enumerate() {
        if ch.len() != n {
            return Err(format!(
                "channel {ci} length ({}) does not match timestamps length ({n})",
                ch.len()
            ));
        }
    }

    match format {
        TableFormat::Csv => {
            if with_header {
                write!(writer, "timestamp_ms").map_err(|e| e.to_string())?;
                for ci in 0..channels.len() {
                    write!(writer, ",ch{ci}").map_err(|e| e.to_string())?;
                }
                writeln!(writer).map_err(|e| e.to_string())?;
            }
            for i in 0..n {
                write!(writer, "{}", timestamps_ms[i]).map_err(|e| e.to_string())?;
                for ch in channels {
                    write!(writer, ",").map_err(|e| e.to_string())?;
                    write_f64_csv(&mut writer, ch[i]).map_err(|e| e.to_string())?;
                }
                writeln!(writer).map_err(|e| e.to_string())?;
            }
        }
        TableFormat::Jsonl => {
            for i in 0..n {
                write!(
                    writer,
                    "{{\"timestamp_ms\":{},\"values\":[",
                    timestamps_ms[i]
                )
                .map_err(|e| e.to_string())?;
                for (ci, ch) in channels.iter().enumerate() {
                    if ci > 0 {
                        write!(writer, ",").map_err(|e| e.to_string())?;
                    }
                    write_f64_json(&mut writer, ch[i]).map_err(|e| e.to_string())?;
                }
                writeln!(writer, "]}}").map_err(|e| e.to_string())?;
            }
        }
    }
    Ok(())
}

fn write_f64_csv<W: Write>(writer: &mut W, v: f64) -> std::io::Result<()> {
    if v.is_nan() {
        writer.write_all(b"NaN")
    } else if v.is_infinite() {
        if v.is_sign_negative() {
            writer.write_all(b"-inf")
        } else {
            writer.write_all(b"inf")
        }
    } else if v == 0.0 && v.is_sign_negative() {
        writer.write_all(b"-0.0")
    } else {
        write!(writer, "{v}")
    }
}

pub(crate) fn write_f64_json<W: Write>(writer: &mut W, v: f64) -> std::io::Result<()> {
    if v.is_nan() {
        writer.write_all(b"\"NaN\"")
    } else if v.is_infinite() {
        if v.is_sign_negative() {
            writer.write_all(b"\"-Infinity\"")
        } else {
            writer.write_all(b"\"Infinity\"")
        }
    } else if v == 0.0 && v.is_sign_negative() {
        writer.write_all(b"-0.0")
    } else {
        write!(writer, "{v}")
    }
}

fn parse_f64_token(tok: &str) -> Result<f64, String> {
    let s = tok.trim().trim_matches('"');
    match s {
        "NaN" | "nan" | "NAN" => Ok(f64::NAN),
        "inf" | "Inf" | "INF" | "Infinity" | "+inf" | "+Infinity" => Ok(f64::INFINITY),
        "-inf" | "-Inf" | "-INF" | "-Infinity" => Ok(f64::NEG_INFINITY),
        "-0" | "-0.0" => Ok(-0.0),
        other => other
            .parse::<f64>()
            .map_err(|_| format!("invalid float value '{other}'")),
    }
}

fn read_csv<R: BufRead>(reader: R) -> Result<SeriesTable, String> {
    let mut timestamps_ms = Vec::new();
    let mut channels: Vec<Vec<f64>> = Vec::new();
    let mut saw_first_nonempty = false;

    for (line_idx, line_res) in reader.lines().enumerate() {
        let line_no = line_idx + 1;
        let raw = line_res.map_err(|e| format!("line {line_no}: {e}"))?;
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = trimmed.split(',').map(str::trim).collect();
        if parts.len() < 2 {
            return Err(format!(
                "CSV line {line_no}: expected at least 2 columns (timestamp_ms,value), found {}",
                parts.len()
            ));
        }

        if !saw_first_nonempty {
            saw_first_nonempty = true;
            if parts[0].parse::<i64>().is_err() {
                continue;
            }
        }

        let ts: i64 = parts[0]
            .parse()
            .map_err(|_| format!("CSV line {line_no}: invalid i64 timestamp '{}'", parts[0]))?;
        let n_ch = parts.len() - 1;
        if channels.is_empty() {
            channels = (0..n_ch).map(|_| Vec::new()).collect();
        } else if channels.len() != n_ch {
            return Err(format!(
                "CSV line {line_no}: expected {} value columns, found {n_ch}",
                channels.len()
            ));
        }

        timestamps_ms.push(ts);
        for (ci, tok) in parts[1..].iter().enumerate() {
            let v = parse_f64_token(tok).map_err(|e| format!("CSV line {line_no}: {e}"))?;
            channels[ci].push(v);
        }
    }

    if timestamps_ms.is_empty() {
        return Err("CSV input contains no data rows".into());
    }

    Ok(SeriesTable {
        timestamps_ms,
        channels,
    })
}

fn read_jsonl<R: BufRead>(reader: R) -> Result<SeriesTable, String> {
    let mut timestamps_ms = Vec::new();
    let mut channels: Vec<Vec<f64>> = Vec::new();

    for (line_idx, line_res) in reader.lines().enumerate() {
        let line_no = line_idx + 1;
        let raw = line_res.map_err(|e| format!("line {line_no}: {e}"))?;
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        let (ts, vals) =
            parse_jsonl_row(trimmed).map_err(|e| format!("JSONL line {line_no}: {e}"))?;
        if vals.is_empty() {
            return Err(format!("JSONL line {line_no}: empty values array"));
        }
        if channels.is_empty() {
            channels = (0..vals.len()).map(|_| Vec::new()).collect();
        } else if channels.len() != vals.len() {
            return Err(format!(
                "JSONL line {line_no}: expected {} channels, found {}",
                channels.len(),
                vals.len()
            ));
        }
        timestamps_ms.push(ts);
        for (ci, v) in vals.into_iter().enumerate() {
            channels[ci].push(v);
        }
    }

    if timestamps_ms.is_empty() {
        return Err("JSONL input contains no data rows".into());
    }

    Ok(SeriesTable {
        timestamps_ms,
        channels,
    })
}

/// Minimal, strict, dependency-free JSONL object parser for `{timestamp_ms|ts, values|value|v}`.
fn parse_jsonl_row(line: &str) -> Result<(i64, Vec<f64>), String> {
    let bytes = line.as_bytes();
    let mut i = skip_ws(bytes, 0);
    if i >= bytes.len() || bytes[i] != b'{' {
        return Err("expected '{'".into());
    }
    i += 1;

    let mut ts: Option<i64> = None;
    let mut vals: Option<Vec<f64>> = None;

    loop {
        i = skip_ws(bytes, i);
        if i >= bytes.len() {
            return Err("unterminated JSON object".into());
        }
        if bytes[i] == b'}' {
            break;
        }
        let (key, next_i) = parse_json_string(bytes, i)?;
        i = skip_ws(bytes, next_i);
        if i >= bytes.len() || bytes[i] != b':' {
            return Err(format!("expected ':' after key '{key}'"));
        }
        i = skip_ws(bytes, i + 1);

        match key.as_str() {
            "timestamp_ms" | "ts" | "t" => {
                let (tok, next_i) = parse_json_scalar(bytes, i)?;
                let parsed: i64 = tok
                    .parse()
                    .map_err(|_| format!("invalid integer timestamp '{tok}'"))?;
                ts = Some(parsed);
                i = next_i;
            }
            "values" => {
                if i >= bytes.len() || bytes[i] != b'[' {
                    return Err("expected '[' for 'values'".into());
                }
                i += 1;
                let mut row = Vec::new();
                loop {
                    i = skip_ws(bytes, i);
                    if i >= bytes.len() {
                        return Err("unterminated 'values' array".into());
                    }
                    if bytes[i] == b']' {
                        i += 1;
                        break;
                    }
                    let (v, next_i) = parse_json_number_or_special(bytes, i)?;
                    row.push(v);
                    i = skip_ws(bytes, next_i);
                    if i < bytes.len() && bytes[i] == b',' {
                        i += 1;
                    } else if i < bytes.len() && bytes[i] == b']' {
                        i += 1;
                        break;
                    } else {
                        return Err("expected ',' or ']' in 'values' array".into());
                    }
                }
                vals = Some(row);
            }
            "value" | "v" => {
                let (v, next_i) = parse_json_number_or_special(bytes, i)?;
                vals = Some(vec![v]);
                i = next_i;
            }
            _ => {
                i = skip_json_value(bytes, i)?;
            }
        }

        i = skip_ws(bytes, i);
        if i < bytes.len() && bytes[i] == b',' {
            i += 1;
        } else if i < bytes.len() && bytes[i] == b'}' {
            break;
        } else {
            return Err("expected ',' or '}' in JSON object".into());
        }
    }

    let ts = ts.ok_or_else(|| "missing 'timestamp_ms' (or 'ts') field".to_string())?;
    let vals = vals.ok_or_else(|| "missing 'values' (or 'value') field".to_string())?;
    Ok((ts, vals))
}

fn skip_ws(b: &[u8], mut i: usize) -> usize {
    while i < b.len() && matches!(b[i], b' ' | b'\t' | b'\r' | b'\n') {
        i += 1;
    }
    i
}

fn parse_json_string(b: &[u8], i: usize) -> Result<(String, usize), String> {
    if i >= b.len() || b[i] != b'"' {
        return Err("expected '\"'".into());
    }
    let mut out = Vec::new();
    let mut idx = i + 1;
    while idx < b.len() {
        let ch = b[idx];
        if ch == b'"' {
            let s = String::from_utf8(out).map_err(|e| format!("invalid UTF-8 in JSON string: {e}"))?;
            return Ok((s, idx + 1));
        }
        if ch == b'\\' {
            idx += 1;
            if idx >= b.len() {
                return Err("unterminated escape sequence".into());
            }
            out.push(b[idx]);
        } else {
            out.push(ch);
        }
        idx += 1;
    }
    Err("unterminated JSON string".into())
}

fn parse_json_scalar(b: &[u8], i: usize) -> Result<(&str, usize), String> {
    let start = i;
    let mut idx = i;
    while idx < b.len() && !matches!(b[idx], b',' | b'}' | b']' | b' ' | b'\t' | b'\r' | b'\n') {
        idx += 1;
    }
    if idx == start {
        return Err("expected scalar token".into());
    }
    let s = std::str::from_utf8(&b[start..idx]).map_err(|e| e.to_string())?;
    Ok((s, idx))
}

fn parse_json_number_or_special(b: &[u8], i: usize) -> Result<(f64, usize), String> {
    if i < b.len() && b[i] == b'"' {
        let (s, next_i) = parse_json_string(b, i)?;
        let v = parse_f64_token(&s)?;
        Ok((v, next_i))
    } else {
        let (s, next_i) = parse_json_scalar(b, i)?;
        let v = parse_f64_token(s)?;
        Ok((v, next_i))
    }
}

fn skip_json_value(b: &[u8], i: usize) -> Result<usize, String> {
    if i >= b.len() {
        return Err("unexpected end of JSON value".into());
    }
    match b[i] {
        b'"' => Ok(parse_json_string(b, i)?.1),
        b'[' | b'{' => {
            let mut depth = 0usize;
            let mut idx = i;
            let mut in_str = false;
            while idx < b.len() {
                match b[idx] {
                    b'"' => in_str = !in_str,
                    b'\\' if in_str => idx += 1,
                    b'[' | b'{' if !in_str => depth += 1,
                    b']' | b'}' if !in_str => {
                        depth -= 1;
                        if depth == 0 {
                            return Ok(idx + 1);
                        }
                    }
                    _ => {}
                }
                idx += 1;
            }
            Err("unterminated nested JSON value".into())
        }
        _ => Ok(parse_json_scalar(b, i)?.1),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn csv_roundtrip_preserves_multichannel_and_special_floats() {
        let input = "timestamp_ms,temp_c,rh_pct\n\
                     1735689600000,21.45,55.2\n\
                     1735689660000,-0.0,inf\n\
                     1735689720000,NaN,-inf\n";
        let tbl = read_table(Cursor::new(input.as_bytes()), TableFormat::Csv).unwrap();
        assert_eq!(
            tbl.timestamps_ms,
            vec![1735689600000, 1735689660000, 1735689720000]
        );
        assert_eq!(tbl.channels.len(), 2);
        assert_eq!(tbl.channels[0][0], 21.45);
        assert_eq!(tbl.channels[0][1].to_bits(), (-0.0f64).to_bits());
        assert!(tbl.channels[0][2].is_nan());
        assert_eq!(tbl.channels[1][1], f64::INFINITY);
        assert_eq!(tbl.channels[1][2], f64::NEG_INFINITY);

        let mut buf = Vec::new();
        write_table(
            &mut buf,
            &tbl.timestamps_ms,
            &tbl.channels,
            TableFormat::Csv,
            true,
        )
        .unwrap();
        let reparsed = read_table(Cursor::new(buf), TableFormat::Csv).unwrap();
        assert_eq!(reparsed.timestamps_ms, tbl.timestamps_ms);
        assert_eq!(
            reparsed.channels[0][0].to_bits(),
            tbl.channels[0][0].to_bits()
        );
        assert_eq!(reparsed.channels[0][1].to_bits(), (-0.0f64).to_bits());
        assert!(reparsed.channels[0][2].is_nan());
    }

    #[test]
    fn jsonl_roundtrip_works() {
        let input = "{\"timestamp_ms\":1735689600000,\"values\":[21.4,6.235]}\n\
                     {\"ts\":1735689660000,\"values\":[21.5,6.234],\"extra\":{\"ok\":true}}\n";
        let tbl = read_table(Cursor::new(input.as_bytes()), TableFormat::Jsonl).unwrap();
        assert_eq!(tbl.timestamps_ms, vec![1735689600000, 1735689660000]);
        assert_eq!(tbl.channels[0], vec![21.4, 21.5]);
        assert_eq!(tbl.channels[1], vec![6.235, 6.234]);

        let mut buf = Vec::new();
        write_table(
            &mut buf,
            &tbl.timestamps_ms,
            &tbl.channels,
            TableFormat::Jsonl,
            false,
        )
        .unwrap();
        let reparsed = read_table(Cursor::new(buf), TableFormat::Jsonl).unwrap();
        assert_eq!(reparsed.timestamps_ms, tbl.timestamps_ms);
        assert_eq!(reparsed.channels, tbl.channels);
    }
}
