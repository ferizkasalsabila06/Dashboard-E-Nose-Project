use std::env;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

struct CsvSignal {
    time_s: Vec<f64>,
    raw: Vec<f64>,
    py_filtered: Vec<f64>,
}

fn read_python_csv(path: &Path) -> Result<CsvSignal, String> {
    let file = File::open(path).map_err(|e| format!("Gagal membuka {}: {}", path.display(), e))?;
    let reader = BufReader::new(file);
    let mut lines = reader.lines();
    let header = lines
        .next()
        .ok_or_else(|| "CSV kosong".to_string())?
        .map_err(|e| e.to_string())?;

    let cols: Vec<&str> = header.split(',').map(|s| s.trim()).collect();
    let idx_t = cols.iter().position(|&c| c == "time_s").unwrap_or(0);
    let idx_raw = cols.iter().position(|&c| c == "raw").unwrap_or(1);
    let idx_py = cols.iter().position(|&c| c == "python_filtered").unwrap_or(cols.len().saturating_sub(1));

    let mut time_s = Vec::new();
    let mut raw = Vec::new();
    let mut py_filtered = Vec::new();

    for line_res in lines {
        let line = line_res.map_err(|e| e.to_string())?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let parts: Vec<&str> = trimmed.split(',').collect();
        if parts.len() <= idx_py.max(idx_raw).max(idx_t) {
            continue;
        }
        if let (Ok(t), Ok(r), Ok(p)) = (
            parts[idx_t].trim().parse::<f64>(),
            parts[idx_raw].trim().parse::<f64>(),
            parts[idx_py].trim().parse::<f64>(),
        ) {
            time_s.push(t);
            raw.push(r);
            py_filtered.push(p);
        }
    }
    Ok(CsvSignal { time_s, raw, py_filtered })
}

fn extract_json_number(json_text: &str, key: &str) -> Option<f64> {
    let needle = format!("\"{}\"", key);
    let pos = json_text.find(&needle)?;
    let rest = &json_text[pos + needle.len()..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start();
    let end = after
        .find(|c: char| !(c.is_ascii_digit() || c == '.' || c == '-' || c == 'e' || c == 'E' || c == '+'))
        .unwrap_or(after.len());
    after[..end].parse::<f64>().ok()
}

fn extract_json_string(json_text: &str, key: &str) -> Option<String> {
    let needle = format!("\"{}\"", key);
    let pos = json_text.find(&needle)?;
    let rest = &json_text[pos + needle.len()..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start();
    if !after.starts_with('"') {
        return None;
    }
    let inner = &after[1..];
    let end = inner.find('"')?;
    Some(inner[..end].to_string())
}

/// 5-tap symmetric Gaussian-weighted refinement + impulse outlier clamp.
fn rust_smooth_and_despike(sig: &[f64]) -> Vec<f64> {
    let n = sig.len();
    if n < 5 {
        return sig.to_vec();
    }
    let mut despiked = sig.to_vec();
    let mut win = [0.0f64; 5];
    for i in 0..n {
        for k in 0..5 {
            let idx = (i as isize + k as isize - 2).clamp(0, (n - 1) as isize) as usize;
            win[k] = sig[idx];
        }
        let mut sorted = win;
        sorted.sort_by(|a, b| a.total_cmp(b));
        let med = sorted[2];
        let mut devs = [0.0f64; 5];
        for k in 0..5 {
            devs[k] = (sorted[k] - med).abs();
        }
        devs.sort_by(|a, b| a.total_cmp(b));
        let mad = devs[2].max(1e-9);
        if 0.6745 * (sig[i] - med).abs() / mad > 4.0 {
            despiked[i] = med;
        }
    }

    // Weighted [1, 4, 6, 4, 1] / 16 zero-phase binomial smoothing
    let weights = [1.0, 4.0, 6.0, 4.0, 1.0];
    let mut out = vec![0.0f64; n];
    for i in 0..n {
        let mut acc = 0.0;
        for (k, &w) in weights.iter().enumerate() {
            let idx = (i as isize + k as isize - 2).clamp(0, (n - 1) as isize) as usize;
            acc += despiked[idx] * w;
        }
        out[i] = acc / 16.0;
    }
    out
}

fn minmax_normalize(sig: &[f64]) -> Vec<f64> {
    if sig.is_empty() {
        return Vec::new();
    }
    let min_v = sig.iter().copied().fold(f64::INFINITY, f64::min);
    let max_v = sig.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let span = (max_v - min_v).max(1e-12);
    sig.iter().map(|&v| (v - min_v) / span).collect()
}

struct Stats {
    min: f64,
    max: f64,
    mean: f64,
    std: f64,
    rms: f64,
    energy: f64,
    auc: f64,
    peak_time_s: f64,
    snr_db: f64,
}

fn compute_stats(time_s: &[f64], raw: &[f64], opt: &[f64]) -> Stats {
    let n = opt.len().max(1);
    let min = opt.iter().copied().fold(f64::INFINITY, f64::min);
    let max = opt.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mean = opt.iter().sum::<f64>() / (n as f64);
    let var = opt.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / (n as f64);
    let std = var.sqrt();
    let energy = opt.iter().map(|&v| v * v).sum::<f64>();
    let rms = (energy / (n as f64)).sqrt();

    let mut auc = 0.0;
    for i in 1..opt.len() {
        let dt = (time_s[i] - time_s[i - 1]).abs();
        auc += 0.5 * (opt[i].abs() + opt[i - 1].abs()) * dt;
    }

    let mut peak_idx = 0usize;
    let mut peak_abs = -1.0f64;
    for (i, &v) in opt.iter().enumerate() {
        if v.abs() > peak_abs {
            peak_abs = v.abs();
            peak_idx = i;
        }
    }
    let peak_time_s = *time_s.get(peak_idx).unwrap_or(&0.0);

    let raw_mean = raw.iter().sum::<f64>() / (n as f64);
    let resid_var = raw
        .iter()
        .zip(opt.iter())
        .map(|(&r, &o)| ((r - raw_mean) - (o - mean)).powi(2))
        .sum::<f64>()
        / (n as f64);
    let snr_db = 10.0 * (var.max(1e-12) / resid_var.max(1e-12)).log10();

    Stats {
        min,
        max,
        mean,
        std,
        rms,
        energy,
        auc,
        peak_time_s,
        snr_db,
    }
}

fn optimize_dataset_dir(dir: &Path) -> Result<(String, f64, f64, f64), String> {
    let py_csv = dir.join("python_processed.csv");
    let py_json_path = dir.join("python_summary.json");
    if !py_csv.exists() {
        return Err(format!("File tidak ditemukan: {}", py_csv.display()));
    }

    let sig = read_python_csv(&py_csv)?;
    let py_json = fs::read_to_string(&py_json_path).unwrap_or_default();
    let dataset_id = extract_json_string(&py_json, "dataset_id")
        .unwrap_or_else(|| dir.file_name().unwrap_or_default().to_string_lossy().to_string());
    let python_ms = extract_json_number(&py_json, "python_ms").unwrap_or(0.0);

    // Benchmark Rust optimization over 20 repeats for accurate timing
    let iters = 20usize;
    let t0 = Instant::now();
    let mut rust_opt = Vec::new();
    let mut rust_norm = Vec::new();
    for _ in 0..iters {
        rust_opt = rust_smooth_and_despike(&sig.py_filtered);
        rust_norm = minmax_normalize(&rust_opt);
    }
    let elapsed_ms = (t0.elapsed().as_secs_f64() * 1000.0) / (iters as f64);
    let stats = compute_stats(&sig.time_s, &sig.raw, &rust_opt);

    let out_csv = dir.join("rust_optimized.csv");
    {
        let f = File::create(&out_csv).map_err(|e| e.to_string())?;
        let mut w = BufWriter::new(f);
        writeln!(w, "time_s,raw,python_filtered,rust_optimized,rust_normalized").map_err(|e| e.to_string())?;
        for i in 0..sig.time_s.len() {
            writeln!(
                w,
                "{:.4},{:.6},{:.6},{:.6},{:.6}",
                sig.time_s[i], sig.raw[i], sig.py_filtered[i], rust_opt[i], rust_norm[i]
            )
            .map_err(|e| e.to_string())?;
        }
    }

    let speedup = if elapsed_ms > 1e-6 && python_ms > 0.0 {
        python_ms / elapsed_ms
    } else {
        1.0
    };

    let out_json = dir.join("rust_optimized.json");
    let json_body = format!(
        "{{\n  \"dataset_id\": \"{}\",\n  \"samples\": {},\n  \"optimization_method\": \"Rust 5-tap MAD Despike + Binomial [1,4,6,4,1]/16 Zero-Phase Smoothing + Min-Max [0,1] Normalization\",\n  \"python_ms\": {:.4},\n  \"rust_ms\": {:.4},\n  \"speedup\": {:.2},\n  \"stats\": {{\n    \"min\": {:.6},\n    \"max\": {:.6},\n    \"mean\": {:.6},\n    \"std\": {:.6},\n    \"rms\": {:.6},\n    \"energy\": {:.6},\n    \"auc\": {:.6},\n    \"peak_time_s\": {:.4},\n    \"snr_db\": {:.2}\n  }}\n}}\n",
        dataset_id,
        sig.time_s.len(),
        python_ms,
        elapsed_ms,
        speedup,
        stats.min,
        stats.max,
        stats.mean,
        stats.std,
        stats.rms,
        stats.energy,
        stats.auc,
        stats.peak_time_s,
        stats.snr_db
    );
    fs::write(&out_json, json_body).map_err(|e| e.to_string())?;
    Ok((dataset_id, python_ms, elapsed_ms, speedup))
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let outputs_root = if args.len() > 1 {
        PathBuf::from(&args[1])
    } else {
        PathBuf::from("outputs")
    };

    if !outputs_root.exists() {
        eprintln!("Folder outputs tidak ditemukan: {}", outputs_root.display());
        std::process::exit(1);
    }

    let mut dirs: Vec<PathBuf> = fs::read_dir(&outputs_root)
        .expect("Gagal membaca folder outputs")
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.is_dir() && p.join("python_processed.csv").exists())
        .collect();
    dirs.sort();

    if dirs.is_empty() {
        eprintln!("Tidak ada subfolder dataset dengan python_processed.csv di {}", outputs_root.display());
        std::process::exit(1);
    }

    println!("=== Rust Optimizer: Memproses {} dataset dari {} ===", dirs.len(), outputs_root.display());
    for d in &dirs {
        match optimize_dataset_dir(d) {
            Ok((id, py_ms, ru_ms, sp)) => {
                println!(
                    "[RUST OK] {:24} | Python={:7.3} ms | Rust={:6.4} ms | Speedup={:6.1}x -> rust_optimized.csv/json",
                    id, py_ms, ru_ms, sp
                );
            }
            Err(e) => {
                eprintln!("[RUST ERR] {}: {}", d.display(), e);
                std::process::exit(1);
            }
        }
    }
}
