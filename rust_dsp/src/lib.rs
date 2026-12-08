use std::f64::consts::PI;
use std::slice;
use std::time::Instant;

/// Helper: reflect index at signal boundaries for zero-phase padding.
#[inline]
fn reflect_index(idx: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let mut i = idx;
    let max_i = (len - 1) as isize;
    while i < 0 || i > max_i {
        if i < 0 {
            i = -i;
        }
        if i > max_i {
            i = 2 * max_i - i;
        }
    }
    i as usize
}

/// Sliding median + MAD despiker for impulse spikes and negative dropouts.
#[no_mangle]
pub unsafe extern "C" fn dsp_median_despike(
    input_ptr: *const f64,
    len: usize,
    window: usize,
    z_thresh: f64,
    output_ptr: *mut f64,
) -> usize {
    if input_ptr.is_null() || output_ptr.is_null() || len == 0 {
        return 0;
    }
    let input = slice::from_raw_parts(input_ptr, len);
    let output = slice::from_raw_parts_mut(output_ptr, len);
    let half = (window.max(3) | 1) / 2;
    let mut buf = Vec::with_capacity(2 * half + 1);
    let mut dev = Vec::with_capacity(2 * half + 1);
    let mut spikes = 0usize;

    for i in 0..len {
        buf.clear();
        let lo = i.saturating_sub(half);
        let hi = (i + half + 1).min(len);
        buf.extend_from_slice(&input[lo..hi]);
        buf.sort_by(|a, b| a.total_cmp(b));
        let blen = buf.len();
        let med = if blen % 2 == 1 {
            buf[blen / 2]
        } else {
            0.5 * (buf[blen / 2 - 1] + buf[blen / 2])
        };

        dev.clear();
        for &v in &buf {
            dev.push((v - med).abs());
        }
        dev.sort_by(|a, b| a.total_cmp(b));
        let dlen = dev.len();
        let mad_raw = if dlen % 2 == 1 {
            dev[dlen / 2]
        } else {
            0.5 * (dev[dlen / 2 - 1] + dev[dlen / 2])
        };
        let mad = mad_raw.max(1e-9);
        let z = 0.6745 * (input[i] - med).abs() / mad;
        if z > z_thresh {
            output[i] = med;
            spikes += 1;
        } else {
            output[i] = input[i];
        }
    }
    spikes
}

/// Centered moving-average filter with edge replication.
#[no_mangle]
pub unsafe extern "C" fn dsp_moving_average(
    input_ptr: *const f64,
    len: usize,
    window: usize,
    output_ptr: *mut f64,
) {
    if input_ptr.is_null() || output_ptr.is_null() || len == 0 {
        return;
    }
    let input = slice::from_raw_parts(input_ptr, len);
    let output = slice::from_raw_parts_mut(output_ptr, len);
    let w = window.max(1);
    let half_l = (w - 1) / 2;
    let half_r = w / 2;

    for i in 0..len {
        let mut sum = 0.0;
        let start = i as isize - half_l as isize;
        let end = i as isize + half_r as isize;
        for j in start..=end {
            let jj = j.clamp(0, (len - 1) as isize) as usize;
            sum += input[jj];
        }
        output[i] = sum / (w as f64);
    }
}

/// Direct FIR convolution ("same" length) with boundary replication.
#[no_mangle]
pub unsafe extern "C" fn dsp_fir_convolve(
    input_ptr: *const f64,
    len: usize,
    kernel_ptr: *const f64,
    klen: usize,
    output_ptr: *mut f64,
) {
    if input_ptr.is_null() || kernel_ptr.is_null() || output_ptr.is_null() || len == 0 || klen == 0 {
        return;
    }
    let input = slice::from_raw_parts(input_ptr, len);
    let kernel = slice::from_raw_parts(kernel_ptr, klen);
    let output = slice::from_raw_parts_mut(output_ptr, len);
    let half = (klen / 2) as isize;

    for i in 0..len {
        let mut acc = 0.0;
        for k in 0..klen {
            let idx = (i as isize + half - k as isize).clamp(0, (len - 1) as isize) as usize;
            acc += input[idx] * kernel[k];
        }
        output[i] = acc;
    }
}

/// Apply cascaded biquad sections (SOS): each section = [b0, b1, b2, a1, a2] (normalized a0=1).
fn apply_sos_forward(input: &[f64], sos: &[f64], n_sections: usize, output: &mut [f64]) {
    output.copy_from_slice(input);
    for s in 0..n_sections {
        let c = &sos[s * 5..(s + 1) * 5];
        let (b0, b1, b2, a1, a2) = (c[0], c[1], c[2], c[3], c[4]);
        let mut z1 = 0.0f64;
        let mut z2 = 0.0f64;
        // Initialize steady-state state for DC matching x[0]
        let dc_den = 1.0 + a1 + a2;
        if dc_den.abs() > 1e-12 {
            let dc_gain = (b0 + b1 + b2) / dc_den;
            let x0 = output[0];
            let y0 = dc_gain * x0;
            z2 = b2 * x0 - a2 * y0;
            z1 = b1 * x0 - a1 * y0 + z2;
        }
        for sample in output.iter_mut() {
            let x = *sample;
            let y = b0 * x + z1;
            z1 = b1 * x - a1 * y + z2;
            z2 = b2 * x - a2 * y;
            *sample = y;
        }
    }
}

/// Causal SOS IIR filter exported to C ABI.
#[no_mangle]
pub unsafe extern "C" fn dsp_iir_biquad(
    input_ptr: *const f64,
    len: usize,
    sos_ptr: *const f64,
    n_sections: usize,
    output_ptr: *mut f64,
) {
    if input_ptr.is_null() || sos_ptr.is_null() || output_ptr.is_null() || len == 0 || n_sections == 0 {
        return;
    }
    let input = slice::from_raw_parts(input_ptr, len);
    let sos = slice::from_raw_parts(sos_ptr, n_sections * 5);
    let output = slice::from_raw_parts_mut(output_ptr, len);
    apply_sos_forward(input, sos, n_sections, output);
}

/// Zero-phase forward-backward SOS IIR filter (`filtfilt`) with odd reflection padding.
#[no_mangle]
pub unsafe extern "C" fn dsp_filtfilt_biquad(
    input_ptr: *const f64,
    len: usize,
    sos_ptr: *const f64,
    n_sections: usize,
    padlen: usize,
    output_ptr: *mut f64,
) {
    if input_ptr.is_null() || sos_ptr.is_null() || output_ptr.is_null() || len == 0 || n_sections == 0 {
        return;
    }
    let input = slice::from_raw_parts(input_ptr, len);
    let sos = slice::from_raw_parts(sos_ptr, n_sections * 5);
    let output = slice::from_raw_parts_mut(output_ptr, len);

    let pad = padlen.min(len.saturating_sub(1));
    let total = len + 2 * pad;
    let mut ext = Vec::with_capacity(total);
    // Odd reflection padding at left
    for i in (1..=pad).rev() {
        let idx = reflect_index(i as isize, len);
        ext.push(2.0 * input[0] - input[idx]);
    }
    ext.extend_from_slice(input);
    // Odd reflection padding at right
    for i in 1..=pad {
        let idx = reflect_index((len - 1) as isize - i as isize, len);
        ext.push(2.0 * input[len - 1] - input[idx]);
    }

    let mut fwd = vec![0.0; total];
    apply_sos_forward(&ext, sos, n_sections, &mut fwd);
    fwd.reverse();
    let mut bwd = vec![0.0; total];
    apply_sos_forward(&fwd, sos, n_sections, &mut bwd);
    bwd.reverse();

    output.copy_from_slice(&bwd[pad..pad + len]);
}

/// Dynamic first-order inverse sensor compensation: y[n] = x[n] + tau * dx/dt.
#[no_mangle]
pub unsafe extern "C" fn dsp_dynamic_compensate(
    input_ptr: *const f64,
    len: usize,
    tau_sec: f64,
    fs_hz: f64,
    output_ptr: *mut f64,
) {
    if input_ptr.is_null() || output_ptr.is_null() || len == 0 {
        return;
    }
    let input = slice::from_raw_parts(input_ptr, len);
    let output = slice::from_raw_parts_mut(output_ptr, len);
    if len < 3 {
        output.copy_from_slice(input);
        return;
    }
    let gain = tau_sec * fs_hz;
    output[0] = input[0] + gain * (input[1] - input[0]);
    for i in 1..len - 1 {
        let dx = 0.5 * (input[i + 1] - input[i - 1]);
        output[i] = input[i] + gain * dx;
    }
    output[len - 1] = input[len - 1] + gain * (input[len - 1] - input[len - 2]);
}

/// Normalized cross-correlation (matched filter) between signal and template.
#[no_mangle]
pub unsafe extern "C" fn dsp_cross_correlate(
    sig_ptr: *const f64,
    len: usize,
    tmpl_ptr: *const f64,
    tlen: usize,
    output_ptr: *mut f64,
) {
    if sig_ptr.is_null() || tmpl_ptr.is_null() || output_ptr.is_null() || len == 0 || tlen == 0 {
        return;
    }
    let sig = slice::from_raw_parts(sig_ptr, len);
    let tmpl = slice::from_raw_parts(tmpl_ptr, tlen);
    let output = slice::from_raw_parts_mut(output_ptr, len);

    let t_mean = tmpl.iter().sum::<f64>() / (tlen as f64);
    let t_norm: f64 = tmpl.iter().map(|&v| (v - t_mean).powi(2)).sum::<f64>().sqrt().max(1e-12);
    let half = (tlen / 2) as isize;

    for i in 0..len {
        let mut s_sum = 0.0;
        for k in 0..tlen {
            let idx = (i as isize - half + k as isize).clamp(0, (len - 1) as isize) as usize;
            s_sum += sig[idx];
        }
        let s_mean = s_sum / (tlen as f64);
        let mut num = 0.0;
        let mut s_sq = 0.0;
        for k in 0..tlen {
            let idx = (i as isize - half + k as isize).clamp(0, (len - 1) as isize) as usize;
            let ds = sig[idx] - s_mean;
            let dt = tmpl[k] - t_mean;
            num += ds * dt;
            s_sq += ds * ds;
        }
        let den = (s_sq.sqrt() * t_norm).max(1e-12);
        output[i] = num / den;
    }
}

/// Iterative Radix-2 Cooley-Tukey FFT on real input (zero-padded to `nfft`, power of 2).
/// window_type: 0=rect, 1=hann, 2=hamming, 3=blackman.
/// out_mag must have length `nfft / 2 + 1`.
#[no_mangle]
pub unsafe extern "C" fn dsp_fft_magnitude(
    input_ptr: *const f64,
    len: usize,
    nfft: usize,
    window_type: usize,
    out_mag_ptr: *mut f64,
) {
    if input_ptr.is_null() || out_mag_ptr.is_null() || len == 0 || !nfft.is_power_of_two() || nfft < 2 {
        return;
    }
    let input = slice::from_raw_parts(input_ptr, len);
    let out_mag = slice::from_raw_parts_mut(out_mag_ptr, nfft / 2 + 1);

    let mut re = vec![0.0f64; nfft];
    let mut im = vec![0.0f64; nfft];
    let mut w_sum = 0.0f64;
    let denom = (len.saturating_sub(1)).max(1) as f64;
    for i in 0..len.min(nfft) {
        let x = i as f64 / denom;
        let w = match window_type {
            1 => 0.5 * (1.0 - (2.0 * PI * x).cos()),                                      // Hann
            2 => 0.54 - 0.46 * (2.0 * PI * x).cos(),                                      // Hamming
            3 => 0.42 - 0.5 * (2.0 * PI * x).cos() + 0.08 * (4.0 * PI * x).cos(),         // Blackman
            _ => 1.0,                                                                     // Rect
        };
        re[i] = input[i] * w;
        w_sum += w;
    }
    let scale = 2.0 / w_sum.max(1e-12);

    // Bit-reversal permutation
    let mut j = 0usize;
    for i in 1..nfft {
        let mut bit = nfft >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    let mut step = 2usize;
    while step <= nfft {
        let half = step >> 1;
        let theta = -2.0 * PI / (step as f64);
        let (w_sin, w_cos) = theta.sin_cos();
        for start in (0..nfft).step_by(step) {
            let mut wr = 1.0f64;
            let mut wi = 0.0f64;
            for k in 0..half {
                let i1 = start + k;
                let i2 = i1 + half;
                let tr = wr * re[i2] - wi * im[i2];
                let ti = wr * im[i2] + wi * re[i2];
                re[i2] = re[i1] - tr;
                im[i2] = im[i1] - ti;
                re[i1] += tr;
                im[i1] += ti;
                let next_wr = wr * w_cos - wi * w_sin;
                wi = wr * w_sin + wi * w_cos;
                wr = next_wr;
            }
        }
        step <<= 1;
    }

    for k in 0..=nfft / 2 {
        let mag = (re[k] * re[k] + im[k] * im[k]).sqrt() * scale;
        out_mag[k] = if k == 0 || k == nfft / 2 { mag * 0.5 } else { mag };
    }
}

/// End-to-end Rust pipeline benchmark returning elapsed milliseconds across `iters` runs.
#[no_mangle]
pub unsafe extern "C" fn dsp_benchmark_pipeline(
    input_ptr: *const f64,
    len: usize,
    sos_ptr: *const f64,
    n_sections: usize,
    nfft: usize,
    window_type: usize,
    iters: usize,
) -> f64 {
    if input_ptr.is_null() || sos_ptr.is_null() || len == 0 || n_sections == 0 || iters == 0 {
        return 0.0;
    }
    let mut tmp1 = vec![0.0f64; len];
    let mut tmp2 = vec![0.0f64; len];
    let mut mag = vec![0.0f64; nfft / 2 + 1];

    let t0 = Instant::now();
    for _ in 0..iters {
        dsp_median_despike(input_ptr, len, 7, 3.5, tmp1.as_mut_ptr());
        dsp_filtfilt_biquad(tmp1.as_ptr(), len, sos_ptr, n_sections, 18, tmp2.as_mut_ptr());
        dsp_dynamic_compensate(tmp2.as_ptr(), len, 0.35, 10.0, tmp1.as_mut_ptr());
        dsp_fft_magnitude(tmp1.as_ptr(), len, nfft, window_type, mag.as_mut_ptr());
    }
    t0.elapsed().as_secs_f64() * 1000.0
}
