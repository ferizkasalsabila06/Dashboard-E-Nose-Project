const COLORS = {
  raw: "#38bdf8",
  baseline: "#eab308",
  causal: "#f472b6",
  zerophase: "#a855f7",
  rustOpt: "#ec4899",
  pink: "#f472b6",
  red: "#fb7185",
  amber: "#eab308",
  emerald: "#8b5cf6",
  sky: "#38bdf8",
  grid: "#f1edf9",
  axis: "#475569",
  text: "#1e1b2e",
  palette: [
    "#f472b6",
    "#a855f7",
    "#38bdf8",
    "#eab308",
    "#c084fc",
    "#60a5fa",
    "#fb7185",
    "#fbbf24",
  ],
};

const FILTER_LABELS = {
  lowpass: "Butterworth Lowpass",
  highpass: "Butterworth Highpass",
  bandpass: "Butterworth Bandpass",
  moving_avg: "Moving Average (FIR)",
};

const RUST_LABELS = {
  mad_binomial: "MAD Despike + Binomial Smooth",
  mad_only: "MAD Despike Only",
  binomial_only: "Binomial Smooth Only",
  passthrough: "Passthrough",
};

const state = {
  datasets: [],
  activeDatasetId: null,
  data: null,
  mainMode: "time",
  specMode: "fft",
  diagMode: "artifacts",
  filtMode: "response",
  hiddenTraces: new Set(),
  hoverCollectors: new WeakMap(),
};

const $ = (id) => document.getElementById(id);

function showToast(msg) {
  const t = $("toast");
  if (!t) return;
  t.textContent = msg;
  t.hidden = false;
  clearTimeout(showToast._timer);
  showToast._timer = setTimeout(() => {
    t.hidden = true;
  }, 3800);
}

function switchTab(tabId) {
  document.querySelectorAll(".tab-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.tab === tabId);
  });
  document.querySelectorAll(".tab-panel").forEach((p) => {
    p.classList.toggle("active", p.id === tabId);
  });
  if (tabId === "tab-lab" && state.data) {
    requestAnimationFrame(() => renderAll(state.data));
  }
  if (tabId === "tab-exports") {
    loadExportsAndPreviews();
  }
}

function setupCanvas(canvas) {
  const rect = canvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const w = Math.max(220, Math.floor(rect.width || 600));
  const h = Math.max(140, Math.floor(rect.height || 260));
  if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
    canvas.width = Math.floor(w * dpr);
    canvas.height = Math.floor(h * dpr);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return { ctx, w, h };
}

function niceTicks(minV, maxV, count = 5) {
  if (!Number.isFinite(minV) || !Number.isFinite(maxV)) return [0, 1];
  if (Math.abs(maxV - minV) < 1e-12) return [minV - 1, minV, minV + 1];
  const step = (maxV - minV) / count;
  return Array.from({ length: count + 1 }, (_, i) => minV + i * step);
}

function fmtNum(v) {
  if (v == null || !Number.isFinite(Number(v))) return "—";
  const num = Number(v);
  if (Math.abs(num) >= 1000 || (Math.abs(num) > 0 && Math.abs(num) < 0.01)) {
    return num.toExponential(2);
  }
  return Number(num.toFixed(3)).toString();
}

function drawAxes(ctx, w, h, pad, xMin, xMax, yMin, yMax, xLabel, yLabel) {
  const pw = w - pad.l - pad.r;
  const ph = h - pad.t - pad.b;
  ctx.strokeStyle = COLORS.grid;
  ctx.lineWidth = 1;
  ctx.font = "10.5px Consolas, monospace";
  ctx.fillStyle = COLORS.axis;

  for (const yv of niceTicks(yMin, yMax, 4)) {
    const py = pad.t + ph - ((yv - yMin) / Math.max(yMax - yMin, 1e-12)) * ph;
    ctx.beginPath();
    ctx.moveTo(pad.l, py);
    ctx.lineTo(w - pad.r, py);
    ctx.stroke();
    ctx.textAlign = "right";
    ctx.fillText(fmtNum(yv), pad.l - 6, py + 3);
  }
  for (const xv of niceTicks(xMin, xMax, 5)) {
    const px = pad.l + ((xv - xMin) / Math.max(xMax - xMin, 1e-12)) * pw;
    ctx.beginPath();
    ctx.moveTo(px, pad.t);
    ctx.lineTo(px, h - pad.b);
    ctx.stroke();
    ctx.textAlign = "center";
    ctx.fillText(fmtNum(xv), px, h - pad.b + 14);
  }
  ctx.strokeStyle = "#cbbbe8";
  ctx.strokeRect(pad.l, pad.t, pw, ph);

  if (xLabel) {
    ctx.fillStyle = COLORS.axis;
    ctx.textAlign = "center";
    ctx.fillText(xLabel, pad.l + pw / 2, h - 4);
  }
  if (yLabel) {
    ctx.save();
    ctx.translate(12, pad.t + ph / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = "center";
    ctx.fillText(yLabel, 0, 0);
    ctx.restore();
  }
}

function drawMultiLineChart(canvas, seriesList, opts = {}) {
  const { ctx, w, h } = setupCanvas(canvas);
  const pad = { l: 58, r: opts.rightAxis ? 56 : 18, t: 18, b: 32 };
  const pw = w - pad.l - pad.r;
  const ph = h - pad.t - pad.b;

  const visible = seriesList.filter(
    (s) => Array.isArray(s.x) && Array.isArray(s.y) && s.x.length > 0 && s.y.length > 0 && !s.hidden
  );
  if (!visible.length) {
    ctx.fillStyle = COLORS.axis;
    ctx.font = "12px sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("Tidak ada data sinyal untuk ditampilkan", w / 2, h / 2);
    return;
  }

  let xMin = Infinity, xMax = -Infinity, yMin = Infinity, yMax = -Infinity, y2Min = Infinity, y2Max = -Infinity;
  for (const s of visible) {
    const len = Math.min(s.x.length, s.y.length);
    for (let i = 0; i < len; i++) {
      const xv = Number(s.x[i]), yv = Number(s.y[i]);
      if (!Number.isFinite(xv) || !Number.isFinite(yv)) continue;
      if (xv < xMin) xMin = xv;
      if (xv > xMax) xMax = xv;
      if (s.yAxis === 2) {
        if (yv < y2Min) y2Min = yv;
        if (yv > y2Max) y2Max = yv;
      } else {
        if (yv < yMin) yMin = yv;
        if (yv > yMax) yMax = yv;
      }
    }
  }
  if (!Number.isFinite(xMin) || !Number.isFinite(xMax)) { xMin = 0; xMax = 1; }
  if (Math.abs(xMax - xMin) < 1e-12) xMax = xMin + 1;
  if (!Number.isFinite(yMin) || !Number.isFinite(yMax)) { yMin = 0; yMax = 1; }
  if (Math.abs(yMax - yMin) < 1e-12) { yMin -= 1; yMax += 1; }
  const yPad = (yMax - yMin) * 0.08;
  yMin -= yPad;
  yMax += yPad;

  if (opts.rightAxis && Number.isFinite(y2Min) && Number.isFinite(y2Max)) {
    if (Math.abs(y2Max - y2Min) < 1e-12) { y2Min -= 1; y2Max += 1; }
    const y2Pad = (y2Max - y2Min) * 0.08;
    y2Min -= y2Pad;
    y2Max += y2Pad;
  }

  drawAxes(ctx, w, h, pad, xMin, xMax, yMin, yMax, opts.xLabel, opts.yLabel);

  if (opts.rightAxis && Number.isFinite(y2Min) && Number.isFinite(y2Max)) {
    ctx.font = "10.5px Consolas, monospace";
    ctx.fillStyle = opts.rightColor || COLORS.amber;
    ctx.textAlign = "left";
    for (const yv of niceTicks(y2Min, y2Max, 4)) {
      const py = pad.t + ph - ((yv - y2Min) / (y2Max - y2Min)) * ph;
      ctx.fillText(fmtNum(yv), w - pad.r + 6, py + 3);
    }
  }

  const mapX = (xv) => pad.l + ((xv - xMin) / (xMax - xMin)) * pw;
  const mapY = (yv, ax) => {
    const lo = ax === 2 ? y2Min : yMin;
    const hi = ax === 2 ? y2Max : yMax;
    return pad.t + ph - ((yv - lo) / Math.max(hi - lo, 1e-12)) * ph;
  };

  for (const s of visible) {
    const len = Math.min(s.x.length, s.y.length);
    ctx.save();
    ctx.strokeStyle = s.color;
    ctx.lineWidth = s.width || 2.0;
    if (s.dash) ctx.setLineDash(s.dash);
    ctx.beginPath();
    let started = false;
    for (let i = 0; i < len; i++) {
      const xv = Number(s.x[i]), yv = Number(s.y[i]);
      if (!Number.isFinite(xv) || !Number.isFinite(yv)) continue;
      const px = mapX(xv), py = mapY(yv, s.yAxis);
      if (!started) { ctx.moveTo(px, py); started = true; }
      else ctx.lineTo(px, py);
    }
    ctx.stroke();
    ctx.restore();
  }

  if (opts.vMarker && Number.isFinite(opts.vMarker.x)) {
    const mx = mapX(opts.vMarker.x);
    ctx.save();
    ctx.strokeStyle = opts.vMarker.color || COLORS.pink;
    ctx.setLineDash([5, 4]);
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(mx, pad.t);
    ctx.lineTo(mx, h - pad.b);
    ctx.stroke();
    ctx.fillStyle = opts.vMarker.color || COLORS.pink;
    ctx.font = "11px Consolas, monospace";
    ctx.textAlign = mx > w - 125 ? "right" : "left";
    ctx.fillText(opts.vMarker.label, mx + (mx > w - 125 ? -6 : 6), pad.t + 14);
    ctx.restore();
  }

  if (opts.markers) {
    for (const m of opts.markers) {
      ctx.fillStyle = m.color;
      for (const pt of m.pts) {
        if (!Number.isFinite(pt.x) || !Number.isFinite(pt.y)) continue;
        ctx.beginPath();
        ctx.arc(mapX(pt.x), mapY(pt.y, 1), m.radius || 3.2, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  }

  if (opts.inlineLegend) {
    let lx = pad.l + 8;
    ctx.font = "11px Consolas, monospace";
    for (const s of visible) {
      ctx.fillStyle = s.color;
      ctx.fillRect(lx, pad.t + 6, 12, 3);
      ctx.fillStyle = COLORS.text;
      ctx.textAlign = "left";
      ctx.fillText(s.label, lx + 16, pad.t + 11);
      lx += ctx.measureText(s.label).width + 30;
    }
  }

  state.hoverCollectors.set(canvas, (mx, my) => {
    if (mx < pad.l || mx > w - pad.r || my < pad.t || my > h - pad.b) return null;
    const xVal = xMin + ((mx - pad.l) / pw) * (xMax - xMin);
    const lines = [`${opts.xLabel || "x"}: ${fmtNum(xVal)}`];
    for (const s of visible.slice(0, 5)) {
      let bestI = 0, bestD = Infinity;
      for (let i = 0; i < s.x.length; i++) {
        const d = Math.abs(s.x[i] - xVal);
        if (d < bestD) { bestD = d; bestI = i; }
      }
      lines.push(`${s.label}: ${fmtNum(s.y[bestI])}`);
    }
    return lines.join("\n");
  });
}

function pastelHeatColor(norm) {
  const t = Math.max(0, Math.min(1, norm));
  const stops = [
    [238, 246, 255],
    [168, 216, 255],
    [212, 181, 255],
    [255, 179, 217],
    [255, 240, 168],
  ];
  const idx = t * (stops.length - 1);
  const i0 = Math.floor(idx), i1 = Math.min(stops.length - 1, i0 + 1);
  const f = idx - i0;
  return `rgb(${Math.round(stops[i0][0] + f * (stops[i1][0] - stops[i0][0]))},${Math.round(stops[i0][1] + f * (stops[i1][1] - stops[i0][1]))},${Math.round(stops[i0][2] + f * (stops[i1][2] - stops[i0][2]))})`;
}

function drawSpectrogram(canvas, stft) {
  const { ctx, w, h } = setupCanvas(canvas);
  const pad = { l: 54, r: 44, t: 16, b: 32 };
  const pw = w - pad.l - pad.r;
  const ph = h - pad.t - pad.b;
  const z = stft?.z_db || [];
  const nF = z.length, nT = z[0]?.length || 0;
  if (!nF || !nT) return;

  const zMin = Number(stft.z_min ?? -80);
  const zMax = Math.max(Number(stft.z_max ?? 0), zMin + 1);
  const cellW = pw / nT, cellH = ph / nF;

  for (let fi = 0; fi < nF; fi++) {
    const py = pad.t + ph - (fi + 1) * cellH;
    for (let ti = 0; ti < nT; ti++) {
      ctx.fillStyle = pastelHeatColor((z[fi][ti] - zMin) / (zMax - zMin));
      ctx.fillRect(pad.l + ti * cellW, py, Math.ceil(cellW + 0.5), Math.ceil(cellH + 0.5));
    }
  }

  const cbX = w - pad.r + 8;
  for (let y = 0; y < ph; y++) {
    ctx.fillStyle = pastelHeatColor(1 - y / ph);
    ctx.fillRect(cbX, pad.t + y, 10, 2);
  }
  ctx.fillStyle = COLORS.axis;
  ctx.font = "10px Consolas, monospace";
  ctx.textAlign = "left";
  ctx.fillText(`${Math.round(zMax)}`, cbX, pad.t + 9);
  ctx.fillText(`${Math.round(zMin)}`, cbX, pad.t + ph);

  drawAxes(ctx, w, h, pad, 0, stft.times_s?.[nT - 1] || 1, 0, stft.freqs_hz?.[nF - 1] || 1, "Waktu (s)", "Hz");
}

function drawBarsChart(canvas, labels, values, opts = {}) {
  const { ctx, w, h } = setupCanvas(canvas);
  const pad = { l: 54, r: 16, t: 20, b: 36 };
  const pw = w - pad.l - pad.r;
  const ph = h - pad.t - pad.b;
  if (!labels.length) return;
  const yMax = Math.max(...values, opts.minMax || 1) * 1.15;
  const yMin = Math.min(0, ...values);
  drawAxes(ctx, w, h, pad, 0, labels.length, yMin, yMax, "", opts.yLabel || "");

  const slot = pw / labels.length;
  const bw = Math.min(48, slot * 0.58);
  labels.forEach((lbl, i) => {
    const val = values[i];
    const bx = pad.l + i * slot + (slot - bw) / 2;
    const by = pad.t + ph - ((val - yMin) / Math.max(yMax - yMin, 1e-12)) * ph;
    const y0 = pad.t + ph - ((0 - yMin) / Math.max(yMax - yMin, 1e-12)) * ph;
    ctx.fillStyle = opts.colors ? opts.colors[i % opts.colors.length] : COLORS.sky;
    ctx.fillRect(bx, Math.min(by, y0), bw, Math.max(2, Math.abs(y0 - by)));
    ctx.fillStyle = COLORS.text;
    ctx.font = "10.5px Consolas, monospace";
    ctx.textAlign = "center";
    if (opts.showValues) ctx.fillText(fmtNum(val), bx + bw / 2, Math.min(by, y0) - 4);
    ctx.fillStyle = COLORS.axis;
    const shortLbl = String(lbl).length > 14 ? String(lbl).slice(0, 13) + "…" : String(lbl);
    ctx.fillText(shortLbl, bx + bw / 2, h - pad.b + 14);
  });
}

function drawGroupedBars(canvas, stages) {
  const { ctx, w, h } = setupCanvas(canvas);
  const pad = { l: 54, r: 16, t: 24, b: 34 };
  const pw = w - pad.l - pad.r;
  const ph = h - pad.t - pad.b;
  if (!stages.length) return;
  const maxV = Math.max(...stages.flatMap((s) => [s.python_ms || 0, s.rust_ms || 0]), 0.1) * 1.18;
  drawAxes(ctx, w, h, pad, 0, stages.length, 0, maxV, "", "ms");

  const slot = pw / stages.length;
  const bw = Math.min(26, slot * 0.28);
  stages.forEach((st, i) => {
    const cx = pad.l + i * slot + slot / 2;
    const hPy = ((st.python_ms || 0) / maxV) * ph;
    ctx.fillStyle = COLORS.amber;
    ctx.fillRect(cx - bw - 2, pad.t + ph - hPy, bw, Math.max(2, hPy));
    if (st.rust_ms != null) {
      const hRu = (st.rust_ms / maxV) * ph;
      ctx.fillStyle = COLORS.pink;
      ctx.fillRect(cx + 2, pad.t + ph - hRu, bw, Math.max(2, hRu));
    }
    ctx.fillStyle = COLORS.text;
    ctx.font = "10.5px Consolas, monospace";
    ctx.textAlign = "center";
    ctx.fillText(st.name, cx, h - pad.b + 14);
  });

  ctx.fillStyle = COLORS.amber;
  ctx.fillRect(pad.l + 10, pad.t + 4, 10, 10);
  ctx.fillStyle = COLORS.text;
  ctx.textAlign = "left";
  ctx.fillText("Python/SciPy", pad.l + 24, pad.t + 13);
  ctx.fillStyle = COLORS.pink;
  ctx.fillRect(pad.l + 125, pad.t + 4, 10, 10);
  ctx.fillStyle = COLORS.text;
  ctx.fillText("Rust Native", pad.l + 139, pad.t + 13);
}

function drawPCAScatter(canvas, pca) {
  const { ctx, w, h } = setupCanvas(canvas);
  const pad = { l: 54, r: 16, t: 22, b: 34 };
  const pw = w - pad.l - pad.r;
  const ph = h - pad.t - pad.b;
  const pts = pca?.points || [];
  if (!pts.length) return;
  let xMin = Math.min(...pts.map((p) => p.pc1)), xMax = Math.max(...pts.map((p) => p.pc1));
  let yMin = Math.min(...pts.map((p) => p.pc2)), yMax = Math.max(...pts.map((p) => p.pc2));
  const xP = Math.max((xMax - xMin) * 0.12, 0.5), yP = Math.max((yMax - yMin) * 0.12, 0.5);
  xMin -= xP; xMax += xP; yMin -= yP; yMax += yP;

  drawAxes(ctx, w, h, pad, xMin, xMax, yMin, yMax, `PC1 (${pca.explained_var?.[0] ?? 0}%)`, `PC2 (${pca.explained_var?.[1] ?? 0}%)`);
  const mapX = (v) => pad.l + ((v - xMin) / (xMax - xMin)) * pw;
  const mapY = (v) => pad.t + ph - ((v - yMin) / (yMax - yMin)) * ph;

  const classes = [...new Set(pts.map((p) => p.label))];
  const colorOf = (lbl) => COLORS.palette[classes.indexOf(lbl) % COLORS.palette.length];

  for (const p of pts) {
    const px = mapX(p.pc1), py = mapY(p.pc2);
    ctx.fillStyle = colorOf(p.label);
    ctx.beginPath();
    if (p.batch === "Batch2_2022") ctx.rect(px - 4, py - 4, 8, 8);
    else ctx.arc(px, py, 4.2, 0, Math.PI * 2);
    ctx.fill();
  }
}

function drawRegressionScatter(canvas, dec) {
  const { ctx, w, h } = setupCanvas(canvas);
  const pad = { l: 56, r: 16, t: 20, b: 34 };
  const pw = w - pad.l - pad.r;
  const ph = h - pad.t - pad.b;
  const allV = [...(dec.actual || []), ...(dec.predicted_dsp || [])];
  if (!allV.length) return;
  let lo = Math.min(...allV), hi = Math.max(...allV);
  const span = Math.max((hi - lo) * 0.1, 1);
  lo -= span; hi += span;

  drawAxes(ctx, w, h, pad, lo, hi, lo, hi, `Aktual (${dec.target_name || "Target"})`, "Prediksi DSP");
  const mapX = (v) => pad.l + ((v - lo) / (hi - lo)) * pw;
  const mapY = (v) => pad.t + ph - ((v - lo) / (hi - lo)) * ph;

  ctx.save();
  ctx.strokeStyle = COLORS.amber;
  ctx.setLineDash([5, 4]);
  ctx.beginPath();
  ctx.moveTo(mapX(lo), mapY(lo));
  ctx.lineTo(mapX(hi), mapY(hi));
  ctx.stroke();
  ctx.restore();

  for (let i = 0; i < dec.actual.length; i++) {
    ctx.fillStyle = COLORS.pink;
    ctx.beginPath();
    ctx.arc(mapX(dec.actual[i]), mapY(dec.predicted_dsp[i]), 4.2, 0, Math.PI * 2);
    ctx.fill();
  }
}

function renderMainChart(payload) {
  const { meta, time_domain, filter_analysis, saved_outputs } = payload || {};
  const td = time_domain || {};
  const om = filter_analysis?.onset_matched || {};

  if (state.mainMode === "onset") {
    $("mainChartBadge").textContent = `Jenis Grafik: Turunan & Matched Filter | Onset: ${fmtNum(om.onset_time_s)}s`;
    $("mainChartTitle").textContent = "1. Turunan (dx/dt), Matched Filter Cross-Correlation & Deteksi Onset";
    $("mainChartSub").textContent = `Onset terdeteksi pada ${fmtNum(om.onset_time_s)} s (max corr = ${fmtNum(om.max_corr)}).`;
    $("mainLegend").innerHTML = `
      <span class="leg-btn"><span class="leg-swatch" style="background:${COLORS.zerophase}"></span>Matched Filter Corr</span>
      <span class="leg-btn"><span class="leg-swatch" style="background:${COLORS.pink}"></span>Turunan dx/dt</span>
    `;
    drawMultiLineChart(
      $("mainCanvas"),
      [
        { label: "Matched Filter Corr", x: om.times_s, y: om.matched_corr, color: COLORS.zerophase, width: 2.0, yAxis: 1 },
        { label: "Turunan dx/dt", x: om.times_s, y: om.derivative, color: COLORS.pink, width: 1.7, yAxis: 2 },
      ],
      {
        xLabel: `Waktu (${meta?.time_unit || "s"})`,
        yLabel: "Norm Corr",
        rightAxis: true,
        rightColor: COLORS.pink,
        vMarker: om.onset_time_s != null ? { x: om.onset_time_s, label: `Onset ${fmtNum(om.onset_time_s)}s`, color: COLORS.pink } : null,
      }
    );
    return;
  }

  if (state.mainMode === "channels") {
    const activeCh = meta?.channel || $("channelSelect").value || "Kanal";
    const featSeries = (payload.features || []).map((f, idx) => ({
      key: `feat_${f.channel}`,
      label: `${f.channel} (Peak ${fmtNum(f.peak)})`,
      x: td.times_s,
      y: (td.final || td.raw || []).map((v) => v * (f.active ? 1 : 0.75 + idx * 0.08)),
      color: COLORS.palette[idx % COLORS.palette.length],
      width: f.active ? 2.4 : 1.5,
      hidden: state.hiddenTraces.has(`feat_${f.channel}`),
    }));
    $("mainChartBadge").textContent = `Jenis Grafik: Perbandingan Kanal (${activeCh})`;
    $("mainChartTitle").textContent = "1. Perbandingan Antar-Kanal Sensor pada Trial Aktif";
    $("mainChartSub").textContent = `Menampilkan profil amplitudo relatif antar-kanal pada trial ${meta?.trial || ""}.`;
    $("mainLegend").innerHTML = featSeries
      .map((t) => `<button class="leg-btn ${t.hidden ? "off" : ""}" data-trace="${t.key}"><span class="leg-swatch" style="background:${t.color}"></span>${t.label}</button>`)
      .join("");
    $("mainLegend").querySelectorAll(".leg-btn").forEach((b) => {
      b.onclick = () => {
        const k = b.dataset.trace;
        if (state.hiddenTraces.has(k)) state.hiddenTraces.delete(k);
        else state.hiddenTraces.add(k);
        renderMainChart(state.data);
      };
    });
    drawMultiLineChart($("mainCanvas"), featSeries, { xLabel: `Waktu (${meta?.time_unit || "s"})`, yLabel: meta?.signal_unit || "Nilai" });
    return;
  }

  $("mainChartBadge").textContent = "Jenis Grafik: Line Chart Domain Waktu";
  $("mainChartTitle").textContent = "1. Perbandingan Sinyal Raw vs Python DSP vs Hasil Optimasi Rust";
  $("mainChartSub").textContent = "Sinyal mentah (Raw), koreksi baseline, hasil filter Python, dan hasil optimasi Rust.";

  const traces = [
    { key: "raw", label: "Raw Signal", x: td.times_s, y: td.raw, color: COLORS.raw, dash: [4, 3], width: 1.7 },
    { key: "baseline", label: "Baseline-Corr", x: td.times_s, y: td.baseline_corrected, color: COLORS.baseline, width: 1.6 },
    { key: "zerophase", label: "Python DSP", x: td.times_s, y: td.final ?? td.zero_phase, color: COLORS.zerophase, width: 2.2 },
  ];

  if ($("causalOverlayChk").checked && Array.isArray(td.causal)) {
    traces.push({ key: "causal", label: "Causal Filter", x: td.times_s, y: td.causal, color: COLORS.causal, dash: [5, 3], width: 1.8 });
  }

  const ruSeries = saved_outputs?.series?.rust_optimized;
  const ruTimes = saved_outputs?.series?.times_s;
  if ($("rustOverlayChk").checked && Array.isArray(ruSeries) && ruSeries.length > 0 && Array.isArray(ruTimes)) {
    traces.push({ key: "rustOpt", label: "Rust Optimized", x: ruTimes, y: ruSeries, color: COLORS.rustOpt, width: 2.2 });
  }

  traces.forEach((t) => { t.hidden = state.hiddenTraces.has(t.key); });

  $("mainLegend").innerHTML = traces
    .map((t) => `<button class="leg-btn ${t.hidden ? "off" : ""}" data-trace="${t.key}"><span class="leg-swatch" style="background:${t.color}"></span>${t.label}</button>`)
    .join("");
  $("mainLegend").querySelectorAll(".leg-btn").forEach((b) => {
    b.onclick = () => {
      const k = b.dataset.trace;
      if (state.hiddenTraces.has(k)) state.hiddenTraces.delete(k);
      else state.hiddenTraces.add(k);
      renderMainChart(state.data);
    };
  });

  drawMultiLineChart($("mainCanvas"), traces, {
    xLabel: `Waktu (${meta?.time_unit || "s"})`,
    yLabel: meta?.signal_unit || "Nilai",
  });
}

function renderAll(payload) {
  state.data = payload;
  const { meta, frequency_domain, filter_analysis, diagnostics, features, analytics, benchmark, saved_outputs } = payload;

  const pyLabel = FILTER_LABELS[$("filterSelect").value] || $("filterSelect").value || "Butterworth Lowpass";
  const ruLabel = RUST_LABELS[$("rustModeSelect").value] || $("rustModeSelect").value || "MAD Despike + Binomial Smooth";
  const desc = meta?.characteristics ? ` — ${meta.characteristics}` : "";
  $("methodText").textContent = `Python: ${pyLabel} | Rust: ${ruLabel}${desc}`;

  const pySum = saved_outputs?.python_summary || {};
  const ruSum = saved_outputs?.rust_summary || {};
  $("outputPathsText").innerHTML = saved_outputs
    ? `<code>outputs/${meta.id}/python_processed.csv</code> (${pySum.python_ms ?? "?"} ms) &rarr; <code>rust_optimized.csv</code> (${ruSum.rust_ms ?? "?"} ms, ${ruSum.speedup ?? "?"}&times;)`
    : `<code>outputs/${meta.id}/</code> siap diproses`;

  const activeFeat = (features || []).find((f) => f.active) || (features && features[0]);
  const kpis = [
    { lbl: "Kelas / Label", val: meta.label ?? "—", cls: "sky" },
    { lbl: "Sampling fs", val: `${meta.fs_hz} Hz`, cls: "" },
    { lbl: "Panjang Sinyal", val: `${meta.n_samples} pts`, cls: "" },
    { lbl: "Peak Terproses", val: activeFeat ? fmtNum(activeFeat.peak) : "—", cls: "ok" },
    { lbl: "AUC", val: activeFeat ? fmtNum(activeFeat.auc) : "—", cls: "" },
    { lbl: "Estimasi SNR", val: activeFeat ? `${activeFeat.snr_db} dB` : "—", cls: "ok" },
    { lbl: "Rust Speedup", val: benchmark?.speedup ? `${benchmark.speedup}×` : "Python Only", cls: "amber" },
  ];
  $("kpiStrip").innerHTML = kpis.map((k) => `<div class="kpi"><div class="k-lbl">${k.lbl}</div><div class="k-val ${k.cls}">${k.val}</div></div>`).join("");

  renderMainChart(payload);

  if (state.specMode === "fft") {
    drawMultiLineChart(
      $("freqCanvas"),
      [
        { label: "FFT Raw (dB)", x: frequency_domain.fft_freqs_hz, y: frequency_domain.fft_raw_db, color: COLORS.baseline, width: 1.6 },
        { label: "FFT Terfilter (dB)", x: frequency_domain.fft_freqs_hz, y: frequency_domain.fft_proc_db, color: COLORS.sky, width: 2.1 },
      ],
      { xLabel: "Frekuensi (Hz)", yLabel: "Magnitudo (dB)", inlineLegend: true }
    );
  } else {
    drawMultiLineChart(
      $("freqCanvas"),
      [
        { label: "PSD Raw (dB)", x: frequency_domain.psd_freqs_hz, y: frequency_domain.psd_raw_db, color: COLORS.baseline, width: 1.6 },
        { label: "PSD Terfilter (dB)", x: frequency_domain.psd_freqs_hz, y: frequency_domain.psd_proc_db, color: COLORS.pink, width: 2.1 },
      ],
      { xLabel: "Frekuensi (Hz)", yLabel: "PSD (dB/Hz)", inlineLegend: true }
    );
  }

  $("stftRangeBadge").textContent = `${frequency_domain.stft.z_min} .. ${frequency_domain.stft.z_max} dB`;
  drawSpectrogram($("stftCanvas"), frequency_domain.stft);

  $("diagStats").innerHTML = [
    `<div class="mini-stat">Spikes: <strong>${diagnostics.spike_count}</strong></div>`,
    `<div class="mini-stat">Hold: <strong>${diagnostics.hold_pct}%</strong></div>`,
    `<div class="mini-stat">Saturasi: <strong>${diagnostics.saturation_count}</strong></div>`,
    `<div class="mini-stat">&Delta;q: <strong>${diagnostics.quantization_step}</strong></div>`,
    `<div class="mini-stat">&Delta;t CV: <strong>${diagnostics.dt_cv}</strong></div>`,
  ].join("");

  if (state.diagMode === "artifacts") {
    const tArr = payload.time_domain.times_s, rawArr = payload.time_domain.raw;
    const nRatio = tArr.length / Math.max(meta.n_samples, 1);
    const toPts = (idxs) => (idxs || []).map((idx) => {
      const i = Math.min(tArr.length - 1, Math.floor(idx * nRatio));
      return { x: tArr[i], y: rawArr[i] };
    });
    drawMultiLineChart(
      $("diagCanvas"),
      [{ label: "Raw Signal", x: tArr, y: rawArr, color: COLORS.sky, width: 1.5 }],
      {
        xLabel: "Waktu (s)",
        yLabel: meta.signal_unit,
        markers: [
          { color: COLORS.pink, pts: toPts(diagnostics.spike_indices), radius: 4.0 },
          { color: COLORS.amber, pts: toPts(diagnostics.hold_indices), radius: 2.6 },
          { color: COLORS.zerophase, pts: toPts(diagnostics.saturation_indices), radius: 3.6 },
        ],
      }
    );
  } else {
    drawMultiLineChart(
      $("diagCanvas"),
      [{ label: "Interval Δt (s)", x: diagnostics.dt_series_x, y: diagnostics.dt_series_y, color: COLORS.sky, width: 1.9 }],
      { xLabel: "Indeks Cuplikan", yLabel: "Δt (detik)", inlineLegend: true }
    );
  }

  if (state.filtMode === "response") {
    const fr = filter_analysis.response;
    drawMultiLineChart(
      $("filterRespCanvas"),
      [
        { label: "|H(f)| dB", x: fr.freqs_hz, y: fr.mag_db, color: COLORS.sky, width: 2.0, yAxis: 1 },
        { label: "Group Delay (samp)", x: fr.freqs_hz, y: fr.group_delay_samples, color: COLORS.amber, width: 1.7, dash: [4, 3], yAxis: 2 },
      ],
      { xLabel: "Frekuensi (Hz)", yLabel: "|H(f)| (dB)", rightAxis: true, rightColor: COLORS.amber, inlineLegend: true }
    );
  } else {
    const om = filter_analysis.onset_matched;
    drawMultiLineChart(
      $("filterRespCanvas"),
      [
        { label: "Matched Filter Corr", x: om.times_s, y: om.matched_corr, color: COLORS.zerophase, width: 2.0, yAxis: 1 },
        { label: "dx/dt", x: om.times_s, y: om.derivative, color: COLORS.pink, width: 1.5, yAxis: 2 },
      ],
      {
        xLabel: "Waktu (s)", yLabel: "Norm Corr", rightAxis: true, rightColor: COLORS.pink, inlineLegend: true,
        vMarker: om.onset_time_s != null ? { x: om.onset_time_s, label: `Onset ${fmtNum(om.onset_time_s)}s`, color: COLORS.pink } : null,
      }
    );
  }

  $("pcaVarBadge").textContent = `Var: ${analytics.pca.explained_var[0]}% + ${analytics.pca.explained_var[1]}%`;
  drawPCAScatter($("pcaCanvas"), analytics.pca);

  const dec = analytics.decision;
  if (dec.mode === "regression") {
    $("decisionChartType").textContent = "Scatter Plot Regresi";
    $("decisionTitle").textContent = `5B. Regresi ${dec.target_name} (LOO Ridge)`;
    $("decisionBadge").textContent = `R² DSP: ${dec.r2_dsp} (Raw: ${dec.r2_raw})`;
    drawRegressionScatter($("decisionCanvas"), dec);
  } else {
    $("decisionChartType").textContent = "Bar Chart Evaluasi";
    $("decisionTitle").textContent = `5B. ${dec.title}`;
    $("decisionBadge").textContent = `${dec.bars[1]?.value ?? dec.bars[0]?.value}%`;
    drawBarsChart(
      $("decisionCanvas"),
      dec.bars.map((b) => b.name),
      dec.bars.map((b) => b.value),
      { yLabel: "Skor (%)", showValues: true, colors: [COLORS.amber, COLORS.pink, COLORS.sky, COLORS.zerophase] }
    );
  }

  $("featureTable").querySelector("tbody").innerHTML = (features || [])
    .map(
      (f) => `<tr class="${f.active ? "active-row" : ""}">
        <td>${f.channel}</td><td>${fmtNum(f.peak)}</td><td>${fmtNum(f.time_to_peak_s)}</td>
        <td>${fmtNum(f.auc)}</td><td>${fmtNum(f.max_slope)}</td><td>${fmtNum(f.energy)}</td><td>${f.snr_db}</td>
      </tr>`
    )
    .join("");

  $("speedupBadge").textContent = benchmark.rust_available ? `${benchmark.speedup}× Lebih Cepat (Rust)` : "Python Fallback";
  $("benchSummary").innerHTML = [
    `<div class="mini-stat">Python DSP: <strong>${benchmark.python_total_ms} ms</strong></div>`,
    `<div class="mini-stat">Rust Native: <strong>${benchmark.rust_total_ms ?? "N/A"} ms</strong></div>`,
    `<div class="mini-stat">Max |&Delta;|: <strong>${benchmark.max_abs_diff ?? "N/A"}</strong></div>`,
  ].join("");
  drawGroupedBars($("benchCanvas"), benchmark.stages || []);
}

function buildExportPngDataUrl(canvas, titleText) {
  const dpr = window.devicePixelRatio || 1;
  const padTop = Math.round(36 * dpr);
  const out = document.createElement("canvas");
  out.width = canvas.width;
  out.height = canvas.height + padTop;
  const ctx = out.getContext("2d");
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, out.width, out.height);
  ctx.fillStyle = "#1e1b2e";
  ctx.font = `bold ${Math.round(14 * dpr)}px Segoe UI, sans-serif`;
  ctx.fillText(titleText, Math.round(14 * dpr), Math.round(23 * dpr));
  ctx.drawImage(canvas, 0, padTop);
  return out.toDataURL("image/png");
}

async function exportSingleChart(canvasId, slug) {
  const cv = $(canvasId);
  if (!cv) return null;
  const title = cv.closest(".card")?.querySelector("h2")?.textContent || slug;
  const dsId = state.activeDatasetId || "dataset";
  const filename = `${dsId}_${slug}.png`;
  const dataUrl = buildExportPngDataUrl(cv, `${dsId} — ${title}`);

  const res = await fetch("/api/export_png", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ filename, image_data: dataUrl }),
  });
  return res.json();
}

async function fetchProcessed() {
  const dsId = state.activeDatasetId;
  if (!dsId) return;
  const res = await fetch("/api/process", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      dataset_id: dsId,
      trial: $("trialSelect").value,
      channel: $("channelSelect").value,
      params: {
        baseline: $("baselineSelect").value,
        filter_type: $("filterSelect").value,
        rust_mode: $("rustModeSelect").value,
        cutoff_hz: parseFloat($("cutoffSlider").value),
        window: $("windowSelect").value,
        zero_phase: $("zeroPhaseChk").checked,
        despike: $("despikeChk").checked,
        dynamic_comp: $("dynCompChk").checked,
        resample_uniform: $("resampleChk").checked,
      },
    }),
  });
  const json = await res.json();
  if (!json.error) renderAll(json);
}

function applyRecommended(meta) {
  const rec = meta.recommended_pipeline || {};
  $("baselineSelect").value = rec.baseline || "initial_mean";
  $("filterSelect").value = rec.filter_type || "lowpass";
  $("rustModeSelect").value = rec.rust_mode || "mad_binomial";
  const c = rec.cutoff_hz ?? meta.fs_hz * 0.15;
  $("cutoffSlider").value = c;
  $("cutoffVal").textContent = Number(c).toFixed(4);
  $("windowSelect").value = rec.window || "hann";
  $("zeroPhaseChk").checked = rec.zero_phase !== false;
  $("despikeChk").checked = Boolean(rec.despike);
  $("dynCompChk").checked = Boolean(rec.dynamic_comp);
  $("resampleChk").checked = Boolean(rec.resample_uniform);
}

async function selectDataset(dsId, goToLab = false) {
  const meta = state.datasets.find((d) => d.id === dsId);
  if (!meta) return;
  state.activeDatasetId = dsId;
  state.hiddenTraces.clear();

  $("datasetSelect").value = dsId;
  $("exportDatasetSelect").value = dsId;
  document.querySelectorAll(".ds-card").forEach((el) => el.classList.toggle("active", el.dataset.id === dsId));

  $("trialSelect").innerHTML = (meta.trials || []).map((t) => `<option value="${t}">${t}</option>`).join("");
  $("trialSelect").value = meta.default_trial || meta.trials?.[0] || "";
  $("channelSelect").innerHTML = (meta.channels || []).map((c) => `<option value="${c}">${c}</option>`).join("");
  $("channelSelect").value = meta.default_channel || meta.channels?.[0] || "";

  const nyq = Math.max((meta.fs_hz || 1) * 0.45, 0.002);
  const slider = $("cutoffSlider");
  slider.min = Math.max(0.0002, nyq * 0.01).toFixed(5);
  slider.max = nyq.toFixed(5);
  slider.step = Math.max(0.0002, nyq * 0.01).toFixed(5);

  applyRecommended(meta);
  if (goToLab) switchTab("tab-lab");
  await fetchProcessed();
}

async function loadExportsAndPreviews() {
  const dsId = $("exportDatasetSelect").value || state.activeDatasetId;
  if (!dsId) return;

  try {
    const expRes = await fetch("/api/exports");
    const expData = await expRes.json();
    const files = expData.files || [];
    $("pngFileList").innerHTML = files.length
      ? files.map((f) => `<li><code>exports_grafik/${f}</code></li>`).join("")
      : `<li>Belum ada file PNG di <code>exports_grafik/</code>. Klik <strong>Download Grafik (PNG)</strong> pada grafik di Tab 2.</li>`;
  } catch (_) {
    $("pngFileList").innerHTML = `<li>Tidak dapat memuat daftar file di <code>exports_grafik/</code>.</li>`;
  }

  try {
    const outRes = await fetch(`/api/outputs/${encodeURIComponent(dsId)}`);
    if (!outRes.ok) {
      $("pyCsvPreview").textContent = `Belum ada file output di outputs/${dsId}/. Jalankan scripts/run_pipeline.py jika ingin mengisi CSV/JSON.`;
      $("ruCsvPreview").textContent = `Belum ada file output di outputs/${dsId}/.`;
      $("pyJsonPreview").textContent = "{}";
      $("ruJsonPreview").textContent = "{}";
      return;
    }
    const out = await outRes.json();
    const s = out.series || {};
    const n = Math.min(20, (s.times_s || []).length);
    const lines = ["time_s,raw,python_filtered,rust_optimized,rust_normalized"];
    for (let i = 0; i < n; i++) {
      lines.push(`${s.times_s[i]},${s.raw[i]},${s.python_filtered[i]},${s.rust_optimized[i]},${s.rust_normalized[i]}`);
    }
    $("pyCsvPreview").textContent = lines.join("\n");
    $("ruCsvPreview").textContent = lines.join("\n");
    $("pyJsonPreview").textContent = JSON.stringify(out.python_summary || {}, null, 2);
    $("ruJsonPreview").textContent = JSON.stringify(out.rust_summary || {}, null, 2);
  } catch (err) {
    $("pyCsvPreview").textContent = `Error: ${err.message}`;
  }
}

function attachTooltips() {
  const tip = $("tooltip");
  document.querySelectorAll("canvas").forEach((cv) => {
    cv.addEventListener("mousemove", (e) => {
      const fn = state.hoverCollectors.get(cv);
      if (!fn) { tip.hidden = true; return; }
      const rect = cv.getBoundingClientRect();
      const txt = fn(e.clientX - rect.left, e.clientY - rect.top);
      if (!txt) { tip.hidden = true; return; }
      tip.textContent = txt;
      tip.hidden = false;
      tip.style.left = `${Math.min(window.innerWidth - 230, e.clientX + 14)}px`;
      tip.style.top = `${Math.max(10, e.clientY - 14)}px`;
    });
    cv.addEventListener("mouseleave", () => { tip.hidden = true; });
  });
}

async function init() {
  const res = await fetch("/api/datasets");
  const info = await res.json();
  state.datasets = info.datasets || [];

  const badge = $("rustBadge");
  if (info.rust_available) {
    badge.classList.remove("offline");
    $("rustBadgeText").textContent = "Rust Native + Python Aktif";
  } else {
    badge.classList.add("offline");
    $("rustBadgeText").textContent = "Python Mode";
  }

  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  $("datasetGrid").innerHTML = state.datasets
    .map(
      (d, i) => `<button class="ds-card ${i === 0 ? "active" : ""}" data-id="${d.id}">
        <span class="ds-badge">Dataset ${i + 1}</span>
        <strong class="ds-name">${d.title}</strong>
        <p class="ds-desc">${d.characteristics || "Sinyal sensor E-Nose"}</p>
        <span class="ds-meta">${(d.trials || []).length} trials &bull; ${(d.channels || []).length} ch &bull; fs ${d.fs_hz} Hz</span>
      </button>`
    )
    .join("");
  $("datasetGrid").querySelectorAll(".ds-card").forEach((btn) => {
    btn.onclick = () => selectDataset(btn.dataset.id, true);
  });

  const dsOptions = state.datasets.map((d) => `<option value="${d.id}">${d.title}</option>`).join("");
  $("datasetSelect").innerHTML = dsOptions;
  $("exportDatasetSelect").innerHTML = dsOptions;

  $("datasetSelect").addEventListener("change", (e) => selectDataset(e.target.value, false));
  $("exportDatasetSelect").addEventListener("change", loadExportsAndPreviews);
  $("reloadExportsBtn").addEventListener("click", loadExportsAndPreviews);

  ["trialSelect", "channelSelect", "baselineSelect", "filterSelect", "rustModeSelect", "windowSelect", "zeroPhaseChk", "causalOverlayChk", "despikeChk", "dynCompChk", "resampleChk", "rustOverlayChk"].forEach((id) => {
    $(id).addEventListener("change", fetchProcessed);
  });

  $("cutoffSlider").addEventListener("input", () => {
    $("cutoffVal").textContent = Number($("cutoffSlider").value).toFixed(4);
  });
  $("cutoffSlider").addEventListener("change", fetchProcessed);

  $("resetBtn").addEventListener("click", () => {
    const meta = state.datasets.find((d) => d.id === state.activeDatasetId);
    if (meta) { applyRecommended(meta); fetchProcessed(); }
  });

  document.querySelectorAll("[data-mainmode]").forEach((b) => {
    b.onclick = () => {
      document.querySelectorAll("[data-mainmode]").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      state.mainMode = b.dataset.mainmode;
      if (state.data) renderMainChart(state.data);
    };
  });

  document.querySelectorAll("[data-spec]").forEach((b) => {
    b.onclick = () => {
      document.querySelectorAll("[data-spec]").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      state.specMode = b.dataset.spec;
      if (state.data) renderAll(state.data);
    };
  });

  document.querySelectorAll("[data-diag]").forEach((b) => {
    b.onclick = () => {
      document.querySelectorAll("[data-diag]").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      state.diagMode = b.dataset.diag;
      if (state.data) renderAll(state.data);
    };
  });

  document.querySelectorAll("[data-filt]").forEach((b) => {
    b.onclick = () => {
      document.querySelectorAll("[data-filt]").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      state.filtMode = b.dataset.filt;
      if (state.data) renderAll(state.data);
    };
  });

  document.querySelectorAll(".btn-dl").forEach((btn) => {
    btn.onclick = async () => {
      const info = await exportSingleChart(btn.dataset.export, btn.dataset.slug);
      if (info?.relative_path) {
        showToast(`Tersimpan ke ${info.relative_path}`);
        if ($("tab-exports").classList.contains("active")) loadExportsAndPreviews();
      }
    };
  });

  $("exportAllBtn").onclick = async () => {
    switchTab("tab-lab");
    await new Promise((r) => setTimeout(r, 80));
    if (state.data) renderAll(state.data);
    const buttons = [...document.querySelectorAll(".btn-dl")];
    for (const btn of buttons) {
      await exportSingleChart(btn.dataset.export, btn.dataset.slug);
    }
    showToast(`${buttons.length} grafik PNG disimpan ke exports_grafik/`);
  };

  window.addEventListener("resize", () => {
    if (state.data && $("tab-lab").classList.contains("active")) renderAll(state.data);
  });

  attachTooltips();
  if (state.datasets.length) {
    await selectDataset(state.datasets[0].id, false);
  }
}

init();