# Proyek Tugas Sistem Pengolahan Sinyal — E-Nose 8-Dataset (Python + Rust)

Dashboard interaktif dan pipeline pengolahan sinyal untuk **8 dataset Electronic Nose (E-Nose)** dengan alur sederhana:
1. **Python (`scripts/run_pipeline.py`)**: Mengolah 8 dataset dari `data/` satu per satu dan menyimpan hasilnya ke `outputs/<nama_dataset>/python_processed.csv` dan `python_summary.json`.
2. **Rust (`rust_optimizer/target/release/rust_optimizer.exe`)**: Membaca CSV/JSON hasil Python, melakukan optimasi cepat (5-tap MAD despike, zero-phase binomial smoothing, normalisasi Min-Max, statistik & benchmark waktu Python vs Rust), lalu menyimpan `rust_optimized.csv` & `rust_optimized.json`.
3. **Dashboard Web (`run_dashboard.py`)**: Menampilkan perbandingan **Raw vs Python DSP vs Rust Optimized**, keterangan jenis pengolahan & jenis grafik yang dipakai, serta tombol **Download PNG** yang langsung menyimpan file gambar ke folder `exports_grafik/`.

---

## Struktur Folder Utama
- `data/` — 8 file CSV dataset ternormalisasi + `manifest.json`
- `outputs/<dataset>/` — Hasil olahan Python (`python_processed.csv/json`) & hasil optimasi Rust (`rust_optimized.csv/json`)
- `exports_grafik/` — Folder penyimpanan otomatis file PNG saat klik tombol **Download PNG** di dashboard
- `backend/` — Server HTTP lokal, loader dataset, engine DSP Python (`dsp_python.py`), bridge Rust (`dsp_rust.py`)
- `rust_dsp/` & `rust_optimizer/` — Kode sumber & binary Rust (`rust_dsp.dll`, `rust_optimizer.exe`, `sps_dashboard.exe`, `sps_pipeline.exe`)
- `frontend/` — Antarmuka web (`index.html`, `styles.css`, `app.js`)
- `.vs/launch.vs.json` & `sps_enose_project.sln` / `.pyproj` — Konfigurasi startup Visual Studio

---

## Cara Menjalankan Langsung di Visual Studio

### Cara 1: Klik Tombol Start / Run (Mode Open Folder — Paling Praktis)
1. Buka **Visual Studio**, pilih **File > Open > Folder...** dan arahkan ke folder `sps_enose_project`.
2. Pada toolbar atas di sebelah tombol hijau **▶ (Start)**, pilih startup item **`Run SPS E-Nose Dashboard (Browser)`** (sudah dikonfigurasi di `.vs/launch.vs.json`).
   - *Opsional*: Pilih **`Run 8-Dataset Pipeline (Python -> Rust)`** jika ingin mengolah ulang seluruh 8 dataset ke folder `outputs/`.
3. Tekan **F5** atau **Ctrl+F5** (Start Without Debugging). Browser akan otomatis terbuka ke `http://127.0.0.1:8765`.
4. Klik tombol **Download PNG** pada grafik mana saja (atau **Simpan Semua Grafik (PNG)**) — gambar akan langsung tersimpan ke folder `exports_grafik/` dan muncul di **Solution Explorer** Visual Studio.

> Catatan: Jika membuka melalui **File > Open > Project/Solution...** (`sps_enose_project.sln`) dan workload Python terpasang, `run_dashboard.py` sudah diset sebagai Startup File di `sps_enose_project.pyproj`.

### Cara 2: Melalui Terminal Visual Studio (`View > Terminal`)
Jika perintah `python` belum terbaca otomatis di PATH Windows (mengacu ke Microsoft Store alias), gunakan path lengkap Python 3.11 berikut:

- **Jalankan pipeline 8 dataset (Python → Rust):**
  ```powershell
  & "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe" scripts\run_pipeline.py
  ```
- **Jalankan dashboard web:**
  ```powershell
  & "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe" run_dashboard.py
  ```
  Atau cukup jalankan batch launcher:
  ```powershell
  .\start_dashboard.bat
  ```
