use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn find_workspace_root() -> PathBuf {
    let cur = env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    if cur.join("run_dashboard.py").exists() {
        return cur;
    }
    if let Ok(exe) = env::current_exe() {
        let mut p = exe.parent().map(Path::to_path_buf).unwrap_or(cur.clone());
        for _ in 0..6 {
            if p.join("run_dashboard.py").exists() {
                return p;
            }
            if let Some(parent) = p.parent() {
                p = parent.to_path_buf();
            } else {
                break;
            }
        }
    }
    cur
}

fn find_python() -> String {
    if let Ok(local) = env::var("LOCALAPPDATA") {
        let py311 = PathBuf::from(local).join("Programs\\Python\\Python311\\python.exe");
        if py311.exists() {
            return py311.to_string_lossy().to_string();
        }
    }
    "python".to_string()
}

fn main() {
    let root = find_workspace_root();
    let py = find_python();
    println!("Workspace : {}", root.display());
    println!("Python    : {}", py);
    println!("Menjalankan dashboard SPS E-Nose (http://127.0.0.1:8765)...");

    let status = Command::new(&py)
        .arg(root.join("run_dashboard.py"))
        .current_dir(&root)
        .status();

    match status {
        Ok(st) => std::process::exit(st.code().unwrap_or(0)),
        Err(e) => {
            eprintln!("Gagal menjalankan Python ({}): {}", py, e);
            std::process::exit(1);
        }
    }
}
