use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os != "windows" {
        return;
    }

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let rc_path = manifest_dir.join("assets").join("replicant_editor.rc");
    let ico_path = manifest_dir.join("assets").join("replicant_editor.ico");

    println!("cargo:rerun-if-env-changed=RC");
    println!("cargo:rerun-if-changed={}", rc_path.display());
    println!("cargo:rerun-if-changed={}", ico_path.display());

    let Some(rc_exe) = find_resource_compiler() else {
        println!(
            "cargo:warning=Could not find rc.exe or llvm-rc.exe; replicant_editor.exe will use the generic app icon."
        );
        return;
    };

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let res_path = out_dir.join("replicant_editor.res");

    let is_llvm_rc = rc_exe
        .file_name()
        .and_then(|n| n.to_str())
        .map(|n| n.to_ascii_lowercase().contains("llvm-rc"))
        .unwrap_or(false);

    let mut cmd = Command::new(&rc_exe);
    if !is_llvm_rc {
        cmd.arg("/nologo");
    }
    cmd.arg("/fo").arg(&res_path).arg(&rc_path);

    let output = cmd.output().unwrap_or_else(|err| {
        panic!(
            "failed to run resource compiler '{}': {err}",
            rc_exe.display()
        )
    });

    if !output.status.success() {
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        panic!(
            "resource compiler '{}' failed for '{}':\nstdout:\n{stdout}\nstderr:\n{stderr}",
            rc_exe.display(),
            rc_path.display()
        );
    }

    println!("cargo:rustc-link-arg-bin=replicant_editor={}", res_path.display());
}

fn find_resource_compiler() -> Option<PathBuf> {
    if let Ok(explicit) = env::var("RC")
        && !explicit.is_empty()
    {
        return Some(PathBuf::from(explicit));
    }

    for candidate in ["rc.exe", "llvm-rc.exe", "llvm-rc"] {
        if command_exists(candidate) {
            return Some(PathBuf::from(candidate));
        }
    }

    find_windows_sdk_rc()
}

fn command_exists(exe: &str) -> bool {
    let Some(path_var) = env::var_os("PATH") else {
        return false;
    };
    env::split_paths(&path_var).any(|dir| dir.join(exe).is_file())
}

fn find_windows_sdk_rc() -> Option<PathBuf> {
    let arch = match env::var("CARGO_CFG_TARGET_ARCH").as_deref() {
        Ok("x86_64") => "x64",
        Ok("x86") => "x86",
        Ok("aarch64") => "arm64",
        _ => "x64",
    };

    let program_files_x86 =
        env::var("ProgramFiles(x86)").unwrap_or_else(|_| r"C:\Program Files (x86)".to_string());
    let kits_bin = Path::new(&program_files_x86)
        .join("Windows Kits")
        .join("10")
        .join("bin");

    let mut versions: Vec<PathBuf> = fs::read_dir(&kits_bin)
        .ok()?
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| path.is_dir())
        .collect();
    versions.sort();
    versions.reverse();

    for version_dir in versions {
        let candidate = version_dir.join(arch).join("rc.exe");
        if candidate.is_file() {
            return Some(candidate);
        }
    }

    None
}
