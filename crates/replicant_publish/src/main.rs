//! Headless CLI for publishing a Replicant project into a standalone binary.
//!
//! Usage:
//!   `replicant-publish <project_dir> [--out <dir>] [--sidecar | --single-binary] [--dev] [--signed-macos-app]`

use std::path::PathBuf;

use replicant_project::{AssetBundleMode, LoadedProject};
use replicant_publish::{PublishError, PublishOptions, PublishRunner};

fn main() {
    let mut args = std::env::args().skip(1);
    let Some(project_arg) = args.next() else {
        print_usage();
        std::process::exit(2);
    };
    if project_arg == "-h" || project_arg == "--help" {
        print_usage();
        return;
    }

    let mut options = PublishOptions::default();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--out" | "-o" => {
                let Some(val) = args.next() else {
                    eprintln!("error: --out requires a directory path");
                    std::process::exit(2);
                };
                options.output_dir = Some(PathBuf::from(val));
            }
            "--sidecar" => {
                options.bundle_mode_override = Some(AssetBundleMode::SidecarPak);
            }
            "--single-binary" => {
                options.bundle_mode_override = Some(AssetBundleMode::SingleBinary);
            }
            "--dev" => {
                options.dev_profile = true;
            }
            "--macos-app" => {
                options.macos_app_bundle = true;
            }
            "--signed-macos-app" => {
                options.signed_macos_app = true;
            }
            other => {
                eprintln!("error: unknown argument '{other}'");
                print_usage();
                std::process::exit(2);
            }
        }
    }

    let project = match LoadedProject::open(&PathBuf::from(&project_arg)) {
        Ok(p) => p,
        Err(err) => {
            eprintln!("error: {err}");
            std::process::exit(1);
        }
    };

    println!("Publishing '{}'...", project.name());
    match PublishRunner::publish_sync(&project, &options) {
        Ok(res) => {
            for w in &res.warnings {
                eprintln!("warning: {w}");
            }
            println!(
                "Published successfully in {:.2}s ({:?}, {} assets, {} bytes packed)",
                res.duration.as_secs_f64(),
                res.effective_bundle_mode,
                res.pak_stats.file_count,
                res.pak_stats.packed_bytes
            );
            println!("  Binary: {}", res.executable_path.display());
            if let Some(ref sidecar) = res.sidecar_pak_path {
                println!("  Pak:    {}", sidecar.display());
            }
            if let Some(ref bundle) = res.app_bundle_path {
                println!("  Bundle: {}", bundle.display());
            }
        }
        Err(PublishError::BuildFailed {
            message,
            diagnostics,
        }) => {
            eprintln!("error: {message}");
            for diag in diagnostics {
                eprintln!("{}", diag.rendered);
            }
            std::process::exit(1);
        }
        Err(err) => {
            eprintln!("error: {err}");
            std::process::exit(1);
        }
    }
}

fn print_usage() {
    eprintln!(
        "Usage: replicant-publish <project_dir> [--out <dir>] [--sidecar | --single-binary] [--dev] [--signed-macos-app]"
    );
}
