#![cfg(windows)]
use std::process::Command;

#[test]
fn doctor_reports_do_not_expose_local_identity() {
    let dir = std::env::temp_dir()
        .join(format!("private-host-private-user-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    std::fs::write(dir.join("Qwen4-private-user-Q4_K_M.gguf"), []).unwrap();
    for mode in ["--json", "--report"] {
        let output = Command::new(env!("CARGO_BIN_EXE_omega-hip"))
            .env("USERNAME", "private-user")
            .env("COMPUTERNAME", "private-host")
            .env("ROCM_DEVICE", "private-host")
            .env("PATH", "")
            .args(["doctor", mode, "--runtime-bin"])
            .arg(&dir)
            .arg("--models-dir")
            .arg(&dir)
            .output()
            .unwrap();
        assert!(output.status.success());
        let text = String::from_utf8(output.stdout).unwrap();
        for secret in ["private-user", "private-host", ":\\"] {
            assert!(!text.contains(secret));
        }
        assert!(text.contains("AMD display driver"));
        if mode == "--json" {
            let doc: serde_json::Value = serde_json::from_str(&text).unwrap();
            assert!(doc["gpu"]["display_driver"].is_string());
            assert!(doc["gpu"]["driver_update_suggested"].is_boolean());
        }
    }
    std::fs::remove_dir_all(dir).unwrap();
}
