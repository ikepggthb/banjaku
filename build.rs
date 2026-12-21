use std::env;
use std::path::PathBuf;
use std::process::Command;

fn compile_hip(
    hipcc: &str,
    rocm_path: &str,
    hip_arch: &str,
    src: &PathBuf,
    lib: &PathBuf,
) {
    let status = Command::new(hipcc)
        .args(["-O3", "-shared", "-fPIC"])
        .arg(format!("--offload-arch={hip_arch}"))
        .arg(format!("-I{rocm_path}/include"))
        .arg(format!("-L{rocm_path}/lib"))
        .arg(format!("-Wl,-rpath,{rocm_path}/lib"))
        .arg(src)
        .arg("-lrocblas")
        .arg("-o")
        .arg(lib)
        .status()
        .unwrap_or_else(|e| panic!("failed to invoke `{hipcc}`: {e}"));
    assert!(
        status.success(),
        "`{hipcc}` failed with status {status} while compiling {}",
        src.display()
    );
}

fn main() {
    println!("cargo:rerun-if-changed=linetable.hip");
    println!("cargo:rerun-if-changed=linetable_v2.hip");
    println!("cargo:rerun-if-changed=linetable_v3.hip");
    println!("cargo:rerun-if-changed=linetable_v4.hip");
    println!("cargo:rerun-if-env-changed=HIP_ARCH");
    println!("cargo:rerun-if-env-changed=ROCM_PATH");
    println!("cargo:rerun-if-env-changed=HIPCC");

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let rocm_path = env::var("ROCM_PATH").unwrap_or_else(|_| "/opt/rocm".to_string());
    let hip_arch = env::var("HIP_ARCH").unwrap_or_else(|_| "gfx1201".to_string());
    let hipcc = env::var("HIPCC").unwrap_or_else(|_| {
        let candidate = PathBuf::from(&rocm_path).join("bin").join("hipcc");
        if candidate.exists() {
            candidate.to_string_lossy().into_owned()
        } else {
            "hipcc".to_string()
        }
    });

    compile_hip(
        &hipcc,
        &rocm_path,
        &hip_arch,
        &manifest_dir.join("linetable.hip"),
        &out_dir.join("liblinetable.so"),
    );
    compile_hip(
        &hipcc,
        &rocm_path,
        &hip_arch,
        &manifest_dir.join("linetable_v2.hip"),
        &out_dir.join("liblinetable_v2.so"),
    );
    compile_hip(
        &hipcc,
        &rocm_path,
        &hip_arch,
        &manifest_dir.join("linetable_v3.hip"),
        &out_dir.join("liblinetable_v3.so"),
    );
    compile_hip(
        &hipcc,
        &rocm_path,
        &hip_arch,
        &manifest_dir.join("linetable_v4.hip"),
        &out_dir.join("liblinetable_v4.so"),
    );

    println!("cargo:rustc-link-lib=dylib=linetable");
    println!("cargo:rustc-link-lib=dylib=linetable_v2");
    println!("cargo:rustc-link-lib=dylib=linetable_v3");
    println!("cargo:rustc-link-lib=dylib=linetable_v4");
    println!("cargo:rustc-link-lib=dylib=rocblas");
    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-search=native={rocm_path}/lib");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", out_dir.display());
    println!("cargo:rustc-link-arg=-Wl,-rpath,{rocm_path}/lib");
}
