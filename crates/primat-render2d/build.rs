use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const GLSL_SHADERS: &[&str] = &[
    "vs_analytic.vert",
    "fs_analytic.frag",
    "vs_path.vert",
    "fs_path_direct.frag",
    "vs_fullscreen.vert",
    "fs_gaussian_blur.frag",
];

fn find_glslc() -> Option<PathBuf> {
    let exe_name = if cfg!(windows) { "glslc.exe" } else { "glslc" };

    if let Some(explicit) = env::var_os("GLSLC") {
        let p = PathBuf::from(explicit);
        if p.is_file() {
            return Some(p);
        }
    }

    if let Some(paths) = env::var_os("PATH") {
        for dir in env::split_paths(&paths) {
            let candidate = dir.join(exe_name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }

    let usr_local = Path::new("/usr/local/bin").join(exe_name);
    if usr_local.is_file() {
        return Some(usr_local);
    }

    if let Some(sdk) = env::var_os("VULKAN_SDK") {
        let candidate = PathBuf::from(sdk).join("bin").join(exe_name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }

    None
}

fn compile_metal(manifest_dir: &Path, out_dir: &Path) {
    let shaders_dir = manifest_dir.join("shaders");
    let src_metal = shaders_dir.join("render2d.metal");
    let air_out = out_dir.join("render2d.air");
    let metallib_out = out_dir.join("render2d.metallib");

    let compile_air = Command::new("xcrun")
        .args(["-sdk", "macosx", "metal", "-std=metal3.1", "-O2", "-I"])
        .arg(&shaders_dir)
        .arg("-c")
        .arg(&src_metal)
        .arg("-o")
        .arg(&air_out)
        .status()
        .expect("Failed to invoke `xcrun -sdk macosx metal`");
    assert!(
        compile_air.success(),
        "xcrun metal failed compiling shaders/render2d.metal"
    );

    let link_lib = Command::new("xcrun")
        .args(["-sdk", "macosx", "metallib"])
        .arg(&air_out)
        .arg("-o")
        .arg(&metallib_out)
        .status()
        .expect("Failed to invoke `xcrun -sdk macosx metallib`");
    assert!(
        link_lib.success(),
        "xcrun metallib failed linking render2d.metallib"
    );

    println!("cargo:rustc-cfg=primat_has_metallib");
}

fn compile_or_copy_vulkan_spirv(manifest_dir: &Path, out_dir: &Path) {
    let shaders_dir = manifest_dir.join("shaders");
    let glsl_dir = shaders_dir.join("glsl");
    let spv_dir = shaders_dir.join("spv");

    if let Some(glslc) = find_glslc() {
        for shader in GLSL_SHADERS {
            let src = glsl_dir.join(shader);
            let dst = out_dir.join(format!("{shader}.spv"));
            let status = Command::new(&glslc)
                .args(["--target-env=vulkan1.3", "-O", "-I"])
                .arg(&shaders_dir)
                .arg(&src)
                .arg("-o")
                .arg(&dst)
                .status()
                .unwrap_or_else(|e| panic!("failed to run {}: {e}", glslc.display()));
            assert!(
                status.success(),
                "glslc failed compiling {}",
                src.display()
            );
        }
    } else {
        for shader in GLSL_SHADERS {
            let prebuilt = spv_dir.join(format!("{shader}.spv"));
            let dst = out_dir.join(format!("{shader}.spv"));
            fs::copy(&prebuilt, &dst).unwrap_or_else(|e| {
                panic!(
                    "glslc not found and prebuilt SPIR-V {} could not be copied: {e}",
                    prebuilt.display()
                )
            });
        }
    }
}

fn main() {
    println!("cargo:rerun-if-changed=shaders/render2d_shared.h");
    println!("cargo:rerun-if-changed=shaders/render2d.metal");
    println!("cargo:rustc-check-cfg=cfg(primat_has_metallib)");

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let test_vulkan = env::var_os("CARGO_FEATURE_TEST_VULKAN").is_some();

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));

    if target_os == "macos" && !test_vulkan {
        compile_metal(&manifest_dir, &out_dir);
    } else {
        println!("cargo:rerun-if-env-changed=GLSLC");
        println!("cargo:rerun-if-env-changed=VULKAN_SDK");
        for shader in GLSL_SHADERS {
            println!("cargo:rerun-if-changed=shaders/glsl/{shader}");
            println!("cargo:rerun-if-changed=shaders/spv/{shader}.spv");
        }
        compile_or_copy_vulkan_spirv(&manifest_dir, &out_dir);
    }
}
