use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const SHARED_HEADERS: &[&str] = &[
    "shared_lang.h",
    "common_shared.h",
    "brdf_shared.h",
    "surface_models_shared.h",
    "compositional_shared.h",
    "tonemap_shared.h",
];

const METAL_SHADER_UNITS: &[&str] = &[
    "ibl_bake",
    "shadow",
    "depth_velocity",
    "forward",
    "post_fx",
];

const GLSL_HEADERS: &[&str] = &["scene_bindings.glsl", "forward_fiber_common.glsl"];

const GLSL_SHADERS: &[&str] = &[
    "bloom_downsample.comp",
    "bloom_upsample.comp",
    "depth_velocity.frag",
    "depth_velocity.vert",
    "depth_velocity_fiber.frag",
    "depth_velocity_fiber.vert",
    "depth_velocity_masked.vert",
    "depth_velocity_masked_standard.frag",
    "depth_velocity_masked_unlit.frag",
    "dof_coc.comp",
    "dof_gather.comp",
    "forward_composable_tissue.frag",
    "forward_dielectric_shell.frag",
    "forward_fiber.vert",
    "forward_fiber_core.frag",
    "forward_fiber_core.vert",
    "forward_fiber_fringe.frag",
    "forward_layered_surface.frag",
    "forward_main.vert",
    "forward_mineralized_wet.frag",
    "forward_overdraw.frag",
    "forward_clay.frag",
    "forward_xray.frag",
    "forward_wireframe.vert",
    "forward_wireframe.frag",
    "forward_pointcloud_depth.frag",
    "forward_points.vert",
    "forward_points.frag",
    "forward_refractive_chamber.frag",
    "forward_standard.frag",
    "forward_unlit.frag",
    "forward_wet_surface.frag",
    "fullscreen.vert",
    "gtao.comp",
    "gtao_upsample.comp",
    "hiz_downsample.comp",
    "hiz_init.comp",
    "ibl_dfg_lut.comp",
    "ibl_equirect_to_cube.comp",
    "ibl_prefilter_ggx.comp",
    "ibl_skin_sss_lut.comp",
    "ibl_studio_cube.comp",
    "post_tonemap.frag",
    "shadow_fiber.frag",
    "shadow_fiber.vert",
    "shadow_masked.vert",
    "shadow_masked_standard.frag",
    "shadow_masked_unlit.frag",
    "shadow_opaque.vert",
    "skin_mask.frag",
    "skybox.frag",
    "skybox.vert",
    "ssr.comp",
    "sss_separable.comp",
    "taa.comp",
];

fn find_glslc() -> Option<PathBuf> {
    if let Ok(explicit) = env::var("GLSLC") {
        let p = PathBuf::from(explicit);
        if Command::new(&p).arg("--version").output().is_ok() {
            return Some(p);
        }
    }
    if Command::new("glslc").arg("--version").output().is_ok() {
        return Some(PathBuf::from("glslc"));
    }
    let usr_local = PathBuf::from("/usr/local/bin/glslc");
    if usr_local.exists() && Command::new(&usr_local).arg("--version").output().is_ok() {
        return Some(usr_local);
    }
    if let Ok(sdk) = env::var("VULKAN_SDK") {
        let p = Path::new(&sdk).join("bin").join("glslc");
        if p.exists() && Command::new(&p).arg("--version").output().is_ok() {
            return Some(p);
        }
    }
    None
}

fn main() {
    println!("cargo:rustc-check-cfg=cfg(primat_has_render3d_metallib)");
    println!("cargo:rustc-check-cfg=cfg(primat_has_render3d_spv)");

    for hdr in SHARED_HEADERS {
        println!("cargo:rerun-if-changed=shaders/{hdr}");
    }

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let has_test_vulkan = env::var_os("CARGO_FEATURE_TEST_VULKAN").is_some();
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let shaders_dir = manifest_dir.join("shaders");

    if target_os == "macos" && !has_test_vulkan {
        for unit in METAL_SHADER_UNITS {
            println!("cargo:rerun-if-changed=shaders/{unit}.metal");
        }

        let mut air_paths = Vec::with_capacity(METAL_SHADER_UNITS.len());
        for unit in METAL_SHADER_UNITS {
            let src = shaders_dir.join(format!("{unit}.metal"));
            let air = out_dir.join(format!("{unit}.air"));
            let status = Command::new("xcrun")
                .args(["-sdk", "macosx", "metal", "-std=metal3.1", "-O2", "-I"])
                .arg(&shaders_dir)
                .arg("-c")
                .arg(&src)
                .arg("-o")
                .arg(&air)
                .status()
                .unwrap_or_else(|e| {
                    panic!("Failed to invoke `xcrun -sdk macosx metal` for {unit}.metal: {e}")
                });
            assert!(
                status.success(),
                "xcrun metal failed compiling shaders/{unit}.metal"
            );
            air_paths.push(air);
        }

        let metallib_out = out_dir.join("render3d.metallib");
        let mut link_cmd = Command::new("xcrun");
        link_cmd.args(["-sdk", "macosx", "metallib"]);
        for air in &air_paths {
            link_cmd.arg(air);
        }
        link_cmd.arg("-o").arg(&metallib_out);

        let link_status = link_cmd
            .status()
            .expect("Failed to invoke `xcrun -sdk macosx metallib`");
        assert!(
            link_status.success(),
            "xcrun metallib failed linking render3d.metallib"
        );

        println!("cargo:rustc-cfg=primat_has_render3d_metallib");
        return;
    }

    // Vulkan 1.4 SPIR-V build path (Linux/Windows default, or macOS `--features test-vulkan`)
    for hdr in GLSL_HEADERS {
        println!("cargo:rerun-if-changed=shaders/glsl/{hdr}");
    }
    for shader in GLSL_SHADERS {
        let spv_name = format!("{}.spv", shader.replace('.', "_"));
        println!("cargo:rerun-if-changed=shaders/glsl/{shader}");
        println!("cargo:rerun-if-changed=shaders/spv/{spv_name}");
    }

    let glsl_dir = shaders_dir.join("glsl");
    let precompiled_dir = shaders_dir.join("spv");
    let glslc = find_glslc();

    for shader in GLSL_SHADERS {
        let spv_name = format!("{}.spv", shader.replace('.', "_"));
        let dst = out_dir.join(&spv_name);
        if let Some(ref compiler) = glslc {
            let src = glsl_dir.join(shader);
            let status = Command::new(compiler)
                .args(["--target-env=vulkan1.2", "-O", "-I"])
                .arg(&shaders_dir)
                .arg(&src)
                .arg("-o")
                .arg(&dst)
                .status()
                .unwrap_or_else(|e| panic!("Failed invoking glslc on {shader}: {e}"));
            assert!(status.success(), "glslc failed compiling shaders/glsl/{shader}");
        } else {
            let precompiled = precompiled_dir.join(&spv_name);
            fs::copy(&precompiled, &dst).unwrap_or_else(|e| {
                panic!(
                    "glslc not found and failed copying precompiled SPIR-V {}: {e}",
                    precompiled.display()
                )
            });
        }
    }

    println!("cargo:rustc-cfg=primat_has_render3d_spv");
}
