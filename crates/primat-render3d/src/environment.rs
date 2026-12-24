//! Shared studio and custom HDRI IBL environment math (3-band L2 SH irradiance integration)
//! and GPU-baked cubemap / DFG / subsurface LUT handles (§5.2, §5.4).

use std::collections::HashMap;

use glam::Vec3;
use primat_gpu::{Extent2D, TextureId};
use primat_view3d::EnvironmentId;

/// Default baked studio cubemap base face resolution (`256×256` RGBA16Float).
pub const STUDIO_IBL_CUBE_SIZE: u32 = 256;
/// Number of prefiltered GGX roughness mip levels (`256, 128, 64, 32, 16, 8`).
pub const STUDIO_IBL_MIP_LEVELS: u32 = 6;
/// Split-sum multi-scatter DFG LUT resolution (`128×128` RG16Float).
pub const DFG_LUT_SIZE: u32 = 128;
/// Pre-integrated curvature × N·L subsurface LUT resolution (`64×64` RGBA16Float).
pub const SKIN_SSS_LUT_SIZE: u32 = 64;

/// Studio 3-Softbox HDR Radiance function used for the default reference environment.
pub fn eval_studio_hdr_radiance(dir: Vec3, roughness: f32) -> Vec3 {
    let alpha2 = (roughness * roughness).max(1e-3);
    let sky_t = (dir.y * 0.5 + 0.5).clamp(0.0, 1.0);
    let mut rad = Vec3::new(0.14, 0.15, 0.18).lerp(Vec3::new(0.38, 0.44, 0.54), sky_t);

    // 1. Key warm beauty softbox
    {
        let box_dir = Vec3::new(0.45, 0.52, 0.72).normalize();
        let k_sharp = 28.0_f32;
        let k_eff = k_sharp / (1.0 + k_sharp * alpha2 * 2.2);
        let energy_norm = (k_eff + 1.0) / (k_sharp + 1.0);
        let cos_a = dir.dot(box_dir).clamp(-1.0, 1.0);
        rad += Vec3::new(7.2, 6.8, 6.2) * (energy_norm * (-k_eff * (1.0 - cos_a)).exp());
    }
    // 2. Cool opposite fill softbox
    {
        let box_dir = Vec3::new(-0.62, 0.34, 0.70).normalize();
        let k_sharp = 18.0_f32;
        let k_eff = k_sharp / (1.0 + k_sharp * alpha2 * 2.2);
        let energy_norm = (k_eff + 1.0) / (k_sharp + 1.0);
        let cos_a = dir.dot(box_dir).clamp(-1.0, 1.0);
        rad += Vec3::new(2.2, 2.6, 3.3) * (energy_norm * (-k_eff * (1.0 - cos_a)).exp());
    }
    // 3. Overhead back-rim strip softbox
    {
        let box_dir = Vec3::new(0.0, 0.94, -0.34).normalize();
        let k_sharp = 32.0_f32;
        let k_eff = k_sharp / (1.0 + k_sharp * alpha2 * 2.2);
        let energy_norm = (k_eff + 1.0) / (k_sharp + 1.0);
        let cos_a = dir.dot(box_dir).clamp(-1.0, 1.0);
        rad += Vec3::new(3.2, 3.2, 3.4) * (energy_norm * (-k_eff * (1.0 - cos_a)).exp());
    }
    rad
}

/// Metal/OpenGL cubemap face direction mapping (`+X, -X, +Y, -Y, +Z, -Z`).
pub fn cubemap_face_dir(face: u32, u: f32, v: f32) -> Vec3 {
    match face {
        0 => Vec3::new(1.0, -v, -u).normalize(),
        1 => Vec3::new(-1.0, -v, u).normalize(),
        2 => Vec3::new(u, 1.0, v).normalize(),
        3 => Vec3::new(u, -1.0, -v).normalize(),
        4 => Vec3::new(u, -v, 1.0).normalize(),
        _ => Vec3::new(-u, -v, -1.0).normalize(),
    }
}

/// Integrates an arbitrary directional linear HDR radiance function `eval_rad(dir)` into
/// 9 raw 3-band L2 SH radiance coefficients over `6 × 64 × 64` solid-angle-weighted cubemap texels.
pub fn integrate_sh_irradiance<F>(mut eval_rad: F) -> [[f32; 4]; 9]
where
    F: FnMut(Vec3) -> Vec3,
{
    const SZ: u32 = 64;
    let mut sh = [Vec3::ZERO; 9];
    let mut weight_sum = 0.0_f64;

    for face in 0..6u32 {
        for y in 0..SZ {
            let v = ((y as f32 + 0.5) / SZ as f32) * 2.0 - 1.0;
            for x in 0..SZ {
                let u = ((x as f32 + 0.5) / SZ as f32) * 2.0 - 1.0;
                let d = cubemap_face_dir(face, u, v);
                let rad = eval_rad(d).max(Vec3::ZERO);

                let tmp = 1.0 + (u as f64) * (u as f64) + (v as f64) * (v as f64);
                let dw = (4.0 / (tmp.sqrt() * tmp)) as f32;
                weight_sum += dw as f64;

                sh[0] += rad * (0.282095 * dw);
                sh[1] += rad * (-0.488603 * d.y * dw);
                sh[2] += rad * (0.488603 * d.z * dw);
                sh[3] += rad * (-0.488603 * d.x * dw);
                sh[4] += rad * (1.092548 * d.x * d.y * dw);
                sh[5] += rad * (-1.092548 * d.y * d.z * dw);
                sh[6] += rad * (0.315392 * (3.0 * d.z * d.z - 1.0) * dw);
                sh[7] += rad * (-1.092548 * d.x * d.z * dw);
                sh[8] += rad * (0.546274 * (d.x * d.x - d.y * d.y) * dw);
            }
        }
    }

    let norm = if weight_sum > 0.0 {
        ((4.0 * std::f64::consts::PI) / weight_sum) as f32
    } else {
        1.0
    };

    let mut out = [[0.0_f32; 4]; 9];
    for i in 0..9 {
        let c = sh[i] * norm;
        out[i] = [c.x, c.y, c.z, 0.0];
    }
    out
}

/// Computes exact 9-coefficient 3-band SH radiance coefficients for the default studio environment.
pub fn compute_studio_sh_irradiance() -> [[f32; 4]; 9] {
    integrate_sh_irradiance(|d| eval_studio_hdr_radiance(d, 0.0))
}

/// Computes 3-band L2 SH radiance coefficients from an equirectangular linear RGB panorama (`top row = +Y zenith`).
pub fn compute_sh_from_equirectangular(
    width: u32,
    height: u32,
    pixels: &[[f32; 3]],
) -> [[f32; 4]; 9] {
    if width == 0 || height == 0 || pixels.len() < (width as usize).saturating_mul(height as usize) {
        return [[0.0; 4]; 9];
    }
    let w = width as usize;
    let h = height as usize;
    integrate_sh_irradiance(|dir| {
        let phi = dir.z.atan2(dir.x);
        let u = (phi / std::f32::consts::TAU + 0.5).rem_euclid(1.0);
        let v = (dir.y.clamp(-1.0, 1.0).acos() / std::f32::consts::PI).clamp(0.0, 1.0);

        let fx = u * (w as f32) - 0.5;
        let fy = (v * (h as f32) - 0.5).clamp(0.0, (h - 1) as f32);
        let x0 = (fx.floor() as isize).rem_euclid(w as isize) as usize;
        let x1 = (x0 + 1) % w;
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(h - 1);
        let tx = fx - fx.floor();
        let ty = fy - (y0 as f32);

        let c00 = Vec3::from_array(pixels[y0 * w + x0]);
        let c10 = Vec3::from_array(pixels[y0 * w + x1]);
        let c01 = Vec3::from_array(pixels[y1 * w + x0]);
        let c11 = Vec3::from_array(pixels[y1 * w + x1]);
        c00.lerp(c10, tx).lerp(c01.lerp(c11, tx), ty)
    })
}

/// Computes 3-band L2 SH radiance coefficients from 6 square cubemap faces (`+X, -X, +Y, -Y, +Z, -Z`).
pub fn compute_sh_from_cubemap_faces(
    face_size: u32,
    faces: &[Vec<[f32; 3]>; 6],
) -> [[f32; 4]; 9] {
    let sz = face_size as usize;
    if sz == 0 || faces.iter().any(|f| f.len() < sz.saturating_mul(sz)) {
        return [[0.0; 4]; 9];
    }
    integrate_sh_irradiance(|dir| sample_cubemap_faces_cpu(dir, sz, faces))
}

fn sample_cubemap_faces_cpu(dir: Vec3, sz: usize, faces: &[Vec<[f32; 3]>; 6]) -> Vec3 {
    let ax = dir.x.abs();
    let ay = dir.y.abs();
    let az = dir.z.abs();
    let (face, u, v) = if ax >= ay && ax >= az {
        let ma = ax.max(1e-6);
        if dir.x >= 0.0 {
            (0usize, -dir.z / ma, -dir.y / ma)
        } else {
            (1usize, dir.z / ma, -dir.y / ma)
        }
    } else if ay >= ax && ay >= az {
        let ma = ay.max(1e-6);
        if dir.y >= 0.0 {
            (2usize, dir.x / ma, dir.z / ma)
        } else {
            (3usize, dir.x / ma, -dir.z / ma)
        }
    } else {
        let ma = az.max(1e-6);
        if dir.z >= 0.0 {
            (4usize, dir.x / ma, -dir.y / ma)
        } else {
            (5usize, -dir.x / ma, -dir.y / ma)
        }
    };
    let s = ((u * 0.5 + 0.5) * (sz as f32) - 0.5).clamp(0.0, (sz - 1) as f32);
    let t = ((v * 0.5 + 0.5) * (sz as f32) - 0.5).clamp(0.0, (sz - 1) as f32);
    let x0 = s.floor() as usize;
    let x1 = (x0 + 1).min(sz - 1);
    let y0 = t.floor() as usize;
    let y1 = (y0 + 1).min(sz - 1);
    let tx = s - (x0 as f32);
    let ty = t - (y0 as f32);
    let slice = &faces[face];
    let c00 = Vec3::from_array(slice[y0 * sz + x0]);
    let c10 = Vec3::from_array(slice[y0 * sz + x1]);
    let c01 = Vec3::from_array(slice[y1 * sz + x0]);
    let c11 = Vec3::from_array(slice[y1 * sz + x1]);
    c00.lerp(c10, tx).lerp(c01.lerp(c11, tx), ty)
}

/// Evaluates diffuse irradiance / PI from 9 raw SH coefficients on CPU (matching `eval_sh_diffuse_irradiance` in `brdf.h`).
pub fn eval_sh_irradiance_cpu(sh: &[[f32; 3]; 9], dir: Vec3) -> Vec3 {
    let n = dir.normalize_or(Vec3::Y);
    let c = |i: usize| Vec3::from_array(sh[i]);
    let irrad = c(0) * 0.282095
        + c(1) * (-0.325735 * n.y)
        + c(2) * (0.325735 * n.z)
        + c(3) * (-0.325735 * n.x)
        + c(4) * (0.273137 * n.x * n.y)
        + c(5) * (-0.273137 * n.y * n.z)
        + c(6) * (0.078848 * (3.0 * n.z * n.z - 1.0))
        + c(7) * (-0.273137 * n.x * n.z)
        + c(8) * (0.136569 * (n.x * n.x - n.y * n.y));
    irrad.max(Vec3::ZERO)
}

/// Uniform unit-radiance (`L = 1.0`) 3-band SH coefficients for white-furnace validation (`sh[0] = sqrt(4*pi)`).
pub fn uniform_white_sh_irradiance() -> [[f32; 4]; 9] {
    let c0 = (4.0_f32 * std::f32::consts::PI).sqrt();
    let mut out = [[0.0_f32; 4]; 9];
    out[0] = [c0, c0, c0, 0.0];
    out
}

/// Deterministic FNV-1a checksum of SH coefficients + bake configuration parameters (§4.2, §5.2).
pub fn compute_ibl_checksum(sh: &[[f32; 4]; 9], cube_size: u32, mip_levels: u32) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let prime: u64 = 0x0000_0100_0000_01b3;
    let mut feed = |bytes: &[u8]| {
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(prime);
        }
    };
    feed(&cube_size.to_le_bytes());
    feed(&mip_levels.to_le_bytes());
    feed(&DFG_LUT_SIZE.to_le_bytes());
    feed(&SKIN_SSS_LUT_SIZE.to_le_bytes());
    for coeff in sh {
        for &v in coeff {
            let bits = if v == 0.0 { 0u32 } else { v.to_bits() };
            feed(&bits.to_le_bytes());
        }
    }
    h
}

/// GPU-baked custom HDRI environment cubemap + 3-band L2 SH irradiance keyed by `EnvironmentId`.
#[derive(Debug, Clone)]
pub struct BakedEnvironmentRecord {
    pub cube_tex: TextureId,
    pub cube_size: u32,
    pub mip_levels: u32,
    pub sh_irradiance: [[f32; 4]; 9],
    pub checksum: u64,
}

/// Shared GPU environment & fallback assets created once per `Renderer3d` device (§5.2).
#[derive(Debug, Clone)]
pub struct EnvironmentAssets {
    pub studio_ibl_cube: TextureId,
    pub white_furnace_cube: Option<TextureId>,
    pub sh_override_cube: Option<(u64, TextureId)>,
    pub custom_environments: HashMap<EnvironmentId, BakedEnvironmentRecord>,
    pub ibl_mip_levels: u32,
    pub studio_sh: [[f32; 4]; 9],
    pub dfg_lut: TextureId,
    pub skin_sss_lut: TextureId,
    pub dummy_white_rgba8: TextureId,
    pub dummy_flat_normal_rgba8: TextureId,
    pub dummy_black_hdr: TextureId,
    pub dummy_screen_ao: TextureId,
    pub dummy_skin_mask_r8: TextureId,
    pub dummy_shadow_array: TextureId,
    pub checksum: u64,
}

impl EnvironmentAssets {
    /// Deterministic checksum of baked SH irradiance + bake parameters.
    #[inline]
    pub fn ibl_checksum(&self) -> u64 {
        self.checksum
    }

    #[inline]
    pub fn cube_extent(&self) -> Extent2D {
        Extent2D::new(STUDIO_IBL_CUBE_SIZE, STUDIO_IBL_CUBE_SIZE)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn studio_sh_irradiance_is_positive_deterministic_and_unit_white_exact() {
        let sh = compute_studio_sh_irradiance();
        let sh2 = compute_studio_sh_irradiance();
        assert_eq!(sh, sh2);
        // L0 band must be strongly positive
        assert!(sh[0][0] > 1.0 && sh[0][1] > 1.0 && sh[0][2] > 1.0);
        // Checksum must be deterministic and non-zero
        let c1 = compute_ibl_checksum(&sh, STUDIO_IBL_CUBE_SIZE, STUDIO_IBL_MIP_LEVELS);
        let c2 = compute_ibl_checksum(&sh2, STUDIO_IBL_CUBE_SIZE, STUDIO_IBL_MIP_LEVELS);
        assert_eq!(c1, c2);
        assert_ne!(c1, 0);

        // Verify uniform white SH evaluates to exact (1.0, 1.0, 1.0) in brdf.h formula
        let white = uniform_white_sh_irradiance();
        let eval_r = white[0][0] * 0.282095;
        assert!((eval_r - 1.0).abs() < 1e-4, "expected 1.0, got {eval_r}");

        // Equirectangular constant unit-white HDRI integrates to the exact same white SH!
        let eq = vec![[1.0_f32; 3]; 32 * 16];
        let eq_sh = compute_sh_from_equirectangular(32, 16, &eq);
        assert!((eq_sh[0][0] * 0.282095 - 1.0).abs() < 1e-3);
    }
}
