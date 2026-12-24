//! Photometric light packing, per-part local light culling, and Reversed-Z shadow matrix stabilization (§5.1, §5.2, §5.3).

use glam::{Mat4, Vec3};
use primat_view3d::{Aabb3, LightDesc3D, LightId, ShadowQualityMode};

use crate::abi::{
    GpuLight, GpuShadowCascade, LIGHT_KIND_DIRECTIONAL, LIGHT_KIND_POINT, LIGHT_KIND_SPOT,
    MAX_SHADOW_MAPS, SHADOW_TYPE_PCF3X3, SHADOW_TYPE_PCSS, ShadowPassUniforms,
};

/// Reversed-Z right-handed perspective projection (`near -> 1.0, far -> 0.0`, Metal clip `z in [0, 1]`).
pub fn perspective_rh_reversed_z(fov_y_rad: f32, aspect: f32, near: f32, far: f32) -> Mat4 {
    let f_y = 1.0 / (fov_y_rad.clamp(0.05, std::f32::consts::PI - 0.05) * 0.5).tan();
    let safe_aspect = aspect.max(0.01);
    let n = near.max(0.001);
    let f = far.max(n + 0.01);
    let inv_fn = 1.0 / (f - n);
    Mat4::from_cols_array(&[
        f_y / safe_aspect, 0.0, 0.0, 0.0,
        0.0, f_y, 0.0, 0.0,
        0.0, 0.0, n * inv_fn, -1.0,
        0.0, 0.0, (f * n) * inv_fn, 0.0,
    ])
}

/// Reversed-Z right-handed orthographic projection (`z_view = -near -> 1.0, z_view = -far -> 0.0`).
/// Supports arbitrary `near < far` (including negative `near` for light-centered ortho volumes).
pub fn orthographic_rh_reversed_z(
    left: f32,
    right: f32,
    bottom: f32,
    top: f32,
    near: f32,
    far: f32,
) -> Mat4 {
    let rml = (right - left).max(1e-4);
    let tmb = (top - bottom).max(1e-4);
    let fmn = (far - near).max(1e-4);
    Mat4::from_cols_array(&[
        2.0 / rml, 0.0, 0.0, 0.0,
        0.0, 2.0 / tmb, 0.0, 0.0,
        0.0, 0.0, 1.0 / fmn, 0.0,
        -(right + left) / rml, -(top + bottom) / tmb, far / fmn, 1.0,
    ])
}

/// Prepared shadow pass job for one slice of the `depth2d_array<float>` shadow atlas.
#[derive(Debug, Clone, Copy)]
pub struct ShadowMapJob {
    pub slice: usize,
    pub light_id: LightId,
    pub pass_uniforms: ShadowPassUniforms,
    pub cascade: GpuShadowCascade,
}

/// Prepared frame lighting arrays ready for GPU upload and per-part light culling.
#[derive(Debug, Clone)]
pub struct PackedSceneLights {
    pub gpu_lights: Vec<GpuLight>,
    pub light_bounds: Vec<Option<Aabb3>>,
    pub shadow_jobs: Vec<ShadowMapJob>,
    pub shadow_cascades: Vec<GpuShadowCascade>,
    /// Unit vector pointing TOWARD the primary key directional light.
    pub key_light_toward_dir: Vec3,
    /// Slice index of the primary key light's shadow map, or `-1` if none.
    pub key_shadow_idx: i32,
    /// Deterministic invalidation key for the rendered shadow depth map slices (independent of PCF/PCSS filter mode).
    pub shadow_depth_key: u64,
    /// Deterministic invalidation key for the view cache (includes shadow filter mode).
    pub shadow_invalidation_key: u64,
}

/// Packs all scene lights (supporting 64+ active lights with zero truncation) and builds
/// texel-stabilized Reversed-Z shadow matrices for up to `MAX_SHADOW_MAPS` directional/spot casters.
pub fn pack_scene_lights(
    lights: &[(LightId, LightDesc3D)],
    caster_world_bounds: Aabb3,
    shadow_mode: ShadowQualityMode,
    shadow_map_size: u32,
    shadow_penumbra_scale: f32,
    caster_geometry_hash: u64,
) -> PackedSceneLights {
    let mut gpu_lights = Vec::with_capacity(lights.len().max(1));
    let mut light_bounds = Vec::with_capacity(lights.len());
    let mut shadow_jobs = Vec::with_capacity(MAX_SHADOW_MAPS);
    let mut shadow_cascades = Vec::with_capacity(MAX_SHADOW_MAPS);

    let shadows_enabled = shadow_mode != ShadowQualityMode::Off && shadow_map_size > 0;
    let shadow_type_f = match shadow_mode {
        ShadowQualityMode::PcssSoft => SHADOW_TYPE_PCSS as f32,
        _ => SHADOW_TYPE_PCF3X3 as f32,
    };

    let mut key_light_toward_dir = Vec3::new(0.45, 0.52, 0.72).normalize();
    let mut key_light_found = false;
    let mut key_shadow_idx: i32 = -1;

    let mut depth_key = Fnv1a64::new();
    depth_key.write_u64(caster_geometry_hash);
    depth_key.write_u32(shadow_map_size);
    if caster_world_bounds.is_valid() {
        depth_key.write_vec3(caster_world_bounds.min);
        depth_key.write_vec3(caster_world_bounds.max);
    }

    for &(light_id, desc) in lights {
        let mut assigned_shadow_idx: i32 = -1;

        if shadows_enabled && desc.casts_shadows() && shadow_jobs.len() < MAX_SHADOW_MAPS {
            match desc {
                LightDesc3D::Directional {
                    direction,
                    shadow_bias,
                    shadow_normal_bias,
                    ..
                } => {
                    let slice = shadow_jobs.len();
                    let (vp, travel) = build_stabilized_directional_shadow_matrix(
                        direction,
                        caster_world_bounds,
                        shadow_map_size,
                    );
                    let texel = 1.0 / (shadow_map_size.max(1) as f32);
                    let cascade = GpuShadowCascade {
                        light_view_proj: vp.to_cols_array_2d(),
                        texel_size_bias_type: [
                            texel,
                            shadow_bias.max(0.0002),
                            shadow_normal_bias.max(0.001),
                            shadow_type_f,
                        ],
                    };
                    let pass_uniforms = ShadowPassUniforms {
                        light_view_proj: vp.to_cols_array_2d(),
                        light_dir_or_pos_ortho: [travel.x, travel.y, travel.z, 1.0],
                        params: [0.28, shadow_bias, shadow_normal_bias, texel],
                    };
                    shadow_jobs.push(ShadowMapJob {
                        slice,
                        light_id,
                        pass_uniforms,
                        cascade,
                    });
                    shadow_cascades.push(cascade);
                    assigned_shadow_idx = slice as i32;
                    depth_key.write_u64(light_id.0);
                    depth_key.write_u64(desc.shadow_key_hash());
                }
                LightDesc3D::Spot {
                    position,
                    direction,
                    range,
                    outer_cone_rad,
                    shadow_bias,
                    shadow_normal_bias,
                    ..
                } => {
                    let slice = shadow_jobs.len();
                    let vp = build_spot_shadow_matrix(position, direction, outer_cone_rad, range);
                    let texel = 1.0 / (shadow_map_size.max(1) as f32);
                    let cascade = GpuShadowCascade {
                        light_view_proj: vp.to_cols_array_2d(),
                        texel_size_bias_type: [
                            texel,
                            shadow_bias.max(0.0002),
                            shadow_normal_bias.max(0.001),
                            shadow_type_f,
                        ],
                    };
                    let pass_uniforms = ShadowPassUniforms {
                        light_view_proj: vp.to_cols_array_2d(),
                        light_dir_or_pos_ortho: [position.x, position.y, position.z, 0.0],
                        params: [0.28, shadow_bias, shadow_normal_bias, texel],
                    };
                    shadow_jobs.push(ShadowMapJob {
                        slice,
                        light_id,
                        pass_uniforms,
                        cascade,
                    });
                    shadow_cascades.push(cascade);
                    assigned_shadow_idx = slice as i32;
                    depth_key.write_u64(light_id.0);
                    depth_key.write_u64(desc.shadow_key_hash());
                }
                LightDesc3D::Point { .. } => {
                    // Baseline §5.3: directional + spot shadows; point lights use direct lighting.
                }
            }
        }

        let gpu_light = match desc {
            LightDesc3D::Directional {
                direction,
                color_linear,
                intensity_lux,
                shadow_bias,
                shadow_normal_bias,
                bulb_radius,
                ..
            } => {
                let travel = direction.normalize_or(Vec3::new(-0.45, -0.52, -0.72).normalize());
                if !key_light_found || assigned_shadow_idx >= 0 && key_shadow_idx < 0 {
                    key_light_toward_dir = -travel;
                    key_light_found = true;
                    if assigned_shadow_idx >= 0 {
                        key_shadow_idx = assigned_shadow_idx;
                    }
                }
                GpuLight {
                    pos_or_dir_kind: [travel.x, travel.y, travel.z, LIGHT_KIND_DIRECTIONAL as f32],
                    color_intensity: [
                        color_linear[0],
                        color_linear[1],
                        color_linear[2],
                        intensity_lux.max(0.0),
                    ],
                    spot_dir_range: [0.0, 0.0, 0.0, 0.0],
                    cones_shadow_idx: [1.0, 0.0, assigned_shadow_idx as f32, bulb_radius.max(0.005)],
                    shadow_bias_normal_penumbra: [
                        shadow_bias,
                        shadow_normal_bias,
                        shadow_penumbra_scale.max(0.25),
                        0.0,
                    ],
                }
            }
            LightDesc3D::Point {
                position,
                color_linear,
                intensity_lumens,
                range,
                shadow_bias,
                shadow_normal_bias,
                bulb_radius,
                ..
            } => GpuLight {
                pos_or_dir_kind: [position.x, position.y, position.z, LIGHT_KIND_POINT as f32],
                color_intensity: [
                    color_linear[0],
                    color_linear[1],
                    color_linear[2],
                    intensity_lumens.max(0.0),
                ],
                spot_dir_range: [0.0, 0.0, 0.0, range.max(0.1)],
                cones_shadow_idx: [1.0, 0.0, -1.0, bulb_radius.max(0.005)],
                shadow_bias_normal_penumbra: [
                    shadow_bias,
                    shadow_normal_bias,
                    shadow_penumbra_scale.max(0.25),
                    0.0,
                ],
            },
            LightDesc3D::Spot {
                position,
                direction,
                color_linear,
                intensity_lumens,
                range,
                inner_cone_rad,
                outer_cone_rad,
                shadow_bias,
                shadow_normal_bias,
                bulb_radius,
                ..
            } => {
                let travel = direction.normalize_or(Vec3::NEG_Y);
                let inner = inner_cone_rad.clamp(0.01, std::f32::consts::FRAC_PI_2 - 0.02);
                let outer = outer_cone_rad.clamp(inner + 0.01, std::f32::consts::FRAC_PI_2 - 0.005);
                if !key_light_found && assigned_shadow_idx >= 0 {
                    key_light_toward_dir = -travel;
                    key_shadow_idx = assigned_shadow_idx;
                    key_light_found = true;
                }
                GpuLight {
                    pos_or_dir_kind: [position.x, position.y, position.z, LIGHT_KIND_SPOT as f32],
                    color_intensity: [
                        color_linear[0],
                        color_linear[1],
                        color_linear[2],
                        intensity_lumens.max(0.0),
                    ],
                    spot_dir_range: [travel.x, travel.y, travel.z, range.max(0.1)],
                    cones_shadow_idx: [
                        inner.cos(),
                        outer.cos(),
                        assigned_shadow_idx as f32,
                        bulb_radius.max(0.005),
                    ],
                    shadow_bias_normal_penumbra: [
                        shadow_bias,
                        shadow_normal_bias,
                        shadow_penumbra_scale.max(0.25),
                        0.0,
                    ],
                }
            }
        };

        gpu_lights.push(gpu_light);
        light_bounds.push(desc.bounding_aabb());
    }

    let (shadow_depth_key, shadow_invalidation_key) = if shadow_jobs.is_empty() {
        (0, 0)
    } else {
        let dk = depth_key.finish().max(1);
        let mut view_key = depth_key;
        view_key.write_u8(shadow_mode as u8);
        view_key.write_f32(shadow_penumbra_scale);
        (dk, view_key.finish().max(1))
    };

    PackedSceneLights {
        gpu_lights,
        light_bounds,
        shadow_jobs,
        shadow_cascades,
        key_light_toward_dir,
        key_shadow_idx,
        shadow_depth_key,
        shadow_invalidation_key,
    }
}

/// Builds a texel-snapped Reversed-Z directional shadow view-projection tightly fitting
/// `caster_world_bounds` with a 10% guard band (§3, §5.2).
pub fn build_stabilized_directional_shadow_matrix(
    light_travel_dir: Vec3,
    caster_world_bounds: Aabb3,
    shadow_map_size: u32,
) -> (Mat4, Vec3) {
    let travel = light_travel_dir.normalize_or(Vec3::new(-0.45, -0.52, -0.72).normalize());
    let up = if travel.y.abs() > 0.96 {
        Vec3::Z
    } else {
        Vec3::Y
    };
    let light_view = glam::camera::rh::view::look_at_mat4(Vec3::ZERO, travel, up);

    let bounds = if caster_world_bounds.is_valid() {
        caster_world_bounds
    } else {
        Aabb3::new(Vec3::splat(-1.5), Vec3::splat(1.5))
    };

    // Transform all 8 AABB corners into light view space
    let corners = [
        Vec3::new(bounds.min.x, bounds.min.y, bounds.min.z),
        Vec3::new(bounds.max.x, bounds.min.y, bounds.min.z),
        Vec3::new(bounds.min.x, bounds.max.y, bounds.min.z),
        Vec3::new(bounds.max.x, bounds.max.y, bounds.min.z),
        Vec3::new(bounds.min.x, bounds.min.y, bounds.max.z),
        Vec3::new(bounds.max.x, bounds.min.y, bounds.max.z),
        Vec3::new(bounds.min.x, bounds.max.y, bounds.max.z),
        Vec3::new(bounds.max.x, bounds.max.y, bounds.max.z),
    ];

    let mut ls_min = Vec3::splat(f32::INFINITY);
    let mut ls_max = Vec3::splat(f32::NEG_INFINITY);
    for c in corners {
        let p = light_view.transform_point3(c);
        ls_min = ls_min.min(p);
        ls_max = ls_max.max(p);
    }

    // 10% XY guard band + square footprint for uniform texel size
    let span_x = (ls_max.x - ls_min.x).max(0.2) * 1.10;
    let span_y = (ls_max.y - ls_min.y).max(0.2) * 1.10;
    let ortho_width = span_x.max(span_y);
    let half_w = ortho_width * 0.5;

    // Snap light-space center (cx, cy) to exact shadow texel increments (§5.2)
    let map_sz = shadow_map_size.max(64) as f32;
    let world_units_per_texel = ortho_width / map_sz;
    let raw_cx = 0.5 * (ls_min.x + ls_max.x);
    let raw_cy = 0.5 * (ls_min.y + ls_max.y);
    let cx = (raw_cx / world_units_per_texel).floor() * world_units_per_texel;
    let cy = (raw_cy / world_units_per_texel).floor() * world_units_per_texel;

    // Right-handed view space: light travels along -Z, so largest z is closest to light (near -> 1.0)
    // and smallest z is farthest from light (far -> 0.0).
    let z_span = (ls_max.z - ls_min.z).max(0.5);
    let z_pad = z_span * 0.15 + 0.35;
    let near = -(ls_max.z + z_pad);
    let far = -(ls_min.z - z_pad);

    let proj = orthographic_rh_reversed_z(
        cx - half_w,
        cx + half_w,
        cy - half_w,
        cy + half_w,
        near,
        far,
    );
    (proj * light_view, travel)
}

/// Builds a Reversed-Z perspective shadow matrix for a focused spot light (§5.3).
pub fn build_spot_shadow_matrix(
    position: Vec3,
    direction: Vec3,
    outer_cone_rad: f32,
    range: f32,
) -> Mat4 {
    let travel = direction.normalize_or(Vec3::NEG_Y);
    let up = if travel.y.abs() > 0.96 {
        Vec3::Z
    } else {
        Vec3::Y
    };
    let view = glam::camera::rh::view::look_at_mat4(position, position + travel, up);
    let fov_y = (2.0 * outer_cone_rad).clamp(0.12, std::f32::consts::PI - 0.12);
    let far = range.max(0.25);
    let near = 0.05_f32.min(far * 0.05).max(0.01);
    let proj = perspective_rh_reversed_z(fov_y, 1.0, near, far);
    proj * view
}

/// Collects indices of all lights affecting `part_world_bounds` (all directional lights + every
/// point/spot light whose conservative bounding AABB intersects `part_world_bounds`, §5.1).
pub fn cull_lights_for_part(
    part_world_bounds: Aabb3,
    light_bounds: &[Option<Aabb3>],
    out_indices: &mut Vec<u32>,
) -> (u32, u32) {
    let offset = out_indices.len() as u32;
    let has_bounds = part_world_bounds.is_valid();
    for (idx, lb) in light_bounds.iter().enumerate() {
        let intersects = match lb {
            None => true, // directional light affects entire scene
            Some(aabb) => !has_bounds || part_world_bounds.intersects(*aabb),
        };
        if intersects {
            out_indices.push(idx as u32);
        }
    }
    let count = (out_indices.len() as u32) - offset;
    (offset, count)
}

#[derive(Clone, Copy)]
struct Fnv1a64(u64);

impl Fnv1a64 {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;

    #[inline]
    const fn new() -> Self {
        Self(Self::OFFSET_BASIS)
    }

    #[inline]
    fn write_bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= b as u64;
            self.0 = self.0.wrapping_mul(Self::PRIME);
        }
    }

    #[inline]
    fn write_u8(&mut self, v: u8) {
        self.write_bytes(&[v]);
    }

    #[inline]
    fn write_u32(&mut self, v: u32) {
        self.write_bytes(&v.to_le_bytes());
    }

    #[inline]
    fn write_u64(&mut self, v: u64) {
        self.write_bytes(&v.to_le_bytes());
    }

    #[inline]
    fn write_f32(&mut self, v: f32) {
        let bits = if v == 0.0 { 0u32 } else { v.to_bits() };
        self.write_u32(bits);
    }

    #[inline]
    fn write_vec3(&mut self, v: Vec3) {
        self.write_f32(v.x);
        self.write_f32(v.y);
        self.write_f32(v.z);
    }

    #[inline]
    const fn finish(self) -> u64 {
        self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reversed_z_perspective_and_ortho_depth_ordering() {
        let p = perspective_rh_reversed_z(45.0_f32.to_radians(), 16.0 / 9.0, 0.1, 100.0);
        let z_near = p.project_point3(Vec3::new(0.0, 0.0, -0.1)).z;
        let z_far = p.project_point3(Vec3::new(0.0, 0.0, -100.0)).z;
        let z_mid = p.project_point3(Vec3::new(0.0, 0.0, -1.0)).z;
        assert!((z_near - 1.0).abs() < 1e-4, "z_near={z_near}");
        assert!(z_far.abs() < 1e-4, "z_far={z_far}");
        assert!(z_mid > 0.0 && z_mid < 1.0);

        // Directional shadow: occluder upstream along -travel must have larger Reversed-Z than receiver
        let bounds = Aabb3::new(Vec3::new(-1.0, 0.0, -1.0), Vec3::new(1.0, 2.0, 1.0));
        let (vp, _travel) =
            build_stabilized_directional_shadow_matrix(Vec3::new(0.0, -1.0, 0.0), bounds, 2048);
        let z_top = vp.project_point3(Vec3::new(0.0, 1.8, 0.0)).z;
        let z_floor = vp.project_point3(Vec3::new(0.0, 0.0, 0.0)).z;
        assert!(z_top > z_floor, "occluder z ({z_top}) must exceed receiver z ({z_floor})");
        assert!(z_floor > 0.0 && z_top < 1.0);
    }

    #[test]
    fn many_lights_64_plus_culling_preserves_every_intersecting_light() {
        let mut lights = Vec::new();
        lights.push((
            LightId(1),
            LightDesc3D::Directional {
                direction: Vec3::new(-0.3, -0.8, -0.5),
                color_linear: [1.0; 3],
                intensity_lux: 45_000.0,
                cast_shadows: true,
                shadow_bias: 0.0005,
                shadow_normal_bias: 0.002,
                shadow_resolution_hint: 2048,
                bulb_radius: 0.02,
            },
        ));
        for i in 0..72u64 {
            lights.push((
                LightId(10 + i),
                LightDesc3D::Point {
                    position: Vec3::new((i % 9) as f32 * 0.5 - 2.0, 1.0, (i / 9) as f32 * 0.5 - 2.0),
                    color_linear: [1.0, 0.8, 0.6],
                    intensity_lumens: 800.0,
                    range: 5.0,
                    cast_shadows: false,
                    shadow_bias: 0.0,
                    shadow_normal_bias: 0.0,
                    shadow_resolution_hint: 0,
                    bulb_radius: 0.02,
                },
            ));
        }

        let packed = pack_scene_lights(
            &lights,
            Aabb3::new(Vec3::splat(-2.0), Vec3::splat(2.0)),
            ShadowQualityMode::Pcf3x3,
            2048,
            1.15,
            42,
        );
        assert_eq!(packed.gpu_lights.len(), 73);
        assert_eq!(packed.shadow_jobs.len(), 1);
        assert!((packed.shadow_jobs[0].pass_uniforms.params[3] - (1.0 / 2048.0)).abs() < 1e-7);
        let mut indices = Vec::new();
        let (_off, count) = cull_lights_for_part(
            Aabb3::new(Vec3::splat(-0.5), Vec3::splat(0.5)),
            &packed.light_bounds,
            &mut indices,
        );
        assert_eq!(count, 73);
    }
}
