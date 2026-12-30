//! Explicit per-view render plan builder: Reversed-Z frustum culling, opaque/masked/transparent
//! draw list sorting by `(material_class, spec_bits, ...)`, per-part light culling, and
//! `FrameUniforms` assembly (§1, §5.1, §5.5).

use glam::{Mat4, Vec3, Vec4};
use primat_gpu::Extent2D;
use primat_view3d::{
    Aabb3, AaMode, AoQualityMode, CameraDesc, DebugViewMode, MaterialAlphaMode, MaterialDesc,
    MaterialId, MeshId, PartId, ProjectionDesc, ShadowQualityMode, SkyboxMode, ViewRequest3D,
};

use crate::abi::{
    DEFAULT_BASE_IBL_INTENSITY, DEFAULT_PRE_EXPOSURE, FRAME_FLAG_HAS_BENT_NORMALS,
    FRAME_FLAG_HAS_CONTACT_SHADOWS, FRAME_FLAG_HAS_SCREEN_AO, FRAME_FLAG_HAS_SCREEN_SSS,
    FRAME_FLAG_HAS_SSR, FRAME_FLAG_HAS_TAA, FRAME_FLAG_MSAA_ACTIVE, FRAME_FLAG_MSAA4X,
    FrameUniforms, MAT_CLASS_FIBER, PART_FLAG_ALPHA_MASKED, PART_FLAG_ALPHA_TO_COVERAGE,
    PART_FLAG_INDEX_U16, PART_FLAG_MIRRORED_WINDING, PART_FLAG_RECEIVE_SSR, PART_FLAG_SCREEN_SSS,
    PART_FLAG_TRANSPARENT, POST_FLAG_BLOOM, POST_FLAG_CAS, POST_FLAG_DITHER, POST_FLAG_DOF,
    POST_FLAG_GAMUT_MAPPING, POST_FLAG_LUMINANCE_SCALING, POST_FLAG_SPATIAL_AA,
    POST_FLAG_VIGNETTE, PartUniforms, debug_view_mode_to_gpu,
};
use crate::environment::uniform_white_sh_irradiance;
use crate::lights::{
    PackedSceneLights, cull_lights_for_part, orthographic_rh_reversed_z, pack_scene_lights,
    perspective_rh_reversed_z,
};
use crate::mesh_cache::{MeshCache, MeshIndexType};
use crate::quality::{
    effective_internal_extent, effective_msaa_samples, effective_shadow_map_size,
    gtao_slices_and_steps, requires_aux_prepass, requires_hiz_pyramid, requires_screen_ao_target,
};
use crate::scene_cache::SceneState;

/// 6 frustum half-space planes `(nx, ny, nz, d)` where `dot(n, p) + d >= 0` is inside.
#[derive(Debug, Clone, Copy)]
pub struct FrustumPlanes {
    pub planes: [Vec4; 6],
}

impl FrustumPlanes {
    /// Extracts 6 right-handed Reversed-Z (`z in [0, 1]`, near = 1, far = 0) clip planes from `view_proj`.
    pub fn from_reversed_z_view_proj(vp: Mat4) -> Self {
        let r0 = vp.row(0);
        let r1 = vp.row(1);
        let r2 = vp.row(2);
        let r3 = vp.row(3);

        let raw = [
            r3 + r0, // Left:   x + w >= 0
            r3 - r0, // Right:  w - x >= 0
            r3 + r1, // Bottom: y + w >= 0
            r3 - r1, // Top:    w - y >= 0
            r2,      // Far:    z >= 0 (Reversed-Z far plane)
            r3 - r2, // Near:   w - z >= 0 (Reversed-Z near plane)
        ];
        let mut planes = [Vec4::ZERO; 6];
        for (dst, p) in planes.iter_mut().zip(raw.iter()) {
            let len = p.truncate().length();
            *dst = if len > 1e-8 { *p / len } else { *p };
        }
        Self { planes }
    }

    /// Conservative AABB-vs-frustum intersection test (returns `true` if potentially visible).
    #[inline]
    pub fn intersects_aabb(&self, aabb: Aabb3) -> bool {
        if !aabb.is_valid() {
            return true;
        }
        for p in &self.planes {
            let px = if p.x >= 0.0 { aabb.max.x } else { aabb.min.x };
            let py = if p.y >= 0.0 { aabb.max.y } else { aabb.min.y };
            let pz = if p.z >= 0.0 { aabb.max.z } else { aabb.min.z };
            if p.x * px + p.y * py + p.z * pz + p.w < 0.0 {
                return false;
            }
        }
        true
    }
}

/// Deterministic Halton(2, 3) subpixel jitter in `[-0.5, 0.5]` pixels converted to `+Y`-up NDC.
pub fn halton_23_ndc_jitter(sample_index: u32, width: u32, height: u32) -> [f32; 2] {
    let h2 = halton_base(sample_index + 1, 2);
    let h3 = halton_base(sample_index + 1, 3);
    let w = width.max(1) as f32;
    let h = height.max(1) as f32;
    let jx = ((h2 - 0.5) * 2.0) / w;
    let jy = ((0.5 - h3) * 2.0) / h;
    [jx, jy]
}

#[inline]
fn halton_base(mut index: u32, base: u32) -> f32 {
    let mut f = 1.0_f32;
    let mut r = 0.0_f32;
    while index > 0 {
        f /= base as f32;
        r += f * ((index % base) as f32);
        index /= base;
    }
    r
}

/// Single culled, sorted draw item ready for backend render pass encoding.
#[derive(Debug, Clone, Copy)]
pub struct PlannedDrawItem {
    pub part_id: PartId,
    pub mesh_id: MeshId,
    pub material_id: MaterialId,
    pub material_class: u32,
    pub material_slot_index: u32,
    pub spec_bits: u32,
    pub double_sided: bool,
    pub mirrored_winding: bool,
    pub transparent: bool,
    pub alpha_masked: bool,
    pub alpha_to_coverage: bool,
    pub transparent_sublayer: u8,
    pub sort_bias: i8,
    pub camera_dist_sq: f32,
    pub uniforms: PartUniforms,
}

/// Complete explicit execution plan for rendering one 3D viewport frame (§1, §5.5).
#[derive(Debug, Clone)]
pub struct FramePlan3d {
    pub output_extent: Extent2D,
    pub internal_extent: Extent2D,
    pub msaa_samples: u32,
    pub unjittered_view_proj: Mat4,
    pub jitter_ndc: [f32; 2],
    pub taa_sample_index: u32,
    pub static_taa_step: bool,
    pub frame_uniforms: FrameUniforms,

    pub run_shadows: bool,
    pub shadow_map_size: u32,
    pub run_aux_prepass: bool,
    pub run_skin_mask: bool,
    pub run_hiz: bool,
    pub run_gtao: bool,
    pub gtao_half_res: bool,
    pub run_contact_shadows: bool,
    pub run_ssr: bool,
    pub run_screen_sss: bool,
    pub run_taa: bool,
    pub run_bloom: bool,
    pub run_dof: bool,
    pub run_overdraw: bool,
    pub run_wireframe: bool,
    pub run_point_cloud: bool,
    pub run_clay: bool,
    pub run_xray: bool,
    pub split_transparent_pass: bool,

    pub packed_lights: PackedSceneLights,
    pub light_indices: Vec<u32>,

    pub shadow_casters_opaque: Vec<PlannedDrawItem>,
    pub shadow_casters_fiber: Vec<PlannedDrawItem>,
    pub opaque_draws: Vec<PlannedDrawItem>,
    /// Front-to-back fiber draws for opaque `fiber_core` and `depth_velocity_fiber`.
    pub masked_fiber_draws: Vec<PlannedDrawItem>,
    /// Back-to-front fiber draws for alpha-blended `fiber_fringe` silhouettes.
    pub fiber_fringe_draws: Vec<PlannedDrawItem>,
    pub transparent_draws: Vec<PlannedDrawItem>,
    pub skin_mask_draws: Vec<PlannedDrawItem>,
}

impl FramePlan3d {
    /// Builds the complete view execution plan from scene cache, mesh cache, camera, and quality.
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        scene: &SceneState,
        meshes: &MeshCache,
        req: &ViewRequest3D,
        supports_msaa_4x: bool,
        env_sh: &[[f32; 4]; 9],
        env_mip_levels: u32,
        white_furnace_mode: bool,
        prev_unjittered_vp: Option<Mat4>,
        prev_jitter_ndc: [f32; 2],
        frame_index: u64,
        taa_sample_index: u32,
        static_taa_step: bool,
    ) -> Self {
        let output_extent = req.extent_px;
        let internal_extent = effective_internal_extent(output_extent, &req.quality);
        let run_overdraw = req.debug_mode == DebugViewMode::Overdraw;
        let run_wireframe = req.debug_mode == DebugViewMode::Wireframe;
        let run_point_cloud = req.debug_mode == DebugViewMode::PointCloud;
        let run_clay = req.debug_mode == DebugViewMode::Clay;
        let run_xray = req.debug_mode == DebugViewMode::XRay;
        let is_special_diag = run_overdraw || run_wireframe || run_point_cloud || run_xray;
        let msaa_samples = if is_special_diag {
            1
        } else {
            effective_msaa_samples(&req.quality, supports_msaa_4x)
        };
        let uses_taa = req.quality.uses_taa()
            && !is_special_diag
            && req.debug_mode != DebugViewMode::ScreenVelocity;

        let aspect = req.aspect_ratio();
        let view_mat = req.camera.view_matrix();
        let proj_mat = camera_reversed_z_proj(&req.camera, aspect);
        let unjittered_view_proj = proj_mat * view_mat;

        let jitter_ndc = if uses_taa {
            halton_23_ndc_jitter(
                taa_sample_index % 8,
                internal_extent.width,
                internal_extent.height,
            )
        } else {
            [0.0, 0.0]
        };
        let jitter_mat = Mat4::from_translation(Vec3::new(jitter_ndc[0], jitter_ndc[1], 0.0));
        let view_proj = jitter_mat * unjittered_view_proj;

        let prev_vp = if let Some(prev_cam) = req.prev_camera {
            camera_reversed_z_view_proj(&prev_cam, aspect)
        } else {
            prev_unjittered_vp.unwrap_or(unjittered_view_proj)
        };

        let inv_proj = proj_mat.inverse();
        let inv_view_proj = unjittered_view_proj.inverse();
        let frustum = FrustumPlanes::from_reversed_z_view_proj(unjittered_view_proj);

        let sorted_lights = scene.sorted_lights();
        let (caster_bounds, caster_hash) =
            scene.compute_caster_bounds_and_hash(meshes, req.visibility_mask);
        let shadow_map_size = effective_shadow_map_size(&req.quality);
        let packed_lights = pack_scene_lights(
            &sorted_lights,
            caster_bounds,
            req.quality.shadow_mode,
            shadow_map_size,
            req.quality.shadow_penumbra_scale,
            caster_hash,
        );

        let mut light_indices: Vec<u32> = Vec::new();
        let mut shadow_casters_opaque = Vec::new();
        let mut shadow_casters_fiber = Vec::new();
        let mut opaque_draws = Vec::new();
        let mut masked_fiber_draws = Vec::new();
        let mut transparent_draws = Vec::new();
        let mut skin_mask_draws = Vec::new();

        let is_ortho = req.camera.ortho_half_height.is_some();
        let cam_fwd = (req.camera.target - req.camera.eye).normalize_or(Vec3::NEG_Z);

        let mut part_ids: Vec<PartId> = scene.parts.keys().copied().collect();
        part_ids.sort_by_key(|p| p.0);

        for part_id in part_ids {
            let cached = &scene.parts[&part_id];
            let p = cached.desc;
            if !p.visible || (p.layer_mask & req.visibility_mask) == 0 {
                continue;
            }
            let Some(mesh) = meshes.get(p.mesh_id) else {
                continue;
            };

            let mat_desc = scene
                .materials
                .get(p.material_id)
                .copied()
                .unwrap_or_default();
            let mat_slot = scene.materials.slot(p.material_id);
            let double_sided = p.double_sided || mat_desc.is_double_sided();
            let transparent = mat_desc.is_transparent();
            let alpha_masked = mat_desc.is_masked();
            let alpha_to_coverage = match mat_desc {
                MaterialDesc::Standard(m) => matches!(
                    m.alpha_mode,
                    MaterialAlphaMode::Mask {
                        alpha_to_coverage: true,
                        ..
                    }
                ),
                MaterialDesc::Unlit(m) => matches!(
                    m.alpha_mode,
                    MaterialAlphaMode::Mask {
                        alpha_to_coverage: true,
                        ..
                    }
                ),
                _ => false,
            };
            let transparent_sublayer = mat_desc.transparent_sublayer();
            let is_fiber = mat_slot.class_id == MAT_CLASS_FIBER;
            let uses_sss = mat_desc.uses_screen_space_sss();

            let det = p.world_transform.determinant();
            let mirrored_winding = det < 0.0;
            let normal_mat = compute_normal_matrix(p.world_transform);

            let prev_world_mat = if static_taa_step {
                p.world_transform
            } else {
                cached.prev_world_transform
            };

            let mut world_aabb = mesh.bounds.transform(p.world_transform);
            if let MaterialDesc::ComposableTissue(tm) = &mat_desc
                && (tm.tubular_network.has_vertex_displacement()
                    || tm.has_elevated_localized_spots())
            {
                let spot_pad = tm
                    .active_localized_spots()
                    .iter()
                    .map(|s| s.elevation_m.max(0.0))
                    .fold(0.0f32, f32::max);
                let pad = tm.tubular_network.relief_extrusion_m.max(0.0)
                    + tm.tubular_network.tendon_definition.max(0.0) * 0.001
                    + spot_pad;
                world_aabb = world_aabb.expand(Vec3::splat(pad));
            }

            let mut part_flags = 0u32;
            if mirrored_winding {
                part_flags |= PART_FLAG_MIRRORED_WINDING;
            }
            if !transparent && req.quality.ssr_enabled {
                part_flags |= PART_FLAG_RECEIVE_SSR;
            }
            if uses_sss && req.quality.sss_screen_space_enabled {
                part_flags |= PART_FLAG_SCREEN_SSS;
            }
            if alpha_masked {
                part_flags |= PART_FLAG_ALPHA_MASKED;
            }
            if alpha_to_coverage {
                part_flags |= PART_FLAG_ALPHA_TO_COVERAGE;
            }
            if transparent {
                part_flags |= PART_FLAG_TRANSPARENT;
            }
            if mesh.index_type == MeshIndexType::U16 {
                part_flags |= PART_FLAG_INDEX_U16;
            }

            let base_item = PlannedDrawItem {
                part_id,
                mesh_id: p.mesh_id,
                material_id: p.material_id,
                material_class: mat_slot.class_id,
                material_slot_index: mat_slot.index,
                spec_bits: mat_slot.spec_bits,
                double_sided,
                mirrored_winding,
                transparent,
                alpha_masked,
                alpha_to_coverage,
                transparent_sublayer,
                sort_bias: p.sort_bias,
                camera_dist_sq: if is_ortho {
                    (world_aabb.center() - req.camera.eye).dot(cam_fwd)
                } else {
                    world_aabb.center().distance_squared(req.camera.eye)
                },
                uniforms: PartUniforms {
                    world_mat: p.world_transform.to_cols_array_2d(),
                    prev_world_mat: prev_world_mat.to_cols_array_2d(),
                    normal_mat: normal_mat.to_cols_array_2d(),
                    material_index_flags: [
                        mat_slot.index,
                        mat_slot.class_id,
                        u32::from(mesh.has_aux),
                        u32::from(p.receive_shadows),
                    ],
                    light_slice_and_ids: [0, 0, part_id.0 as u32, part_flags],
                },
            };

            if p.cast_shadows && !transparent {
                if is_fiber {
                    shadow_casters_fiber.push(base_item);
                } else {
                    shadow_casters_opaque.push(base_item);
                }
            }

            if !frustum.intersects_aabb(world_aabb) {
                continue;
            }

            let (light_off, light_cnt) =
                cull_lights_for_part(world_aabb, &packed_lights.light_bounds, &mut light_indices);
            let mut item = base_item;
            item.uniforms.light_slice_and_ids[0] = light_off;
            item.uniforms.light_slice_and_ids[1] = light_cnt;

            if transparent {
                transparent_draws.push(item);
            } else if is_fiber {
                masked_fiber_draws.push(item);
            } else {
                if uses_sss {
                    skin_mask_draws.push(item);
                }
                opaque_draws.push(item);
            }
        }

        // Sort shadow opaque casters to minimize PSO switches (displaced vs masked vs plain opaque)
        shadow_casters_opaque.sort_by(|a, b| {
            (
                a.alpha_masked,
                a.spec_bits & 1,
                a.material_class,
                a.double_sided,
                a.mirrored_winding,
                a.mesh_id.0,
                a.part_id.0,
            )
                .cmp(&(
                    b.alpha_masked,
                    b.spec_bits & 1,
                    b.material_class,
                    b.double_sided,
                    b.mirrored_winding,
                    b.mesh_id.0,
                    b.part_id.0,
                ))
        });

        // Sort opaque draws: class -> spec_bits -> double_sided -> mirrored -> material -> mesh -> front-to-back -> part_id
        opaque_draws.sort_by(|a, b| {
            (
                a.material_class,
                a.spec_bits,
                a.double_sided,
                a.mirrored_winding,
                a.material_slot_index,
                a.mesh_id.0,
            )
                .cmp(&(
                    b.material_class,
                    b.spec_bits,
                    b.double_sided,
                    b.mirrored_winding,
                    b.material_slot_index,
                    b.mesh_id.0,
                ))
                .then_with(|| a.camera_dist_sq.total_cmp(&b.camera_dist_sq))
                .then_with(|| a.part_id.0.cmp(&b.part_id.0))
        });

        // Front-to-back order for opaque `fiber_core` & `depth_velocity_fiber`
        masked_fiber_draws.sort_by(|a, b| {
            (a.spec_bits, a.double_sided, a.material_slot_index, a.mesh_id.0)
                .cmp(&(b.spec_bits, b.double_sided, b.material_slot_index, b.mesh_id.0))
                .then_with(|| a.camera_dist_sq.total_cmp(&b.camera_dist_sq))
                .then_with(|| a.part_id.0.cmp(&b.part_id.0))
        });

        // Back-to-front order for premultiplied alpha-blended `fiber_fringe`
        let mut fiber_fringe_draws = masked_fiber_draws.clone();
        fiber_fringe_draws.sort_by(|a, b| {
            a.sort_bias
                .cmp(&b.sort_bias)
                .then_with(|| b.camera_dist_sq.total_cmp(&a.camera_dist_sq))
                .then_with(|| a.spec_bits.cmp(&b.spec_bits))
                .then_with(|| a.part_id.0.cmp(&b.part_id.0))
        });

        // Sort transparent draws: sort_bias ascending -> transparent_sublayer ascending -> back-to-front -> class/spec_bits -> part_id
        transparent_draws.sort_by(|a, b| {
            a.sort_bias
                .cmp(&b.sort_bias)
                .then_with(|| a.transparent_sublayer.cmp(&b.transparent_sublayer))
                .then_with(|| b.camera_dist_sq.total_cmp(&a.camera_dist_sq))
                .then_with(|| a.material_class.cmp(&b.material_class))
                .then_with(|| a.spec_bits.cmp(&b.spec_bits))
                .then_with(|| a.part_id.0.cmp(&b.part_id.0))
        });

        // Sort skin_mask draws by displacement specialization
        skin_mask_draws.sort_by_key(|a| (a.spec_bits & 1, a.double_sided, a.mirrored_winding, a.part_id.0));

        let has_skin_parts = !skin_mask_draws.is_empty();
        let is_final_view = req.debug_mode == DebugViewMode::Final;
        let is_ssr_conf_view = req.debug_mode == DebugViewMode::SsrConfidence;
        let is_velocity_view = req.debug_mode == DebugViewMode::ScreenVelocity;

        let run_shadows = req.quality.shadow_mode != ShadowQualityMode::Off
            && shadow_map_size > 0
            && !packed_lights.shadow_jobs.is_empty()
            && !is_special_diag;
        let run_aux_prepass = !is_special_diag
            && (requires_aux_prepass(&req.quality, has_skin_parts && is_final_view, msaa_samples)
                || is_velocity_view
                || is_ssr_conf_view);
        let (ao_slices, ao_steps, gtao_half_res) = gtao_slices_and_steps(req.quality.ao_mode);
        let run_gtao = req.quality.ao_mode != AoQualityMode::Off && !is_special_diag;
        let run_contact_shadows = req.quality.contact_shadows_enabled && !is_special_diag;
        let run_hiz = !is_special_diag
            && ((requires_hiz_pyramid(&req.quality) && is_final_view) || is_ssr_conf_view);
        let run_ssr =
            !is_special_diag && ((req.quality.ssr_enabled && is_final_view) || is_ssr_conf_view);
        let run_screen_sss =
            req.quality.sss_screen_space_enabled && has_skin_parts && is_final_view;
        let run_skin_mask = run_screen_sss;
        let run_taa = uses_taa;
        let run_bloom =
            req.quality.bloom_enabled && req.quality.bloom_strength > 0.0005 && is_final_view;
        let run_dof =
            req.quality.dof_enabled && req.quality.dof_coc_scale > 0.001 && is_final_view;
        let split_transparent_pass = !is_special_diag
            && !run_clay
            && (!transparent_draws.is_empty() || !fiber_fringe_draws.is_empty())
            && (run_ssr || run_screen_sss)
            && !is_ssr_conf_view;

        let mut frame_flags = 0u32;
        if run_gtao {
            frame_flags |= FRAME_FLAG_HAS_SCREEN_AO | FRAME_FLAG_HAS_BENT_NORMALS;
        }
        if run_contact_shadows {
            frame_flags |= FRAME_FLAG_HAS_CONTACT_SHADOWS;
        }
        if run_ssr {
            frame_flags |= FRAME_FLAG_HAS_SSR;
        }
        if run_taa {
            frame_flags |= FRAME_FLAG_HAS_TAA;
        }
        if run_screen_sss {
            frame_flags |= FRAME_FLAG_HAS_SCREEN_SSS;
        }
        if msaa_samples > 1 {
            frame_flags |= FRAME_FLAG_MSAA_ACTIVE;
        }
        if msaa_samples >= 4 {
            frame_flags |= FRAME_FLAG_MSAA4X;
        }

        let mut post_flags = 0u32;
        if req.quality.aa_mode == AaMode::SpatialEdge1x {
            post_flags |= POST_FLAG_SPATIAL_AA;
        }
        let cas_sharp = if run_taa {
            req.quality.cas_sharpening.max(req.quality.taa_sharpness)
        } else {
            req.quality.cas_sharpening
        };
        if cas_sharp > 0.005 {
            post_flags |= POST_FLAG_CAS;
        }
        if run_bloom {
            post_flags |= POST_FLAG_BLOOM;
        }
        if run_dof {
            post_flags |= POST_FLAG_DOF;
        }
        if req.quality.luminance_scaling {
            post_flags |= POST_FLAG_LUMINANCE_SCALING;
        }
        if req.quality.gamut_mapping {
            post_flags |= POST_FLAG_GAMUT_MAPPING;
        }
        if req.quality.vignette_enabled {
            post_flags |= POST_FLAG_VIGNETTE;
        }
        if req.quality.dithering_enabled {
            post_flags |= POST_FLAG_DITHER;
        }

        let (ibl_intensity, pre_exposure, sh_irradiance) = if white_furnace_mode {
            (1.0_f32, 1.0_f32, uniform_white_sh_irradiance())
        } else {
            let sh = if let Some(override_sh) = scene.environment.sh_irradiance_override {
                let mut arr = [[0.0_f32; 4]; 9];
                for i in 0..9 {
                    arr[i] = [override_sh[i][0], override_sh[i][1], override_sh[i][2], 0.0];
                }
                arr
            } else {
                *env_sh
            };
            (
                DEFAULT_BASE_IBL_INTENSITY * scene.environment.intensity_multiplier.max(0.0),
                DEFAULT_PRE_EXPOSURE,
                sh,
            )
        };

        let skybox_color = match scene.environment.skybox {
            SkyboxMode::SolidColor(c) => [c[0], c[1], c[2], 0.0],
            SkyboxMode::EnvironmentCubemap => [
                req.clear_color[0],
                req.clear_color[1],
                req.clear_color[2],
                1.0,
            ],
            SkyboxMode::Disabled => [
                req.clear_color[0],
                req.clear_color[1],
                req.clear_color[2],
                0.0,
            ],
        };

        let ao_packed = (ao_slices & 0xFFFF) | ((ao_steps & 0xFFFF) << 16);
        let contact_steps = (req.quality.contact_shadow_steps as u32).clamp(4, 16);

        let (cam_near, cam_far) = match req.camera.projection_desc() {
            ProjectionDesc::Perspective { near, far, .. } => {
                let n = near.max(0.001);
                (n, far.max(n + 0.1))
            }
            ProjectionDesc::Orthographic { near, far, .. } => (near, far.max(near + 0.1)),
        };

        let frame_uniforms = FrameUniforms {
            view_proj: view_proj.to_cols_array_2d(),
            unjittered_view_proj: unjittered_view_proj.to_cols_array_2d(),
            prev_view_proj: prev_vp.to_cols_array_2d(),
            inv_view_proj: inv_view_proj.to_cols_array_2d(),
            view_mat: view_mat.to_cols_array_2d(),
            proj_mat: proj_mat.to_cols_array_2d(),
            inv_proj: inv_proj.to_cols_array_2d(),
            camera_pos_fov: [
                req.camera.eye.x,
                req.camera.eye.y,
                req.camera.eye.z,
                req.camera.fov_y_rad,
            ],
            camera_near_far_aspect_focus: [
                cam_near,
                cam_far,
                aspect,
                req.quality.dof_focus_distance.max(0.06),
            ],
            viewport_size_inv: [
                internal_extent.width as f32,
                internal_extent.height as f32,
                1.0 / (internal_extent.width.max(1) as f32),
                1.0 / (internal_extent.height.max(1) as f32),
            ],
            jitter_prev_curr: [
                prev_jitter_ndc[0],
                prev_jitter_ndc[1],
                jitter_ndc[0],
                jitter_ndc[1],
            ],
            env_params: [
                ibl_intensity,
                scene.environment.rotation_yaw_rad,
                pre_exposure,
                (frame_index & 0xFFFF) as f32,
            ],
            skybox_color,
            sh_irradiance,
            light_count_shadow_count_debug_mode_flags: [
                packed_lights.gpu_lights.len() as u32,
                packed_lights.shadow_cascades.len() as u32,
                debug_view_mode_to_gpu(req.debug_mode),
                frame_flags,
            ],
            ao_ssr_params: [
                req.quality.ao_radius,
                req.quality.ao_intensity,
                req.quality.ssr_max_distance,
                req.quality.ssr_thickness,
            ],
            contact_ssr_params: [
                req.quality.contact_shadow_distance,
                req.quality.contact_shadow_intensity,
                req.quality.ssr_stride,
                0.55,
            ],
            key_light_dir_shadow: [
                packed_lights.key_light_toward_dir.x,
                packed_lights.key_light_toward_dir.y,
                packed_lights.key_light_toward_dir.z,
                packed_lights.key_shadow_idx as f32,
            ],
            post_params0: [
                req.quality.exposure_ev,
                req.quality.contrast,
                req.quality.saturation,
                req.quality.bloom_strength,
            ],
            post_params1: [
                req.quality.tonemap.to_code() as f32,
                cas_sharp,
                req.quality.taa_feedback,
                req.quality.vignette_midpoint,
            ],
            post_params2: [
                req.quality.dof_coc_scale,
                req.quality.dof_focus_distance,
                12.0,
                0.35,
            ],
            post_params3: [
                1.10 * (-req.quality.exposure_ev.clamp(-4.0, 4.0)).exp2(),
                0.25 * (-req.quality.exposure_ev.clamp(-4.0, 4.0)).exp2(),
                16.0,
                0.75,
            ],
            post_flags_and_counts: [
                post_flags,
                env_mip_levels.max(1),
                ao_packed,
                contact_steps,
            ],
        };

        let _ = requires_screen_ao_target(&req.quality);

        Self {
            output_extent,
            internal_extent,
            msaa_samples,
            unjittered_view_proj,
            jitter_ndc,
            taa_sample_index,
            static_taa_step,
            frame_uniforms,
            run_shadows,
            shadow_map_size,
            run_aux_prepass,
            run_skin_mask,
            run_hiz,
            run_gtao,
            gtao_half_res,
            run_contact_shadows,
            run_ssr,
            run_screen_sss,
            run_taa,
            run_bloom,
            run_dof,
            run_overdraw,
            run_wireframe,
            run_point_cloud,
            run_clay,
            run_xray,
            split_transparent_pass,
            packed_lights,
            light_indices,
            shadow_casters_opaque,
            shadow_casters_fiber,
            opaque_draws,
            masked_fiber_draws,
            fiber_fringe_draws,
            transparent_draws,
            skin_mask_draws,
        }
    }

    pub fn has_screen_ao_pass(&self) -> bool {
        self.run_gtao || self.run_contact_shadows
    }

    pub fn total_forward_draws(&self) -> u32 {
        (self.opaque_draws.len() + self.masked_fiber_draws.len() + self.transparent_draws.len())
            as u32
    }
}

/// Computes `inverse(transpose(world_mat))` safely for non-uniform scale & mirrored instances (§5.1).
#[inline]
pub fn compute_normal_matrix(world_mat: Mat4) -> Mat4 {
    let det = world_mat.determinant();
    if det.abs() > 1e-10 {
        world_mat.inverse().transpose()
    } else {
        Mat4::IDENTITY
    }
}

/// Helper to build a Reversed-Z unjittered camera projection matrix (perspective or orthographic).
#[inline]
pub fn camera_reversed_z_proj(cam: &CameraDesc, aspect: f32) -> Mat4 {
    let safe_aspect = aspect.max(0.01);
    match cam.projection_desc() {
        ProjectionDesc::Perspective {
            fov_y_rad,
            near,
            far,
        } => perspective_rh_reversed_z(fov_y_rad, safe_aspect, near, far),
        ProjectionDesc::Orthographic {
            half_height,
            near,
            far,
        } => {
            let hh = half_height.max(1e-4);
            let hw = hh * safe_aspect;
            orthographic_rh_reversed_z(-hw, hw, -hh, hh, near, far)
        }
    }
}

/// Helper to build a Reversed-Z unjittered camera view-projection matrix.
#[inline]
pub fn camera_reversed_z_view_proj(cam: &CameraDesc, aspect: f32) -> Mat4 {
    camera_reversed_z_proj(cam, aspect) * cam.view_matrix()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reversed_z_frustum_culling_accepts_visible_and_rejects_outside_boxes() {
        let cam = CameraDesc {
            eye: Vec3::new(0.0, 0.0, 5.0),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y_rad: 45.0_f32.to_radians(),
            ortho_half_height: None,
            near: 0.1,
            far: 20.0,
            camera_revision: 1,
        };
        let vp = camera_reversed_z_view_proj(&cam, 1.0);
        let frustum = FrustumPlanes::from_reversed_z_view_proj(vp);

        assert!(frustum.intersects_aabb(Aabb3::new(Vec3::splat(-0.5), Vec3::splat(0.5))));
        assert!(!frustum.intersects_aabb(Aabb3::new(
            Vec3::new(-0.5, -0.5, 8.0),
            Vec3::new(0.5, 0.5, 10.0)
        )));
        assert!(!frustum.intersects_aabb(Aabb3::new(
            Vec3::new(-0.5, -0.5, -30.0),
            Vec3::new(0.5, 0.5, -25.0)
        )));
        assert!(!frustum.intersects_aabb(Aabb3::new(
            Vec3::new(20.0, -0.5, -0.5),
            Vec3::new(22.0, 0.5, 0.5)
        )));
    }

    #[test]
    fn normal_matrix_handles_non_uniform_and_mirrored_scale() {
        let m = Mat4::from_scale(Vec3::new(-2.0, 0.5, 1.0));
        let nm = compute_normal_matrix(m);
        let n = nm.transform_vector3(Vec3::new(1.0, 1.0, 0.0)).normalize();
        let t_prime = m.transform_vector3(Vec3::new(1.0, -1.0, 0.0));
        assert!(n.dot(t_prime).abs() < 1e-5);
    }

    #[test]
    fn orthographic_reversed_z_projection_and_frustum_culling() {
        let cam = CameraDesc {
            eye: Vec3::new(0.0, 0.0, 5.0),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y_rad: 45.0_f32.to_radians(),
            ortho_half_height: Some(1.0),
            near: 0.1,
            far: 20.0,
            camera_revision: 1,
        };
        let aspect = 1.5;
        let proj = camera_reversed_z_proj(&cam, aspect);
        assert!((proj.w_axis.w - 1.0).abs() < 1e-6);
        assert!((proj.y_axis.y - 1.0).abs() < 1e-6);

        let vp = camera_reversed_z_view_proj(&cam, aspect);
        let p_near = vp.project_point3(Vec3::new(0.0, 0.0, 4.9));
        let p_far = vp.project_point3(Vec3::new(0.0, 0.0, -15.0));
        assert!((p_near.z - 1.0).abs() < 1e-4, "p_near.z={}", p_near.z);
        assert!(p_far.z.abs() < 1e-4, "p_far.z={}", p_far.z);

        let frustum = FrustumPlanes::from_reversed_z_view_proj(vp);
        assert!(frustum.intersects_aabb(Aabb3::new(
            Vec3::new(-1.0, -0.5, -1.0),
            Vec3::new(1.0, 0.5, 1.0)
        )));
        assert!(!frustum.intersects_aabb(Aabb3::new(
            Vec3::new(1.8, -0.2, -0.2),
            Vec3::new(2.2, 0.2, 0.2)
        )));
        assert!(!frustum.intersects_aabb(Aabb3::new(
            Vec3::new(-0.2, 1.2, -0.2),
            Vec3::new(0.2, 1.6, 0.2)
        )));
        assert!(!frustum.intersects_aabb(Aabb3::new(
            Vec3::new(-0.2, -0.2, 5.2),
            Vec3::new(0.2, 0.2, 6.0)
        )));
    }
}
