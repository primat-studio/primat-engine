//! Typed material table packing all 9 `primat-view3d` material classes into dense GPU storage arrays
//! with CPU-precomputed optical/geometric invariants and compile-time specialization masks (§2, §2.1).

use std::collections::HashMap;

use glam::Vec3;
use primat_gpu::TextureViewId;
use primat_view3d::{
    ComposableTissueMaterialDesc, DielectricShellMaterialDesc, FiberMaterialDesc,
    LayeredSurfaceMaterialDesc, MAX_LOCALIZED_TISSUE_SPOTS, MAX_TUBULAR_SEGMENTS,
    MaterialAlphaMode, MaterialDesc, MaterialId, MaterialSpecializationFlags,
    MineralizedWetSurfaceMaterialDesc, RefractiveChamberMaterialDesc, StandardMaterialDesc,
    TubularSegmentKind, UnlitMaterialDesc, WetSurfaceMaterialDesc,
};

use crate::abi::{
    GpuComposableTissueMaterial, GpuDielectricShellMaterial, GpuFiberMaterial,
    GpuLayeredSurfaceMaterial, GpuLocalizedTissueSpot, GpuMineralizedWetMaterial,
    GpuRefractiveChamberMaterial, GpuStandardMaterial, GpuTissueRegionHighlight,
    GpuTubularSegment, GpuUnlitMaterial, GpuWetSurfaceMaterial, MAT_CLASS_COMPOSABLE_TISSUE,
    MAT_CLASS_DIELECTRIC_SHELL, MAT_CLASS_FIBER, MAT_CLASS_LAYERED_SURFACE,
    MAT_CLASS_MINERALIZED_WET, MAT_CLASS_REFRACTIVE_CHAMBER, MAT_CLASS_STANDARD, MAT_CLASS_UNLIT,
    MAT_CLASS_WET_SURFACE, SHELL_MODE_LIQUID_MENISCUS, SHELL_MODE_REFRACTIVE_DOME,
    STD_TEX_FLAG_ALBEDO, STD_TEX_FLAG_EMISSIVE, STD_TEX_FLAG_NORMAL, STD_TEX_FLAG_ORM,
    STD_TEX_FLAG_USE_VERTEX_COLOR,
};

/// Optional per-slot texture bindings and coverage flags for `StandardMaterialDesc`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StandardTextureSet {
    pub albedo: Option<TextureViewId>,
    pub normal: Option<TextureViewId>,
    pub orm: Option<TextureViewId>,
    pub emissive: Option<TextureViewId>,
    pub alpha_to_coverage: bool,
}

/// Optional per-slot texture binding and coverage flag for `UnlitMaterialDesc`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct UnlitTextureSet {
    pub color: Option<TextureViewId>,
    pub alpha_to_coverage: bool,
}

/// Resolved GPU slot location and specialization mask for a single `MaterialId`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MaterialSlot {
    pub class_id: u32,
    pub index: u32,
    pub spec_flags: MaterialSpecializationFlags,
    pub spec_bits: u32,
}

impl Default for MaterialSlot {
    fn default() -> Self {
        Self {
            class_id: MAT_CLASS_STANDARD,
            index: 0,
            spec_flags: MaterialSpecializationFlags::default(),
            spec_bits: 0,
        }
    }
}

/// CPU-side versioned table of all 9 typed material class arrays for one scene.
///
/// Index `0` in every class array is ALWAYS populated with a valid fallback default
/// so GPU buffer bindings never have length 0 or out-of-bounds reads.
#[derive(Debug, Clone)]
pub struct MaterialTable {
    entries: HashMap<MaterialId, MaterialDesc>,
    slots: HashMap<MaterialId, MaterialSlot>,

    pub standard: Vec<GpuStandardMaterial>,
    pub standard_textures: Vec<StandardTextureSet>,
    pub layered: Vec<GpuLayeredSurfaceMaterial>,
    pub shell: Vec<GpuDielectricShellMaterial>,
    pub wet: Vec<GpuWetSurfaceMaterial>,
    pub fiber: Vec<GpuFiberMaterial>,
    pub unlit: Vec<GpuUnlitMaterial>,
    pub unlit_textures: Vec<UnlitTextureSet>,
    pub tissue: Vec<GpuComposableTissueMaterial>,
    pub chamber: Vec<GpuRefractiveChamberMaterial>,
    pub mineralized_wet: Vec<GpuMineralizedWetMaterial>,

    revision: u64,
    packed_revision: u64,
}

impl Default for MaterialTable {
    fn default() -> Self {
        Self::new()
    }
}

impl MaterialTable {
    pub fn new() -> Self {
        let mut table = Self {
            entries: HashMap::new(),
            slots: HashMap::new(),
            standard: Vec::new(),
            standard_textures: Vec::new(),
            layered: Vec::new(),
            shell: Vec::new(),
            wet: Vec::new(),
            fiber: Vec::new(),
            unlit: Vec::new(),
            unlit_textures: Vec::new(),
            tissue: Vec::new(),
            chamber: Vec::new(),
            mineralized_wet: Vec::new(),
            revision: 1,
            packed_revision: 0,
        };
        table.rebuild_packed();
        table
    }

    #[inline]
    pub fn revision(&self) -> u64 {
        self.revision
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.slots.clear();
        self.revision = self.revision.wrapping_add(1).max(1);
    }

    pub fn upsert(&mut self, id: MaterialId, desc: MaterialDesc) {
        if self.entries.get(&id) == Some(&desc) {
            return;
        }
        self.entries.insert(id, desc);
        self.revision = self.revision.wrapping_add(1).max(1);
    }

    pub fn remove(&mut self, id: MaterialId) -> bool {
        if self.entries.remove(&id).is_some() {
            self.revision = self.revision.wrapping_add(1).max(1);
            true
        } else {
            false
        }
    }

    #[inline]
    pub fn get(&self, id: MaterialId) -> Option<&MaterialDesc> {
        self.entries.get(&id)
    }

    #[inline]
    pub fn slot(&self, id: MaterialId) -> MaterialSlot {
        self.slots.get(&id).copied().unwrap_or_default()
    }

    /// Rebuilds the dense per-class GPU storage arrays if any material changed since the last pack.
    /// Returns `true` when GPU buffers need re-upload.
    pub fn rebuild_if_dirty(&mut self) -> bool {
        if self.packed_revision == self.revision {
            return false;
        }
        self.rebuild_packed();
        true
    }

    fn rebuild_packed(&mut self) {
        self.slots.clear();
        self.standard.clear();
        self.standard_textures.clear();
        self.layered.clear();
        self.shell.clear();
        self.wet.clear();
        self.fiber.clear();
        self.unlit.clear();
        self.unlit_textures.clear();
        self.tissue.clear();
        self.chamber.clear();
        self.mineralized_wet.clear();

        // Slot 0 in every buffer is a guaranteed valid fallback entry.
        // Slot 0 of `unlit` is pure opaque white `[1,1,1,1]` (also reused by the R8 SSS-mask pass).
        self.standard
            .push(pack_standard(&StandardMaterialDesc::default()));
        self.standard_textures.push(StandardTextureSet::default());
        self.layered
            .push(pack_layered(&LayeredSurfaceMaterialDesc::default()));
        self.shell
            .push(pack_shell(&DielectricShellMaterialDesc::default()));
        self.wet.push(pack_wet(&WetSurfaceMaterialDesc::default()));
        self.fiber.push(pack_fiber(&FiberMaterialDesc::default()));
        self.unlit.push(pack_unlit(&UnlitMaterialDesc::default()));
        self.unlit_textures.push(UnlitTextureSet::default());
        self.tissue
            .push(pack_composable_tissue(&ComposableTissueMaterialDesc::default()));
        self.chamber
            .push(pack_refractive_chamber(&RefractiveChamberMaterialDesc::default()));
        self.mineralized_wet.push(pack_mineralized_wet(
            &MineralizedWetSurfaceMaterialDesc::default(),
        ));

        let mut sorted: Vec<(MaterialId, MaterialDesc)> =
            self.entries.iter().map(|(&id, &d)| (id, d)).collect();
        sorted.sort_by_key(|(id, _)| id.0);

        for (id, desc) in sorted {
            let spec_flags = desc.specialization_flags();
            let spec_bits = spec_flags.to_bits();
            let (class_id, index) = match desc {
                MaterialDesc::Standard(m) => {
                    let index = self.standard.len() as u32;
                    self.standard.push(pack_standard(&m));
                    self.standard_textures.push(StandardTextureSet {
                        albedo: m.base_color_texture,
                        normal: m.normal_texture,
                        orm: m.metallic_roughness_occlusion_texture,
                        emissive: m.emissive_texture,
                        alpha_to_coverage: matches!(
                            m.alpha_mode,
                            MaterialAlphaMode::Mask {
                                alpha_to_coverage: true,
                                ..
                            }
                        ),
                    });
                    (MAT_CLASS_STANDARD, index)
                }
                MaterialDesc::LayeredSurface(m) => {
                    let index = self.layered.len() as u32;
                    self.layered.push(pack_layered(&m));
                    (MAT_CLASS_LAYERED_SURFACE, index)
                }
                MaterialDesc::DielectricShell(m) => {
                    let index = self.shell.len() as u32;
                    self.shell.push(pack_shell(&m));
                    (MAT_CLASS_DIELECTRIC_SHELL, index)
                }
                MaterialDesc::WetSurface(m) => {
                    let index = self.wet.len() as u32;
                    self.wet.push(pack_wet(&m));
                    (MAT_CLASS_WET_SURFACE, index)
                }
                MaterialDesc::Fiber(m) => {
                    let index = self.fiber.len() as u32;
                    self.fiber.push(pack_fiber(&m));
                    (MAT_CLASS_FIBER, index)
                }
                MaterialDesc::Unlit(m) => {
                    let index = self.unlit.len() as u32;
                    self.unlit.push(pack_unlit(&m));
                    self.unlit_textures.push(UnlitTextureSet {
                        color: m.color_texture,
                        alpha_to_coverage: matches!(
                            m.alpha_mode,
                            MaterialAlphaMode::Mask {
                                alpha_to_coverage: true,
                                ..
                            }
                        ),
                    });
                    (MAT_CLASS_UNLIT, index)
                }
                MaterialDesc::ComposableTissue(m) => {
                    let index = self.tissue.len() as u32;
                    self.tissue.push(pack_composable_tissue(&m));
                    (MAT_CLASS_COMPOSABLE_TISSUE, index)
                }
                MaterialDesc::RefractiveChamber(m) => {
                    let index = self.chamber.len() as u32;
                    self.chamber.push(pack_refractive_chamber(&m));
                    (MAT_CLASS_REFRACTIVE_CHAMBER, index)
                }
                MaterialDesc::MineralizedWetSurface(m) => {
                    let index = self.mineralized_wet.len() as u32;
                    self.mineralized_wet.push(pack_mineralized_wet(&m));
                    (MAT_CLASS_MINERALIZED_WET, index)
                }
            };
            self.slots.insert(
                id,
                MaterialSlot {
                    class_id,
                    index,
                    spec_flags,
                    spec_bits,
                },
            );
        }

        self.packed_revision = self.revision;
    }

    #[inline]
    pub fn standard_texture_set(&self, slot_index: u32) -> StandardTextureSet {
        self.standard_textures
            .get(slot_index as usize)
            .copied()
            .unwrap_or_default()
    }

    #[inline]
    pub fn unlit_texture_set(&self, slot_index: u32) -> UnlitTextureSet {
        self.unlit_textures
            .get(slot_index as usize)
            .copied()
            .unwrap_or_default()
    }

    /// Iterates all external `TextureViewId`s bound across active materials in this table.
    pub fn referenced_texture_views(&self) -> impl Iterator<Item = TextureViewId> + '_ {
        let std_iter = self.standard_textures.iter().flat_map(|s| {
            [s.albedo, s.normal, s.orm, s.emissive]
                .into_iter()
                .flatten()
        });
        let unlit_iter = self.unlit_textures.iter().filter_map(|u| u.color);
        std_iter.chain(unlit_iter)
    }
}

#[inline]
fn normalize_dir_or(raw: [f32; 3], fallback: Vec3) -> [f32; 3] {
    let v = Vec3::from_array(raw);
    let n = if v.is_finite() && v.length_squared() > 1e-10 {
        v.normalize()
    } else {
        fallback.normalize()
    };
    n.to_array()
}

pub fn pack_standard(m: &StandardMaterialDesc) -> GpuStandardMaterial {
    let alpha_cutoff = match m.alpha_mode {
        MaterialAlphaMode::Mask { cutoff, .. } => cutoff.clamp(0.0, 1.0),
        _ => 0.0,
    };
    let mut tex_flags: u32 = 0;
    if m.base_color_texture.is_some() {
        tex_flags |= STD_TEX_FLAG_ALBEDO;
    }
    if m.normal_texture.is_some() {
        tex_flags |= STD_TEX_FLAG_NORMAL;
    }
    if m.metallic_roughness_occlusion_texture.is_some() {
        tex_flags |= STD_TEX_FLAG_ORM;
    }
    if m.use_vertex_color {
        tex_flags |= STD_TEX_FLAG_USE_VERTEX_COLOR;
    }
    if m.emissive_texture.is_some() {
        tex_flags |= STD_TEX_FLAG_EMISSIVE;
    }
    GpuStandardMaterial {
        base_color: m.base_color,
        surface_params: [
            m.roughness.clamp(0.04, 1.0),
            m.metallic.clamp(0.0, 1.0),
            m.reflectance.clamp(0.0, 1.0),
            m.occlusion_strength.clamp(0.0, 1.0),
        ],
        emissive_color: [
            m.emissive_linear[0],
            m.emissive_linear[1],
            m.emissive_linear[2],
            0.0,
        ],
        clearcoat_and_flags: [
            m.clearcoat.clamp(0.0, 1.0),
            m.clearcoat_roughness.clamp(0.04, 1.0),
            alpha_cutoff,
            f32::from_bits(tex_flags),
        ],
    }
}

pub fn pack_layered(m: &LayeredSurfaceMaterialDesc) -> GpuLayeredSurfaceMaterial {
    GpuLayeredSurfaceMaterial {
        base_color_rough: [
            m.base_color[0],
            m.base_color[1],
            m.base_color[2],
            m.roughness.clamp(0.05, 0.96),
        ],
        sss_color_strength: [
            m.subsurface_color[0],
            m.subsurface_color[1],
            m.subsurface_color[2],
            m.subsurface_strength.clamp(0.0, 1.35),
        ],
        translucency_thickness_coat: [
            m.translucency.clamp(0.0, 1.0),
            m.thickness_scale.clamp(0.25, 3.0),
            m.coat_weight.clamp(0.0, 1.0),
            m.coat_roughness.clamp(0.05, 0.65),
        ],
        micro_relief_fuzz_pad: [
            m.micro_relief_strength.clamp(0.0, 2.0),
            m.micro_relief_frequency.clamp(10.0, 4000.0),
            m.grazing_fuzz.clamp(0.0, 1.5),
            0.0,
        ],
        secondary_color_rough: [
            m.secondary_layer_color[0],
            m.secondary_layer_color[1],
            m.secondary_layer_color[2],
            m.secondary_layer_roughness.clamp(0.05, 0.96),
        ],
    }
}

pub fn pack_shell(m: &DielectricShellMaterialDesc) -> GpuDielectricShellMaterial {
    let mode = if m.meniscus_mode {
        SHELL_MODE_LIQUID_MENISCUS as f32
    } else {
        SHELL_MODE_REFRACTIVE_DOME as f32
    };
    let min_op = m.min_opacity.clamp(0.0, 1.0);
    let max_op = m.max_opacity.clamp(min_op, 1.0);
    let fallback_dir = Vec3::new(0.45, 0.52, 0.72);
    let hl_dir = normalize_dir_or(m.highlight_dir, fallback_dir);
    let catch_dir = normalize_dir_or(m.catchlights.key_light_dir, fallback_dir);
    let catch_int = if !m.meniscus_mode && m.catchlights.enabled {
        m.catchlights.intensity.clamp(0.0, 4.0)
    } else {
        0.0
    };

    GpuDielectricShellMaterial {
        highlight_dir_intensity: [hl_dir[0], hl_dir[1], hl_dir[2], m.highlight_intensity],
        optical_params: [
            m.ior.max(1.01),
            m.roughness.clamp(0.005, 1.0),
            m.clearcoat.clamp(0.0, 1.0),
            m.clearcoat_roughness.clamp(0.005, 1.0),
        ],
        fresnel_and_opacity: [m.fresnel_f0(), m.inv_ior(), min_op, max_op],
        tint_and_mode: [m.tint_linear[0], m.tint_linear[1], m.tint_linear[2], mode],
        mucosal_params: [
            m.mucosal_roughness.clamp(0.005, 1.0),
            m.mucosal_clearcoat.clamp(0.0, 1.0),
            m.mucosal_clearcoat_roughness.clamp(0.005, 1.0),
            if m.meniscus_mode && m.mucosal_zone_enabled {
                1.0
            } else {
                0.0
            },
        ],
        mucosal_shift_refl: [
            m.mucosal_warm_shift_rgb[0],
            m.mucosal_warm_shift_rgb[1],
            m.mucosal_warm_shift_rgb[2],
            m.mucosal_reflectance.clamp(0.04, 1.0),
        ],
        catch_key_dir_intensity: [catch_dir[0], catch_dir[1], catch_dir[2], catch_int],
        catch_primary_geom: [
            m.catchlights.primary_half_size[0].max(0.005),
            m.catchlights.primary_half_size[1].max(0.005),
            m.catchlights.primary_corner_radius.max(0.0),
            m.catchlights.primary_baffle.clamp(0.0, 1.0),
        ],
        catch_primary_color_sec_scale: [
            m.catchlights.primary_color_rgb[0],
            m.catchlights.primary_color_rgb[1],
            m.catchlights.primary_color_rgb[2],
            m.catchlights.secondary_intensity_scale.max(0.0),
        ],
        catch_mullions: [
            m.catchlights.mullion_weights[0].clamp(0.0, 1.0),
            m.catchlights.mullion_weights[1].clamp(0.0, 1.0),
            m.catchlights.mullion_offset_and_width[0],
            m.catchlights.mullion_offset_and_width[1].max(1e-4),
        ],
        catch_secondary_and_fade: [
            m.catchlights.secondary_color_rgb[0],
            m.catchlights.secondary_color_rgb[1],
            m.catchlights.secondary_color_rgb[2],
            m.catchlights.secondary_octabox_radius.max(0.0),
        ],
        catch_uv_fade_pad: [
            m.catchlights.radial_uv_fade[0],
            m.catchlights.radial_uv_fade[1],
            0.0,
            0.0,
        ],
    }
}

pub fn pack_wet(m: &WetSurfaceMaterialDesc) -> GpuWetSurfaceMaterial {
    GpuWetSurfaceMaterial {
        base_color_rough: [
            m.base_color[0],
            m.base_color[1],
            m.base_color[2],
            m.roughness.clamp(0.05, 0.95),
        ],
        secondary_color_rough: [
            m.secondary_color[0],
            m.secondary_color[1],
            m.secondary_color[2],
            m.secondary_roughness.clamp(0.05, 0.95),
        ],
        sss_color_strength: [
            m.subsurface_color[0],
            m.subsurface_color[1],
            m.subsurface_color[2],
            m.subsurface_strength.clamp(0.0, 1.0),
        ],
        wetness_relief_cavity: [
            m.wetness.clamp(0.0, 1.0),
            m.wet_coat_roughness.clamp(0.03, 0.45),
            m.micro_relief_strength.clamp(0.0, 2.0),
            m.cavity_exposure.clamp(0.05, 1.0),
        ],
    }
}

pub fn pack_fiber(m: &FiberMaterialDesc) -> GpuFiberMaterial {
    let dir = normalize_dir_or(m.light_dir_hint, Vec3::new(0.45, 0.50, 0.74));
    GpuFiberMaterial {
        hair_params: [
            m.primary_reflection,
            m.secondary_reflection,
            0.0,
            m.stylize.clamp(0.0, 1.0),
        ],
        hair_light_hint: [dir[0], dir[1], dir[2], m.transmission],
        coverage_params: [
            m.alpha_cutoff.clamp(0.02, 0.95),
            0.76,
            m.longitudinal_roughness.clamp(0.06, 0.55),
            0.0,
        ],
    }
}

pub fn pack_unlit(m: &UnlitMaterialDesc) -> GpuUnlitMaterial {
    let alpha_cutoff = match m.alpha_mode {
        MaterialAlphaMode::Mask { cutoff, .. } => cutoff.clamp(0.0, 1.0),
        _ => 0.0,
    };
    GpuUnlitMaterial {
        color: m.color_linear,
        params: [
            0.0,
            if m.use_vertex_color { 1.0 } else { 0.0 },
            if m.color_texture.is_some() { 1.0 } else { 0.0 },
            alpha_cutoff,
        ],
    }
}

pub fn pack_composable_tissue(m: &ComposableTissueMaterialDesc) -> GpuComposableTissueMaterial {
    let rs = &m.reference_space;
    let ch = &m.chromophores;
    let tn = &m.tubular_network;
    let sf = &m.surface;

    let inv_scale = rs.effective_inv_scale();
    let light_dir = normalize_dir_or(sf.light_dir_hint, Vec3::new(0.45, 0.52, 0.72));

    // CPU-precomputed scar segment vector & XY reciprocal squared length
    let scar_ab = [
        sf.scar_end[0] - sf.scar_start[0],
        sf.scar_end[1] - sf.scar_start[1],
        sf.scar_end[2] - sf.scar_start[2],
    ];
    let scar_xy_len_sq = scar_ab[0] * scar_ab[0] + scar_ab[1] * scar_ab[1];
    let scar_inv_len_sq = if scar_xy_len_sq.is_finite() && scar_xy_len_sq > 1e-12 {
        1.0 / scar_xy_len_sq
    } else {
        0.0
    };

    // CPU-precomputed active tubular segments (compacting enabled entries & invariants)
    let invariants = tn.precompute_segment_invariants();
    let mut gpu_segments = [GpuTubularSegment::default(); MAX_TUBULAR_SEGMENTS];
    let mut active_count = 0usize;
    let limit = (tn.segment_count as usize).min(MAX_TUBULAR_SEGMENTS);
    for (seg, inv) in tn.segments[..limit].iter().zip(invariants[..limit].iter()) {
        if seg.kind == TubularSegmentKind::Disabled {
            continue;
        }
        let ab_len = (inv.ab[0] * inv.ab[0] + inv.ab[1] * inv.ab[1] + inv.ab[2] * inv.ab[2]).sqrt();
        gpu_segments[active_count] = GpuTubularSegment {
            p0_kind: [seg.p0[0], seg.p0[1], seg.p0[2], seg.kind.to_code() as f32],
            p1_len: [seg.p1[0], seg.p1[1], seg.p1[2], ab_len],
            ab_inv_len_sq: [inv.ab[0], inv.ab[1], inv.ab[2], inv.inv_len_sq],
            dir0_pad: [seg.dir0[0], seg.dir0[1], seg.dir0[2], 0.0],
            dir1_pad: [seg.dir1[0], seg.dir1[1], seg.dir1[2], 0.0],
            radii_weights: seg.radii_weights,
            axial_bounds: seg.axial_bounds,
        };
        active_count += 1;
    }

    GpuComposableTissueMaterial {
        ref_origin_inv_scale: [
            rs.origin_offset[0],
            rs.origin_offset[1],
            rs.origin_offset[2],
            inv_scale,
        ],
        ref_band_and_flags: [
            rs.axial_partition_band_y[0],
            rs.axial_partition_band_y[1],
            if rs.bilateral_symmetry_x { 1.0 } else { 0.0 },
            if sf.cranial_zone_shading { 1.0 } else { 0.0 },
        ],
        primary_ext_conc: [
            ch.primary_extinction_rgb[0],
            ch.primary_extinction_rgb[1],
            ch.primary_extinction_rgb[2],
            ch.pigment_concentration,
        ],
        secondary_ext_warmth: [
            ch.secondary_extinction_rgb[0],
            ch.secondary_extinction_rgb[1],
            ch.secondary_extinction_rgb[2],
            ch.pigment_warmth,
        ],
        substrate_and_opt_scale: [
            ch.substrate_scatter_rgb[0],
            ch.substrate_scatter_rgb[1],
            ch.substrate_scatter_rgb[2],
            ch.optical_depth_scale,
        ],
        perfusion_ext_density: [
            ch.perfusion_extinction_rgb[0],
            ch.perfusion_extinction_rgb[1],
            ch.perfusion_extinction_rgb[2],
            ch.perfusion_density,
        ],
        venous_tint_perf_scale: [
            ch.venous_tint_rgb[0],
            ch.venous_tint_rgb[1],
            ch.venous_tint_rgb[2],
            ch.perfusion_optical_scale,
        ],
        sss_scatter_strength: [
            ch.sss_scatter_rgb[0],
            ch.sss_scatter_rgb[1],
            ch.sss_scatter_rgb[2],
            ch.sss_strength,
        ],
        thin_slab_ext_thick: [
            ch.thin_slab_extinction_rgb[0],
            ch.thin_slab_extinction_rgb[1],
            ch.thin_slab_extinction_rgb[2],
            ch.thickness_scale.max(0.05),
        ],
        chromophore_extra: [
            ch.concentration_exponent.max(0.1),
            ch.genetic_vascularity.max(0.0),
            ch.under_cavity_venous.max(0.0),
            ch.friction_pad_lightening.max(0.0),
        ],
        macules_and_coat: [
            ch.solar_macules.max(0.0),
            ch.cellular_spots.max(0.0),
            sf.sebum_coat.max(0.0),
            sf.pore_relief.max(0.0),
        ],
        wrinkles_and_keratin: [
            sf.age_wrinkles.max(0.0),
            sf.dynamic_strain_wrinkles.max(0.0),
            sf.joint_keratin_roughness,
            if sf.keratin_plate_enabled { 1.0 } else { 0.0 },
        ],
        mucosal_follicle_fuzz: [
            sf.mucosal_vermilion.max(0.0),
            sf.mucosal_wetness.max(0.0),
            sf.follicle_shadow.max(0.0),
            sf.grazing_fuzz.max(0.0),
        ],
        canopy_root_shadow_rgb: [
            sf.canopy_root_shadow.max(0.0),
            sf.canopy_root_rgb[0],
            sf.canopy_root_rgb[1],
            sf.canopy_root_rgb[2],
        ],
        canopy_and_stylize: [
            sf.canopy_penumbra.max(0.0),
            sf.canopy_reach.max(0.0),
            sf.master_stylize.clamp(0.0, 1.0),
            sf.planar_facets.clamp(0.0, 1.0),
        ],
        radial_landmark_pos_en: [
            sf.radial_landmark_sym_pos[0],
            sf.radial_landmark_sym_pos[1],
            sf.radial_landmark_sym_pos[2],
            if !sf.radial_landmark_enabled {
                0.0
            } else if sf.radial_landmark_papilla_radius_m > 1e-4 {
                sf.radial_landmark_papilla_radius_m.clamp(0.001, 0.20)
            } else {
                1.0
            },
        ],
        landmarks_params: [
            sf.radial_landmark_pigment,
            sf.radial_landmark_radius_m.max(0.005),
            sf.pit_landmark_yz[0],
            sf.pit_landmark_yz[1],
        ],
        scar_start_intensity: [
            sf.scar_start[0],
            sf.scar_start[1],
            sf.scar_start[2],
            sf.scar_intensity.max(0.0),
        ],
        scar_end_blush: [sf.scar_end[0], sf.scar_end[1], sf.scar_end[2], sf.blush_boost],
        scar_ab_inv_len_sq: [scar_ab[0], scar_ab[1], scar_ab[2], scar_inv_len_sq],
        light_hint_highlight: [
            light_dir[0],
            light_dir[1],
            light_dir[2],
            sf.active_highlight_alpha.clamp(0.0, 1.0),
        ],
        tubular_params: [
            tn.trunk_visibility.max(0.0),
            tn.relief_extrusion_m.max(0.0),
            tn.hypertrophy_branching.max(0.0),
            tn.caliber_tortuosity,
        ],
        tubular_meta: [
            tn.tendon_definition.max(0.0),
            active_count as f32,
            0.0,
            0.0,
        ],
        segments: gpu_segments,
        spot_meta: {
            let mut spot_n = 0usize;
            for sp in m.active_localized_spots() {
                if sp.radius_m > 1e-5 {
                    spot_n += 1;
                }
            }
            [spot_n as f32, 0.0, 0.0, 0.0]
        },
        region_highlight: {
            let rh = &m.region_highlight;
            if rh.is_active() {
                GpuTissueRegionHighlight {
                    center_active: [rh.center_ref[0], rh.center_ref[1], rh.center_ref[2], 1.0],
                    inv_extents_mirror: [
                        1.0 / rh.half_extents_m[0].max(1e-4),
                        1.0 / rh.half_extents_m[1].max(1e-4),
                        1.0 / rh.half_extents_m[2].max(1e-4),
                        if rh.bilateral_mirror_x { 1.0 } else { 0.0 },
                    ],
                    color_alpha: [
                        rh.color_rgb[0].clamp(0.0, 4.0),
                        rh.color_rgb[1].clamp(0.0, 4.0),
                        rh.color_rgb[2].clamp(0.0, 4.0),
                        rh.alpha.clamp(0.0, 1.0),
                    ],
                }
            } else {
                GpuTissueRegionHighlight::default()
            }
        },
        localized_spots: {
            let mut gpu_spots = [GpuLocalizedTissueSpot::default(); MAX_LOCALIZED_TISSUE_SPOTS];
            let mut dst = 0usize;
            for sp in m.active_localized_spots() {
                if sp.radius_m <= 1e-5 || dst >= MAX_LOCALIZED_TISSUE_SPOTS {
                    continue;
                }
                let n_raw = Vec3::from_array(sp.surface_normal);
                let n = if n_raw.is_finite() && n_raw.length_squared() > 1e-6 {
                    n_raw.normalize().to_array()
                } else {
                    [0.0, 0.0, 0.0]
                };
                gpu_spots[dst] = GpuLocalizedTissueSpot {
                    pos_radius: [
                        sp.reference_pos[0],
                        sp.reference_pos[1],
                        sp.reference_pos[2],
                        sp.radius_m.clamp(0.0003, 0.08),
                    ],
                    normal_aspect: [n[0], n[1], n[2], sp.aspect_ratio.clamp(0.4, 2.5)],
                    pigment_elev: [
                        sp.pigment_density.clamp(0.0, 1.0),
                        sp.pigment_warmth.clamp(0.0, 1.0),
                        sp.elevation_m.clamp(0.0, 0.004),
                        sp.border_softness.clamp(0.05, 1.0),
                    ],
                    shape_sel: [
                        sp.angle_rad,
                        sp.irregularity.clamp(0.0, 1.0),
                        sp.selected_highlight.clamp(0.0, 1.0),
                        sp.shape_seed,
                    ],
                };
                dst += 1;
            }
            gpu_spots
        },
    }
}

pub fn pack_refractive_chamber(m: &RefractiveChamberMaterialDesc) -> GpuRefractiveChamberMaterial {
    let p = &m.primary_zone;
    let s = &m.secondary_zone;
    GpuRefractiveChamberMaterial {
        chamber_optics: [
            m.inv_ior(),
            m.fresnel_f0(),
            m.chamber_depth_m.max(0.0),
            m.dome_uv_radius.max(0.05),
        ],
        dome_and_dynamics: [
            m.dome_bulge.max(0.0),
            m.collarette_pos.clamp(0.05, 0.90),
            m.aperture_closure.clamp(0.0, 1.0),
            m.gaze_pitch_rad,
        ],
        light_xy_pad: [m.light_dir_xy[0], m.light_dir_xy[1], 0.0, 0.0],
        pigment_ramp0: [
            m.pigment_ramp_rgb[0][0],
            m.pigment_ramp_rgb[0][1],
            m.pigment_ramp_rgb[0][2],
            0.0,
        ],
        pigment_ramp1: [
            m.pigment_ramp_rgb[1][0],
            m.pigment_ramp_rgb[1][1],
            m.pigment_ramp_rgb[1][2],
            0.0,
        ],
        pigment_ramp2: [
            m.pigment_ramp_rgb[2][0],
            m.pigment_ramp_rgb[2][1],
            m.pigment_ramp_rgb[2][2],
            0.0,
        ],
        pigment_ramp3: [
            m.pigment_ramp_rgb[3][0],
            m.pigment_ramp_rgb[3][1],
            m.pigment_ramp_rgb[3][2],
            0.0,
        ],
        substrate_base_pad: [
            m.substrate_base_rgb[0],
            m.substrate_base_rgb[1],
            m.substrate_base_rgb[2],
            0.0,
        ],
        substrate_vessel_pad: [
            m.substrate_vessel_rgb[0],
            m.substrate_vessel_rgb[1],
            m.substrate_vessel_rgb[2],
            0.0,
        ],
        primary_tint_conc: [
            p.stromal_tint_rgb[0],
            p.stromal_tint_rgb[1],
            p.stromal_tint_rgb[2],
            p.pigment_concentration.clamp(0.0, 1.0),
        ],
        primary_params: [
            p.limbal_ring.clamp(0.0, 2.0),
            p.substrate_vascularity.clamp(0.0, 2.0),
            p.trabeculae_detail.clamp(0.0, 1.5),
            p.aperture_dilation,
        ],
        secondary_tint_conc: [
            s.stromal_tint_rgb[0],
            s.stromal_tint_rgb[1],
            s.stromal_tint_rgb[2],
            s.pigment_concentration.clamp(0.0, 1.0),
        ],
        secondary_params: [
            s.limbal_ring.clamp(0.0, 2.0),
            s.substrate_vascularity.clamp(0.0, 2.0),
            s.trabeculae_detail.clamp(0.0, 1.5),
            s.aperture_dilation,
        ],
        zone_scales_tints: [
            p.iris_scale.clamp(0.65, 1.40),
            s.iris_scale.clamp(0.65, 1.40),
            p.substrate_tint.clamp(-1.0, 1.0),
            s.substrate_tint.clamp(-1.0, 1.0),
        ],
    }
}

pub fn pack_mineralized_wet(m: &MineralizedWetSurfaceMaterialDesc) -> GpuMineralizedWetMaterial {
    GpuMineralizedWetMaterial {
        oral_core: [
            m.whiteness.clamp(0.0, 1.0),
            m.wetness.clamp(0.0, 1.0),
            m.master_stylize.clamp(0.0, 1.0),
            m.cavity_aperture.clamp(0.0, 1.0),
        ],
        oral_detail: [
            m.gloss.clamp(0.0, 1.0),
            m.papillae_moisture.clamp(0.0, 1.0),
            m.papillae_color.clamp(0.0, 1.0),
            m.papillae_roughness.clamp(0.0, 1.0),
        ],
        dentine_freq: [
            m.dentine_rgb[0],
            m.dentine_rgb[1],
            m.dentine_rgb[2],
            m.perikymata_freq.max(1.0),
        ],
        enamel_ao: [
            m.enamel_rgb[0],
            m.enamel_rgb[1],
            m.enamel_rgb[2],
            m.embrasure_ao.clamp(0.0, 1.0),
        ],
        cervical_dentine_meniscus: [
            m.cervical_dentine_rgb[0],
            m.cervical_dentine_rgb[1],
            m.cervical_dentine_rgb[2],
            m.meniscus_roughness.clamp(0.02, 0.50),
        ],
        incisal_opalescence_pad: [
            m.incisal_opalescence_rgb[0],
            m.incisal_opalescence_rgb[1],
            m.incisal_opalescence_rgb[2],
            0.0,
        ],
        cervical_stain_pad: [
            m.cervical_stain_rgb[0],
            m.cervical_stain_rgb[1],
            m.cervical_stain_rgb[2],
            0.0,
        ],
        selection_primary_pad: [
            m.selection_primary_rgb[0],
            m.selection_primary_rgb[1],
            m.selection_primary_rgb[2],
            0.0,
        ],
        selection_secondary_pad: [
            m.selection_secondary_rgb[0],
            m.selection_secondary_rgb[1],
            m.selection_secondary_rgb[2],
            0.0,
        ],
        mucosa_base_pad: [
            m.mucosa_base_rgb[0],
            m.mucosa_base_rgb[1],
            m.mucosa_base_rgb[2],
            0.0,
        ],
        mucosa_margin_pad: [
            m.mucosa_margin_rgb[0],
            m.mucosa_margin_rgb[1],
            m.mucosa_margin_rgb[2],
            0.0,
        ],
        mucosa_pigment_pad: [
            m.mucosa_pigment_rgb[0],
            m.mucosa_pigment_rgb[1],
            m.mucosa_pigment_rgb[2],
            0.0,
        ],
        papillae_light_freq0: [
            m.papillae_light_rgb[0],
            m.papillae_light_rgb[1],
            m.papillae_light_rgb[2],
            m.papillae_freqs[0].max(1.0),
        ],
        papillae_dark_freq1: [
            m.papillae_dark_rgb[0],
            m.papillae_dark_rgb[1],
            m.papillae_dark_rgb[2],
            m.papillae_freqs[1].max(1.0),
        ],
        papillae_filiform_pad: [
            m.papillae_filiform_tip_rgb[0],
            m.papillae_filiform_tip_rgb[1],
            m.papillae_filiform_tip_rgb[2],
            0.0,
        ],
        papillae_fungiform_pad: [
            m.papillae_fungiform_rgb[0],
            m.papillae_fungiform_rgb[1],
            m.papillae_fungiform_rgb[2],
            0.0,
        ],
        cavity_deep_tint_pad: [
            m.cavity_deep_tint_rgb[0],
            m.cavity_deep_tint_rgb[1],
            m.cavity_deep_tint_rgb[2],
            0.0,
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use primat_view3d::TubularSegmentDesc;

    #[test]
    fn material_table_always_has_valid_fallback_and_packs_all_nine_classes() {
        let mut table = MaterialTable::new();
        assert_eq!(table.standard.len(), 1);
        assert_eq!(table.layered.len(), 1);
        assert_eq!(table.shell.len(), 1);
        assert_eq!(table.wet.len(), 1);
        assert_eq!(table.fiber.len(), 1);
        assert_eq!(table.unlit.len(), 1);
        assert_eq!(table.tissue.len(), 1);
        assert_eq!(table.chamber.len(), 1);
        assert_eq!(table.mineralized_wet.len(), 1);

        let mut tissue = ComposableTissueMaterialDesc::default();
        tissue.surface.scar_intensity = 0.65;
        tissue.tubular_network.trunk_visibility = 0.50;
        tissue.tubular_network.relief_extrusion_m = 0.0004;
        tissue.tubular_network.segment_count = 1;
        tissue.tubular_network.segments[0] = TubularSegmentDesc {
            kind: TubularSegmentKind::CylindricalVein,
            p0: [0.1, 0.2, 0.0],
            p1: [0.1, 0.5, 0.4],
            dir0: [0.0, 0.0, 1.0],
            dir1: [0.0, 0.0, 1.0],
            radii_weights: [1.0, 0.1, 1.0, 0.0],
            axial_bounds: [1.0, 0.0, 0.0, 1.0],
        };

        table.upsert(
            MaterialId(1),
            MaterialDesc::Standard(StandardMaterialDesc::default()),
        );
        table.upsert(
            MaterialId(2),
            MaterialDesc::LayeredSurface(LayeredSurfaceMaterialDesc::default()),
        );
        table.upsert(
            MaterialId(3),
            MaterialDesc::DielectricShell(DielectricShellMaterialDesc::default()),
        );
        table.upsert(
            MaterialId(4),
            MaterialDesc::WetSurface(WetSurfaceMaterialDesc::default()),
        );
        table.upsert(
            MaterialId(5),
            MaterialDesc::Fiber(FiberMaterialDesc::default()),
        );
        table.upsert(
            MaterialId(6),
            MaterialDesc::Unlit(UnlitMaterialDesc::default()),
        );
        table.upsert(MaterialId(7), MaterialDesc::ComposableTissue(tissue));
        table.upsert(
            MaterialId(8),
            MaterialDesc::RefractiveChamber(RefractiveChamberMaterialDesc::default()),
        );
        table.upsert(
            MaterialId(9),
            MaterialDesc::MineralizedWetSurface(MineralizedWetSurfaceMaterialDesc::default()),
        );

        assert!(table.rebuild_if_dirty());
        assert!(!table.rebuild_if_dirty());

        assert_eq!(table.slot(MaterialId(1)).class_id, MAT_CLASS_STANDARD);
        assert_eq!(table.slot(MaterialId(2)).class_id, MAT_CLASS_LAYERED_SURFACE);
        assert_eq!(table.slot(MaterialId(3)).class_id, MAT_CLASS_DIELECTRIC_SHELL);
        assert_eq!(table.slot(MaterialId(4)).class_id, MAT_CLASS_WET_SURFACE);
        assert_eq!(table.slot(MaterialId(5)).class_id, MAT_CLASS_FIBER);
        assert_eq!(table.slot(MaterialId(6)).class_id, MAT_CLASS_UNLIT);
        assert_eq!(table.slot(MaterialId(7)).class_id, MAT_CLASS_COMPOSABLE_TISSUE);
        assert_eq!(table.slot(MaterialId(8)).class_id, MAT_CLASS_REFRACTIVE_CHAMBER);
        assert_eq!(table.slot(MaterialId(9)).class_id, MAT_CLASS_MINERALIZED_WET);

        let tissue_slot = table.slot(MaterialId(7));
        assert!(tissue_slot.spec_flags.has_vertex_displacement);
        assert!(tissue_slot.spec_flags.has_scar);
        assert_eq!(tissue_slot.spec_bits, tissue_slot.spec_flags.to_bits());

        // Verify CPU precomputations on packed tissue
        let gpu_tissue = &table.tissue[1];
        assert_eq!(gpu_tissue.tubular_meta[1], 1.0);
        assert!((gpu_tissue.segments[0].p1_len[3] - 0.5).abs() < 1e-5); // sqrt(0.3^2 + 0.4^2) = 0.5
        assert!((gpu_tissue.segments[0].ab_inv_len_sq[3] - 4.0).abs() < 1e-5); // 1 / 0.25 = 4.0
        assert!(gpu_tissue.scar_ab_inv_len_sq[3] > 1.0);
    }
}
