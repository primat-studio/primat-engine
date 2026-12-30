//! Species-agnostic parametric & compositional biophysical material descriptors.
//!
//! Enables any biological species, organ, or physical multi-layer object to express its optical
//! absorption/scattering spectra, 3D tubular relief networks, refractive chambers, and mineralized
//! wet zones purely through zero-allocation (`Copy`) engine parameters—without embedding hardcoded
//! anatomical coordinates in shaders or shipping platform-specific shader binaries in domain crates.

/// Maximum number of parametric 3D tubular relief segments (veins, tendons, ridges) in a
/// [`TubularReliefNetworkDesc`].
pub const MAX_TUBULAR_SEGMENTS: usize = 20;

/// Maximum number of discrete localized surface spots (nevi, macules, local lesions/markers) in a
/// [`ComposableTissueMaterialDesc`].
pub const MAX_LOCALIZED_TISSUE_SPOTS: usize = 32;

/// Rest-pose reference coordinate mapping and regional partition band for procedural tissue evaluation.
///
/// Maps per-vertex `SurfaceAttributes::reference_pos` into canonical metric evaluation space via
/// `p_ref = (reference_pos - origin_offset) * inv_scale`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReferenceSpaceDesc {
    pub origin_offset: [f32; 3],
    pub inv_scale: f32,
    /// Smooth Y-axis transition band `[y_lower, y_upper]` separating postcranial/lower (`0.0`)
    /// from cranial/upper (`1.0`) vertex mask semantics.
    pub axial_partition_band_y: [f32; 2],
    /// Mirrors procedural tubular/landmark evaluation across the sagittal X plane (`|p_ref.x|`).
    pub bilateral_symmetry_x: bool,
}

impl Default for ReferenceSpaceDesc {
    fn default() -> Self {
        Self {
            origin_offset: [0.0, 0.0, 0.0],
            inv_scale: 1.0,
            axial_partition_band_y: [0.60, 0.65],
            bilateral_symmetry_x: true,
        }
    }
}

impl ReferenceSpaceDesc {
    /// Returns a guaranteed positive finite inverse scale factor (`>= 1e-4`).
    #[inline]
    pub fn effective_inv_scale(&self) -> f32 {
        if self.inv_scale.is_finite() && self.inv_scale > 1e-4 {
            self.inv_scale
        } else {
            1.0
        }
    }
}

/// Multi-layer Beer-Lambert chromophore absorption, dermal perfusion, Rayleigh deep scatter,
/// subsurface scattering, and macule/spot parameters for [`ComposableTissueMaterialDesc`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChromophoreLayerDesc {
    /// Primary outer/epidermal pigment extinction spectrum `[R, G, B]` (e.g. eumelanin `[0.56, 0.86, 1.18]`).
    pub primary_extinction_rgb: [f32; 3],
    /// Secondary outer/epidermal pigment extinction spectrum `[R, G, B]` (e.g. pheomelanin `[0.44, 0.84, 1.34]`).
    pub secondary_extinction_rgb: [f32; 3],
    /// Normalized outer pigment concentration in `[0..1]`.
    pub pigment_concentration: f32,
    /// Blend ratio between `primary_extinction_rgb` (`0.0`) and `secondary_extinction_rgb` (`1.0`).
    pub pigment_warmth: f32,
    /// Optical depth multiplier on `pow(concentration, concentration_exponent)` (e.g. `2.95`).
    pub optical_depth_scale: f32,
    /// Power-law exponent mapping pigment concentration to optical depth (e.g. `1.35`).
    pub concentration_exponent: f32,
    /// Collagenous/substrate diffuse scatter reflectance `[R, G, B]` (e.g. `[0.95, 0.90, 0.88]`).
    pub substrate_scatter_rgb: [f32; 3],
    /// Vascular/perfusion chromophore extinction spectrum `[R, G, B]` (e.g. hemoglobin `[0.045, 0.62, 0.46]`).
    pub perfusion_extinction_rgb: [f32; 3],
    /// Baseline perfusion density (e.g. oxyhemoglobin `[0..1+]`).
    pub perfusion_density: f32,
    /// Optical depth scale applied to `perfusion_extinction_rgb * blood` (e.g. `0.52`).
    pub perfusion_optical_scale: f32,
    /// Rayleigh/Tyndall deep dermal scatter tint `[R, G, B]` for subcutaneous vessels (e.g. `[0.36, 0.63, 0.84]`).
    pub venous_tint_rgb: [f32; 3],
    /// Fine subdermal venous web visibility `[0..1]`.
    pub genetic_vascularity: f32,
    /// Periorbital / thin-cavity venous pooling darkness `[0..1]`.
    pub under_cavity_venous: f32,
    /// Subsurface single/multiple scattering tint `[R, G, B]`.
    pub sss_scatter_rgb: [f32; 3],
    /// Subsurface scattering blend strength `[0..1+]`.
    pub sss_strength: f32,
    /// Slab thickness multiplier (`1.0` = nominal thickness).
    pub thickness_scale: f32,
    /// Thin-slab Beer-Lambert transmission extinction spectrum in `m^-1` (`exp(-sigma_a * thickness_m)`).
    pub thin_slab_extinction_rgb: [f32; 3],
    /// Solar macule / freckle cluster intensity `[0..1]`.
    pub solar_macules: f32,
    /// Discrete pigmented cellular spot / mole density `[0..1]`.
    pub cellular_spots: f32,
    /// Pigment inhibition & perfusion shift on high-friction pads (palms, soles, paw pads) `[0..1]`.
    pub friction_pad_lightening: f32,
}

impl Default for ChromophoreLayerDesc {
    fn default() -> Self {
        Self {
            primary_extinction_rgb: [0.56, 0.86, 1.18],
            secondary_extinction_rgb: [0.44, 0.84, 1.34],
            pigment_concentration: 0.24,
            pigment_warmth: 0.42,
            optical_depth_scale: 2.95,
            concentration_exponent: 1.35,
            substrate_scatter_rgb: [0.95, 0.90, 0.88],
            perfusion_extinction_rgb: [0.045, 0.62, 0.46],
            perfusion_density: 0.50,
            perfusion_optical_scale: 0.52,
            venous_tint_rgb: [0.36, 0.63, 0.84],
            genetic_vascularity: 0.35,
            under_cavity_venous: 0.20,
            sss_scatter_rgb: [0.92, 0.26, 0.16],
            sss_strength: 0.85,
            thickness_scale: 1.0,
            thin_slab_extinction_rgb: [14.4, 75.2, 140.8],
            solar_macules: 0.10,
            cellular_spots: 0.0,
            friction_pad_lightening: 0.55,
        }
    }
}

/// Mathematical profile & distance-evaluation class for a single [`TubularSegmentDesc`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum TubularSegmentKind {
    /// Inactive slot.
    #[default]
    Disabled = 0,
    /// Cylindrical arc-distance around internal axis `p0 -> p1` with interpolated radial direction `mix(dir0, dir1, t)`.
    /// - `radii_weights`: `[radius_trunk_mult, max_radial_m, amplitude_weight, friction_pad_inhibit]`
    /// - `axial_bounds`: `[gate_base, gate_branch_scale, gate_strain_scale, gate_clamp_max]`
    CylindricalVein = 1,
    /// Planar-projected venous arch/ray from `p0` on plane with normal `dir0` to `p1` (and optional paired ray `p0 -> dir1` when `dir1 != [0; 3]`).
    /// - `radii_weights`: `[radius_trunk_mult, plane_min_offset_m, amplitude_weight, friction_pad_inhibit]`
    /// - `axial_bounds`: `[lateral_fade_min_x, lateral_fade_max_x, 0.0, 0.0]`
    PlanarArchVein = 2,
    /// Regional surface-projected oblique vessel line passing through `p0` toward `p1`.
    /// - `dir0`: `[x_fade_in_min, x_fade_in_max, z_fade_in_min]`
    /// - `dir1`: `[z_fade_in_max, slope_zy, tortuosity_z_scale]`
    /// - `radii_weights`: `[radius_trunk_mult, 0.0, amplitude_weight, friction_pad_inhibit]`
    /// - `axial_bounds`: `[y_fade_in_min, y_fade_in_max, y_fade_out_min, y_fade_out_max]`
    GaussianSpotVein = 3,
    /// Linear or planar-projected extensor tendon segment `p0 -> p1` (projected onto plane `(p0, dir0)` when `dir0 != [0; 3]`, with optional paired ray `p0 -> dir1`).
    /// - `radii_weights`: `[radius_m, plane_min_offset_m, amplitude_weight, stretch_strain_gain]`
    /// - `axial_bounds`: `[lateral_fade_min_x, lateral_fade_max_x, strain_clamp_max, friction_pad_inhibit]`
    LinearTendon = 4,
    /// Posterior lower-limb cylindrical tendon around axis `p0 -> p1` with direction `mix(dir0, dir1, t)`.
    /// - `radii_weights`: `[radius_m, max_radial_m, amplitude_weight, stretch_strain_gain]`
    /// - `axial_bounds`: `[y_min, y_max, z_max, strain_clamp_max]`
    AchillesTendon = 5,
    /// Cervical/axial cylindrical tendon around axis `p0 -> p1` modulated by `abs(live_strain)`.
    /// - `radii_weights`: `[radius_m, max_radial_m, amplitude_weight, abs_strain_gain]`
    /// - `axial_bounds`: `[y_min, y_max, z_min, base_strain_weight]`
    CervicalTendon = 6,
    /// 3D linear skeletal/tendinous ridge segment `p0 -> p1`.
    /// - `radii_weights`: `[radius_m, 0.0, amplitude_weight, 0.0]`
    /// - `axial_bounds`: `[y_min, y_max, z_min, 0.0]`
    ClavicleRidge = 7,
}

impl TubularSegmentKind {
    #[inline]
    pub const fn to_code(self) -> u8 {
        self as u8
    }

    #[inline]
    pub const fn is_vein(self) -> bool {
        matches!(
            self,
            Self::CylindricalVein | Self::PlanarArchVein | Self::GaussianSpotVein
        )
    }

    #[inline]
    pub const fn is_tendon(self) -> bool {
        matches!(
            self,
            Self::LinearTendon | Self::AchillesTendon | Self::CervicalTendon | Self::ClavicleRidge
        )
    }
}

/// CPU-precomputed geometric invariants for a [`TubularSegmentDesc`] (`ab = p1 - p0` and `1.0 / dot(ab, ab)`),
/// eliminating redundant per-vertex/per-pixel vector subtractions and divisions on the GPU.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct TubularSegmentInvariants {
    pub ab: [f32; 3],
    pub inv_len_sq: f32,
}

/// Parametric 3D tubular relief segment (superficial vein trunk, venous arch, tendon, or skeletal ridge).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct TubularSegmentDesc {
    pub kind: TubularSegmentKind,
    pub p0: [f32; 3],
    pub p1: [f32; 3],
    pub dir0: [f32; 3],
    pub dir1: [f32; 3],
    pub radii_weights: [f32; 4],
    pub axial_bounds: [f32; 4],
}

impl TubularSegmentDesc {
    /// Precomputes `ab = p1 - p0` and `inv_len_sq = 1.0 / dot(ab, ab)` (`0.0` for disabled or zero-length segments).
    #[inline]
    pub fn precompute_invariants(&self) -> TubularSegmentInvariants {
        if self.kind == TubularSegmentKind::Disabled {
            return TubularSegmentInvariants::default();
        }
        let ab = [
            self.p1[0] - self.p0[0],
            self.p1[1] - self.p0[1],
            self.p1[2] - self.p0[2],
        ];
        let len_sq = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
        let inv_len_sq = if len_sq.is_finite() && len_sq > 1e-12 {
            1.0 / len_sq
        } else {
            0.0
        };
        TubularSegmentInvariants { ab, inv_len_sq }
    }
}

/// Fixed-capacity (`Copy`, zero heap allocation) 3D vascular & tendinous relief network.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TubularReliefNetworkDesc {
    pub segments: [TubularSegmentDesc; MAX_TUBULAR_SEGMENTS],
    pub segment_count: u8,
    pub trunk_visibility: f32,
    pub relief_extrusion_m: f32,
    pub hypertrophy_branching: f32,
    pub caliber_tortuosity: f32,
    pub tendon_definition: f32,
}

impl Default for TubularReliefNetworkDesc {
    fn default() -> Self {
        Self {
            segments: [TubularSegmentDesc::default(); MAX_TUBULAR_SEGMENTS],
            segment_count: 0,
            trunk_visibility: 0.0,
            relief_extrusion_m: 0.0,
            hypertrophy_branching: 0.0,
            caliber_tortuosity: 0.55,
            tendon_definition: 0.0,
        }
    }
}

impl TubularReliefNetworkDesc {
    /// Slice of populated active segments (`0..min(segment_count, MAX_TUBULAR_SEGMENTS)`).
    #[inline]
    pub fn active_segments(&self) -> &[TubularSegmentDesc] {
        let count = (self.segment_count as usize).min(MAX_TUBULAR_SEGMENTS);
        &self.segments[..count]
    }

    /// Precomputes `ab = p1 - p0` and `inv_len_sq = 1.0 / dot(ab, ab)` across all active segments.
    pub fn precompute_segment_invariants(
        &self,
    ) -> [TubularSegmentInvariants; MAX_TUBULAR_SEGMENTS] {
        let mut out = [TubularSegmentInvariants::default(); MAX_TUBULAR_SEGMENTS];
        let count = (self.segment_count as usize).min(MAX_TUBULAR_SEGMENTS);
        for (dst, seg) in out[..count].iter_mut().zip(self.segments[..count].iter()) {
            *dst = seg.precompute_invariants();
        }
        out
    }

    /// Returns `true` when 3D silhouette vertex extrusion along surface normals is active.
    #[inline]
    pub fn has_vertex_displacement(&self) -> bool {
        let count = (self.segment_count as usize).min(MAX_TUBULAR_SEGMENTS);
        if count == 0 {
            return false;
        }
        let vein_disp = self.trunk_visibility > 0.005 && self.relief_extrusion_m > 0.00002;
        let tendon_disp = self.tendon_definition > 0.02;
        vein_disp || tendon_disp
    }

    /// Returns `true` when optical or micro-bump tubular evaluation is active in the fragment stage.
    #[inline]
    pub fn has_active_relief(&self) -> bool {
        let count = (self.segment_count as usize).min(MAX_TUBULAR_SEGMENTS);
        count > 0 && (self.trunk_visibility > 0.005 || self.tendon_definition > 0.02)
    }
}

/// Composable surface micro-relief, dual-lobe sebum/keratin coat, mucosal transition, canopy shadow,
/// parametric landmarks, and fibrotic scar parameters for [`ComposableTissueMaterialDesc`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TissueSurfaceFeaturesDesc {
    pub sebum_coat: f32,
    pub pore_relief: f32,
    pub age_wrinkles: f32,
    pub dynamic_strain_wrinkles: f32,
    pub joint_keratin_roughness: f32,
    pub mucosal_vermilion: f32,
    pub mucosal_wetness: f32,
    pub follicle_shadow: f32,
    pub grazing_fuzz: f32,
    pub canopy_root_shadow: f32,
    pub canopy_root_rgb: [f32; 3],
    pub canopy_penumbra: f32,
    pub canopy_reach: f32,
    /// Bilateral radial pigment/papilla landmark center `[+x, y, z]` in reference meters.
    pub radial_landmark_sym_pos: [f32; 3],
    pub radial_landmark_enabled: bool,
    pub radial_landmark_pigment: f32,
    pub radial_landmark_radius_m: f32,
    /// Optional explicit papilla radius in reference meters (`0.0` = automatic `0.26 * radial_landmark_radius_m`).
    pub radial_landmark_papilla_radius_m: f32,
    /// Midline pit landmark `[y, z]` in reference meters (e.g. umbilicus).
    pub pit_landmark_yz: [f32; 2],
    pub scar_intensity: f32,
    /// Fibrotic scar start `[x, y, z_fade_min]` in reference meters.
    pub scar_start: [f32; 3],
    /// Fibrotic scar end `[x, y, z_fade_max]` in reference meters.
    pub scar_end: [f32; 3],
    pub blush_boost: f32,
    /// Enables regional cranial vascular/capillary/compression-furrow modulation.
    pub cranial_zone_shading: bool,
    /// Enables ungual keratin plate (nail/claw) optical bed & clearcoat evaluation on negative `uv1.x`.
    pub keratin_plate_enabled: bool,
    pub master_stylize: f32,
    pub planar_facets: f32,
    pub active_highlight_alpha: f32,
    pub light_dir_hint: [f32; 3],
    pub double_sided: bool,
    pub screen_space_sss: bool,
}

impl Default for TissueSurfaceFeaturesDesc {
    fn default() -> Self {
        Self {
            sebum_coat: 0.35,
            pore_relief: 0.55,
            age_wrinkles: 0.15,
            dynamic_strain_wrinkles: 0.65,
            joint_keratin_roughness: 0.45,
            mucosal_vermilion: 0.55,
            mucosal_wetness: 0.45,
            follicle_shadow: 0.0,
            grazing_fuzz: 0.35,
            canopy_root_shadow: 0.0,
            canopy_root_rgb: [0.08, 0.06, 0.05],
            canopy_penumbra: 0.0,
            canopy_reach: 0.0,
            radial_landmark_sym_pos: [0.0, 0.0, 0.0],
            radial_landmark_enabled: false,
            radial_landmark_pigment: 0.0,
            radial_landmark_radius_m: 0.019,
            radial_landmark_papilla_radius_m: 0.0,
            pit_landmark_yz: [0.0, 0.0],
            scar_intensity: 0.0,
            scar_start: [-0.019, 0.812, 0.108],
            scar_end: [0.023, 0.788, 0.125],
            blush_boost: 0.15,
            cranial_zone_shading: false,
            keratin_plate_enabled: false,
            master_stylize: 0.0,
            planar_facets: 0.0,
            active_highlight_alpha: 0.0,
            light_dir_hint: [0.45, 0.52, 0.72],
            double_sided: true,
            screen_space_sss: true,
        }
    }
}

/// A discrete localized pigmented/raised surface feature anchored in canonical `reference_pos` space.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LocalizedTissueSpotDesc {
    /// Position in canonical `SurfaceAttributes::reference_pos` space (meters).
    pub reference_pos: [f32; 3],
    /// Radius along major axis in canonical meters (`<= 0.0` disables this slot).
    pub radius_m: f32,
    /// Current surface unit normal at the anchor (used to prevent bleed across thin sheets;
    /// `[0.0, 0.0, 0.0]` disables normal gating).
    pub surface_normal: [f32; 3],
    /// Aspect ratio (`1.0` = circular, `> 1.0` = elliptical elongation).
    pub aspect_ratio: f32,
    /// Pigment absorption density in `[0.0..1.0]` (`0.0` = faint tan, `1.0` = deep dark brown).
    pub pigment_density: f32,
    /// Pigment warmth in `[0.0..1.0]` (`0.0` = cool sepia, `1.0` = warm reddish-brown).
    pub pigment_warmth: f32,
    /// Physical dome elevation above the skin surface in meters (`0.0` = flat macule, up to `0.003` = raised papule).
    pub elevation_m: f32,
    /// Edge feathering softness in `[0.05..1.0]`.
    pub border_softness: f32,
    /// In-plane orientation angle in radians for elliptical spots.
    pub angle_rad: f32,
    /// Organic border irregularity amplitude in `[0.0..1.0]`.
    pub irregularity: f32,
    /// Interactive viewport selection highlight intensity in `[0.0..1.0]` (0 = none, 1 = selected).
    pub selected_highlight: f32,
    /// Deterministic shape noise seed.
    pub shape_seed: f32,
}

impl Default for LocalizedTissueSpotDesc {
    fn default() -> Self {
        Self {
            reference_pos: [0.0, 0.0, 0.0],
            radius_m: 0.0,
            surface_normal: [0.0, 0.0, 0.0],
            aspect_ratio: 1.0,
            pigment_density: 0.65,
            pigment_warmth: 0.35,
            elevation_m: 0.0,
            border_softness: 0.30,
            angle_rad: 0.0,
            irregularity: 0.18,
            selected_highlight: 0.0,
            shape_seed: 1.0,
        }
    }
}

/// Interactive 3D ellipsoidal surface region highlight evaluated in canonical `reference_pos` space
/// (zero mesh rebuild or solver evaluation on viewport hover/selection).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TissueRegionHighlightDesc {
    /// Center in canonical `SurfaceAttributes::reference_pos` space (meters).
    pub center_ref: [f32; 3],
    /// Ellipsoid semi-axes `(rx, ry, rz)` in canonical meters (`<= 0.0` disables highlight).
    pub half_extents_m: [f32; 3],
    /// Highlight RGB color (linear).
    pub color_rgb: [f32; 3],
    /// Highlight opacity/intensity in `[0.0..1.0]` (`0.0` = inactive).
    pub alpha: f32,
    /// Mirror highlight symmetrically across `reference_pos.x == 0` for bilateral regions.
    pub bilateral_mirror_x: bool,
}

impl Default for TissueRegionHighlightDesc {
    fn default() -> Self {
        Self {
            center_ref: [0.0, 0.0, 0.0],
            half_extents_m: [0.0, 0.0, 0.0],
            color_rgb: [0.22, 0.72, 1.0],
            alpha: 0.0,
            bilateral_mirror_x: false,
        }
    }
}

impl TissueRegionHighlightDesc {
    #[inline]
    pub fn is_active(&self) -> bool {
        self.alpha > 1e-3
            && self.half_extents_m[0] > 1e-4
            && self.half_extents_m[1] > 1e-4
            && self.half_extents_m[2] > 1e-4
    }
}

/// Composable multi-layer biological tissue material (`Copy`, zero heap allocation).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ComposableTissueMaterialDesc {
    pub reference_space: ReferenceSpaceDesc,
    pub chromophores: ChromophoreLayerDesc,
    pub tubular_network: TubularReliefNetworkDesc,
    pub surface: TissueSurfaceFeaturesDesc,
    pub localized_spots: [LocalizedTissueSpotDesc; MAX_LOCALIZED_TISSUE_SPOTS],
    pub localized_spot_count: u8,
    pub region_highlight: TissueRegionHighlightDesc,
}

impl Default for ComposableTissueMaterialDesc {
    fn default() -> Self {
        Self {
            reference_space: ReferenceSpaceDesc::default(),
            chromophores: ChromophoreLayerDesc::default(),
            tubular_network: TubularReliefNetworkDesc::default(),
            surface: TissueSurfaceFeaturesDesc::default(),
            localized_spots: [LocalizedTissueSpotDesc::default(); MAX_LOCALIZED_TISSUE_SPOTS],
            localized_spot_count: 0,
            region_highlight: TissueRegionHighlightDesc::default(),
        }
    }
}

impl ComposableTissueMaterialDesc {
    #[inline]
    pub fn active_localized_spots(&self) -> &[LocalizedTissueSpotDesc] {
        let count = (self.localized_spot_count as usize).min(MAX_LOCALIZED_TISSUE_SPOTS);
        &self.localized_spots[..count]
    }

    #[inline]
    pub fn has_localized_spots_or_highlight(&self) -> bool {
        self.region_highlight.is_active()
            || self
                .active_localized_spots()
                .iter()
                .any(|s| s.radius_m > 1e-5)
    }

    #[inline]
    pub fn has_elevated_localized_spots(&self) -> bool {
        self.active_localized_spots()
            .iter()
            .any(|s| s.radius_m > 1e-5 && s.elevation_m > 1e-5)
    }
}

/// Per-zone (primary/left or secondary/right) iris stroma, pigment, aperture, and substrate parameters
/// for [`RefractiveChamberMaterialDesc`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OpticalIrisZoneDesc {
    pub stromal_tint_rgb: [f32; 3],
    pub pigment_concentration: f32,
    pub limbal_ring: f32,
    pub substrate_vascularity: f32,
    pub trabeculae_detail: f32,
    pub aperture_dilation: f32,
    pub iris_scale: f32,
    pub substrate_tint: f32,
}

impl Default for OpticalIrisZoneDesc {
    fn default() -> Self {
        Self {
            stromal_tint_rgb: [0.28, 0.46, 0.62],
            pigment_concentration: 0.35,
            limbal_ring: 0.65,
            substrate_vascularity: 0.22,
            trabeculae_detail: 0.85,
            aperture_dilation: 0.0,
            iris_scale: 1.0,
            substrate_tint: 0.0,
        }
    }
}

/// General anterior refractive optical chamber + radial fibrous iris/stroma + vascularized substrate
/// material (vertebrate eyes, heterochromia, camera lenses with internal iris diaphragms).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RefractiveChamberMaterialDesc {
    /// Physical index of refraction of the anterior aqueous chamber (e.g. `1.376`).
    pub chamber_ior: f32,
    /// Peak anterior chamber depth in meters along the optical axis (e.g. `0.00285`).
    pub chamber_depth_m: f32,
    /// UV-space radius of the refractive dome around `(0.5, 0.5)` (e.g. `0.205`).
    pub dome_uv_radius: f32,
    /// Radial normal bulge factor for Snell ray refraction across the dome (e.g. `0.70`).
    pub dome_bulge: f32,
    /// Normalized radial position `[0..1]` of the stromal collarette ridge (e.g. `0.34`).
    pub collarette_pos: f32,
    /// 4-stop stromal pigment scattering/absorption color curve `[low, mid_low, mid_high, deep]`.
    pub pigment_ramp_rgb: [[f32; 3]; 4],
    /// Outer substrate (sclera) baseline diffuse reflectance `[R, G, B]`.
    pub substrate_base_rgb: [f32; 3],
    /// Outer substrate superficial vessel tint `[R, G, B]`.
    pub substrate_vessel_rgb: [f32; 3],
    /// Primary zone (`color0.b > 0.5`, e.g. left eye).
    pub primary_zone: OpticalIrisZoneDesc,
    /// Secondary zone (`color0.b <= 0.5`, e.g. right eye for bilateral heterochromia).
    pub secondary_zone: OpticalIrisZoneDesc,
    /// Upper/lower margin closure `[0..1]` driving dynamic contact penumbra & lash stripe occlusion.
    pub aperture_closure: f32,
    /// Vertical gaze pitch angle in radians shifting eyelid margin occlusion relative to the globe.
    pub gaze_pitch_rad: f32,
    /// Tangent/world XY directional hint for opposite-limbus iris caustic focusing.
    pub light_dir_xy: [f32; 2],
    pub double_sided: bool,
}

impl Default for RefractiveChamberMaterialDesc {
    fn default() -> Self {
        let zone = OpticalIrisZoneDesc::default();
        Self {
            chamber_ior: 1.376,
            chamber_depth_m: 0.00285,
            dome_uv_radius: 0.205,
            dome_bulge: 0.70,
            collarette_pos: 0.34,
            pigment_ramp_rgb: [
                [0.20, 0.46, 0.72],
                [0.34, 0.48, 0.22],
                [0.15, 0.065, 0.025],
                [0.036, 0.015, 0.006],
            ],
            substrate_base_rgb: [0.89, 0.86, 0.83],
            substrate_vessel_rgb: [0.68, 0.16, 0.15],
            primary_zone: zone,
            secondary_zone: zone,
            aperture_closure: 0.0,
            gaze_pitch_rad: 0.0,
            light_dir_xy: [0.45, 0.52],
            double_sided: false,
        }
    }
}

impl RefractiveChamberMaterialDesc {
    /// Precomputes reciprocal chamber IOR `1.0 / max(chamber_ior, 1.0)` for Snell refraction.
    #[inline]
    pub fn inv_ior(&self) -> f32 {
        let ior = if self.chamber_ior.is_finite() {
            self.chamber_ior.max(1.0)
        } else {
            1.0
        };
        1.0 / ior
    }

    /// Normal-incidence Fresnel reflectance `F0` of the anterior chamber medium.
    #[inline]
    pub fn fresnel_f0(&self) -> f32 {
        let ior = self.chamber_ior.max(1.0);
        let r = (ior - 1.0) / (ior + 1.0);
        r * r
    }
}

/// Multi-zone wet mineralized & mucosal cavity surface combining hard enamel/dentine elements,
/// stippled vascular mucosa with liquid meniscus, and dual-scale Voronoi papillae.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MineralizedWetSurfaceMaterialDesc {
    /// Normalized mineralized element whiteness `[0..1]`.
    pub whiteness: f32,
    /// Mineralized enamel specular gloss `[0..1]`.
    pub gloss: f32,
    /// Warm dentine core color `[R, G, B]`.
    pub dentine_rgb: [f32; 3],
    /// Bright mineralized enamel color `[R, G, B]`.
    pub enamel_rgb: [f32; 3],
    /// Cervical root dentine gradient color `[R, G, B]`.
    pub cervical_dentine_rgb: [f32; 3],
    /// Translucent incisal edge Rayleigh opalescence tint `[R, G, B]`.
    pub incisal_opalescence_rgb: [f32; 3],
    /// Cervical plaque/tartar stain color `[R, G, B]`.
    pub cervical_stain_rgb: [f32; 3],
    /// Horizontal enamel micro-groove (`perikymata`) spatial frequency along `uv.y`.
    pub perikymata_freq: f32,
    /// Interproximal embrasure ambient occlusion strength `[0..1]`.
    pub embrasure_ao: f32,
    /// Element selection highlight color for mode `1` (`uv1.y` integer part == 1).
    pub selection_primary_rgb: [f32; 3],
    /// Element selection highlight color for mode `2+` (`uv1.y` integer part >= 2).
    pub selection_secondary_rgb: [f32; 3],
    /// Stippled soft-tissue mucosa baseline color `[R, G, B]`.
    pub mucosa_base_rgb: [f32; 3],
    /// Vascularized mucosal margin band color `[R, G, B]`.
    pub mucosa_margin_rgb: [f32; 3],
    /// Melanin-pigmented mucosa tint `[R, G, B]`.
    pub mucosa_pigment_rgb: [f32; 3],
    /// Mucosa & mineralized surface liquid film wetness `[0..1]`.
    pub wetness: f32,
    /// Roughness at the pooled liquid meniscus line.
    pub meniscus_roughness: f32,
    /// Moisture film level on the Voronoi papillae zone `[0..1]`.
    pub papillae_moisture: f32,
    /// Baseline color shift on the Voronoi papillae zone `[0..1]`.
    pub papillae_color: f32,
    /// Micro-roughness control on the Voronoi papillae zone `[0..1]`.
    pub papillae_roughness: f32,
    /// Dual-scale UV Voronoi cell frequencies `[fine_filiform_freq, coarse_fungiform_freq]`.
    pub papillae_freqs: [f32; 2],
    /// Light baseline tint of the papillae dorsum `[R, G, B]`.
    pub papillae_light_rgb: [f32; 3],
    /// Deep vascular baseline tint of the papillae dorsum `[R, G, B]`.
    pub papillae_dark_rgb: [f32; 3],
    /// Keratinized filiform papillae tip tint `[R, G, B]`.
    pub papillae_filiform_tip_rgb: [f32; 3],
    /// Vascular fungiform papillae bud tint `[R, G, B]`.
    pub papillae_fungiform_rgb: [f32; 3],
    /// Cavity opening aperture `[0..1]` controlling warm interior light attenuation and overhang shadow.
    pub cavity_aperture: f32,
    /// Warm interior multiple-scattering shadow tint when `cavity_aperture` is small `[R, G, B]`.
    pub cavity_deep_tint_rgb: [f32; 3],
    pub master_stylize: f32,
    pub double_sided: bool,
}

impl Default for MineralizedWetSurfaceMaterialDesc {
    fn default() -> Self {
        Self {
            whiteness: 0.65,
            gloss: 0.78,
            dentine_rgb: [0.76, 0.65, 0.46],
            enamel_rgb: [0.92, 0.90, 0.85],
            cervical_dentine_rgb: [0.68, 0.54, 0.36],
            incisal_opalescence_rgb: [0.72, 0.78, 0.86],
            cervical_stain_rgb: [0.54, 0.40, 0.24],
            perikymata_freq: 920.0,
            embrasure_ao: 0.24,
            selection_primary_rgb: [0.48, 0.77, 1.0],
            selection_secondary_rgb: [1.0, 0.55, 0.23],
            mucosa_base_rgb: [0.59, 0.205, 0.225],
            mucosa_margin_rgb: [0.68, 0.17, 0.20],
            mucosa_pigment_rgb: [0.30, 0.14, 0.13],
            wetness: 0.72,
            meniscus_roughness: 0.04,
            papillae_moisture: 0.75,
            papillae_color: 0.50,
            papillae_roughness: 0.35,
            papillae_freqs: [210.0, 68.0],
            papillae_light_rgb: [0.58, 0.24, 0.25],
            papillae_dark_rgb: [0.42, 0.11, 0.14],
            papillae_filiform_tip_rgb: [0.68, 0.29, 0.30],
            papillae_fungiform_rgb: [0.74, 0.17, 0.20],
            cavity_aperture: 0.15,
            cavity_deep_tint_rgb: [0.24, 0.10, 0.11],
            master_stylize: 0.0,
            double_sided: true,
        }
    }
}
