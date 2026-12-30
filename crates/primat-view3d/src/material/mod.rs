//! Typed renderer-neutral 3D material descriptions (§2, §2.1, §5.4).
//!
//! Defines general-purpose and compositional physical material classes (`Standard`, `LayeredSurface`,
//! `DielectricShell`, `WetSurface`, `Fiber`, `Unlit`, `ComposableTissue`, `RefractiveChamber`,
//! `MineralizedWetSurface`) plus compile-time shader specialization flags (`MaterialSpecializationFlags`).
//! Contains zero backend GPU APIs or domain-hardcoded shader extensions.

pub mod compositional;
pub mod standard;
pub mod surface;

pub use compositional::{
    ChromophoreLayerDesc, ComposableTissueMaterialDesc, LocalizedTissueSpotDesc,
    MAX_LOCALIZED_TISSUE_SPOTS, MAX_TUBULAR_SEGMENTS, MineralizedWetSurfaceMaterialDesc,
    OpticalIrisZoneDesc, ReferenceSpaceDesc, RefractiveChamberMaterialDesc,
    TissueRegionHighlightDesc, TissueSurfaceFeaturesDesc, TubularReliefNetworkDesc,
    TubularSegmentDesc, TubularSegmentInvariants, TubularSegmentKind,
};
pub use standard::{FiberMaterialDesc, StandardMaterialDesc, UnlitMaterialDesc};
pub use surface::{
    AreaCatchlightDesc, DielectricShellMaterialDesc, LayeredSurfaceMaterialDesc,
    WetSurfaceMaterialDesc,
};

/// Surface coverage / alpha blending contract for a material class (§2, §5.5).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum MaterialAlphaMode {
    /// Fully opaque surface rendered in the opaque forward pass with depth write enabled.
    #[default]
    Opaque,
    /// Alpha-tested cutout surface (e.g. fibers, foliage) with explicit cutoff threshold.
    Mask {
        cutoff: f32,
        alpha_to_coverage: bool,
    },
    /// Linear premultiplied alpha blending (`ONE, ONE_MINUS_SRC_ALPHA`), depth-tested without depth write.
    TransparentPremultiplied,
}

/// Compile-time pipeline / function-constant specialization flags derived from a [`MaterialDesc`].
///
/// Enables backend shader compilers (Metal function constants, SPIR-V specialization constants) to
/// dead-code-eliminate unused displacement, tubular, clearcoat, subsurface, landmark, and texture paths.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct MaterialSpecializationFlags {
    pub has_vertex_displacement: bool,
    pub has_tubular_relief: bool,
    pub has_micro_relief: bool,
    pub has_scar: bool,
    pub has_landmarks: bool,
    pub has_clearcoat: bool,
    pub has_subsurface: bool,
    pub has_area_catchlights: bool,
    pub has_mucosal_zone: bool,
    pub has_albedo_tex: bool,
    pub has_normal_tex: bool,
    pub has_orm_tex: bool,
    pub has_emissive_tex: bool,
    pub alpha_masked: bool,
    pub has_localized_spots: bool,
}

impl MaterialSpecializationFlags {
    /// Packs all specialization booleans into a deterministic 32-bit pipeline cache key mask.
    #[inline]
    pub const fn to_bits(&self) -> u32 {
        (self.has_vertex_displacement as u32)
            | ((self.has_tubular_relief as u32) << 1)
            | ((self.has_micro_relief as u32) << 2)
            | ((self.has_scar as u32) << 3)
            | ((self.has_landmarks as u32) << 4)
            | ((self.has_clearcoat as u32) << 5)
            | ((self.has_subsurface as u32) << 6)
            | ((self.has_area_catchlights as u32) << 7)
            | ((self.has_mucosal_zone as u32) << 8)
            | ((self.has_albedo_tex as u32) << 9)
            | ((self.has_normal_tex as u32) << 10)
            | ((self.has_orm_tex as u32) << 11)
            | ((self.has_emissive_tex as u32) << 12)
            | ((self.alpha_masked as u32) << 13)
            | ((self.has_localized_spots as u32) << 14)
    }

    /// Reconstructs specialization flags from a packed 32-bit mask produced by [`Self::to_bits`].
    #[inline]
    pub const fn from_bits(bits: u32) -> Self {
        Self {
            has_vertex_displacement: (bits & (1 << 0)) != 0,
            has_tubular_relief: (bits & (1 << 1)) != 0,
            has_micro_relief: (bits & (1 << 2)) != 0,
            has_scar: (bits & (1 << 3)) != 0,
            has_landmarks: (bits & (1 << 4)) != 0,
            has_clearcoat: (bits & (1 << 5)) != 0,
            has_subsurface: (bits & (1 << 6)) != 0,
            has_area_catchlights: (bits & (1 << 7)) != 0,
            has_mucosal_zone: (bits & (1 << 8)) != 0,
            has_albedo_tex: (bits & (1 << 9)) != 0,
            has_normal_tex: (bits & (1 << 10)) != 0,
            has_orm_tex: (bits & (1 << 11)) != 0,
            has_emissive_tex: (bits & (1 << 12)) != 0,
            alpha_masked: (bits & (1 << 13)) != 0,
            has_localized_spots: (bits & (1 << 14)) != 0,
        }
    }
}

/// Strongly typed renderer-neutral 3D material union (`Copy`, zero heap allocation).
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MaterialDesc {
    Standard(StandardMaterialDesc),
    LayeredSurface(LayeredSurfaceMaterialDesc),
    DielectricShell(DielectricShellMaterialDesc),
    WetSurface(WetSurfaceMaterialDesc),
    Fiber(FiberMaterialDesc),
    Unlit(UnlitMaterialDesc),
    ComposableTissue(ComposableTissueMaterialDesc),
    RefractiveChamber(RefractiveChamberMaterialDesc),
    MineralizedWetSurface(MineralizedWetSurfaceMaterialDesc),
}

impl Default for MaterialDesc {
    fn default() -> Self {
        Self::Standard(StandardMaterialDesc::default())
    }
}

impl MaterialDesc {
    /// Returns the effective coverage / alpha blending mode of this material class.
    #[inline]
    pub const fn alpha_mode(&self) -> MaterialAlphaMode {
        match self {
            Self::Standard(m) => m.alpha_mode,
            Self::LayeredSurface(_)
            | Self::WetSurface(_)
            | Self::ComposableTissue(_)
            | Self::RefractiveChamber(_)
            | Self::MineralizedWetSurface(_) => MaterialAlphaMode::Opaque,
            Self::DielectricShell(_) => MaterialAlphaMode::TransparentPremultiplied,
            Self::Fiber(m) => MaterialAlphaMode::Mask {
                cutoff: m.alpha_cutoff,
                alpha_to_coverage: true,
            },
            Self::Unlit(m) => m.alpha_mode,
        }
    }

    /// Returns `true` if the material renders in the transparent pass (`depth_write = false`).
    #[inline]
    pub const fn is_transparent(&self) -> bool {
        matches!(
            self.alpha_mode(),
            MaterialAlphaMode::TransparentPremultiplied
        )
    }

    /// Returns `true` if the material uses alpha cutout masking (`Mask`).
    #[inline]
    pub const fn is_masked(&self) -> bool {
        matches!(self.alpha_mode(), MaterialAlphaMode::Mask { .. })
    }

    /// Returns `true` if back-face culling should be disabled for this material class.
    #[inline]
    pub const fn is_double_sided(&self) -> bool {
        match self {
            Self::Standard(m) => m.double_sided,
            Self::LayeredSurface(m) => m.double_sided,
            Self::DielectricShell(m) => m.double_sided,
            Self::WetSurface(m) => m.double_sided,
            Self::Fiber(_) => true,
            Self::Unlit(m) => m.double_sided,
            Self::ComposableTissue(m) => m.surface.double_sided,
            Self::RefractiveChamber(m) => m.double_sided,
            Self::MineralizedWetSurface(m) => m.double_sided,
        }
    }

    /// Returns `true` if the material participates in screen-space separable subsurface scattering.
    #[inline]
    pub const fn uses_screen_space_sss(&self) -> bool {
        match self {
            Self::LayeredSurface(m) => m.screen_space_sss,
            Self::ComposableTissue(m) => m.surface.screen_space_sss,
            _ => false,
        }
    }

    /// Secondary ordering tier among transparent draws (`0` before `1`, etc.).
    #[inline]
    pub const fn transparent_sublayer(&self) -> u8 {
        match self {
            Self::DielectricShell(m) => m.meniscus_mode as u8,
            _ => 0,
        }
    }

    /// Stable numeric class discriminant (`0..=8`) for draw-call pipeline sorting.
    #[inline]
    pub const fn class_index(&self) -> u8 {
        match self {
            Self::Standard(_) => 0,
            Self::LayeredSurface(_) => 1,
            Self::DielectricShell(_) => 2,
            Self::WetSurface(_) => 3,
            Self::Fiber(_) => 4,
            Self::Unlit(_) => 5,
            Self::ComposableTissue(_) => 6,
            Self::RefractiveChamber(_) => 7,
            Self::MineralizedWetSurface(_) => 8,
        }
    }

    /// Computes compile-time shader specialization flags for dead-code elimination of inactive lobes.
    pub fn specialization_flags(&self) -> MaterialSpecializationFlags {
        let alpha_masked = self.is_masked();
        match self {
            Self::Standard(m) => MaterialSpecializationFlags {
                has_clearcoat: m.clearcoat > 1e-3,
                has_albedo_tex: m.base_color_texture.is_some(),
                has_normal_tex: m.normal_texture.is_some(),
                has_orm_tex: m.metallic_roughness_occlusion_texture.is_some(),
                has_emissive_tex: m.emissive_texture.is_some(),
                alpha_masked,
                ..Default::default()
            },
            Self::LayeredSurface(m) => MaterialSpecializationFlags {
                has_micro_relief: m.micro_relief_strength > 1e-4,
                has_clearcoat: m.coat_weight > 1e-3,
                has_subsurface: m.subsurface_strength > 1e-3
                    || m.translucency > 1e-3
                    || m.grazing_fuzz > 1e-3,
                alpha_masked,
                ..Default::default()
            },
            Self::DielectricShell(m) => MaterialSpecializationFlags {
                has_clearcoat: m.clearcoat > 1e-3
                    || (m.meniscus_mode && m.mucosal_zone_enabled && m.mucosal_clearcoat > 1e-3),
                has_area_catchlights: !m.meniscus_mode
                    && m.catchlights.enabled
                    && m.catchlights.intensity > 1e-4,
                has_mucosal_zone: m.meniscus_mode && m.mucosal_zone_enabled,
                alpha_masked,
                ..Default::default()
            },
            Self::WetSurface(m) => MaterialSpecializationFlags {
                has_micro_relief: m.micro_relief_strength > 1e-4,
                has_clearcoat: m.wetness > 1e-3,
                has_subsurface: m.subsurface_strength > 1e-3,
                alpha_masked,
                ..Default::default()
            },
            Self::Fiber(m) => MaterialSpecializationFlags {
                has_subsurface: m.transmission > 1e-3,
                alpha_masked,
                ..Default::default()
            },
            Self::Unlit(m) => MaterialSpecializationFlags {
                has_albedo_tex: m.color_texture.is_some(),
                alpha_masked,
                ..Default::default()
            },
            Self::ComposableTissue(m) => {
                let has_localized_spots = m.has_localized_spots_or_highlight();
                let has_vertex_displacement = m.tubular_network.has_vertex_displacement()
                    || m.has_elevated_localized_spots();
                let has_tubular_relief = m.tubular_network.has_active_relief()
                    || m.chromophores.genetic_vascularity > 0.01;
                let has_scar = m.surface.scar_intensity > 0.005;
                let has_landmarks = m.surface.radial_landmark_enabled
                    || m.surface.cranial_zone_shading
                    || m.surface.keratin_plate_enabled
                    || m.surface.pit_landmark_yz != [0.0, 0.0];
                let has_mucosal_zone =
                    m.surface.mucosal_vermilion > 1e-3 || m.surface.mucosal_wetness > 1e-3;
                let has_micro_relief = (1.0 - m.surface.master_stylize * 0.78) > 1e-4
                    && (m.surface.pore_relief > 1e-4
                        || m.surface.age_wrinkles > 1e-4
                        || m.surface.dynamic_strain_wrinkles > 1e-4
                        || has_scar
                        || has_tubular_relief
                        || has_mucosal_zone
                        || m.surface.radial_landmark_enabled
                        || m.surface.keratin_plate_enabled
                        || has_localized_spots);
                let has_clearcoat = m.surface.sebum_coat > 1e-3
                    || has_mucosal_zone
                    || m.surface.keratin_plate_enabled
                    || has_scar
                    || has_tubular_relief;
                let has_subsurface =
                    m.chromophores.sss_strength > 1e-3 || m.surface.grazing_fuzz > 1e-3;
                MaterialSpecializationFlags {
                    has_vertex_displacement,
                    has_tubular_relief,
                    has_micro_relief,
                    has_scar,
                    has_landmarks,
                    has_clearcoat,
                    has_subsurface,
                    has_mucosal_zone,
                    alpha_masked,
                    has_localized_spots,
                    ..Default::default()
                }
            }
            Self::RefractiveChamber(_) => MaterialSpecializationFlags {
                has_clearcoat: true,
                alpha_masked,
                ..Default::default()
            },
            Self::MineralizedWetSurface(m) => MaterialSpecializationFlags {
                has_micro_relief: (1.0 - m.master_stylize * 0.75) > 1e-4,
                has_clearcoat: m.wetness > 1e-3 || m.papillae_moisture > 1e-3,
                has_subsurface: true,
                has_mucosal_zone: true,
                alpha_masked,
                ..Default::default()
            },
        }
    }
}
