//! Layered subsurface, dielectric shell / liquid meniscus, and wet surface material descriptors.

/// General-purpose multi-layer subsurface scattering, dual-lobe specular, and procedural micro-relief
/// surface material (wax, marble, jade, silicone, foliage, stylized organic materials).
///
/// Coordinate-system and topology independent: region variations come exclusively from optional
/// per-vertex `SurfaceAttributes` (`reference_pos`, `strain`, `layer_masks`, `region_uv`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LayeredSurfaceMaterialDesc {
    pub base_color: [f32; 3],
    pub roughness: f32,
    pub subsurface_color: [f32; 3],
    pub subsurface_strength: f32,
    pub translucency: f32,
    pub thickness_scale: f32,
    pub coat_weight: f32,
    pub coat_roughness: f32,
    pub micro_relief_strength: f32,
    pub micro_relief_frequency: f32,
    pub grazing_fuzz: f32,
    pub secondary_layer_color: [f32; 3],
    pub secondary_layer_roughness: f32,
    pub double_sided: bool,
    pub screen_space_sss: bool,
}

impl Default for LayeredSurfaceMaterialDesc {
    fn default() -> Self {
        Self {
            base_color: [0.72, 0.54, 0.44],
            roughness: 0.44,
            subsurface_color: [0.90, 0.24, 0.14],
            subsurface_strength: 0.75,
            translucency: 0.35,
            thickness_scale: 1.0,
            coat_weight: 0.25,
            coat_roughness: 0.18,
            micro_relief_strength: 0.45,
            micro_relief_frequency: 420.0,
            grazing_fuzz: 0.20,
            secondary_layer_color: [0.62, 0.32, 0.30],
            secondary_layer_roughness: 0.24,
            double_sided: true,
            screen_space_sss: true,
        }
    }
}

/// Composable analytical area-light specular catchlight configuration for curved dielectric shells
/// (primary rounded-rectangle softbox with optional window cross-mullions + opposite octagonal fill emitter).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AreaCatchlightDesc {
    /// Enables analytical area-emitter catchlight evaluation in the fragment stage.
    pub enabled: bool,
    /// Direction toward the primary key area emitter.
    pub key_light_dir: [f32; 3],
    /// Radiant intensity multiplier (`0.0` disables catchlight emission).
    pub intensity: f32,
    /// Projected tangent-plane half-extents `[half_width, half_height]` of the primary rounded-rect softbox.
    pub primary_half_size: [f32; 2],
    /// Rounded-corner radius of the primary rectangular softbox.
    pub primary_corner_radius: f32,
    /// Linear RGB radiance tint of the primary softbox.
    pub primary_color_rgb: [f32; 3],
    /// Cross-mullion bar attenuation weights `[vertical_bar, horizontal_bar]` (`[0.0, 0.0]` = unbaffled).
    pub mullion_weights: [f32; 2],
    /// Horizontal mullion Y-offset and Gaussian bar half-width `[y_offset, bar_half_width]`.
    pub mullion_offset_and_width: [f32; 2],
    /// Center baffle radial falloff across the primary softbox.
    pub primary_baffle: f32,
    /// Radius of the opposite octagonal fill emitter (`0.0` disables secondary fill).
    pub secondary_octabox_radius: f32,
    /// Relative intensity scale of the secondary octagonal fill light.
    pub secondary_intensity_scale: f32,
    /// Linear RGB radiance tint of the secondary octagonal fill light.
    pub secondary_color_rgb: [f32; 3],
    /// Optional radial UV dome fade `[inner_radius, outer_radius]` centered at UV `(0.5, 0.5)` (`[0.0, 0.0]` = unmasked).
    pub radial_uv_fade: [f32; 2],
}

impl AreaCatchlightDesc {
    /// Disabled analytical catchlight preset.
    pub const NONE: Self = Self {
        enabled: false,
        key_light_dir: [0.45, 0.52, 0.72],
        intensity: 0.0,
        primary_half_size: [0.185, 0.235],
        primary_corner_radius: 0.042,
        primary_color_rgb: [1.18, 1.14, 1.08],
        mullion_weights: [0.0, 0.0],
        mullion_offset_and_width: [0.03, 0.011],
        primary_baffle: 0.0,
        secondary_octabox_radius: 0.0,
        secondary_intensity_scale: 0.0,
        secondary_color_rgb: [0.78, 0.88, 1.05],
        radial_uv_fade: [0.0, 0.0],
    };

    /// Studio beauty softbox (with subtle window cross-mullions) + opposite cool fill octabox preset.
    pub const fn studio_softbox_octabox(key_light_dir: [f32; 3], intensity: f32) -> Self {
        Self {
            enabled: true,
            key_light_dir,
            intensity,
            primary_half_size: [0.185, 0.235],
            primary_corner_radius: 0.042,
            primary_color_rgb: [1.18, 1.14, 1.08],
            mullion_weights: [0.18, 0.15],
            mullion_offset_and_width: [0.03, 0.011],
            primary_baffle: 0.16,
            secondary_octabox_radius: 0.145,
            secondary_intensity_scale: 0.36,
            secondary_color_rgb: [0.78, 0.88, 1.05],
            radial_uv_fade: [0.114, 0.140],
        }
    }
}

impl Default for AreaCatchlightDesc {
    fn default() -> Self {
        Self::NONE
    }
}

/// Transparent refractive/Fresnel dielectric shell or thin liquid meniscus material
/// (glass domes, optical lenses, corneas, protective visors, liquid tear films & mucosal caruncles).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DielectricShellMaterialDesc {
    /// Physical index of refraction (`>= 1.0`, e.g. `1.333` water, `1.376` cornea, `1.50` crown glass).
    pub ior: f32,
    pub roughness: f32,
    pub clearcoat: f32,
    pub clearcoat_roughness: f32,
    pub tint_linear: [f32; 3],
    pub min_opacity: f32,
    pub max_opacity: f32,
    pub highlight_dir: [f32; 3],
    pub highlight_intensity: f32,
    /// When `true`, renders a thin grazing-enhanced liquid film / meniscus rather than a clear refractive dome.
    pub meniscus_mode: bool,
    pub double_sided: bool,
    /// Optional analytical studio area-light catchlights reflected off the dielectric dome.
    pub catchlights: AreaCatchlightDesc,
    /// Enables a secondary vertex-masked (`uv1.x > 0.5`) wet mucosal/glandular tissue zone on meniscus geometry.
    pub mucosal_zone_enabled: bool,
    pub mucosal_roughness: f32,
    pub mucosal_clearcoat: f32,
    pub mucosal_clearcoat_roughness: f32,
    pub mucosal_reflectance: f32,
    pub mucosal_warm_shift_rgb: [f32; 3],
}

impl Default for DielectricShellMaterialDesc {
    fn default() -> Self {
        Self {
            ior: 1.45,
            roughness: 0.025,
            clearcoat: 0.0,
            clearcoat_roughness: 0.02,
            tint_linear: [0.98, 0.99, 1.0],
            min_opacity: 0.02,
            max_opacity: 0.88,
            highlight_dir: [0.45, 0.52, 0.72],
            highlight_intensity: 0.65,
            meniscus_mode: false,
            double_sided: false,
            catchlights: AreaCatchlightDesc::NONE,
            mucosal_zone_enabled: false,
            mucosal_roughness: 0.042,
            mucosal_clearcoat: 1.0,
            mucosal_clearcoat_roughness: 0.020,
            mucosal_reflectance: 0.82,
            mucosal_warm_shift_rgb: [0.05, 0.02, 0.02],
        }
    }
}

impl DielectricShellMaterialDesc {
    /// Thin grazing-Fresnel liquid meniscus preset (`IOR = 1.333`, double-sided).
    pub const fn liquid_meniscus_default() -> Self {
        Self {
            ior: 1.333,
            roughness: 0.035,
            clearcoat: 1.0,
            clearcoat_roughness: 0.02,
            tint_linear: [0.96, 0.97, 1.0],
            min_opacity: 0.04,
            max_opacity: 0.45,
            highlight_dir: [0.45, 0.52, 0.72],
            highlight_intensity: 0.50,
            meniscus_mode: true,
            double_sided: true,
            catchlights: AreaCatchlightDesc::NONE,
            mucosal_zone_enabled: false,
            mucosal_roughness: 0.042,
            mucosal_clearcoat: 1.0,
            mucosal_clearcoat_roughness: 0.020,
            mucosal_reflectance: 0.82,
            mucosal_warm_shift_rgb: [0.05, 0.02, 0.02],
        }
    }

    /// Computes normal-incidence dielectric Fresnel reflectance `F0 = ((ior - 1) / (ior + 1))^2`.
    #[inline]
    pub fn fresnel_f0(&self) -> f32 {
        let ior = self.ior.max(1.0);
        let r = (ior - 1.0) / (ior + 1.0);
        r * r
    }

    /// Precomputes air-to-shell reciprocal index of refraction `1.0 / max(ior, 1.0)` for Snell refraction.
    #[inline]
    pub fn inv_ior(&self) -> f32 {
        let ior = if self.ior.is_finite() {
            self.ior.max(1.0)
        } else {
            1.0
        };
        1.0 / ior
    }
}

/// General-purpose wet multi-layer dielectric/subsurface surface with moisture-film clearcoat
/// and procedural micro-relief (wet stone, glazed ceramic, damp organic surfaces).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WetSurfaceMaterialDesc {
    pub base_color: [f32; 3],
    pub roughness: f32,
    pub secondary_color: [f32; 3],
    pub secondary_roughness: f32,
    pub subsurface_color: [f32; 3],
    pub subsurface_strength: f32,
    pub wetness: f32,
    pub wet_coat_roughness: f32,
    pub micro_relief_strength: f32,
    pub cavity_exposure: f32,
    pub double_sided: bool,
}

impl Default for WetSurfaceMaterialDesc {
    fn default() -> Self {
        Self {
            base_color: [0.76, 0.74, 0.70],
            roughness: 0.18,
            secondary_color: [0.52, 0.24, 0.24],
            secondary_roughness: 0.34,
            subsurface_color: [0.80, 0.38, 0.32],
            subsurface_strength: 0.45,
            wetness: 0.82,
            wet_coat_roughness: 0.045,
            micro_relief_strength: 0.40,
            cavity_exposure: 0.85,
            double_sided: true,
        }
    }
}
