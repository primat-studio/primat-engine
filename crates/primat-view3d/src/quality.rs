//! Typed per-view rendering quality configuration (§2, §5.3, §5.5, §6.2).
//!
//! Replaces the legacy opaque `quality_blob: Vec<u8>` with strongly typed profiles and
//! deterministic visual cache hashing.

/// Anti-aliasing strategy for a 3D view (§5.5).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum AaMode {
    None = 0,
    Msaa2x = 1,
    #[default]
    Msaa4x = 2,
    TaaUltra = 3,
    SpatialEdge1x = 4,
}

impl AaMode {
    /// Hardware MSAA sample count required for the forward HDR attachment.
    #[inline]
    pub const fn sample_count(self) -> u32 {
        match self {
            Self::Msaa2x => 2,
            Self::Msaa4x => 4,
            Self::None | Self::TaaUltra | Self::SpatialEdge1x => 1,
        }
    }

    /// Returns `true` if this mode uses temporal accumulation and Halton jitter.
    #[inline]
    pub const fn is_temporal(self) -> bool {
        matches!(self, Self::TaaUltra)
    }
}

/// Shadow map filtering strategy (§5.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum ShadowQualityMode {
    Off = 0,
    #[default]
    Pcf3x3 = 1,
    PcssSoft = 2,
}

/// Screen-space ambient occlusion mode (§5.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum AoQualityMode {
    Off = 0,
    #[default]
    GtaoHalfBalanced = 1,
    GtaoFullUltra = 2,
}

/// Analytical HDR-to-SDR tone-mapping curve (§5.5).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum TonemapMode {
    #[default]
    AgxPunchy = 0,
    AgxNeutral = 1,
    PbrNeutral = 2,
    Gt7Uchimura = 3,
    AcesFitted = 4,
    HejlFilmic = 5,
}

impl TonemapMode {
    /// Returns the stable numeric curve code (`0..=5`) matching the GPU post-FX shader.
    #[inline]
    pub const fn to_code(self) -> u8 {
        self as u8
    }
}

/// Complete typed quality configuration for a single 3D viewport (§2, §5.3, §5.5).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ViewQuality {
    pub internal_resolution_scale: f32,
    pub aa_mode: AaMode,
    pub taa_sharpness: f32,
    pub taa_feedback: f32,
    pub shadow_mode: ShadowQualityMode,
    pub shadow_map_size: u16,
    pub shadow_penumbra_scale: f32,
    pub ao_mode: AoQualityMode,
    pub ao_radius: f32,
    pub ao_intensity: f32,
    pub contact_shadows_enabled: bool,
    pub contact_shadow_steps: u8,
    pub contact_shadow_intensity: f32,
    pub contact_shadow_distance: f32,
    pub ssr_enabled: bool,
    pub ssr_max_distance: f32,
    pub ssr_thickness: f32,
    pub ssr_stride: f32,
    pub sss_screen_space_enabled: bool,
    pub bloom_enabled: bool,
    pub bloom_strength: f32,
    pub bloom_high_quality: bool,
    pub dof_enabled: bool,
    pub dof_coc_scale: f32,
    pub dof_focus_distance: f32,
    pub cas_sharpening: f32,
    pub tonemap: TonemapMode,
    pub luminance_scaling: bool,
    pub gamut_mapping: bool,
    pub exposure_ev: f32,
    pub contrast: f32,
    pub saturation: f32,
    pub vignette_enabled: bool,
    pub vignette_midpoint: f32,
    pub dithering_enabled: bool,
}

impl Default for ViewQuality {
    fn default() -> Self {
        Self::balanced_default()
    }
}

impl ViewQuality {
    /// Balanced hardware profile: 4x MSAA, 2048px 3x3 PCF shadows, half-res GTAO, Bloom, AgX Punchy (§5.3, §5.5).
    pub const fn balanced_default() -> Self {
        Self {
            internal_resolution_scale: 1.0,
            aa_mode: AaMode::Msaa4x,
            taa_sharpness: 0.25,
            taa_feedback: 0.12,
            shadow_mode: ShadowQualityMode::Pcf3x3,
            shadow_map_size: 2048,
            shadow_penumbra_scale: 1.15,
            ao_mode: AoQualityMode::GtaoHalfBalanced,
            ao_radius: 0.22,
            ao_intensity: 0.78,
            contact_shadows_enabled: false,
            contact_shadow_steps: 8,
            contact_shadow_intensity: 0.55,
            contact_shadow_distance: 0.22,
            ssr_enabled: false,
            ssr_max_distance: 3.0,
            ssr_thickness: 0.08,
            ssr_stride: 2.0,
            sss_screen_space_enabled: false,
            bloom_enabled: true,
            bloom_strength: 0.048,
            bloom_high_quality: false,
            dof_enabled: false,
            dof_coc_scale: 1.0,
            dof_focus_distance: 1.8,
            cas_sharpening: 0.0,
            tonemap: TonemapMode::AgxPunchy,
            luminance_scaling: false,
            gamut_mapping: true,
            exposure_ev: 0.0,
            contrast: 1.0,
            saturation: 1.0,
            vignette_enabled: false,
            vignette_midpoint: 0.5,
            dithering_enabled: true,
        }
    }

    /// Ultra quality profile: TAA Ultra, 4096px PCSS shadows, full-res GTAO, contact shadows, SSR, screen-space SSS, HQ bloom (§5.3, §5.5).
    pub const fn ultra_default() -> Self {
        Self {
            internal_resolution_scale: 1.0,
            aa_mode: AaMode::TaaUltra,
            taa_sharpness: 0.36,
            taa_feedback: 0.14,
            shadow_mode: ShadowQualityMode::PcssSoft,
            shadow_map_size: 4096,
            shadow_penumbra_scale: 1.15,
            ao_mode: AoQualityMode::GtaoFullUltra,
            ao_radius: 0.22,
            ao_intensity: 0.78,
            contact_shadows_enabled: true,
            contact_shadow_steps: 12,
            contact_shadow_intensity: 0.55,
            contact_shadow_distance: 0.22,
            ssr_enabled: true,
            ssr_max_distance: 3.0,
            ssr_thickness: 0.08,
            ssr_stride: 2.0,
            sss_screen_space_enabled: true,
            bloom_enabled: true,
            bloom_strength: 0.048,
            bloom_high_quality: true,
            dof_enabled: false,
            dof_coc_scale: 1.0,
            dof_focus_distance: 1.8,
            cas_sharpening: 0.36,
            tonemap: TonemapMode::AgxPunchy,
            luminance_scaling: false,
            gamut_mapping: true,
            exposure_ev: 0.0,
            contrast: 1.0,
            saturation: 1.0,
            vignette_enabled: false,
            vignette_midpoint: 0.5,
            dithering_enabled: true,
        }
    }

    /// Hardware MSAA sample count implied by `self.aa_mode`.
    #[inline]
    pub const fn msaa_sample_count(&self) -> u32 {
        self.aa_mode.sample_count()
    }

    /// Returns `true` when temporal anti-aliasing history is active.
    #[inline]
    pub const fn uses_taa(&self) -> bool {
        self.aa_mode.is_temporal()
    }

    /// Deterministic 64-bit FNV-1a hash of visually active quality fields (§2).
    ///
    /// Sub-parameters belonging to disabled passes (e.g. `dof_*` when `!dof_enabled`,
    /// `ssr_*` when `!ssr_enabled`, `taa_*` when `aa_mode != TaaUltra`) are omitted so
    /// changing an inactive knob does not trigger spurious re-renders.
    pub fn quality_revision_hash(&self) -> u64 {
        let mut h = Fnv1a64::new();
        h.write_f32(self.internal_resolution_scale);
        h.write_u8(self.aa_mode as u8);
        if self.aa_mode == AaMode::TaaUltra {
            h.write_f32(self.taa_sharpness);
            h.write_f32(self.taa_feedback);
        }

        h.write_u8(self.shadow_mode as u8);
        if self.shadow_mode != ShadowQualityMode::Off {
            h.write_u16(self.shadow_map_size);
            h.write_f32(self.shadow_penumbra_scale);
        }

        h.write_u8(self.ao_mode as u8);
        if self.ao_mode != AoQualityMode::Off {
            h.write_f32(self.ao_radius);
            h.write_f32(self.ao_intensity);
        }

        h.write_bool(self.contact_shadows_enabled);
        if self.contact_shadows_enabled {
            h.write_u8(self.contact_shadow_steps);
            h.write_f32(self.contact_shadow_intensity);
            h.write_f32(self.contact_shadow_distance);
        }

        h.write_bool(self.ssr_enabled);
        if self.ssr_enabled {
            h.write_f32(self.ssr_max_distance);
            h.write_f32(self.ssr_thickness);
            h.write_f32(self.ssr_stride);
        }

        h.write_bool(self.sss_screen_space_enabled);

        h.write_bool(self.bloom_enabled);
        if self.bloom_enabled {
            h.write_f32(self.bloom_strength);
            h.write_bool(self.bloom_high_quality);
        }

        h.write_bool(self.dof_enabled);
        if self.dof_enabled {
            h.write_f32(self.dof_coc_scale);
            h.write_f32(self.dof_focus_distance);
        }

        h.write_f32(self.cas_sharpening);
        h.write_u8(self.tonemap.to_code());
        h.write_bool(self.luminance_scaling);
        h.write_bool(self.gamut_mapping);
        h.write_f32(self.exposure_ev);
        h.write_f32(self.contrast);
        h.write_f32(self.saturation);

        h.write_bool(self.vignette_enabled);
        if self.vignette_enabled {
            h.write_f32(self.vignette_midpoint);
        }
        h.write_bool(self.dithering_enabled);
        h.finish()
    }

    /// Hash covering only shadow-map generation parameters (for shared shadow cache lookup, §3).
    pub fn shadow_quality_hash(&self) -> u64 {
        if self.shadow_mode == ShadowQualityMode::Off {
            return 0;
        }
        let mut h = Fnv1a64::new();
        h.write_u8(self.shadow_mode as u8);
        h.write_u16(self.shadow_map_size);
        h.write_f32(self.shadow_penumbra_scale);
        h.finish().max(1)
    }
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
    fn write_bool(&mut self, v: bool) {
        self.write_u8(u8::from(v));
    }

    #[inline]
    fn write_u16(&mut self, v: u16) {
        self.write_bytes(&v.to_le_bytes());
    }

    #[inline]
    fn write_f32(&mut self, v: f32) {
        let bits = if v == 0.0 {
            0.0_f32.to_bits()
        } else if v.is_nan() {
            f32::NAN.to_bits()
        } else {
            v.to_bits()
        };
        self.write_bytes(&bits.to_le_bytes());
    }

    #[inline]
    const fn finish(self) -> u64 {
        self.0
    }
}
