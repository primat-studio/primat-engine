//! Standard Cook-Torrance PBR, cylindrical fiber/strand, and unlit material descriptors.

use primat_gpu::TextureViewId;

use super::MaterialAlphaMode;

/// General-purpose Cook-Torrance GGX PBR material for dielectric and metallic surfaces.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StandardMaterialDesc {
    pub base_color: [f32; 4],
    pub base_color_texture: Option<TextureViewId>,
    pub normal_texture: Option<TextureViewId>,
    /// Packed `(R = occlusion, G = roughness, B = metallic)` linear texture.
    pub metallic_roughness_occlusion_texture: Option<TextureViewId>,
    pub occlusion_strength: f32,
    pub roughness: f32,
    pub metallic: f32,
    pub reflectance: f32,
    pub emissive_linear: [f32; 3],
    pub emissive_texture: Option<TextureViewId>,
    pub clearcoat: f32,
    pub clearcoat_roughness: f32,
    pub use_vertex_color: bool,
    pub double_sided: bool,
    pub alpha_mode: MaterialAlphaMode,
}

impl Default for StandardMaterialDesc {
    fn default() -> Self {
        Self {
            base_color: [0.5, 0.5, 0.5, 1.0],
            base_color_texture: None,
            normal_texture: None,
            metallic_roughness_occlusion_texture: None,
            occlusion_strength: 1.0,
            roughness: 0.45,
            metallic: 0.0,
            reflectance: 0.50,
            emissive_linear: [0.0, 0.0, 0.0],
            emissive_texture: None,
            clearcoat: 0.0,
            clearcoat_roughness: 0.1,
            use_vertex_color: false,
            double_sided: false,
            alpha_mode: MaterialAlphaMode::Opaque,
        }
    }
}

/// General-purpose anisotropic cylindrical fiber / fur / strand material
/// (Marschner/Chiang R+TT+TRT BCSDF + Zinke Dual-Scattering + analytical subpixel ribbon coverage).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FiberMaterialDesc {
    pub primary_reflection: f32,
    pub secondary_reflection: f32,
    pub transmission: f32,
    pub longitudinal_roughness: f32,
    pub stylize: f32,
    pub light_dir_hint: [f32; 3],
    /// Alpha mask cutoff threshold for legacy ribbon strips (default `0.28`).
    pub alpha_cutoff: f32,
}

impl Default for FiberMaterialDesc {
    fn default() -> Self {
        Self {
            primary_reflection: 1.05,
            secondary_reflection: 1.15,
            transmission: 0.95,
            longitudinal_roughness: 0.27,
            stylize: 0.0,
            light_dir_hint: [0.45, 0.50, 0.74],
            alpha_cutoff: 0.28,
        }
    }
}

/// Constant emissive / unlit material for gizmos, selection outlines, 3D annotations, and debug probes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UnlitMaterialDesc {
    pub color_linear: [f32; 4],
    pub color_texture: Option<TextureViewId>,
    pub use_vertex_color: bool,
    pub double_sided: bool,
    pub alpha_mode: MaterialAlphaMode,
}

impl Default for UnlitMaterialDesc {
    fn default() -> Self {
        Self {
            color_linear: [1.0, 1.0, 1.0, 1.0],
            color_texture: None,
            use_vertex_color: false,
            double_sided: false,
            alpha_mode: MaterialAlphaMode::Opaque,
        }
    }
}
