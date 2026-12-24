//! Photometric light sources, Radiance `.hdr` decoding, and IBL environment descriptors (§2, §5.2, §5.3).

use glam::Vec3;

use super::{Aabb3, EnvironmentId};

/// Photometric 3D light source with explicit shadow metadata (§2, §5.2, §5.3).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LightDesc3D {
    Directional {
        direction: Vec3,
        color_linear: [f32; 3],
        intensity_lux: f32,
        cast_shadows: bool,
        shadow_bias: f32,
        shadow_normal_bias: f32,
        shadow_resolution_hint: u16,
        bulb_radius: f32,
    },
    Point {
        position: Vec3,
        color_linear: [f32; 3],
        intensity_lumens: f32,
        range: f32,
        cast_shadows: bool,
        shadow_bias: f32,
        shadow_normal_bias: f32,
        shadow_resolution_hint: u16,
        bulb_radius: f32,
    },
    Spot {
        position: Vec3,
        direction: Vec3,
        color_linear: [f32; 3],
        intensity_lumens: f32,
        range: f32,
        inner_cone_rad: f32,
        outer_cone_rad: f32,
        cast_shadows: bool,
        shadow_bias: f32,
        shadow_normal_bias: f32,
        shadow_resolution_hint: u16,
        bulb_radius: f32,
    },
}

impl LightDesc3D {
    /// Returns whether this light casts shadows.
    #[inline]
    pub const fn casts_shadows(&self) -> bool {
        match *self {
            Self::Directional { cast_shadows, .. }
            | Self::Point { cast_shadows, .. }
            | Self::Spot { cast_shadows, .. } => cast_shadows,
        }
    }

    /// Preferred shadow map edge resolution in texels (`0` lets the renderer use `ViewQuality::shadow_map_size`).
    #[inline]
    pub const fn shadow_resolution_hint(&self) -> u16 {
        match *self {
            Self::Directional {
                shadow_resolution_hint,
                ..
            }
            | Self::Point {
                shadow_resolution_hint,
                ..
            }
            | Self::Spot {
                shadow_resolution_hint,
                ..
            } => shadow_resolution_hint,
        }
    }

    /// Physical light source radius (for PCSS penumbra estimation and specular normalization).
    #[inline]
    pub const fn bulb_radius(&self) -> f32 {
        match *self {
            Self::Directional { bulb_radius, .. }
            | Self::Point { bulb_radius, .. }
            | Self::Spot { bulb_radius, .. } => bulb_radius,
        }
    }

    /// Conservative world-space AABB for local light culling (`None` for infinite directional lights, §5.1).
    #[inline]
    pub fn bounding_aabb(&self) -> Option<Aabb3> {
        match *self {
            Self::Directional { .. } => None,
            Self::Point {
                position, range, ..
            }
            | Self::Spot {
                position, range, ..
            } => {
                let r = Vec3::splat(range.max(0.0));
                Some(Aabb3::new(position - r, position + r))
            }
        }
    }

    /// Deterministic shadow cache key hash (§2, §3).
    ///
    /// Returns `0` when `cast_shadows == false`. For shadow-casting lights, hashes light geometry
    /// and shadow parameters while deliberately ignoring pure photometric color and intensity so
    /// dimming/tinting a light does not invalidate cached shadow maps (§3).
    pub fn shadow_key_hash(&self) -> u64 {
        if !self.casts_shadows() {
            return 0;
        }
        let mut h = Fnv1a64::new();
        match *self {
            Self::Directional {
                direction,
                shadow_bias,
                shadow_normal_bias,
                shadow_resolution_hint,
                bulb_radius,
                ..
            } => {
                h.write_u8(1);
                let d = direction.normalize_or_zero();
                h.write_vec3(d);
                h.write_f32(shadow_bias);
                h.write_f32(shadow_normal_bias);
                h.write_u16(shadow_resolution_hint);
                h.write_f32(bulb_radius);
            }
            Self::Point {
                position,
                range,
                shadow_bias,
                shadow_normal_bias,
                shadow_resolution_hint,
                bulb_radius,
                ..
            } => {
                h.write_u8(2);
                h.write_vec3(position);
                h.write_f32(range);
                h.write_f32(shadow_bias);
                h.write_f32(shadow_normal_bias);
                h.write_u16(shadow_resolution_hint);
                h.write_f32(bulb_radius);
            }
            Self::Spot {
                position,
                direction,
                range,
                outer_cone_rad,
                shadow_bias,
                shadow_normal_bias,
                shadow_resolution_hint,
                bulb_radius,
                ..
            } => {
                h.write_u8(3);
                h.write_vec3(position);
                let d = direction.normalize_or_zero();
                h.write_vec3(d);
                h.write_f32(range);
                h.write_f32(outer_cone_rad);
                h.write_f32(shadow_bias);
                h.write_f32(shadow_normal_bias);
                h.write_u16(shadow_resolution_hint);
                h.write_f32(bulb_radius);
            }
        }
        h.finish().max(1)
    }
}

/// Background clear / skybox rendering mode for a scene (§2).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SkyboxMode {
    /// Clear viewport background to a solid linear RGBA color.
    SolidColor([f32; 4]),
    /// Sample the active environment cubemap background.
    EnvironmentCubemap,
    /// Leave clear color controlled solely by `ViewRequest3D::clear_color`.
    Disabled,
}

impl Default for SkyboxMode {
    fn default() -> Self {
        Self::SolidColor([0.004, 0.005, 0.008, 1.0])
    }
}

/// Source HDR radiance image data for creating or replacing a custom IBL environment (`EnvironmentId`).
#[derive(Debug, Clone, PartialEq)]
pub enum EnvironmentImageSource {
    /// Equirectangular 2:1 panoramic linear HDR radiance (`width * height` RGB pixels, top row = +Y zenith).
    EquirectangularLinearRgb {
        width: u32,
        height: u32,
        pixels: Vec<[f32; 3]>,
    },
    /// Six square cubemap faces (`+X, -X, +Y, -Y, +Z, -Z` matching Metal/OpenGL cubemap face convention),
    /// each containing `face_size * face_size` linear HDR RGB pixels.
    CubemapFacesLinearRgb {
        face_size: u32,
        faces: Box<[Vec<[f32; 3]>; 6]>,
    },
    /// Raw Radiance `.hdr` (`32-bit_rle_rgbe`) file bytes decoded into equirectangular linear HDR radiance.
    RadianceHdrBytes(Vec<u8>),
}

/// Custom HDR environment creation / replacement payload keyed by `EnvironmentId`.
#[derive(Debug, Clone, PartialEq)]
pub struct EnvironmentCreate {
    pub env_id: EnvironmentId,
    pub source: EnvironmentImageSource,
    /// Target prefiltered GGX cubemap face edge resolution (`0` uses renderer default `256`).
    pub prefilter_cube_size: u32,
}

/// Decodes a Radiance `.hdr` (`#?RADIANCE` / `#?RGBE`, uncompressed or adaptive RLE) byte buffer
/// into `(width, height, linear_rgb_pixels)` with top-to-bottom (`-Y`) row order.
pub fn decode_radiance_hdr_rgbe(bytes: &[u8]) -> Result<(u32, u32, Vec<[f32; 3]>), String> {
    if !bytes.starts_with(b"#?") {
        return Err("invalid Radiance HDR header: missing `#?` magic".into());
    }
    let mut cursor = 0usize;
    let mut exposure = 1.0_f32;
    let mut format_ok = true;

    // 1. Parse ASCII header lines up to the empty line separator
    loop {
        if cursor >= bytes.len() {
            return Err("unexpected EOF inside Radiance HDR header".into());
        }
        let line_end = bytes[cursor..]
            .iter()
            .position(|&b| b == b'\n')
            .ok_or_else(|| "unterminated line in Radiance HDR header".to_string())?
            + cursor;
        let raw_line = &bytes[cursor..line_end];
        cursor = line_end + 1;
        let line = raw_line.strip_suffix(b"\r").unwrap_or(raw_line);
        if line.is_empty() {
            break;
        }
        if let Ok(s) = std::str::from_utf8(line) {
            let trimmed = s.trim();
            if let Some(fmt) = trimmed.strip_prefix("FORMAT=")
                && fmt.trim() != "32-bit_rle_rgbe"
            {
                format_ok = false;
            }
            if let Some(exp_str) = trimmed.strip_prefix("EXPOSURE=")
                && let Ok(val) = exp_str.trim().parse::<f32>()
                && val.is_finite()
                && val > 1e-12
            {
                exposure *= val;
            }
        }
    }
    if !format_ok {
        return Err("unsupported Radiance HDR format (expected 32-bit_rle_rgbe)".into());
    }

    // 2. Parse resolution string (`-Y <height> +X <width>` or `+Y <height> +X <width>`)
    let res_end = bytes[cursor..]
        .iter()
        .position(|&b| b == b'\n')
        .ok_or_else(|| "missing resolution line in Radiance HDR".to_string())?
        + cursor;
    let res_raw = &bytes[cursor..res_end];
    cursor = res_end + 1;
    let res_str = std::str::from_utf8(res_raw.strip_suffix(b"\r").unwrap_or(res_raw))
        .map_err(|_| "non-UTF8 resolution line in Radiance HDR".to_string())?;
    let parts: Vec<&str> = res_str.split_whitespace().collect();
    if parts.len() != 4 || (parts[0] != "-Y" && parts[0] != "+Y") || parts[2] != "+X" {
        return Err(format!(
            "unsupported Radiance HDR orientation `{res_str}` (expected `-Y <H> +X <W>`)"
        ));
    }
    let flip_y = parts[0] == "+Y";
    let height: u32 = parts[1]
        .parse()
        .map_err(|_| "invalid Radiance HDR height".to_string())?;
    let width: u32 = parts[3]
        .parse()
        .map_err(|_| "invalid Radiance HDR width".to_string())?;
    if width == 0 || height == 0 || width > 16384 || height > 16384 {
        return Err(format!("invalid Radiance HDR dimensions {width}x{height}"));
    }

    let w = width as usize;
    let h = height as usize;
    let total_px = w
        .checked_mul(h)
        .ok_or_else(|| "Radiance HDR pixel count overflow".to_string())?;
    let inv_exposure = if exposure > 1e-12 {
        1.0 / exposure
    } else {
        1.0
    };

    let mut out = vec![[0.0_f32; 3]; total_px];
    let mut scanline = vec![[0u8; 4]; w];

    for row in 0..h {
        if cursor + 4 <= bytes.len()
            && (8..=0x7FFF).contains(&w)
            && bytes[cursor] == 2
            && bytes[cursor + 1] == 2
            && (((bytes[cursor + 2] as usize) << 8) | (bytes[cursor + 3] as usize)) == w
        {
            // Adaptive planar RLE scanline
            cursor += 4;
            for ch in 0..4usize {
                let mut x = 0usize;
                while x < w {
                    if cursor >= bytes.len() {
                        return Err("unexpected EOF in Radiance HDR RLE stream".into());
                    }
                    let code = bytes[cursor];
                    cursor += 1;
                    if code > 128 {
                        let count = (code - 128) as usize;
                        if x + count > w || cursor >= bytes.len() {
                            return Err("corrupt RLE run in Radiance HDR scanline".into());
                        }
                        let val = bytes[cursor];
                        cursor += 1;
                        for px in &mut scanline[x..x + count] {
                            px[ch] = val;
                        }
                        x += count;
                    } else {
                        let count = code as usize;
                        if count == 0 || x + count > w || cursor + count > bytes.len() {
                            return Err("corrupt RLE literal run in Radiance HDR scanline".into());
                        }
                        for (i, px) in scanline[x..x + count].iter_mut().enumerate() {
                            px[ch] = bytes[cursor + i];
                        }
                        cursor += count;
                        x += count;
                    }
                }
            }
        } else {
            // Uncompressed RGBE scanline
            let need = w * 4;
            if cursor + need > bytes.len() {
                return Err("unexpected EOF in uncompressed Radiance HDR scanline".into());
            }
            for (i, px) in scanline.iter_mut().enumerate() {
                let base = cursor + i * 4;
                *px = [
                    bytes[base],
                    bytes[base + 1],
                    bytes[base + 2],
                    bytes[base + 3],
                ];
            }
            cursor += need;
        }

        let dst_row = if flip_y { h - 1 - row } else { row };
        let dst_slice = &mut out[dst_row * w..(dst_row + 1) * w];
        for (dst, &[r, g, b, e]) in dst_slice.iter_mut().zip(scanline.iter()) {
            if e == 0 {
                *dst = [0.0, 0.0, 0.0];
            } else {
                let scale = 2.0_f32.powi((e as i32) - 136) * inv_exposure;
                *dst = [
                    ((r as f32) + 0.5) * scale,
                    ((g as f32) + 0.5) * scale,
                    ((b as f32) + 0.5) * scale,
                ];
            }
        }
    }

    Ok((width, height, out))
}

/// Scene IBL and skybox environment state (§2, §5.2).
///
/// Rotating or scaling `intensity_multiplier` updates small shader uniforms without rebaking IBL assets (§3, §5.2).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EnvironmentDesc {
    pub env_id: EnvironmentId,
    pub skybox: SkyboxMode,
    pub intensity_multiplier: f32,
    pub rotation_yaw_rad: f32,
    /// Optional 3-band L2 spherical harmonics irradiance override (9 linear RGB coefficients).
    pub sh_irradiance_override: Option<[[f32; 3]; 9]>,
    pub revision: u64,
}

impl Default for EnvironmentDesc {
    fn default() -> Self {
        Self {
            env_id: EnvironmentId::DEFAULT,
            skybox: SkyboxMode::default(),
            intensity_multiplier: 1.0,
            rotation_yaw_rad: 0.0,
            sh_irradiance_override: None,
            revision: 1,
        }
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
