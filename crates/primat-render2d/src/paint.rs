use bytemuck::{Pod, Zeroable};
use primat_gpu::{Extent2D, Rect, TextureOrigin, TextureViewId, ViewportSource};

use crate::assets::{SpriteRegion, SpriteSource, StaticVectorIcon, paint_static_icon};

/// sRGB color in `[0.0..=1.0]` with straight alpha (converted to linear premultiplied at GPU upload).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Color {
    pub r: f32,
    pub g: f32,
    pub b: f32,
    pub a: f32,
}

impl Color {
    pub const TRANSPARENT: Self = Self::rgba(0.0, 0.0, 0.0, 0.0);
    pub const WHITE: Self = Self::rgba(1.0, 1.0, 1.0, 1.0);
    pub const BLACK: Self = Self::rgba(0.0, 0.0, 0.0, 1.0);

    #[inline]
    pub const fn rgba(r: f32, g: f32, b: f32, a: f32) -> Self {
        Self { r, g, b, a }
    }

    #[inline]
    pub fn from_rgba8(r: u8, g: u8, b: u8, a: u8) -> Self {
        Self {
            r: r as f32 / 255.0,
            g: g as f32 / 255.0,
            b: b as f32 / 255.0,
            a: a as f32 / 255.0,
        }
    }

    #[inline]
    pub fn with_alpha(self, a: f32) -> Self {
        Self { a: a.clamp(0.0, 1.0), ..self }
    }

    /// Decodes sRGB `[0..1]` into linear light and premultiplies by alpha (§5.1).
    #[inline]
    pub fn to_linear_premultiplied(self) -> [f32; 4] {
        let a = self.a.clamp(0.0, 1.0);
        [
            srgb_to_linear(self.r) * a,
            srgb_to_linear(self.g) * a,
            srgb_to_linear(self.b) * a,
            a,
        ]
    }
}

/// Exact IEC 61966-2-1 sRGB -> linear decoding.
#[inline]
pub fn srgb_to_linear(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Exact IEC 61966-2-1 linear -> sRGB encoding (used in CPU reference checks).
#[inline]
pub fn linear_to_srgb(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.0031308 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

/// Packs two `f32` values into IEEE 754 binary16 half-floats (`low 16 bits = a, high 16 bits = b`)
/// matching Metal Shading Language `as_type<half2>(uint)`.
#[inline]
pub fn pack_f16x2(a: f32, b: f32) -> u32 {
    (f32_to_f16_bits(a) as u32) | ((f32_to_f16_bits(b) as u32) << 16)
}

#[inline]
fn f32_to_f16_bits(v: f32) -> u16 {
    if !v.is_finite() {
        return 0;
    }
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127;
    let mant = bits & 0x007F_FFFF;
    if exp > 15 {
        return sign | 0x7BFF;
    }
    if exp < -14 {
        if exp < -24 {
            return sign;
        }
        let shift = (-14 - exp) as u32;
        let sub = ((mant | 0x0080_0000) >> (13 + shift)) as u16;
        return sign | sub;
    }
    let h_exp = ((exp + 15) as u16) << 10;
    let round = ((mant >> 12) & 1) as u16;
    let h_mant = ((mant >> 13) as u16).saturating_add(round);
    if h_mant >= 0x0400 {
        sign | (((exp + 16).min(30) as u16) << 10)
    } else {
        sign | h_exp | h_mant
    }
}

/// 2D affine transform `[a, b, c, d, tx, ty]` (`x' = a*x + c*y + tx`, `y' = b*x + d*y + ty`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Affine2D {
    pub m: [f32; 6],
}

impl Default for Affine2D {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Affine2D {
    pub const IDENTITY: Self = Self {
        m: [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
    };

    #[inline]
    pub const fn translate(tx: f32, ty: f32) -> Self {
        Self {
            m: [1.0, 0.0, 0.0, 1.0, tx, ty],
        }
    }

    #[inline]
    pub const fn scale(sx: f32, sy: f32) -> Self {
        Self {
            m: [sx, 0.0, 0.0, sy, 0.0, 0.0],
        }
    }

    #[inline]
    pub fn rotate(angle_rad: f32) -> Self {
        let (s, c) = angle_rad.sin_cos();
        Self {
            m: [c, s, -s, c, 0.0, 0.0],
        }
    }

    #[inline]
    pub fn concat(self, rhs: Self) -> Self {
        let a = self.m;
        let b = rhs.m;
        Self {
            m: [
                a[0] * b[0] + a[2] * b[1],
                a[1] * b[0] + a[3] * b[1],
                a[0] * b[2] + a[2] * b[3],
                a[1] * b[2] + a[3] * b[3],
                a[0] * b[4] + a[2] * b[5] + a[4],
                a[1] * b[4] + a[3] * b[5] + a[5],
            ],
        }
    }

    #[inline]
    pub fn transform_point(self, x: f32, y: f32) -> (f32, f32) {
        (
            self.m[0] * x + self.m[2] * y + self.m[4],
            self.m[1] * x + self.m[3] * y + self.m[5],
        )
    }

    /// Conservative maximum singular value of the 2x2 linear part for local tessellation tolerance (§5.1).
    pub fn max_singular_value(self) -> f32 {
        let a = self.m[0] as f64;
        let b = self.m[1] as f64;
        let c = self.m[2] as f64;
        let d = self.m[3] as f64;
        let s1 = a * a + b * b + c * c + d * d;
        let diff = (a * a + b * b) - (c * c + d * d);
        let cross = 2.0 * (a * c + b * d);
        let root = (diff * diff + cross * cross).sqrt();
        ((0.5 * (s1 + root)).max(0.0).sqrt() as f32).max(1e-4)
    }

    pub fn inverse(self) -> Option<Self> {
        let det = self.m[0] * self.m[3] - self.m[1] * self.m[2];
        if det.abs() < 1e-8 {
            return None;
        }
        let inv = 1.0 / det;
        let a = self.m[3] * inv;
        let b = -self.m[1] * inv;
        let c = -self.m[2] * inv;
        let d = self.m[0] * inv;
        let tx = -(a * self.m[4] + c * self.m[5]);
        let ty = -(b * self.m[4] + d * self.m[5]);
        Some(Self {
            m: [a, b, c, d, tx, ty],
        })
    }
}

/// Per-corner border radii in logical points (`tl, tr, br, bl`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct CornerRadii {
    pub tl: f32,
    pub tr: f32,
    pub br: f32,
    pub bl: f32,
}

impl CornerRadii {
    pub const ZERO: Self = Self::uniform(0.0);

    #[inline]
    pub const fn uniform(r: f32) -> Self {
        Self {
            tl: r,
            tr: r,
            br: r,
            bl: r,
        }
    }

    #[inline]
    pub fn to_array(self) -> [f32; 4] {
        [self.tl, self.tr, self.br, self.bl]
    }

    #[inline]
    pub fn scale(self, s: f32) -> [f32; 4] {
        [self.tl * s, self.tr * s, self.br * s, self.bl * s]
    }

    #[inline]
    pub fn is_zero(self) -> bool {
        self.tl <= 0.0 && self.tr <= 0.0 && self.br <= 0.0 && self.bl <= 0.0
    }
}

/// Gradient stop in `[0.0..=1.0]` with sRGB color.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GradientStop {
    pub offset: f32,
    pub color: Color,
}

/// Paint brush for shapes and paths.
#[derive(Debug, Clone, PartialEq)]
pub enum Paint {
    Solid(Color),
    LinearGradient {
        start: [f32; 2],
        end: [f32; 2],
        stops: Vec<GradientStop>,
    },
    RadialGradient {
        center: [f32; 2],
        inner_radius: f32,
        outer_radius: f32,
        stops: Vec<GradientStop>,
    },
}

impl Paint {
    pub fn solid(color: Color) -> Self {
        Self::Solid(color)
    }
}

/// Fill rule for `PathFill` operations (§5.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum FillRule {
    #[default]
    NonZero,
    EvenOdd,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum LineCap {
    #[default]
    Butt,
    Round,
    Square,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum LineJoin {
    #[default]
    Miter,
    Round,
    Bevel,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StrokeStyle {
    pub width: f32,
    pub cap: LineCap,
    pub join: LineJoin,
    pub miter_limit: f32,
}

impl Default for StrokeStyle {
    fn default() -> Self {
        Self {
            width: 1.5,
            cap: LineCap::Round,
            join: LineJoin::Round,
            miter_limit: 4.0,
        }
    }
}

/// Path command stream in local coordinates (zero XML/SVG at runtime!).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PathCmd {
    MoveTo(f32, f32),
    LineTo(f32, f32),
    QuadTo(f32, f32, f32, f32),
    CubicTo(f32, f32, f32, f32, f32, f32),
    Close,
}

/// Clip shape applied to subsequent ops inside a chunk.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClipRegion {
    pub rect: Rect,
    pub radii: CornerRadii,
}

impl ClipRegion {
    pub fn rect(rect: Rect) -> Self {
        Self {
            rect,
            radii: CornerRadii::ZERO,
        }
    }

    pub fn rounded(rect: Rect, radii: CornerRadii) -> Self {
        Self { rect, radii }
    }
}

/// Stable identifier for a retained `PaintChunk` (§5.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct PaintChunkId(pub u64);

/// Positioned glyph run emitted by `TextSystem` into a `PaintChunk`.
#[derive(Debug, Clone, PartialEq)]
pub struct GlyphRunOp {
    pub origin: [f32; 2],
    pub color: Color,
    pub text: String,
    pub font_size: f32,
    pub max_width: Option<f32>,
    pub bold: bool,
    pub monospace: bool,
    pub layout_key: u64,
}

/// Bounded set of 2D drawing operations (§5.1 contract).
#[derive(Debug, Clone)]
pub enum PaintOp {
    PushClip(ClipRegion),
    PopClip,
    PushLayer {
        bounds: Rect,
        opacity: f32,
        blur_sigma: f32,
    },
    PopLayer,
    SolidRect {
        rect: Rect,
        paint: Paint,
    },
    RoundedRect {
        rect: Rect,
        radii: CornerRadii,
        paint: Paint,
        border_width: f32,
        border_color: Option<Color>,
    },
    Ellipse {
        rect: Rect,
        paint: Paint,
        border_width: f32,
        border_color: Option<Color>,
    },
    RectShadow {
        rect: Rect,
        radii: CornerRadii,
        color: Color,
        sigma: f32,
        offset: [f32; 2],
    },
    PathFill {
        cache_key: u64,
        commands: Vec<PathCmd>,
        transform: Affine2D,
        fill_rule: FillRule,
        paint: Paint,
    },
    PathStroke {
        cache_key: u64,
        commands: Vec<PathCmd>,
        transform: Affine2D,
        stroke: StrokeStyle,
        paint: Paint,
    },
    GlyphRun(GlyphRunOp),
    Image {
        rect: Rect,
        texture: TextureViewId,
        uv: Rect,
        tint: Color,
        premultiplied: bool,
        origin: TextureOrigin,
    },
    Sprite {
        rect: Rect,
        source: SpriteSource,
        uv: [f32; 4],
        tint: Color,
        premultiplied: bool,
        origin: TextureOrigin,
    },
    CompositeViewport {
        rect: Rect,
        radii: CornerRadii,
        source: ViewportSource,
    },
}

/// Retained ordered paint list chunk owned by a UI region / component (§5.1).
#[derive(Debug, Clone, Default)]
pub struct PaintChunk {
    pub id: PaintChunkId,
    pub revision: u64,
    pub z_layer: i32,
    pub ops: Vec<PaintOp>,
}

impl PaintChunk {
    pub fn new(id: PaintChunkId, revision: u64, z_layer: i32) -> Self {
        Self {
            id,
            revision,
            z_layer,
            ops: Vec::new(),
        }
    }

    pub fn push(&mut self, op: PaintOp) {
        self.ops.push(op);
    }

    pub fn solid_rect(&mut self, rect: Rect, color: Color) {
        self.ops.push(PaintOp::SolidRect {
            rect,
            paint: Paint::Solid(color),
        });
    }

    pub fn rounded_rect(
        &mut self,
        rect: Rect,
        radii: CornerRadii,
        color: Color,
        border_width: f32,
        border_color: Option<Color>,
    ) {
        self.ops.push(PaintOp::RoundedRect {
            rect,
            radii,
            paint: Paint::Solid(color),
            border_width,
            border_color,
        });
    }

    pub fn text(
        &mut self,
        x: f32,
        y: f32,
        text: impl Into<String>,
        font_size: f32,
        color: Color,
        max_width: Option<f32>,
    ) {
        let s = text.into();
        let layout_key = hash_text_layout_key(&s, font_size, max_width, false, false);
        self.ops.push(PaintOp::GlyphRun(GlyphRunOp {
            origin: [x, y],
            color,
            text: s,
            font_size,
            max_width,
            bold: false,
            monospace: false,
            layout_key,
        }));
    }

    #[allow(clippy::too_many_arguments)]
    pub fn text_styled(
        &mut self,
        x: f32,
        y: f32,
        text: impl Into<String>,
        font_size: f32,
        color: Color,
        max_width: Option<f32>,
        bold: bool,
        monospace: bool,
    ) {
        let s = text.into();
        let layout_key = hash_text_layout_key(&s, font_size, max_width, bold, monospace);
        self.ops.push(PaintOp::GlyphRun(GlyphRunOp {
            origin: [x, y],
            color,
            text: s,
            font_size,
            max_width,
            bold,
            monospace,
            layout_key,
        }));
    }

    /// Paints a caller-supplied `SpriteRegion` directly into `dest` preserving subpixel coordinates.
    pub fn sprite(&mut self, region: SpriteRegion, dest: Rect, tint: Color) {
        self.ops.push(PaintOp::Sprite {
            rect: dest,
            source: region.source,
            uv: region.uv,
            tint,
            premultiplied: region.premultiplied,
            origin: region.origin,
        });
    }

    /// Paints a caller-supplied `SpriteRegion` aspect-fitted inside `dest` with `tint`.
    pub fn sprite_fitted(&mut self, region: SpriteRegion, dest: Rect, tint: Color) {
        let [aw, ah] = region.aspect_size;
        let scale = (dest.width / aw.max(1e-4)).min(dest.height / ah.max(1e-4));
        let rw = aw * scale;
        let rh = ah * scale;
        let fitted = Rect::new(
            dest.x + (dest.width - rw) * 0.5,
            dest.y + (dest.height - rh) * 0.5,
            rw,
            rh,
        );
        self.sprite(region, fitted, tint);
    }

    /// Paints a caller-supplied static vector icon aspect-fitted inside `dest`.
    pub fn vector_icon(
        &mut self,
        icon: &StaticVectorIcon,
        dest: Rect,
        fg_color: Color,
        accent_color: Color,
        muted_color: Color,
        tint_override: Option<Color>,
    ) {
        paint_static_icon(
            self,
            icon,
            dest,
            fg_color,
            accent_color,
            muted_color,
            tint_override,
        );
    }
}

/// FNV-1a 64-bit hash for stable text layout caching (color excluded so color changes reuse shaping!).
pub fn hash_text_layout_key(
    text: &str,
    font_size: f32,
    max_width: Option<f32>,
    bold: bool,
    monospace: bool,
) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    let mix = |h: &mut u64, bytes: &[u8]| {
        for &b in bytes {
            *h ^= b as u64;
            *h = h.wrapping_mul(0x100000001b3);
        }
    };
    mix(&mut h, text.as_bytes());
    mix(&mut h, &font_size.to_bits().to_le_bytes());
    mix(
        &mut h,
        &max_width.map(f32::to_bits).unwrap_or(u32::MAX).to_le_bytes(),
    );
    mix(&mut h, &[bold as u8, monospace as u8]);
    h
}

/// Snap logical rect into stable physical pixel edges (§5.1 shared edge rounding).
#[inline]
pub fn logical_to_physical_rect(rect: Rect, scale: f32) -> [f32; 4] {
    let x0 = (rect.x * scale).round();
    let y0 = (rect.y * scale).round();
    let x1 = ((rect.x + rect.width) * scale).round();
    let y1 = ((rect.y + rect.height) * scale).round();
    [x0, y0, (x1 - x0).max(0.0), (y1 - y0).max(0.0)]
}

/// Exact physical rect preserving subpixel positions (used for analytical AA subpixel tests & paths).
#[inline]
pub fn logical_to_physical_rect_exact(rect: Rect, scale: f32) -> [f32; 4] {
    [
        rect.x * scale,
        rect.y * scale,
        rect.width * scale,
        rect.height * scale,
    ]
}

// ============================================================================
// Shared Rust <-> Metal Shader POD Structs (Exact ABI Assertions §4.3)
// ============================================================================

pub const KIND_SOLID_RECT: u32 = 0;
pub const KIND_ROUNDED_RECT: u32 = 1;
pub const KIND_ELLIPSE: u32 = 2;
pub const KIND_RECT_SHADOW: u32 = 3;
pub const KIND_TEXTURED_QUAD: u32 = 4;

pub const PAINT_SOLID: u32 = 0;
pub const PAINT_LINEAR_GRAD2: u32 = 1;
pub const PAINT_RADIAL_GRAD2: u32 = 2;
pub const PAINT_LUT_LINEAR: u32 = 3;
pub const PAINT_LUT_RADIAL: u32 = 4;
pub const PAINT_SAMPLE_R8_COVERAGE: u32 = 5;
pub const PAINT_SAMPLE_RGBA_PREMUL: u32 = 6;
pub const PAINT_SAMPLE_RGBA_STRAIGHT: u32 = 7;
pub const PAINT_SAMPLE_OPAQUE: u32 = 8;

pub const FLAG_STROKE_BORDER: u32 = 1 << 0;
pub const FLAG_FLIP_V: u32 = 1 << 1;
pub const FLAG_SRGB_DECODE: u32 = 1 << 2;
pub const FLAG_SRGB_ENCODE_UNDO: u32 = 1 << 3;

#[inline]
pub const fn pack_clip_chain_flags(base_flags: u32, chain_start: u32, chain_count: u32) -> u32 {
    let start16 = chain_start & 0xFFFF;
    let count8 = chain_count & 0xFF;
    (base_flags & 0xFF) | (start16 << 8) | (count8 << 24)
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct Render2dUniforms {
    pub viewport_size_px: [f32; 2],
    pub scale_factor: f32,
    pub lut_height: f32,
    pub global_clip_px: [f32; 4],
    pub extra0: [f32; 4],
    pub extra1: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct PathPaintUniforms {
    pub color0_linear: [f32; 4],
    pub color1_linear: [f32; 4],
    pub grad_params: [f32; 4],
    /// `x = clip_chain_start`, `y = paint_mode`, `z = clip_chain_count`, `w = aux_bits`
    pub kind_flags: [u32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct AnalyticInstance {
    pub rect_px: [f32; 4],
    pub radii_px: [f32; 4],
    pub color0_linear: [f32; 4],
    pub color1_linear: [f32; 4],
    pub grad_params: [f32; 4],
    pub clip_rect_px: [f32; 4],
    pub clip_radii_px: [f32; 4],
    pub kind_flags: [u32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct PathVertex {
    pub pos_px: [f32; 2],
    pub uv: [f32; 2],
    pub color_linear: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct BlurParams {
    pub texel_step: [f32; 2],
    pub sigma: f32,
    pub radius: i32,
    pub tint_linear: [f32; 4],
}

const _: () = {
    assert!(std::mem::size_of::<Render2dUniforms>() == 64);
    assert!(std::mem::size_of::<PathPaintUniforms>() == 64);
    assert!(std::mem::size_of::<AnalyticInstance>() == 128);
    assert!(std::mem::size_of::<PathVertex>() == 32);
    assert!(std::mem::size_of::<BlurParams>() == 32);
    assert!(std::mem::offset_of!(AnalyticInstance, kind_flags) == 112);
};

/// Integer physical scissor rectangle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PhysicalScissor {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl PhysicalScissor {
    pub fn full(extent: Extent2D) -> Self {
        Self {
            x: 0,
            y: 0,
            width: extent.width,
            height: extent.height,
        }
    }

    pub fn from_rect_clamped(rect_px: [f32; 4], extent: Extent2D) -> Self {
        let min_x = rect_px[0].floor().clamp(0.0, extent.width as f32) as u32;
        let min_y = rect_px[1].floor().clamp(0.0, extent.height as f32) as u32;
        let max_x = (rect_px[0] + rect_px[2])
            .ceil()
            .clamp(0.0, extent.width as f32) as u32;
        let max_y = (rect_px[1] + rect_px[3])
            .ceil()
            .clamp(0.0, extent.height as f32) as u32;
        Self {
            x: min_x,
            y: min_y,
            width: max_x.saturating_sub(min_x),
            height: max_y.saturating_sub(min_y),
        }
    }

    pub fn intersect(self, other: Self) -> Self {
        let min_x = self.x.max(other.x);
        let min_y = self.y.max(other.y);
        let max_x = (self.x + self.width).min(other.x + other.width);
        let max_y = (self.y + self.height).min(other.y + other.height);
        Self {
            x: min_x,
            y: min_y,
            width: max_x.saturating_sub(min_x),
            height: max_y.saturating_sub(min_y),
        }
    }
}
