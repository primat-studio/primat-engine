use primat_gpu::{Rect, TextureOrigin, TextureViewId};

use crate::paint::{
    Affine2D, Color, FillRule, LineCap, LineJoin, Paint, PaintChunk, PaintOp, PathCmd, StrokeStyle,
};

/// Semantic style color slots resolved at paint time without runtime XML/SVG parsing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StyleColorSlot {
    /// Use the color baked into the normalized vector layer.
    Fixed,
    /// Override with primary UI foreground / icon color.
    Foreground,
    /// Override with accent / active highlight color.
    Accent,
    /// Override with muted secondary color.
    Muted,
}

/// Static normalized vector path layer (zero runtime SVG/XML parsing).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StaticVectorLayer {
    pub commands: &'static [PathCmd],
    pub fill_rule: Option<FillRule>,
    pub fill_rgba8: [u8; 4],
    pub stroke_rgba8: [u8; 4],
    pub stroke_width: f32,
    pub stroke_cap: LineCap,
    pub stroke_join: LineJoin,
    pub stroke_miter: f32,
    pub color_slot: StyleColorSlot,
}

/// Caller-supplied static vector icon definition.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StaticVectorIcon {
    pub name: &'static str,
    pub viewbox: [f32; 4], // x, y, w, h
    pub layers: &'static [StaticVectorLayer],
    pub has_raster_fallback: bool,
}

/// Opaque identifier for an application-registered sprite sheet / atlas texture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct SpriteSheetId(pub u32);

/// Backing texture source for a 2D sprite region.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SpriteSource {
    /// Samples a sprite sheet registered on the renderer by `SpriteSheetId`.
    Sheet(SpriteSheetId),
    /// Samples an explicit GPU `TextureViewId` directly.
    Texture(TextureViewId),
}

/// Caller-supplied rectangular UV region within a sprite sheet or GPU texture.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpriteRegion {
    pub source: SpriteSource,
    /// Normalized `[u, v, width, height]` region in `[0.0..=1.0]`.
    pub uv: [f32; 4],
    /// Logical aspect dimensions `[width, height]` used for aspect-ratio fitting.
    pub aspect_size: [f32; 2],
    /// Whether the source texture stores premultiplied RGBA (`false` = straight alpha).
    pub premultiplied: bool,
    /// Texture coordinate origin.
    pub origin: TextureOrigin,
}

impl SpriteRegion {
    #[inline]
    pub const fn from_sheet(
        sheet: SpriteSheetId,
        uv: [f32; 4],
        aspect_size: [f32; 2],
    ) -> Self {
        Self {
            source: SpriteSource::Sheet(sheet),
            uv,
            aspect_size,
            premultiplied: false,
            origin: TextureOrigin::TopLeft,
        }
    }

    #[inline]
    pub const fn from_texture(
        texture: TextureViewId,
        uv: [f32; 4],
        aspect_size: [f32; 2],
    ) -> Self {
        Self {
            source: SpriteSource::Texture(texture),
            uv,
            aspect_size,
            premultiplied: false,
            origin: TextureOrigin::TopLeft,
        }
    }

    #[inline]
    pub const fn with_premultiplied(mut self, premultiplied: bool) -> Self {
        self.premultiplied = premultiplied;
        self
    }

    #[inline]
    pub const fn with_origin(mut self, origin: TextureOrigin) -> Self {
        self.origin = origin;
        self
    }
}

/// Generic caller-supplied icon asset (either pre-normalized vector paths or a textured sprite region).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum IconAsset {
    Vector(&'static StaticVectorIcon),
    Sprite(SpriteRegion),
}

/// Paints a caller-supplied pre-normalized vector icon aspect-fitted into `dest`.
pub fn paint_static_icon(
    chunk: &mut PaintChunk,
    icon: &StaticVectorIcon,
    dest: Rect,
    fg_color: Color,
    accent_color: Color,
    muted_color: Color,
    tint_override: Option<Color>,
) {
    let vb_w = icon.viewbox[2].max(1e-4);
    let vb_h = icon.viewbox[3].max(1e-4);
    let scale = (dest.width / vb_w).min(dest.height / vb_h);
    let ox = dest.x + (dest.width - vb_w * scale) * 0.5 - icon.viewbox[0] * scale;
    let oy = dest.y + (dest.height - vb_h * scale) * 0.5 - icon.viewbox[1] * scale;
    let xf = Affine2D::translate(ox, oy).concat(Affine2D::scale(scale, scale));

    let base_hash = fnv1a_str(icon.name);
    for (idx, layer) in icon.layers.iter().enumerate() {
        let key = base_hash ^ ((idx as u64).wrapping_mul(0x9e3779b97f4a7c15));
        let resolve = |rgba8: [u8; 4]| -> Color {
            let baked = Color::from_rgba8(rgba8[0], rgba8[1], rgba8[2], rgba8[3]);
            if let Some(ov) = tint_override {
                return ov.with_alpha(baked.a * ov.a);
            }
            match layer.color_slot {
                StyleColorSlot::Fixed => baked,
                StyleColorSlot::Foreground => fg_color.with_alpha(baked.a * fg_color.a),
                StyleColorSlot::Accent => accent_color.with_alpha(baked.a * accent_color.a),
                StyleColorSlot::Muted => muted_color.with_alpha(baked.a * muted_color.a),
            }
        };

        if let Some(rule) = layer.fill_rule
            && layer.fill_rgba8[3] > 0
        {
            chunk.push(PaintOp::PathFill {
                cache_key: key,
                commands: layer.commands.to_vec(),
                transform: xf,
                fill_rule: rule,
                paint: Paint::Solid(resolve(layer.fill_rgba8)),
            });
        }
        if layer.stroke_width > 0.0 && layer.stroke_rgba8[3] > 0 {
            chunk.push(PaintOp::PathStroke {
                cache_key: key ^ 0x5555_aaaa_5555_aaaa,
                commands: layer.commands.to_vec(),
                transform: xf,
                stroke: StrokeStyle {
                    width: layer.stroke_width,
                    cap: layer.stroke_cap,
                    join: layer.stroke_join,
                    miter_limit: layer.stroke_miter,
                },
                paint: Paint::Solid(resolve(layer.stroke_rgba8)),
            });
        }
    }
}

/// Paints a generic `IconAsset` (either vector paths or sprite region) aspect-fitted into `dest`.
pub fn paint_icon_asset(
    chunk: &mut PaintChunk,
    icon: IconAsset,
    dest: Rect,
    fg_color: Color,
    accent_color: Color,
    muted_color: Color,
    tint_override: Option<Color>,
) {
    match icon {
        IconAsset::Vector(vec_icon) => {
            paint_static_icon(
                chunk,
                vec_icon,
                dest,
                fg_color,
                accent_color,
                muted_color,
                tint_override,
            );
        }
        IconAsset::Sprite(region) => {
            chunk.sprite_fitted(region, dest, tint_override.unwrap_or(fg_color));
        }
    }
}

pub fn fnv1a_str(s: &str) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for &b in s.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}
