use std::collections::HashMap;

use lyon_path::Path as LyonPath;
use lyon_path::math::point;
use lyon_tessellation::{
    BuffersBuilder, FillOptions, FillRule as LyonFillRule, FillTessellator, FillVertex,
    LineCap as LyonLineCap, LineJoin as LyonLineJoin, StrokeOptions, StrokeTessellator,
    StrokeVertex, VertexBuffers,
};

use crate::paint::{Affine2D, FillRule, LineCap, LineJoin, PathCmd, StrokeStyle};

/// Physical flattening tolerance target for curves (`<= 0.25 physical px`, §5.1 & §8).
pub const BASE_PHYSICAL_FLATTEN_TOLERANCE_PX: f32 = 0.25;

/// Tessellated path mesh stored in local coordinates (positions + triangle indices),
/// reusable across color changes and finer-or-equal tolerance buckets!
#[derive(Debug, Clone)]
pub struct TessellatedPath {
    pub positions: Vec<[f32; 2]>,
    pub indices: Vec<u32>,
    pub tolerance_local: f32,
    pub bounds_local: [f32; 4], // min_x, min_y, max_x, max_y
}

impl TessellatedPath {
    pub fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum PathVariantKey {
    Fill(FillRule),
    Stroke {
        width_bits: u32,
        cap: LineCap,
        join: LineJoin,
        miter_bits: u32,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct CacheEntryKey {
    geometry_key: u64,
    variant: PathVariantKey,
}

#[derive(Debug, Clone)]
struct CachedPathEntry {
    mesh: TessellatedPath,
    last_used_tick: u64,
}

/// Bounded CPU tessellation cache using conservative `max_singular_value` tolerance buckets
/// with hysteresis and partial LRU eviction so finer available tessellations are reused without
/// re-tessellating or cliff-clearing (§5.1).
pub struct PathTessellationCache {
    fill_tess: FillTessellator,
    stroke_tess: StrokeTessellator,
    entries: HashMap<CacheEntryKey, CachedPathEntry>,
    ephemeral_scratch: TessellatedPath,
    max_entries: usize,
    access_clock: u64,
    pub tessellation_count: u64,
    pub cache_hits: u64,
}

impl Default for PathTessellationCache {
    fn default() -> Self {
        Self::new(2048)
    }
}

impl PathTessellationCache {
    pub fn new(max_entries: usize) -> Self {
        Self {
            fill_tess: FillTessellator::new(),
            stroke_tess: StrokeTessellator::new(),
            entries: HashMap::new(),
            ephemeral_scratch: TessellatedPath {
                positions: Vec::with_capacity(32),
                indices: Vec::with_capacity(64),
                tolerance_local: 0.25,
                bounds_local: [0.0; 4],
            },
            max_entries: max_entries.max(32),
            access_clock: 0,
            tessellation_count: 0,
            cache_hits: 0,
        }
    }

    #[inline]
    pub fn entry_count(&self) -> usize {
        self.entries.len()
    }

    fn evict_oldest_quarter(&mut self) {
        let count = self.entries.len();
        if count == 0 {
            return;
        }
        let target_remove = (count / 4).max(1);
        let mut keys_ticks: Vec<(CacheEntryKey, u64)> = self
            .entries
            .iter()
            .map(|(&k, v)| (k, v.last_used_tick))
            .collect();
        if target_remove < keys_ticks.len() {
            keys_ticks.select_nth_unstable_by_key(target_remove - 1, |&(_, tick)| tick);
        }
        for &(k, _) in keys_ticks.iter().take(target_remove) {
            self.entries.remove(&k);
        }
    }

    /// Computes conservative local-space flattening tolerance from `transform` and DPI `scale`.
    #[inline]
    pub fn local_tolerance(transform: Affine2D, scale_factor: f32) -> f32 {
        let clamped_scale = primat_gpu::clamp_scale_factor_f32(scale_factor);
        let max_sv = (transform.max_singular_value() * clamped_scale).max(0.25);
        // Quantize into power-of-2 buckets for stable reuse with hysteresis
        let raw = BASE_PHYSICAL_FLATTEN_TOLERANCE_PX / max_sv;
        let exp = raw.log2().floor();
        2.0_f32.powf(exp).clamp(0.002, 0.25)
    }

    pub fn get_or_tessellate_fill(
        &mut self,
        geometry_key: u64,
        commands: &[PathCmd],
        fill_rule: FillRule,
        transform: Affine2D,
        scale_factor: f32,
    ) -> &TessellatedPath {
        if geometry_key == 0 {
            self.ephemeral_scratch.positions.clear();
            self.ephemeral_scratch.indices.clear();
            // O(N) fast-path for any closed convex polygon [MoveTo, LineTo..., Close] (e.g. rounded ViewCube & tooth crowns!)
            if commands.len() >= 4
                && matches!(commands.first(), Some(PathCmd::MoveTo(_, _)))
                && matches!(commands.last(), Some(PathCmd::Close))
                && commands[1..commands.len() - 1]
                    .iter()
                    .all(|c| matches!(c, PathCmd::LineTo(_, _)))
            {
                let mut min_x = f32::MAX;
                let mut min_y = f32::MAX;
                let mut max_x = f32::MIN;
                let mut max_y = f32::MIN;
                for cmd in &commands[..commands.len() - 1] {
                    let (px, py) = match *cmd {
                        PathCmd::MoveTo(x, y) | PathCmd::LineTo(x, y) => (x, y),
                        _ => continue,
                    };
                    min_x = min_x.min(px);
                    min_y = min_y.min(py);
                    max_x = max_x.max(px);
                    max_y = max_y.max(py);
                    self.ephemeral_scratch.positions.push([px, py]);
                }
                let n = self.ephemeral_scratch.positions.len() as u32;
                if n >= 3 {
                    for i in 1..(n - 1) {
                        self.ephemeral_scratch.indices.extend_from_slice(&[0, i, i + 1]);
                    }
                }
                self.ephemeral_scratch.bounds_local = [min_x, min_y, max_x, max_y];
            } else {
                let desired_tol = Self::local_tolerance(transform, scale_factor);
                self.ephemeral_scratch =
                    tessellate_fill_with(&mut self.fill_tess, commands, fill_rule, desired_tol);
            }
            return &self.ephemeral_scratch;
        }

        let desired_tol = Self::local_tolerance(transform, scale_factor);
        let key = CacheEntryKey {
            geometry_key,
            variant: PathVariantKey::Fill(fill_rule),
        };

        self.access_clock = self.access_clock.wrapping_add(1);
        let tick = self.access_clock;

        // Hysteresis: reuse existing mesh if its local tolerance is finer or within 1.15x of desired
        let needs_build = match self.entries.get_mut(&key) {
            Some(existing) if existing.mesh.tolerance_local <= desired_tol * 1.15 => {
                existing.last_used_tick = tick;
                self.cache_hits += 1;
                false
            }
            _ => true,
        };

        if needs_build {
            if !self.entries.contains_key(&key) && self.entries.len() >= self.max_entries {
                self.evict_oldest_quarter();
            }
            let mesh = tessellate_fill_with(&mut self.fill_tess, commands, fill_rule, desired_tol);
            self.tessellation_count += 1;
            self.entries.insert(
                key,
                CachedPathEntry {
                    mesh,
                    last_used_tick: tick,
                },
            );
        }
        &self.entries.get(&key).unwrap().mesh
    }

    pub fn get_or_tessellate_stroke(
        &mut self,
        geometry_key: u64,
        commands: &[PathCmd],
        stroke: StrokeStyle,
        transform: Affine2D,
        scale_factor: f32,
    ) -> &TessellatedPath {
        if geometry_key == 0 {
            self.ephemeral_scratch.positions.clear();
            self.ephemeral_scratch.indices.clear();
            let is_closed_poly = commands.len() >= 4
                && matches!(commands.first(), Some(PathCmd::MoveTo(_, _)))
                && matches!(commands.last(), Some(PathCmd::Close))
                && commands[1..commands.len() - 1]
                    .iter()
                    .all(|c| matches!(c, PathCmd::LineTo(_, _)));
            let is_open_polyline = commands.len() >= 2
                && matches!(commands.first(), Some(PathCmd::MoveTo(_, _)))
                && commands[1..]
                    .iter()
                    .all(|c| matches!(c, PathCmd::LineTo(_, _)));
            if is_closed_poly || is_open_polyline {
                let end = if is_closed_poly {
                    commands.len() - 1
                } else {
                    commands.len()
                };
                let mut pts = Vec::with_capacity(end);
                for cmd in &commands[..end] {
                    if let PathCmd::MoveTo(x, y) | PathCmd::LineTo(x, y) = *cmd {
                        pts.push([x, y]);
                    }
                }
                let hw = (stroke.width * 0.5).max(0.25);
                let mut min_x = f32::MAX;
                let mut min_y = f32::MAX;
                let mut max_x = f32::MIN;
                let mut max_y = f32::MIN;
                let seg_count = if is_closed_poly {
                    pts.len()
                } else {
                    pts.len().saturating_sub(1)
                };
                for i in 0..seg_count {
                    let a = pts[i];
                    let b = pts[(i + 1) % pts.len()];
                    let dx = b[0] - a[0];
                    let dy = b[1] - a[1];
                    let len = (dx * dx + dy * dy).sqrt();
                    if len < 1e-4 {
                        continue;
                    }
                    let nx = -dy / len * hw;
                    let ny = dx / len * hw;
                    let base = self.ephemeral_scratch.positions.len() as u32;
                    let quad = [
                        [a[0] - nx, a[1] - ny],
                        [a[0] + nx, a[1] + ny],
                        [b[0] + nx, b[1] + ny],
                        [b[0] - nx, b[1] - ny],
                    ];
                    for [px, py] in quad {
                        min_x = min_x.min(px);
                        min_y = min_y.min(py);
                        max_x = max_x.max(px);
                        max_y = max_y.max(py);
                    }
                    self.ephemeral_scratch.positions.extend_from_slice(&quad);
                    self.ephemeral_scratch.indices.extend_from_slice(&[
                        base,
                        base + 1,
                        base + 2,
                        base,
                        base + 2,
                        base + 3,
                    ]);
                }
                self.ephemeral_scratch.bounds_local = if min_x <= max_x {
                    [min_x, min_y, max_x, max_y]
                } else {
                    [0.0; 4]
                };
            } else {
                let desired_tol = Self::local_tolerance(transform, scale_factor);
                self.ephemeral_scratch =
                    tessellate_stroke_with(&mut self.stroke_tess, commands, stroke, desired_tol);
            }
            return &self.ephemeral_scratch;
        }

        let desired_tol = Self::local_tolerance(transform, scale_factor);
        let key = CacheEntryKey {
            geometry_key,
            variant: PathVariantKey::Stroke {
                width_bits: stroke.width.to_bits(),
                cap: stroke.cap,
                join: stroke.join,
                miter_bits: stroke.miter_limit.to_bits(),
            },
        };

        self.access_clock = self.access_clock.wrapping_add(1);
        let tick = self.access_clock;

        let needs_build = match self.entries.get_mut(&key) {
            Some(existing) if existing.mesh.tolerance_local <= desired_tol * 1.15 => {
                existing.last_used_tick = tick;
                self.cache_hits += 1;
                false
            }
            _ => true,
        };

        if needs_build {
            if !self.entries.contains_key(&key) && self.entries.len() >= self.max_entries {
                self.evict_oldest_quarter();
            }
            let mesh = tessellate_stroke_with(&mut self.stroke_tess, commands, stroke, desired_tol);
            self.tessellation_count += 1;
            self.entries.insert(
                key,
                CachedPathEntry {
                    mesh,
                    last_used_tick: tick,
                },
            );
        }
        &self.entries.get(&key).unwrap().mesh
    }
}

pub fn build_lyon_path(commands: &[PathCmd]) -> LyonPath {
    let mut b = LyonPath::builder();
    let mut in_subpath = false;
    for &cmd in commands {
        match cmd {
            PathCmd::MoveTo(x, y) => {
                if in_subpath {
                    b.end(false);
                }
                b.begin(point(x, y));
                in_subpath = true;
            }
            PathCmd::LineTo(x, y) => {
                if !in_subpath {
                    b.begin(point(x, y));
                    in_subpath = true;
                } else {
                    b.line_to(point(x, y));
                }
            }
            PathCmd::QuadTo(cx, cy, x, y) => {
                if !in_subpath {
                    b.begin(point(x, y));
                    in_subpath = true;
                } else {
                    b.quadratic_bezier_to(point(cx, cy), point(x, y));
                }
            }
            PathCmd::CubicTo(c1x, c1y, c2x, c2y, x, y) => {
                if !in_subpath {
                    b.begin(point(x, y));
                    in_subpath = true;
                } else {
                    b.cubic_bezier_to(point(c1x, c1y), point(c2x, c2y), point(x, y));
                }
            }
            PathCmd::Close => {
                if in_subpath {
                    b.end(true);
                    in_subpath = false;
                }
            }
        }
    }
    if in_subpath {
        b.end(false);
    }
    b.build()
}

pub fn tessellate_fill_with(
    tess: &mut FillTessellator,
    commands: &[PathCmd],
    fill_rule: FillRule,
    tolerance_local: f32,
) -> TessellatedPath {
    let path = build_lyon_path(commands);
    let mut buffers: VertexBuffers<[f32; 2], u32> = VertexBuffers::new();
    let opts = FillOptions::tolerance(tolerance_local).with_fill_rule(match fill_rule {
        FillRule::NonZero => LyonFillRule::NonZero,
        FillRule::EvenOdd => LyonFillRule::EvenOdd,
    });
    let _ = tess.tessellate_path(
        &path,
        &opts,
        &mut BuffersBuilder::new(&mut buffers, |v: FillVertex| {
            let p = v.position();
            [p.x, p.y]
        }),
    );
    let bounds_local = compute_bounds(&buffers.vertices);
    TessellatedPath {
        positions: buffers.vertices,
        indices: buffers.indices,
        tolerance_local,
        bounds_local,
    }
}

pub fn tessellate_stroke_with(
    tess: &mut StrokeTessellator,
    commands: &[PathCmd],
    stroke: StrokeStyle,
    tolerance_local: f32,
) -> TessellatedPath {
    let path = build_lyon_path(commands);
    let mut buffers: VertexBuffers<[f32; 2], u32> = VertexBuffers::new();
    let cap = match stroke.cap {
        LineCap::Butt => LyonLineCap::Butt,
        LineCap::Round => LyonLineCap::Round,
        LineCap::Square => LyonLineCap::Square,
    };
    let join = match stroke.join {
        LineJoin::Miter => LyonLineJoin::Miter,
        LineJoin::Round => LyonLineJoin::Round,
        LineJoin::Bevel => LyonLineJoin::Bevel,
    };
    let opts = StrokeOptions::tolerance(tolerance_local)
        .with_line_width(stroke.width.max(0.25))
        .with_start_cap(cap)
        .with_end_cap(cap)
        .with_line_join(join)
        .with_miter_limit(stroke.miter_limit.max(1.0));
    let _ = tess.tessellate_path(
        &path,
        &opts,
        &mut BuffersBuilder::new(&mut buffers, |v: StrokeVertex| {
            let p = v.position();
            [p.x, p.y]
        }),
    );
    let bounds_local = compute_bounds(&buffers.vertices);
    TessellatedPath {
        positions: buffers.vertices,
        indices: buffers.indices,
        tolerance_local,
        bounds_local,
    }
}

fn compute_bounds(verts: &[[f32; 2]]) -> [f32; 4] {
    if verts.is_empty() {
        return [0.0, 0.0, 0.0, 0.0];
    }
    let mut min_x = f32::MAX;
    let mut min_y = f32::MAX;
    let mut max_x = f32::MIN;
    let mut max_y = f32::MIN;
    for &[x, y] in verts {
        min_x = min_x.min(x);
        min_y = min_y.min(y);
        max_x = max_x.max(x);
        max_y = max_y.max(y);
    }
    [min_x, min_y, max_x, max_y]
}
