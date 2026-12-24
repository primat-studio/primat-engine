use std::collections::HashMap;

use cosmic_text::{
    Attrs, Buffer, CacheKey, Family, FontSystem, Metrics, Shaping, SwashCache, SwashContent,
    Weight, Wrap,
};
use etagere::{AllocId, BucketedAtlasAllocator, size2};
use primat_gpu::{
    Extent2D, FrameSlotRing, Rect, SubmissionSerial, TextureRegion, TransactionId, WorkLifecycle,
};


/// Positioned glyph inside a cached `TextLayout` (color-independent so color changes reuse shaping!).
#[derive(Debug, Clone, Copy)]
pub struct PositionedGlyph {
    pub cache_key: CacheKey,
    pub x_px: f32,
    pub y_px: f32,
    pub advance_x_px: f32,
    pub w_px: f32,
    pub line_y_px: f32,
    pub start_byte: usize,
    pub end_byte: usize,
    pub is_rtl: bool,
}

/// Cached shaped text layout shared by UI measurement, caret/selection hit testing, and 2D paint (§5.3).
#[derive(Debug, Clone)]
pub struct CachedTextLayout {
    pub width_logical: f32,
    pub height_logical: f32,
    pub line_count: usize,
    pub glyphs: Vec<PositionedGlyph>,
    pub scale_factor: f32,
}

#[inline]
fn snap_char_boundary(text: &str, idx: usize) -> usize {
    let mut b = idx.min(text.len());
    while b > 0 && !text.is_char_boundary(b) {
        b -= 1;
    }
    b
}

impl CachedTextLayout {
    /// Returns the nearest UTF-8 character-boundary byte index for a local logical `x` click point,
    /// using per-glyph advance widths, midpoint snapping, and BiDi (`is_rtl`) edge mapping.
    pub fn hit_test_byte_index(&self, text: &str, local_x_logical: f32) -> usize {
        if text.is_empty() || self.glyphs.is_empty() {
            return 0;
        }
        let scale = primat_gpu::clamp_scale_factor_f32(self.scale_factor);
        let x_px = local_x_logical * scale;

        // Check if `x_px` falls directly inside a glyph's horizontal advance `[gx0, gx1]`
        for g in &self.glyphs {
            let gx0 = g.advance_x_px;
            let gx1 = g.advance_x_px + g.w_px.max(1.0);
            if x_px >= gx0 && x_px <= gx1 {
                let start = snap_char_boundary(text, g.start_byte);
                let end = snap_char_boundary(text, g.end_byte);
                let span_chars = text.get(start..end).map(|s| s.chars().count()).unwrap_or(1);
                if span_chars <= 1 {
                    let mid = (gx0 + gx1) * 0.5;
                    let raw = if g.is_rtl {
                        if x_px < mid { end } else { start }
                    } else if x_px < mid {
                        start
                    } else {
                        end
                    };
                    return snap_char_boundary(text, raw);
                }
                // Multi-codepoint ligature / cluster: map proportionally across codepoints
                let frac = ((x_px - gx0) / (gx1 - gx0).max(1e-4)).clamp(0.0, 1.0);
                let logical_frac = if g.is_rtl { 1.0 - frac } else { frac };
                let char_step = (logical_frac * span_chars as f32).round() as usize;
                if let Some(sub) = text.get(start..end) {
                    let byte_off = sub
                        .char_indices()
                        .nth(char_step)
                        .map(|(i, _)| i)
                        .unwrap_or(sub.len());
                    return snap_char_boundary(text, start + byte_off);
                }
                return start;
            }
        }

        // Outside or between glyph advances: pick nearest visual glyph edge (`left_edge` vs `right_edge`)
        let mut best_byte = 0usize;
        let mut best_dist = f32::MAX;
        for g in &self.glyphs {
            let left_x = g.advance_x_px;
            let right_x = g.advance_x_px + g.w_px.max(0.0);
            let (left_byte, right_byte) = if g.is_rtl {
                (g.end_byte, g.start_byte)
            } else {
                (g.start_byte, g.end_byte)
            };
            let dl = (x_px - left_x).abs();
            if dl < best_dist {
                best_dist = dl;
                best_byte = left_byte;
            }
            let dr = (x_px - right_x).abs();
            if dr <= best_dist {
                best_dist = dr;
                best_byte = right_byte;
            }
        }
        snap_char_boundary(text, best_byte)
    }

    /// Returns the logical X coordinate for a caret at `byte_idx` (BiDi- and ligature-aware).
    pub fn caret_x_logical(&self, byte_idx: usize) -> f32 {
        let scale = primat_gpu::clamp_scale_factor_f32(self.scale_factor);
        if self.glyphs.is_empty() {
            return 0.0;
        }
        if byte_idx == 0 {
            let first = &self.glyphs[0];
            if first.start_byte == 0 {
                let x = if first.is_rtl {
                    first.advance_x_px + first.w_px
                } else {
                    first.advance_x_px
                };
                return x / scale;
            }
            return 0.0;
        }
        for g in &self.glyphs {
            if byte_idx >= g.start_byte && byte_idx <= g.end_byte {
                let span = g.end_byte.saturating_sub(g.start_byte);
                if byte_idx == g.start_byte {
                    let x = if g.is_rtl {
                        g.advance_x_px + g.w_px
                    } else {
                        g.advance_x_px
                    };
                    return x / scale;
                }
                if byte_idx == g.end_byte {
                    let x = if g.is_rtl {
                        g.advance_x_px
                    } else {
                        g.advance_x_px + g.w_px
                    };
                    return x / scale;
                }
                if span > 0 {
                    let frac = (byte_idx - g.start_byte) as f32 / span as f32;
                    let x = if g.is_rtl {
                        g.advance_x_px + g.w_px * (1.0 - frac)
                    } else {
                        g.advance_x_px + g.w_px * frac
                    };
                    return x / scale;
                }
            }
        }
        // Fallback if `byte_idx` is between non-contiguous runs or past the end
        for g in &self.glyphs {
            if byte_idx < g.start_byte {
                let x = if g.is_rtl {
                    g.advance_x_px + g.w_px
                } else {
                    g.advance_x_px
                };
                return x / scale;
            }
        }
        self.width_logical
    }
}

/// Allocation entry inside the grayscale `R8Unorm` or color `Rgba8UnormSrgb` glyph atlas.
#[derive(Debug, Clone, Copy)]
pub struct AtlasGlyphEntry {
    pub alloc_id: AllocId,
    pub atlas_rect: TextureRegion,
    pub placement_left: i32,
    pub placement_top: i32,
    pub is_color: bool,
    pub last_used_serial: SubmissionSerial,
    pub pending_used_tx: Option<(TransactionId, SubmissionSerial)>,
}

/// Pending dirty-rect upload emitted when a glyph misses the atlas cache (§5.3).
#[derive(Debug, Clone)]
pub struct AtlasDirtyUpload {
    pub is_color: bool,
    pub region: TextureRegion,
    pub bytes_per_row: u32,
    pub data: Vec<u8>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StagedGlyphState {
    Pending,
    Encoded {
        tx_id: TransactionId,
        serial: SubmissionSerial,
    },
}

#[derive(Debug, Clone)]
struct StagedGlyphUpload {
    cache_key: CacheKey,
    upload: AtlasDirtyUpload,
    state: StagedGlyphState,
}

#[derive(Debug, Clone)]
struct CachedLayoutEntry {
    layout: CachedTextLayout,
    last_used_tick: u64,
}

/// Unified text shaping + glyph atlas manager backed by `cosmic-text 0.19` + `etagere 0.3` (§5.3).
pub struct TextEngine {
    font_system: FontSystem,
    swash_cache: SwashCache,
    scratch_buffer: Option<Buffer>,
    layout_cache: HashMap<u64, CachedLayoutEntry>,
    max_layouts: usize,
    layout_clock: u64,

    pub mask_atlas_extent: Extent2D,
    pub color_atlas_extent: Extent2D,
    mask_allocator: BucketedAtlasAllocator,
    color_allocator: BucketedAtlasAllocator,
    glyph_entries: HashMap<CacheKey, AtlasGlyphEntry>,
    staged_uploads: Vec<StagedGlyphUpload>,

    pub shaping_count: u64,
    pub layout_cache_hits: u64,
    pub rasterized_glyph_count: u64,
    pub atlas_upload_bytes_total: u64,
}

fn system_font_database() -> cosmic_text::fontdb::Database {
    use cosmic_text::fontdb::{Database, Query};

    let mut db = Database::new();
    db.load_system_fonts();

    let (sans, mono): (&[&str], &[&str]) = match std::env::consts::OS {
        "macos" => (
            &[".SF NS", "SF Pro Text", "Helvetica Neue", "Helvetica"],
            &[".SF NS Mono", "SF Mono", "Menlo", "Monaco"],
        ),
        "windows" => (
            &["Segoe UI", "Arial"],
            &["Cascadia Mono", "Consolas", "Courier New"],
        ),
        _ => (&[], &[]),
    };

    let resolve = |family: Family<'_>, preferred: &[&str], monospace: bool| {
        preferred
            .iter()
            .copied()
            .chain(std::iter::once(db.family_name(&family)))
            .find_map(|name| {
                let id = db.query(&Query {
                    families: &[Family::Name(name)],
                    ..Default::default()
                })?;
                let face = db.face(id)?;
                (face.monospaced == monospace).then(|| name.to_owned())
            })
            .or_else(|| {
                db.faces()
                    .filter(|f| f.monospaced == monospace)
                    .filter(|f| {
                        let name = f.post_script_name.to_ascii_lowercase();
                        !name.contains("emoji") && !name.contains("symbol")
                    })
                    .find_map(|f| f.families.first().map(|(name, _)| name.clone()))
            })
    };

    let sans = resolve(Family::SansSerif, sans, false);
    let mono = resolve(Family::Monospace, mono, true);

    if let Some(name) = sans {
        db.set_sans_serif_family(name);
    }
    if let Some(name) = mono {
        db.set_monospace_family(name);
    }
    db
}

pub fn load_system_bold_font() -> Option<(Vec<u8>, u32)> {
    let db = system_font_database();
    let id = db.query(&cosmic_text::fontdb::Query {
        families: &[Family::SansSerif],
        weight: Weight::BOLD,
        ..Default::default()
    })?;
    db.with_face_data(id, |bytes, index| (bytes.to_vec(), index))
}

impl Default for TextEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl TextEngine {
    /// Initializes text shaping using installed system fonts.
    pub fn new() -> Self {
        let font_system = FontSystem::new_with_locale_and_db(
            "en-US".to_string(),
            system_font_database(),
        );
        let mask_ext = Extent2D::new(2048, 2048); // 4 MiB R8Unorm
        let color_ext = Extent2D::new(1024, 1024); // 4 MiB RGBA8UnormSrgb (well inside 32 MiB shared budget!)

        Self {
            font_system,
            swash_cache: SwashCache::new(),
            scratch_buffer: None,
            layout_cache: HashMap::new(),
            max_layouts: 1024,
            layout_clock: 0,
            mask_atlas_extent: mask_ext,
            color_atlas_extent: color_ext,
            mask_allocator: BucketedAtlasAllocator::new(size2(
                mask_ext.width as i32,
                mask_ext.height as i32,
            )),
            color_allocator: BucketedAtlasAllocator::new(size2(
                color_ext.width as i32,
                color_ext.height as i32,
            )),
            glyph_entries: HashMap::new(),
            staged_uploads: Vec::new(),
            shaping_count: 0,
            layout_cache_hits: 0,
            rasterized_glyph_count: 0,
            atlas_upload_bytes_total: 0,
        }
    }

    pub fn atlas_memory_bytes(&self) -> usize {
        (self.mask_atlas_extent.pixel_count()) + (self.color_atlas_extent.pixel_count() * 4)
    }

    /// Reconciles staged glyph uploads and glyph usage timestamps against `ring`:
    /// - Completed uploads release their CPU backup bytes.
    /// - Cancelled or failed GPU uploads revert to `Pending` so the next frame re-uploads them.
    /// - Submitted in-flight uploads stay retained without re-uploading until completion.
    pub fn reconcile_with_ring(&mut self, ring: &FrameSlotRing) {
        for entry in self.glyph_entries.values_mut() {
            if let Some((tx_id, ser)) = entry.pending_used_tx {
                match ring.work_state(tx_id, ser) {
                    WorkLifecycle::Cancelled => {
                        entry.pending_used_tx = None;
                    }
                    WorkLifecycle::Completed | WorkLifecycle::Failed => {
                        entry.last_used_serial = entry.last_used_serial.max(ser);
                        entry.pending_used_tx = None;
                    }
                    WorkLifecycle::Encoded | WorkLifecycle::Submitted => {}
                }
            }
        }
        self.staged_uploads.retain_mut(|item| match item.state {
            StagedGlyphState::Pending => true,
            StagedGlyphState::Encoded { tx_id, serial } => match ring.work_state(tx_id, serial) {
                WorkLifecycle::Completed => false,
                WorkLifecycle::Cancelled | WorkLifecycle::Failed => {
                    item.state = StagedGlyphState::Pending;
                    true
                }
                WorkLifecycle::Encoded | WorkLifecycle::Submitted => true,
            },
        });
    }

    #[inline]
    pub fn layout_cache_len(&self) -> usize {
        self.layout_cache.len()
    }

    pub fn set_max_layouts(&mut self, max_layouts: usize) {
        self.max_layouts = max_layouts.max(16);
    }

    fn evict_oldest_layouts(&mut self) {
        let count = self.layout_cache.len();
        if count == 0 {
            return;
        }
        let target_remove = (count / 4).max(1);
        let mut keys_ticks: Vec<(u64, u64)> = self
            .layout_cache
            .iter()
            .map(|(&k, v)| (k, v.last_used_tick))
            .collect();
        if target_remove < keys_ticks.len() {
            keys_ticks.select_nth_unstable_by_key(target_remove - 1, |&(_, tick)| tick);
        }
        for &(k, _) in keys_ticks.iter().take(target_remove) {
            self.layout_cache.remove(&k);
        }
    }

    /// Shapes (or retrieves cached) `CachedTextLayout` for `(text, font_size, max_width, bold, monospace, scale)`.
    /// Color is excluded from the key so hover/active color transitions do 0 re-shaping (§5.3, §8).
    #[allow(clippy::too_many_arguments)]
    pub fn shape_text(
        &mut self,
        layout_key: u64,
        text: &str,
        font_size_logical: f32,
        max_width_logical: Option<f32>,
        bold: bool,
        monospace: bool,
        scale_factor: f32,
    ) -> &CachedTextLayout {
        let scale = primat_gpu::clamp_scale_factor_f32(scale_factor);
        let full_key = layout_key ^ (scale.to_bits() as u64).rotate_left(17);
        self.layout_clock = self.layout_clock.wrapping_add(1);
        let tick = self.layout_clock;
        if let Some(entry) = self.layout_cache.get_mut(&full_key) {
            entry.last_used_tick = tick;
            self.layout_cache_hits += 1;
            return &self.layout_cache.get(&full_key).unwrap().layout;
        }

        if self.layout_cache.len() >= self.max_layouts {
            self.evict_oldest_layouts();
        }

        let font_px = (font_size_logical * scale).max(6.0);
        let line_h_px = (font_px * 1.32).ceil();
        let metrics = Metrics::new(font_px, line_h_px);
        let mut buffer = match self.scratch_buffer.take() {
            Some(mut b) => {
                b.set_metrics(metrics);
                b
            }
            None => Buffer::new(&mut self.font_system, metrics),
        };
        let wrap_w = max_width_logical.map(|w| (w * scale).max(1.0));
        buffer.set_wrap(if wrap_w.is_some() {
            Wrap::WordOrGlyph
        } else {
            Wrap::None
        });
        buffer.set_size(wrap_w, None);

        let family = if monospace {
            Family::Monospace
        } else {
            Family::SansSerif
        };
        let mut attrs = Attrs::new().family(family);
        if bold && !monospace {
            attrs = attrs.weight(Weight::SEMIBOLD);
        }
        buffer.set_text(text, &attrs, Shaping::Advanced, None);
        buffer.shape_until_scroll(&mut self.font_system, false);

        let mut glyphs = Vec::new();
        let mut max_x_px = 0.0f32;
        let mut max_y_px = line_h_px;
        let mut line_count = 0usize;

        for run in buffer.layout_runs() {
            line_count = line_count.max(run.line_i + 1);
            max_x_px = max_x_px.max(run.line_w);
            max_y_px = max_y_px.max(run.line_top + run.line_height);
            for g in run.glyphs.iter() {
                let physical = g.physical((0.0, 0.0), 1.0);
                glyphs.push(PositionedGlyph {
                    cache_key: physical.cache_key,
                    x_px: physical.x as f32,
                    y_px: physical.y as f32,
                    advance_x_px: g.x,
                    w_px: g.w,
                    line_y_px: run.line_y,
                    start_byte: g.start,
                    end_byte: g.end,
                    is_rtl: g.level.is_rtl(),
                });
            }
        }
        self.scratch_buffer = Some(buffer);

        let layout = CachedTextLayout {
            width_logical: max_x_px / scale,
            height_logical: max_y_px / scale,
            line_count: line_count.max(1),
            glyphs,
            scale_factor: scale,
        };
        self.shaping_count += 1;
        self.layout_cache.insert(
            full_key,
            CachedLayoutEntry {
                layout,
                last_used_tick: tick,
            },
        );
        &self.layout_cache.get(&full_key).unwrap().layout
    }

    /// Measures text bounds in logical points using the unified layout cache (§5.3).
    #[allow(clippy::too_many_arguments)]
    pub fn measure_text(
        &mut self,
        layout_key: u64,
        text: &str,
        font_size_logical: f32,
        max_width_logical: Option<f32>,
        bold: bool,
        monospace: bool,
        scale_factor: f32,
    ) -> (f32, f32) {
        let layout = self.shape_text(
            layout_key,
            text,
            font_size_logical,
            max_width_logical,
            bold,
            monospace,
            scale_factor,
        );
        (layout.width_logical, layout.height_logical)
    }

    /// Resolves a glyph in the atlas, rasterizing via Swash and staging a transactional dirty-rect upload on cache miss.
    pub fn resolve_glyph_transactional(
        &mut self,
        cache_key: CacheKey,
        active_tx: Option<(TransactionId, SubmissionSerial)>,
        current_serial: SubmissionSerial,
        completed_serial: SubmissionSerial,
    ) -> Option<AtlasGlyphEntry> {
        if let Some(entry) = self.glyph_entries.get_mut(&cache_key) {
            if let Some((tx_id, ser)) = active_tx {
                if let Some((prev_tx, prev_ser)) = entry.pending_used_tx
                    && prev_tx != tx_id
                {
                    entry.last_used_serial = entry.last_used_serial.max(prev_ser);
                }
                entry.pending_used_tx = Some((tx_id, ser));
            } else {
                entry.last_used_serial = entry.last_used_serial.max(current_serial);
            }
            return Some(*entry);
        }

        let image = self
            .swash_cache
            .get_image(&mut self.font_system, cache_key)
            .as_ref()?
            .clone();
        let w = image.placement.width;
        let h = image.placement.height;
        if w == 0 || h == 0 {
            return None;
        }

        let is_color = matches!(image.content, SwashContent::Color);
        let pad = 1i32;
        let req_size = size2(w as i32 + pad * 2, h as i32 + pad * 2);

        let alloc = if is_color {
            self.color_allocator.allocate(req_size).or_else(|| {
                self.evict_completed_glyphs(true, completed_serial);
                self.color_allocator.allocate(req_size)
            })?
        } else {
            self.mask_allocator.allocate(req_size).or_else(|| {
                self.evict_completed_glyphs(false, completed_serial);
                self.mask_allocator.allocate(req_size)
            })?
        };

        let region = TextureRegion {
            x: (alloc.rectangle.min.x + pad) as u32,
            y: (alloc.rectangle.min.y + pad) as u32,
            width: w,
            height: h,
        };

        let (bytes_per_row, data) = match image.content {
            SwashContent::Mask => (w, image.data),
            SwashContent::Color => (w * 4, image.data),
            SwashContent::SubpixelMask => {
                // Convert RGB subpixel coverage into smooth luma grayscale coverage
                let mut mono = Vec::with_capacity((w * h) as usize);
                for px in image.data.as_chunks::<3>().0 {
                    let avg = ((px[0] as u16 + px[1] as u16 + px[2] as u16) / 3) as u8;
                    mono.push(avg);
                }
                (w, mono)
            }
        };

        self.atlas_upload_bytes_total += data.len() as u64;
        self.rasterized_glyph_count += 1;
        self.staged_uploads.push(StagedGlyphUpload {
            cache_key,
            upload: AtlasDirtyUpload {
                is_color,
                region,
                bytes_per_row,
                data,
            },
            state: StagedGlyphState::Pending,
        });

        let entry = AtlasGlyphEntry {
            alloc_id: alloc.id,
            atlas_rect: region,
            placement_left: image.placement.left,
            placement_top: image.placement.top,
            is_color,
            last_used_serial: if active_tx.is_some() {
                SubmissionSerial(0)
            } else {
                current_serial
            },
            pending_used_tx: active_tx,
        };
        self.glyph_entries.insert(cache_key, entry);
        Some(entry)
    }

    /// Resolves a glyph in standalone non-transactional mode.
    pub fn resolve_glyph(
        &mut self,
        cache_key: CacheKey,
        current_serial: SubmissionSerial,
        completed_serial: SubmissionSerial,
    ) -> Option<AtlasGlyphEntry> {
        self.resolve_glyph_transactional(cache_key, None, current_serial, completed_serial)
    }

    fn evict_completed_glyphs(&mut self, color: bool, completed_serial: SubmissionSerial) {
        let mut to_evict: Vec<(CacheKey, AllocId, SubmissionSerial)> = self
            .glyph_entries
            .iter()
            .filter(|(k, e)| {
                e.is_color == color
                    && e.pending_used_tx.is_none()
                    && e.last_used_serial <= completed_serial
                    && !self.staged_uploads.iter().any(|u| &u.cache_key == *k)
            })
            .map(|(&k, e)| (k, e.alloc_id, e.last_used_serial))
            .collect();
        to_evict.sort_by_key(|(_, _, s)| *s);
        let evict_count = (to_evict.len() / 3).max(16).min(to_evict.len());
        for (k, alloc_id, _) in to_evict.into_iter().take(evict_count) {
            self.glyph_entries.remove(&k);
            if color {
                self.color_allocator.deallocate(alloc_id);
            } else {
                self.mask_allocator.deallocate(alloc_id);
            }
        }
    }

    /// Returns all currently `Pending` uploads without removing their CPU backup bytes,
    /// so cancelled frames automatically retry them on the next transaction.
    pub fn collect_pending_uploads(&self) -> Vec<AtlasDirtyUpload> {
        self.staged_uploads
            .iter()
            .filter(|u| u.state == StagedGlyphState::Pending)
            .map(|u| u.upload.clone())
            .collect()
    }

    /// Marks all `Pending` uploads as encoded into `(tx_id, serial)` after command-buffer blit encoding succeeds.
    pub fn mark_uploads_encoded(&mut self, tx_id: TransactionId, serial: SubmissionSerial) {
        for item in &mut self.staged_uploads {
            if item.state == StagedGlyphState::Pending {
                item.state = StagedGlyphState::Encoded { tx_id, serial };
            }
        }
    }

    /// Drains `Pending` uploads in standalone CPU-only tests where no `FrameSlotRing` is active.
    pub fn take_pending_uploads(&mut self) -> Vec<AtlasDirtyUpload> {
        let mut out = Vec::new();
        self.staged_uploads.retain(|item| {
            if item.state == StagedGlyphState::Pending {
                out.push(item.upload.clone());
                false
            } else {
                true
            }
        });
        out
    }

    pub fn reset(&mut self) {
        self.layout_cache.clear();
        self.glyph_entries.clear();
        self.staged_uploads.clear();
        self.mask_allocator = BucketedAtlasAllocator::new(size2(
            self.mask_atlas_extent.width as i32,
            self.mask_atlas_extent.height as i32,
        ));
        self.color_allocator = BucketedAtlasAllocator::new(size2(
            self.color_atlas_extent.width as i32,
            self.color_atlas_extent.height as i32,
        ));
    }

    /// Computes normalized UV rectangle inside the mask or color atlas for `entry`.
    #[inline]
    pub fn atlas_uv(&self, entry: &AtlasGlyphEntry) -> Rect {
        let ext = if entry.is_color {
            self.color_atlas_extent
        } else {
            self.mask_atlas_extent
        };
        let inv_w = 1.0 / ext.width.max(1) as f32;
        let inv_h = 1.0 / ext.height.max(1) as f32;
        Rect::new(
            entry.atlas_rect.x as f32 * inv_w,
            entry.atlas_rect.y as f32 * inv_h,
            entry.atlas_rect.width as f32 * inv_w,
            entry.atlas_rect.height as f32 * inv_h,
        )
    }
}
