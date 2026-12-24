use primat_gpu::Rect;

/// Standard line-height ratio used by `cosmic-text` / `primat-render2d` for single-line UI labels.
pub const TEXT_LINE_HEIGHT_RATIO: f32 = 1.32;

/// Computes the exact top-Y coordinate that vertically centers a single line of text at `font_size`
/// inside `rect` (matching `primat-render2d`'s `1.32×` line-height box).
#[inline]
pub fn centered_text_y(rect: Rect, font_size: f32) -> f32 {
    rect.y + (rect.height - font_size * TEXT_LINE_HEIGHT_RATIO) * 0.5
}

/// Positions a rect of `(width, height)` at `x` vertically centered on `track_center_y`.
#[inline]
pub fn align_rect_to_track_center(x: f32, width: f32, height: f32, track_center_y: f32) -> Rect {
    Rect::new(x, track_center_y - height * 0.5, width, height)
}

/// Shared horizontal slider row geometry guaranteeing that the leading icon, horizontal track,
/// and optional trailing value box all share the exact same `track_rect` vertical centerline.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrackAlignedSliderRow {
    pub icon_rect: Rect,
    pub track_rect: Rect,
    pub trailing_rect: Option<Rect>,
}

impl TrackAlignedSliderRow {
    /// Builds a horizontal `[icon | track | optional trailing readout]` row centered on `track_center_y`.
    /// `trailing` is `Some((trailing_width, trailing_height, trailing_gap))`.
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        x: f32,
        total_width: f32,
        track_center_y: f32,
        icon_size: f32,
        icon_gap: f32,
        track_height: f32,
        trailing: Option<(f32, f32, f32)>,
    ) -> Self {
        let icon_rect = align_rect_to_track_center(x, icon_size, icon_size, track_center_y);
        let track_x = x + icon_size + icon_gap;
        let (track_w, trailing_rect) = if let Some((tw, th, tgap)) = trailing {
            let trk_w = (total_width - icon_size - icon_gap - tgap - tw).max(24.0);
            let trailing_x = track_x + trk_w + tgap;
            (
                trk_w,
                Some(align_rect_to_track_center(
                    trailing_x,
                    tw,
                    th,
                    track_center_y,
                )),
            )
        } else {
            ((total_width - icon_size - icon_gap).max(24.0), None)
        };
        let track_rect = align_rect_to_track_center(track_x, track_w, track_height, track_center_y);
        Self {
            icon_rect,
            track_rect,
            trailing_rect,
        }
    }
}

/// Horizontal flex/row distribution helper returning exact child rects.
pub fn layout_row(bounds: Rect, widths: &[f32], gap: f32) -> Vec<Rect> {
    let mut out = Vec::with_capacity(widths.len());
    let mut x = bounds.x;
    for &w in widths {
        out.push(Rect::new(x, bounds.y, w.max(0.0), bounds.height));
        x += w.max(0.0) + gap;
    }
    out
}

/// Vertical column distribution helper returning exact child rects.
pub fn layout_column(bounds: Rect, heights: &[f32], gap: f32) -> Vec<Rect> {
    let mut out = Vec::with_capacity(heights.len());
    let mut y = bounds.y;
    for &h in heights {
        out.push(Rect::new(bounds.x, y, bounds.width, h.max(0.0)));
        y += h.max(0.0) + gap;
    }
    out
}

/// Responsive grid distribution helper computing `(columns, cell_rects)`.
pub fn layout_grid(
    bounds: Rect,
    item_count: usize,
    min_cell_w: f32,
    cell_h: f32,
    gap: f32,
) -> (usize, Vec<Rect>) {
    let cols = (((bounds.width + gap) / (min_cell_w + gap)).floor() as usize).max(1);
    let cell_w = ((bounds.width - gap * (cols.saturating_sub(1) as f32)) / cols as f32).max(1.0);
    let mut out = Vec::with_capacity(item_count);
    for i in 0..item_count {
        let col = i % cols;
        let row = i / cols;
        out.push(Rect::new(
            bounds.x + col as f32 * (cell_w + gap),
            bounds.y + row as f32 * (cell_h + gap),
            cell_w,
            cell_h,
        ));
    }
    (cols, out)
}

/// Retained scroll viewport state tracking scroll offset, content height, and change detection.
#[derive(Debug, Clone, Copy, Default)]
pub struct ScrollViewportState {
    pub scroll_y: f32,
    pub content_height: f32,
    pub viewport_rect: Rect,
}

impl ScrollViewportState {
    pub fn max_scroll(&self) -> f32 {
        (self.content_height - self.viewport_rect.height).max(0.0)
    }

    pub fn scroll_by(&mut self, delta_y: f32) -> bool {
        let prev = self.scroll_y;
        self.scroll_y = (self.scroll_y - delta_y).clamp(0.0, self.max_scroll());
        (self.scroll_y - prev).abs() > 1e-4
    }

    pub fn clamp(&mut self) {
        self.scroll_y = self.scroll_y.clamp(0.0, self.max_scroll());
    }

    pub fn ensure_visible(&mut self, item_y: f32, item_h: f32) -> bool {
        let prev = self.scroll_y;
        if item_y < self.scroll_y {
            self.scroll_y = item_y;
        } else if item_y + item_h > self.scroll_y + self.viewport_rect.height {
            self.scroll_y = item_y + item_h - self.viewport_rect.height;
        }
        self.clamp();
        (self.scroll_y - prev).abs() > 1e-4
    }
}
