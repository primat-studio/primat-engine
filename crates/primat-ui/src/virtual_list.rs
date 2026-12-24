use std::collections::HashMap;
use std::hash::Hash;
use std::ops::Range;

use primat_gpu::Rect;
use primat_render2d::{ClipRegion, Color, CornerRadii, PaintChunk, PaintChunkId, PaintOp};

use crate::component::{
    Component, Constraints, Dirty, EventCx, Handled, LayoutCx, PaintCx, Size, WidgetId,
};
use crate::input::{EventRouter, HitEntry, KeyCode, PointerButton, RoutedEvent, UiEvent};
use crate::layout::ScrollViewportState;

#[derive(Debug, Clone, PartialEq)]
pub struct VirtualListProps<K: Copy + Eq + Hash> {
    pub keys: Vec<K>,
    pub row_height: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VirtualListAction<K> {
    Selected(K),
    Activated(K),
}

/// Virtualized fixed-row-height list supporting 10,000+ rows with O(visible + overscan)
/// layout/paint complexity, O(1) indexed key lookup, stable key focus & selection across
/// reorders, and non-interleaved batching (§6.1, §8 M2).
#[derive(Debug)]
pub struct VirtualList<K: Copy + Eq + Hash> {
    pub id: WidgetId,
    pub row_height: f32,
    pub overscan: usize,
    pub scroll: ScrollViewportState,
    pub selected_key: Option<K>,
    pub focused_key: Option<K>,
    pub hovered_key: Option<K>,
    pub last_rendered_rows: usize,
    key_index: HashMap<K, usize>,
    retained_keys: Vec<K>,
}

impl<K: Copy + Eq + Hash> VirtualList<K> {
    pub fn new(id: WidgetId, row_height: f32) -> Self {
        Self {
            id,
            row_height: row_height.max(16.0),
            overscan: 3,
            scroll: ScrollViewportState::default(),
            selected_key: None,
            focused_key: None,
            hovered_key: None,
            last_rendered_rows: 0,
            key_index: HashMap::new(),
            retained_keys: Vec::new(),
        }
    }

    pub fn set_bounds(&mut self, rect: Rect, total_items: usize) {
        self.scroll.viewport_rect = rect;
        self.scroll.content_height = total_items as f32 * self.row_height;
        self.scroll.clamp();
    }

    /// Computes `[start..end)` visible + overscan row index range in O(1).
    pub fn visible_range(&self, total_items: usize) -> Range<usize> {
        if total_items == 0 || self.scroll.viewport_rect.height <= 0.0 {
            return 0..0;
        }
        let first_vis = (self.scroll.scroll_y / self.row_height).floor().max(0.0) as usize;
        let vis_count = (self.scroll.viewport_rect.height / self.row_height).ceil() as usize + 1;
        let start = first_vis.saturating_sub(self.overscan);
        let end = (first_vis + vis_count + self.overscan).min(total_items);
        start..end
    }

    /// Returns logical rect of row `index` inside the scroll viewport.
    #[inline]
    pub fn row_rect(&self, index: usize) -> Rect {
        Rect::new(
            self.scroll.viewport_rect.x,
            self.scroll.viewport_rect.y + index as f32 * self.row_height - self.scroll.scroll_y,
            self.scroll.viewport_rect.width,
            self.row_height,
        )
    }

    fn ensure_key_index_synced(&mut self, keys: &[K]) {
        let matches_len = self.key_index.len() == keys.len();
        let probe_ok = matches_len
            && keys
                .first()
                .is_none_or(|k0| self.key_index.get(k0) == Some(&0))
            && keys.last().is_none_or(|kl| {
                self.key_index.get(kl) == Some(&(keys.len().saturating_sub(1)))
            });
        if !probe_ok {
            self.rebuild_key_index(keys);
        }
    }

    fn rebuild_key_index(&mut self, keys: &[K]) {
        self.key_index.clear();
        self.key_index.reserve(keys.len());
        for (i, &k) in keys.iter().enumerate() {
            self.key_index.insert(k, i);
        }
    }

    /// Returns the row index of `key` in `O(1)` using the retained key index map.
    #[inline]
    pub fn index_of_key(&mut self, keys: &[K], key: K) -> Option<usize> {
        self.ensure_key_index_synced(keys);
        self.key_index
            .get(&key)
            .copied()
            .filter(|&idx| keys.get(idx) == Some(&key))
            .or_else(|| {
                self.rebuild_key_index(keys);
                self.key_index.get(&key).copied()
            })
    }

    /// Moves focus by `delta` (`-1` or `+1`) across `keys` in `O(1)` and keeps focused row scrolled into view.
    pub fn move_focus(&mut self, keys: &[K], delta: isize) -> Option<K> {
        if keys.is_empty() {
            self.focused_key = None;
            return None;
        }
        let cur_idx = self
            .focused_key
            .or(self.selected_key)
            .and_then(|k| self.index_of_key(keys, k))
            .unwrap_or(0);
        let next_idx = (cur_idx as isize + delta).clamp(0, keys.len() as isize - 1) as usize;
        let next_key = keys[next_idx];
        self.focused_key = Some(next_key);
        self.selected_key = Some(next_key);
        self.scroll
            .ensure_visible(next_idx as f32 * self.row_height, self.row_height);
        Some(next_key)
    }

    /// Reconciles selection/focus after host data filtering or reordering, rebuilding the `O(1)`
    /// key lookup table in a single pass and preserving stable keys!
    pub fn reconcile_keys(&mut self, keys: &[K]) {
        self.rebuild_key_index(keys);
        self.scroll.content_height = keys.len() as f32 * self.row_height;
        if let Some(sel) = self.selected_key
            && !self.key_index.contains_key(&sel)
        {
            self.selected_key = None;
        }
        if let Some(foc) = self.focused_key {
            if let Some(&pos) = self.key_index.get(&foc) {
                self.scroll
                    .ensure_visible(pos as f32 * self.row_height, self.row_height);
            } else {
                self.focused_key = None;
            }
        }
        if let Some(hov) = self.hovered_key
            && !self.key_index.contains_key(&hov)
        {
            self.hovered_key = None;
        }
        self.scroll.clamp();
    }

    /// Registers hit targets and paints ONLY the visible + overscan slice (`O(visible)` even for 10,000+ rows!),
    /// grouping all row background shapes before row glyph runs so the entire list compiles to 2 draw calls!
    pub fn paint_and_register<FLabel>(
        &mut self,
        keys: &[K],
        label_for_idx: FLabel,
        chunk: &mut PaintChunk,
        router: &mut EventRouter,
        z_layer: i32,
    ) where
        FLabel: Fn(usize, K) -> String,
    {
        let vp = self.scroll.viewport_rect;
        self.scroll.content_height = keys.len() as f32 * self.row_height;
        self.scroll.clamp();

        // Container backdrop
        chunk.rounded_rect(
            vp,
            CornerRadii::uniform(6.0),
            Color::from_rgba8(18, 20, 26, 255),
            1.0,
            Some(Color::from_rgba8(42, 46, 56, 255)),
        );
        chunk.push(PaintOp::PushClip(ClipRegion::rounded(
            vp.expand(-1.0),
            CornerRadii::uniform(5.0),
        )));

        let range = self.visible_range(keys.len());
        self.last_rendered_rows = range.len();

        // Pass 1: Register hit regions & emit ALL non-overlapping row background rects (`TextureSourceBinding::None`)
        for idx in range.clone() {
            let key = keys[idx];
            let r = self.row_rect(idx);
            let row_wid = self.id.child(idx as u64);
            router.register_hit(HitEntry {
                id: row_wid,
                rect: r,
                clip: vp,
                z_layer,
                is_modal: false,
                accepts_focus: true,
            });

            let is_sel = self.selected_key == Some(key);
            let is_foc = self.focused_key == Some(key);
            let is_hov = self.hovered_key == Some(key);

            let bg = if is_sel {
                Color::from_rgba8(52, 82, 138, 220)
            } else if is_hov {
                Color::from_rgba8(32, 36, 46, 220)
            } else if idx % 2 == 0 {
                Color::from_rgba8(22, 24, 31, 255)
            } else {
                Color::from_rgba8(19, 21, 27, 255)
            };
            let border = is_foc.then_some(Color::from_rgba8(116, 174, 255, 255));
            chunk.rounded_rect(
                Rect::new(
                    r.x + 3.0,
                    r.y + 1.0,
                    (r.width - 6.0).max(0.0),
                    (r.height - 2.0).max(0.0),
                ),
                CornerRadii::uniform(4.0),
                bg,
                if is_foc { 1.0 } else { 0.0 },
                border,
            );
        }

        // Scrollbar thumb (`TextureSourceBinding::None`, merges with row backgrounds!)
        let max_s = self.scroll.max_scroll();
        if max_s > 0.0 && vp.height > 16.0 {
            let ratio = (vp.height / self.scroll.content_height.max(1.0)).clamp(0.08, 1.0);
            let thumb_h = (vp.height * ratio).max(18.0);
            let thumb_y = vp.y + (self.scroll.scroll_y / max_s) * (vp.height - thumb_h);
            chunk.rounded_rect(
                Rect::new(
                    vp.max_x() - 6.0,
                    thumb_y + 2.0,
                    4.0,
                    (thumb_h - 4.0).max(8.0),
                ),
                CornerRadii::uniform(2.0),
                Color::from_rgba8(96, 106, 126, 170),
                0.0,
                None,
            );
        }

        // Pass 2: Emit ALL row text labels (`TextureSourceBinding::GlyphMaskAtlas`) in one contiguous run!
        for idx in range {
            let key = keys[idx];
            let r = self.row_rect(idx);
            let is_sel = self.selected_key == Some(key);
            let text = label_for_idx(idx, key);
            chunk.text(
                r.x + 10.0,
                r.y + (r.height - 13.0) * 0.5,
                text,
                12.0,
                if is_sel {
                    Color::from_rgba8(245, 248, 255, 255)
                } else {
                    Color::from_rgba8(204, 210, 222, 255)
                },
                Some((r.width - 20.0).max(12.0)),
            );
        }

        chunk.push(PaintOp::PopClip);
    }
}

impl<K: Copy + Eq + Hash + std::fmt::Debug> Component for VirtualList<K> {
    type Props = VirtualListProps<K>;
    type Action = VirtualListAction<K>;

    fn update(&mut self, props: &Self::Props) -> Dirty {
        let mut dirty = Dirty::NONE;
        let new_rh = props.row_height.max(16.0);
        if (self.row_height - new_rh).abs() > 1e-4 {
            self.row_height = new_rh;
            dirty = Dirty::ALL;
        }
        if self.retained_keys != props.keys {
            self.retained_keys = props.keys.clone();
            self.reconcile_keys(&self.retained_keys.clone());
            dirty = dirty.union(Dirty::ARRANGE);
        }
        dirty
    }

    fn measure(&mut self, constraints: Constraints, cx: &mut LayoutCx) -> Size {
        cx.measure_calls += 1;
        let desired_h = (self.retained_keys.len() as f32 * self.row_height).clamp(64.0, 320.0);
        constraints.clamp(Size::new(240.0, desired_h))
    }

    fn arrange(&mut self, rect: Rect, cx: &mut LayoutCx) {
        if self.scroll.viewport_rect != rect {
            cx.arrange_calls += 1;
            let len = self.retained_keys.len();
            self.set_bounds(rect, len);
        }
    }

    fn event(&mut self, routed: RoutedEvent, cx: &mut EventCx<Self::Action>) -> Handled {
        let keys = self.retained_keys.clone();
        if keys.is_empty() {
            return Handled::Ignored;
        }
        match routed.event {
            UiEvent::Scroll { delta_y, .. } => {
                if self.scroll.scroll_by(delta_y) {
                    cx.mark(Dirty::ARRANGE);
                    Handled::Consumed
                } else {
                    Handled::Ignored
                }
            }
            UiEvent::PointerDown {
                y,
                button: PointerButton::Left,
                click_count,
                ..
            } => {
                let rel_y = y - self.scroll.viewport_rect.y + self.scroll.scroll_y;
                let idx = (rel_y / self.row_height).floor().max(0.0) as usize;
                if let Some(&key) = keys.get(idx) {
                    self.selected_key = Some(key);
                    self.focused_key = Some(key);
                    cx.request_focus = Some(self.id);
                    cx.emit(VirtualListAction::Selected(key));
                    if click_count >= 2 {
                        cx.emit(VirtualListAction::Activated(key));
                    }
                    cx.mark(Dirty::PAINT_AND_SEMANTICS);
                    Handled::Consumed
                } else {
                    Handled::Ignored
                }
            }
            UiEvent::KeyDown { key, .. } if routed.is_focused => match key {
                KeyCode::ArrowUp => {
                    if let Some(k) = self.move_focus(&keys, -1) {
                        cx.emit(VirtualListAction::Selected(k));
                        cx.mark(Dirty::PAINT_AND_SEMANTICS);
                    }
                    Handled::Consumed
                }
                KeyCode::ArrowDown => {
                    if let Some(k) = self.move_focus(&keys, 1) {
                        cx.emit(VirtualListAction::Selected(k));
                        cx.mark(Dirty::PAINT_AND_SEMANTICS);
                    }
                    Handled::Consumed
                }
                KeyCode::PageUp => {
                    let page = (self.scroll.viewport_rect.height / self.row_height)
                        .floor()
                        .max(1.0) as isize;
                    if let Some(k) = self.move_focus(&keys, -page) {
                        cx.emit(VirtualListAction::Selected(k));
                        cx.mark(Dirty::PAINT_AND_SEMANTICS);
                    }
                    Handled::Consumed
                }
                KeyCode::PageDown => {
                    let page = (self.scroll.viewport_rect.height / self.row_height)
                        .floor()
                        .max(1.0) as isize;
                    if let Some(k) = self.move_focus(&keys, page) {
                        cx.emit(VirtualListAction::Selected(k));
                        cx.mark(Dirty::PAINT_AND_SEMANTICS);
                    }
                    Handled::Consumed
                }
                KeyCode::Home => {
                    if let Some(&k) = keys.first() {
                        self.focused_key = Some(k);
                        self.selected_key = Some(k);
                        self.scroll.ensure_visible(0.0, self.row_height);
                        cx.emit(VirtualListAction::Selected(k));
                        cx.mark(Dirty::PAINT_AND_SEMANTICS);
                    }
                    Handled::Consumed
                }
                KeyCode::End => {
                    if let Some(&k) = keys.last() {
                        let last_idx = keys.len() - 1;
                        self.focused_key = Some(k);
                        self.selected_key = Some(k);
                        self.scroll
                            .ensure_visible(last_idx as f32 * self.row_height, self.row_height);
                        cx.emit(VirtualListAction::Selected(k));
                        cx.mark(Dirty::PAINT_AND_SEMANTICS);
                    }
                    Handled::Consumed
                }
                KeyCode::Enter => {
                    if let Some(k) = self.selected_key.or(self.focused_key) {
                        cx.emit(VirtualListAction::Activated(k));
                        Handled::Consumed
                    } else {
                        Handled::Ignored
                    }
                }
                _ => Handled::Ignored,
            },
            _ => Handled::Ignored,
        }
    }

    fn paint(&mut self, cx: &mut PaintCx) {
        let keys = self.retained_keys.clone();
        let mut dummy_router = EventRouter::default();
        let chunk = cx.chunk_mut(PaintChunkId(self.id.0), 1, 10);
        self.paint_and_register(
            &keys,
            |idx, k| format!("Row {idx} ({k:?})"),
            chunk,
            &mut dummy_router,
            10,
        );
        cx.refresh_ops_telemetry();
    }
}
