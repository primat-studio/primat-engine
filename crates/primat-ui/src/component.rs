use primat_gpu::Rect;
use primat_render2d::{PaintChunk, PaintChunkId, TextEngine};

/// Stable hierarchical widget identity within a window (§6.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct WidgetId(pub u64);

impl WidgetId {
    pub const ROOT: Self = Self(1);

    pub const fn new(raw: u64) -> Self {
        Self(if raw == 0 { 1 } else { raw })
    }

    pub fn from_label(label: &str) -> Self {
        let mut h = 0xcbf29ce484222325u64;
        for &b in label.as_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        Self::new(h)
    }

    pub const fn child(self, index: u64) -> Self {
        let x = self
            .0
            .wrapping_mul(0x9e3779b97f4a7c15)
            .wrapping_add(index.wrapping_add(1));
        Self::new(x ^ (x >> 27))
    }

    pub fn accesskit_id(self) -> accesskit::NodeId {
        accesskit::NodeId(self.0.max(1))
    }
}

/// Explicit granular invalidation mask distinguishing color/hover from layout geometry (§6.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Dirty {
    pub measure: bool,
    pub arrange: bool,
    pub paint: bool,
    pub hit: bool,
    pub semantics: bool,
}

impl Dirty {
    pub const NONE: Self = Self {
        measure: false,
        arrange: false,
        paint: false,
        hit: false,
        semantics: false,
    };

    pub const PAINT: Self = Self {
        measure: false,
        arrange: false,
        paint: true,
        hit: false,
        semantics: false,
    };

    pub const PAINT_AND_SEMANTICS: Self = Self {
        measure: false,
        arrange: false,
        paint: true,
        hit: false,
        semantics: true,
    };

    pub const ARRANGE: Self = Self {
        measure: false,
        arrange: true,
        paint: true,
        hit: true,
        semantics: true,
    };

    pub const ALL: Self = Self {
        measure: true,
        arrange: true,
        paint: true,
        hit: true,
        semantics: true,
    };

    #[inline]
    pub fn any(self) -> bool {
        self.measure || self.arrange || self.paint || self.hit || self.semantics
    }

    #[inline]
    pub fn union(self, other: Self) -> Self {
        Self {
            measure: self.measure || other.measure,
            arrange: self.arrange || other.arrange,
            paint: self.paint || other.paint,
            hit: self.hit || other.hit,
            semantics: self.semantics || other.semantics,
        }
    }
}

/// Logical 2D size returned by `Component::measure`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Size {
    pub width: f32,
    pub height: f32,
}

impl Size {
    pub const ZERO: Self = Self {
        width: 0.0,
        height: 0.0,
    };

    #[inline]
    pub const fn new(width: f32, height: f32) -> Self {
        Self { width, height }
    }
}

/// Min/max box layout constraints in logical points (§6.1).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Constraints {
    pub min_w: f32,
    pub max_w: f32,
    pub min_h: f32,
    pub max_h: f32,
}

impl Constraints {
    pub fn tight(width: f32, height: f32) -> Self {
        Self {
            min_w: width,
            max_w: width,
            min_h: height,
            max_h: height,
        }
    }

    pub fn loose(max_w: f32, max_h: f32) -> Self {
        Self {
            min_w: 0.0,
            max_w: max_w.max(0.0),
            min_h: 0.0,
            max_h: max_h.max(0.0),
        }
    }

    #[inline]
    pub fn clamp(self, size: Size) -> Size {
        Size {
            width: size.width.clamp(self.min_w, self.max_w.max(self.min_w)),
            height: size.height.clamp(self.min_h, self.max_h.max(self.min_h)),
        }
    }
}

/// Layout context measuring subtrees and tracking exact invalidation telemetry for §8 invariants.
pub struct LayoutCx<'a> {
    pub scale_factor: f32,
    pub text: Option<&'a mut TextEngine>,
    pub measure_calls: u64,
    pub arrange_calls: u64,
}

impl<'a> LayoutCx<'a> {
    pub fn new(scale_factor: f32, text: Option<&'a mut TextEngine>) -> Self {
        Self {
            scale_factor: primat_gpu::clamp_scale_factor_f32(scale_factor),
            text,
            measure_calls: 0,
            arrange_calls: 0,
        }
    }

    pub fn measure_text_width(&mut self, text: &str, font_size: f32, monospace: bool) -> (f32, f32) {
        if let Some(ref mut eng) = self.text {
            let key = primat_render2d::hash_text_layout_key(text, font_size, None, false, monospace);
            eng.measure_text(key, text, font_size, None, false, monospace, self.scale_factor)
        } else {
            (text.chars().count() as f32 * font_size * 0.56, font_size * 1.32)
        }
    }
}

/// Paint context recording into retained `PaintChunk`s.
pub struct PaintCx {
    pub chunks: Vec<PaintChunk>,
    pub active_clip: Rect,
    pub scale_factor: f32,
    pub theme: crate::widgets::UiTheme,
    pub paint_ops_emitted: u64,
}

impl PaintCx {
    pub fn new(viewport_rect: Rect, scale_factor: f32) -> Self {
        Self {
            chunks: Vec::with_capacity(16),
            active_clip: viewport_rect,
            scale_factor: primat_gpu::clamp_scale_factor_f32(scale_factor),
            theme: crate::widgets::UiTheme::default(),
            paint_ops_emitted: 0,
        }
    }

    pub fn with_theme(mut self, theme: crate::widgets::UiTheme) -> Self {
        self.theme = theme;
        self
    }

    pub fn refresh_ops_telemetry(&mut self) {
        self.paint_ops_emitted = self.chunks.iter().map(|c| c.ops.len() as u64).sum();
    }

    pub fn chunk_mut(&mut self, id: PaintChunkId, revision: u64, z_layer: i32) -> &mut PaintChunk {
        if let Some(pos) = self.chunks.iter().position(|c| c.id == id) {
            self.chunks[pos].revision = revision;
            self.chunks[pos].z_layer = z_layer;
            &mut self.chunks[pos]
        } else {
            self.chunks.push(PaintChunk::new(id, revision, z_layer));
            self.chunks.last_mut().unwrap()
        }
    }
}

/// Event handling outcome.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Handled {
    Ignored,
    Consumed,
}

impl Handled {
    #[inline]
    pub fn is_consumed(self) -> bool {
        matches!(self, Self::Consumed)
    }
}

/// Event dispatch context carrying typed actions and focus/capture requests.
pub struct EventCx<A> {
    pub actions: Vec<A>,
    pub dirty: Dirty,
    pub request_capture: Option<WidgetId>,
    pub release_capture: bool,
    pub request_focus: Option<WidgetId>,
    pub clear_focus: bool,
    pub wants_ime: Option<Rect>,
    pub clipboard_write: Option<String>,
}

impl<A> Default for EventCx<A> {
    fn default() -> Self {
        Self {
            actions: Vec::new(),
            dirty: Dirty::NONE,
            request_capture: None,
            release_capture: false,
            request_focus: None,
            clear_focus: false,
            wants_ime: None,
            clipboard_write: None,
        }
    }
}

impl<A> EventCx<A> {
    pub fn emit(&mut self, action: A) {
        self.actions.push(action);
    }

    pub fn mark(&mut self, dirty: Dirty) {
        self.dirty = self.dirty.union(dirty);
    }
}

/// Statically-typed UI component trait (§6.1 contract).
pub trait Component {
    type Props;
    type Action;

    fn update(&mut self, props: &Self::Props) -> Dirty;
    fn measure(&mut self, constraints: Constraints, cx: &mut LayoutCx) -> Size;
    fn arrange(&mut self, rect: Rect, cx: &mut LayoutCx);
    fn event(
        &mut self,
        event: crate::input::RoutedEvent,
        cx: &mut EventCx<Self::Action>,
    ) -> Handled;
    fn paint(&mut self, cx: &mut PaintCx);
}
