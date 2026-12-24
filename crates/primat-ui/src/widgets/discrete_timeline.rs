use primat_gpu::Rect;
use primat_render2d::{Color, CornerRadii, Paint, PaintChunk, PaintChunkId, PaintOp};

use crate::component::{
    Component, Constraints, Dirty, EventCx, Handled, LayoutCx, PaintCx, Size, WidgetId,
};
use crate::input::{KeyCode, PointerButton, RoutedEvent, UiEvent};

use super::theme::UiTheme;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DiscreteTimelineSpec {
    pub min_step: u32,
    pub max_step: u32,
    pub major_step_interval: u32,
    pub track_padding: f32,
}

impl Default for DiscreteTimelineSpec {
    fn default() -> Self {
        Self {
            min_step: 0,
            max_step: 100,
            major_step_interval: 10,
            track_padding: 16.0,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct DiscreteTimelineProps {
    pub spec: DiscreteTimelineSpec,
    pub active_step: u32,
    pub marked_steps: Vec<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiscreteTimelineAction {
    StepChanged(u32),
    StepCommitted(u32),
}

#[derive(Debug, Clone)]
pub struct DiscreteTimeline {
    pub id: WidgetId,
    pub rect: Rect,
    pub spec: DiscreteTimelineSpec,
    pub active_step: u32,
    pub hovered_step: Option<u32>,
    pub dragging: bool,
    pub marked_steps: Vec<u32>,
}

impl DiscreteTimeline {
    pub fn new(id: WidgetId, spec: DiscreteTimelineSpec, initial_step: u32) -> Self {
        let min_s = spec.min_step;
        let max_s = spec.max_step.max(min_s);
        let norm_spec = DiscreteTimelineSpec {
            min_step: min_s,
            max_step: max_s,
            major_step_interval: spec.major_step_interval.max(1),
            track_padding: spec.track_padding.max(0.0),
        };
        Self {
            id,
            rect: Rect::ZERO,
            spec: norm_spec,
            active_step: initial_step.clamp(min_s, max_s),
            hovered_step: None,
            dragging: false,
            marked_steps: Vec::new(),
        }
    }

    pub fn step_from_x(&self, x: f32) -> u32 {
        let pad = self.spec.track_padding;
        let usable = (self.rect.width - pad * 2.0).max(1.0);
        let t = ((x - (self.rect.x + pad)) / usable).clamp(0.0, 1.0);
        let span = (self.spec.max_step - self.spec.min_step) as f32;
        self.spec.min_step + (t * span).round() as u32
    }

    pub fn x_for_step(&self, step: u32) -> f32 {
        let pad = self.spec.track_padding;
        let usable = (self.rect.width - pad * 2.0).max(1.0);
        let clamped = step.clamp(self.spec.min_step, self.spec.max_step);
        let span = (self.spec.max_step - self.spec.min_step).max(1) as f32;
        self.rect.x + pad + ((clamped - self.spec.min_step) as f32 / span) * usable
    }

    /// Emits all geometric shapes first (`TextureSourceBinding::None`) and all major-step glyph labels
    /// second (`TextureSourceBinding::GlyphMaskAtlas`) so the entire timeline compiles to 2 draw calls!
    pub fn paint_into(&self, chunk: &mut PaintChunk, theme: &UiTheme) {
        chunk.rounded_rect(
            self.rect,
            CornerRadii::uniform(8.0),
            theme.bg_panel,
            1.0,
            Some(theme.border_subtle),
        );

        let track_y = self.rect.y + self.rect.height * 0.56;
        let x0 = self.x_for_step(self.spec.min_step);
        let x1 = self.x_for_step(self.spec.max_step);
        chunk.solid_rect(
            Rect::new(x0, track_y - 1.0, (x1 - x0).max(1.0), 2.0),
            Color::from_rgba8(54, 60, 74, 255),
        );

        let major_interval = self.spec.major_step_interval.max(1);
        for step in self.spec.min_step..=self.spec.max_step {
            let tx = self.x_for_step(step);
            let is_major = (step - self.spec.min_step).is_multiple_of(major_interval)
                || step == self.spec.max_step;
            let is_marked = self.marked_steps.contains(&step);
            let h = if is_major { 10.0 } else { 5.0 };
            let col = if is_marked {
                theme.override_dot
            } else if is_major {
                Color::from_rgba8(130, 140, 160, 220)
            } else {
                Color::from_rgba8(66, 72, 86, 180)
            };
            chunk.solid_rect(Rect::new(tx - 0.5, track_y - h * 0.5, 1.2, h), col);
        }

        if let Some(hs) = self.hovered_step {
            let hx = self.x_for_step(hs);
            chunk.solid_rect(
                Rect::new(hx - 1.0, track_y - 9.0, 2.0, 18.0),
                theme.accent_soft,
            );
        }

        let ax = self.x_for_step(self.active_step);
        chunk.push(PaintOp::Ellipse {
            rect: Rect::new(ax - 6.0, track_y - 6.0, 12.0, 12.0),
            paint: Paint::Solid(theme.accent),
            border_width: 1.5,
            border_color: Some(Color::WHITE),
        });

        // Contiguous pass for major-step labels (`GlyphMaskAtlas`)
        for step in self.spec.min_step..=self.spec.max_step {
            let is_major = (step - self.spec.min_step).is_multiple_of(major_interval)
                || step == self.spec.max_step;
            if is_major {
                let tx = self.x_for_step(step);
                chunk.text_styled(
                    tx - 8.0,
                    self.rect.y + 5.0,
                    format!("{step}"),
                    9.5,
                    theme.text_muted,
                    None,
                    false,
                    true,
                );
            }
        }
    }
}

impl Component for DiscreteTimeline {
    type Props = DiscreteTimelineProps;
    type Action = DiscreteTimelineAction;

    fn update(&mut self, props: &Self::Props) -> Dirty {
        let mut dirty = Dirty::NONE;
        if self.spec != props.spec {
            self.spec = DiscreteTimelineSpec {
                min_step: props.spec.min_step,
                max_step: props.spec.max_step.max(props.spec.min_step),
                major_step_interval: props.spec.major_step_interval.max(1),
                track_padding: props.spec.track_padding.max(0.0),
            };
            dirty = Dirty::ALL;
        }
        if !self.dragging {
            let clamped = props.active_step.clamp(self.spec.min_step, self.spec.max_step);
            if self.active_step != clamped {
                self.active_step = clamped;
                dirty = dirty.union(Dirty::PAINT_AND_SEMANTICS);
            }
        }
        if self.marked_steps != props.marked_steps {
            self.marked_steps = props.marked_steps.clone();
            dirty = dirty.union(Dirty::PAINT);
        }
        dirty
    }

    fn measure(&mut self, constraints: Constraints, cx: &mut LayoutCx) -> Size {
        cx.measure_calls += 1;
        constraints.clamp(Size::new(320.0, 44.0))
    }

    fn arrange(&mut self, rect: Rect, cx: &mut LayoutCx) {
        if self.rect != rect {
            cx.arrange_calls += 1;
            self.rect = rect;
        }
    }

    fn event(&mut self, routed: RoutedEvent, cx: &mut EventCx<Self::Action>) -> Handled {
        match routed.event {
            UiEvent::PointerDown {
                x,
                button: PointerButton::Left,
                ..
            } => {
                self.dragging = true;
                let s = self.step_from_x(x);
                self.active_step = s;
                cx.request_capture = Some(self.id);
                cx.request_focus = Some(self.id);
                cx.emit(DiscreteTimelineAction::StepChanged(s));
                cx.mark(Dirty::PAINT_AND_SEMANTICS);
                Handled::Consumed
            }
            UiEvent::PointerMove { x, .. } => {
                let s = self.step_from_x(x);
                if self.dragging {
                    if s != self.active_step {
                        self.active_step = s;
                        cx.emit(DiscreteTimelineAction::StepChanged(s));
                        cx.mark(Dirty::PAINT_AND_SEMANTICS);
                    }
                    Handled::Consumed
                } else {
                    if self.hovered_step != Some(s) {
                        self.hovered_step = Some(s);
                        cx.mark(Dirty::PAINT);
                    }
                    Handled::Consumed
                }
            }
            UiEvent::PointerUp {
                button: PointerButton::Left,
                ..
            } if self.dragging => {
                self.dragging = false;
                cx.release_capture = true;
                cx.emit(DiscreteTimelineAction::StepCommitted(self.active_step));
                cx.mark(Dirty::PAINT_AND_SEMANTICS);
                Handled::Consumed
            }
            UiEvent::PointerCancel => {
                self.dragging = false;
                self.hovered_step = None;
                cx.release_capture = true;
                cx.mark(Dirty::PAINT);
                Handled::Consumed
            }
            UiEvent::KeyDown { key, .. } if routed.is_focused => match key {
                KeyCode::ArrowLeft => {
                    let next = self.active_step.saturating_sub(1).max(self.spec.min_step);
                    if next != self.active_step {
                        self.active_step = next;
                        cx.emit(DiscreteTimelineAction::StepChanged(next));
                        cx.emit(DiscreteTimelineAction::StepCommitted(next));
                        cx.mark(Dirty::PAINT_AND_SEMANTICS);
                    }
                    Handled::Consumed
                }
                KeyCode::ArrowRight => {
                    let next = (self.active_step + 1).min(self.spec.max_step);
                    if next != self.active_step {
                        self.active_step = next;
                        cx.emit(DiscreteTimelineAction::StepChanged(next));
                        cx.emit(DiscreteTimelineAction::StepCommitted(next));
                        cx.mark(Dirty::PAINT_AND_SEMANTICS);
                    }
                    Handled::Consumed
                }
                _ => Handled::Ignored,
            },
            _ => Handled::Ignored,
        }
    }

    fn paint(&mut self, cx: &mut PaintCx) {
        let theme = cx.theme;
        let chunk = cx.chunk_mut(PaintChunkId(self.id.0), 1, 10);
        self.paint_into(chunk, &theme);
        cx.refresh_ops_telemetry();
    }
}
