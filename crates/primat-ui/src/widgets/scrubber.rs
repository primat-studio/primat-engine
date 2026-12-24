use accesskit::{Action, Role};
use primat_gpu::Rect;
use primat_render2d::{ClipRegion, Color, CornerRadii, Paint, PaintChunk, PaintChunkId, PaintOp};

use crate::component::{
    Component, Constraints, Dirty, EventCx, Handled, LayoutCx, PaintCx, Size, WidgetId,
};
use crate::input::{
    GestureId, HostEditCommand, KeyCode, OpaqueEditTarget, PointerButton, RoutedEvent, UiEvent,
};
use crate::layout::centered_text_y;
use crate::semantics::SemanticNodeDesc;

use super::text_input::{TextInput, TextInputAction};
use super::theme::UiTheme;

#[derive(Debug, Clone, PartialEq)]
pub struct ScrubberSpec<T = OpaqueEditTarget> {
    pub label: String,
    pub unit_suffix: String,
    pub min: f32,
    pub max: f32,
    pub default_value: f32,
    pub step: f32,
    pub target: T,
    pub has_override: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ScrubberProps<T = OpaqueEditTarget> {
    pub spec: ScrubberSpec<T>,
    pub value: f32,
    pub clip_rect: Rect,
}

#[derive(Debug, Clone)]
pub struct Scrubber<T = OpaqueEditTarget> {
    pub id: WidgetId,
    pub rect: Rect,
    pub clip_rect: Rect,
    pub spec: ScrubberSpec<T>,
    pub value: f32,
    pub hovered: bool,
    pub dragging: bool,
    pub focused: bool,
    pub active_gesture: Option<GestureId>,
    drag_start_x: f32,
    drag_start_value: f32,
    pub inline_edit: Option<TextInput>,
    local_gesture_seq: u64,
}

impl<T: Copy> Scrubber<T> {
    pub fn new(id: WidgetId, spec: ScrubberSpec<T>, initial_value: f32) -> Self {
        let clamped = initial_value.clamp(spec.min, spec.max);
        Self {
            id,
            rect: Rect::ZERO,
            clip_rect: Rect::ZERO,
            spec,
            value: clamped,
            hovered: false,
            dragging: false,
            focused: false,
            active_gesture: None,
            drag_start_x: 0.0,
            drag_start_value: clamped,
            inline_edit: None,
            local_gesture_seq: 1,
        }
    }

    pub fn set_value_external(&mut self, value: f32) -> Dirty {
        let clamped = value.clamp(self.spec.min, self.spec.max);
        if (self.value - clamped).abs() > 1e-5 && !self.dragging && self.inline_edit.is_none() {
            self.value = clamped;
            Dirty::PAINT_AND_SEMANTICS
        } else {
            Dirty::NONE
        }
    }

    pub fn set_hovered(&mut self, hovered: bool) -> Dirty {
        if self.hovered != hovered {
            self.hovered = hovered;
            Dirty::PAINT_AND_SEMANTICS
        } else {
            Dirty::NONE
        }
    }

    /// Updates keyboard focus state; if focus is lost while an inline numeric editor is open,
    /// finalizes (`Commit` if valid number, else `Cancel`) and closes the inline editor cleanly!
    pub fn set_focused(&mut self, focused: bool, cx: &mut EventCx<HostEditCommand<T>>) -> Dirty {
        let mut dirty = Dirty::NONE;
        if self.focused != focused {
            self.focused = focused;
            dirty = Dirty::PAINT_AND_SEMANTICS;
        }
        if !focused && let Some(editor) = self.inline_edit.take() {
            self.finalize_inline_edit_text(&editor.text, cx);
            dirty = Dirty::PAINT_AND_SEMANTICS;
        }
        cx.mark(dirty);
        dirty
    }

    fn finalize_inline_edit_text(&mut self, raw: &str, cx: &mut EventCx<HostEditCommand<T>>) {
        if let Ok(parsed) = raw.trim().replace(',', ".").parse::<f32>()
            && parsed.is_finite()
        {
            let clamped = parsed.clamp(self.spec.min, self.spec.max);
            self.value = clamped;
            if let Some(g) = self.active_gesture.take() {
                cx.emit(HostEditCommand::Preview {
                    gesture: g,
                    value: clamped,
                });
                cx.emit(HostEditCommand::Commit { gesture: g });
            }
        } else {
            self.value = self.drag_start_value;
            if let Some(g) = self.active_gesture.take() {
                cx.emit(HostEditCommand::Cancel { gesture: g });
            }
        }
    }

    pub fn is_inline_editing(&self) -> bool {
        self.inline_edit.is_some()
    }

    pub fn semantic_node(&self) -> SemanticNodeDesc {
        SemanticNodeDesc {
            id: self.id,
            role: Role::Slider,
            label: self.spec.label.clone(),
            bounds: self.rect,
            value: Some(format!("{:.1}{}", self.value, self.spec.unit_suffix)),
            numeric_value: Some(self.value as f64),
            min_value: Some(self.spec.min as f64),
            max_value: Some(self.spec.max as f64),
            disabled: false,
            actions: vec![
                Action::Focus,
                Action::Increment,
                Action::Decrement,
                Action::SetValue,
            ],
        }
    }

    /// Handles pointer/keyboard/IME input, producing exact `HostEditCommand<T>` lifecycle events (§6.2).
    pub fn handle_event(
        &mut self,
        ev: &UiEvent,
        alloc_gesture: &mut dyn FnMut() -> GestureId,
        cx: &mut EventCx<HostEditCommand<T>>,
    ) -> Handled {
        // Inline numeric text entry mode shares the exact same HostEditCommand contract!
        if let Some(mut editor) = self.inline_edit.take() {
            // Clicking outside `self.rect` commits/cancels the inline edit and closes it cleanly!
            if let UiEvent::PointerDown { x, y, .. } = ev
                && !self.rect.contains(*x, *y)
            {
                self.finalize_inline_edit_text(&editor.text, cx);
                self.focused = false;
                cx.clear_focus = true;
                cx.mark(Dirty::PAINT_AND_SEMANTICS);
                return Handled::Ignored;
            }
            if matches!(
                ev,
                UiEvent::KeyDown {
                    key: KeyCode::Tab,
                    ..
                }
            ) {
                self.finalize_inline_edit_text(&editor.text, cx);
                self.focused = false;
                cx.mark(Dirty::PAINT_AND_SEMANTICS);
                return Handled::Ignored;
            }

            let mut text_cx = EventCx::<TextInputAction>::default();
            let handled = editor.handle_event(ev, &mut text_cx);
            cx.dirty = cx.dirty.union(text_cx.dirty);
            cx.clipboard_write = text_cx.clipboard_write;
            if text_cx.request_capture.is_some() {
                cx.request_capture = Some(self.id);
            }
            if text_cx.release_capture {
                cx.release_capture = true;
            }
            let mut keep_open = true;
            let mut finalized = false;
            for act in text_cx.actions {
                match act {
                    TextInputAction::Changed(s) => {
                        if let Ok(parsed) = s.trim().replace(',', ".").parse::<f32>()
                            && parsed.is_finite()
                        {
                            let clamped = parsed.clamp(self.spec.min, self.spec.max);
                            self.value = clamped;
                            if let Some(g) = self.active_gesture {
                                cx.emit(HostEditCommand::Preview {
                                    gesture: g,
                                    value: clamped,
                                });
                            }
                        }
                    }
                    TextInputAction::Submitted(s) => {
                        keep_open = false;
                        finalized = true;
                        self.finalize_inline_edit_text(&s, cx);
                        cx.clear_focus = true;
                    }
                    TextInputAction::Cancelled => {
                        keep_open = false;
                        finalized = true;
                        self.value = self.drag_start_value;
                        if let Some(g) = self.active_gesture.take() {
                            cx.emit(HostEditCommand::Cancel { gesture: g });
                        }
                        cx.clear_focus = true;
                    }
                }
            }
            if keep_open && editor.focused {
                self.inline_edit = Some(editor);
            } else if !finalized {
                // Focus lost via WindowFocus(false) or PointerCancel -> finalize cleanly!
                self.finalize_inline_edit_text(&editor.text, cx);
                self.focused = false;
                cx.clear_focus = true;
                cx.mark(Dirty::PAINT_AND_SEMANTICS);
            }
            return handled;
        }

        match ev {
            UiEvent::PointerDown {
                x,
                button: PointerButton::Left,
                click_count,
                ..
            } => {
                let g = alloc_gesture();
                self.active_gesture = Some(g);
                self.drag_start_x = *x;
                self.drag_start_value = self.value;
                self.focused = true;
                cx.emit(HostEditCommand::BeginEdit {
                    target: self.spec.target,
                    gesture: g,
                    baseline_value: self.value,
                });

                if *click_count >= 2 {
                    // Double-click enters inline numeric editing
                    let mut ti = TextInput::new(self.id.child(999), "");
                    ti.rect = self.rect;
                    ti.set_text(format!("{:.2}", self.value));
                    ti.select_all();
                    ti.focused = true;
                    self.inline_edit = Some(ti);
                    cx.request_focus = Some(self.id);
                    cx.wants_ime = Some(self.rect);
                    cx.mark(Dirty::PAINT_AND_SEMANTICS);
                } else {
                    self.dragging = true;
                    cx.request_capture = Some(self.id);
                    cx.request_focus = Some(self.id);
                    cx.mark(Dirty::PAINT_AND_SEMANTICS);
                }
                Handled::Consumed
            }
            UiEvent::PointerMove { x, mods, .. } if self.dragging => {
                let span = (self.spec.max - self.spec.min).max(1e-4);
                let px_width = self.rect.width.max(120.0);
                let sensitivity = if mods.shift { 0.12 } else { 1.0 };
                let delta_val = ((*x - self.drag_start_x) / px_width) * span * sensitivity;
                let new_val = (self.drag_start_value + delta_val).clamp(self.spec.min, self.spec.max);
                if (new_val - self.value).abs() > 1e-5 {
                    self.value = new_val;
                    if let Some(g) = self.active_gesture {
                        cx.emit(HostEditCommand::Preview {
                            gesture: g,
                            value: new_val,
                        });
                    }
                    cx.mark(Dirty::PAINT_AND_SEMANTICS);
                }
                Handled::Consumed
            }
            UiEvent::PointerUp {
                button: PointerButton::Left,
                ..
            } if self.dragging => {
                self.dragging = false;
                cx.release_capture = true;
                if let Some(g) = self.active_gesture.take() {
                    cx.emit(HostEditCommand::Commit { gesture: g });
                }
                cx.mark(Dirty::PAINT_AND_SEMANTICS);
                Handled::Consumed
            }
            UiEvent::KeyDown {
                key: KeyCode::Escape,
                ..
            } if self.dragging => {
                self.dragging = false;
                self.value = self.drag_start_value;
                cx.release_capture = true;
                if let Some(g) = self.active_gesture.take() {
                    cx.emit(HostEditCommand::Cancel { gesture: g });
                }
                cx.mark(Dirty::PAINT_AND_SEMANTICS);
                Handled::Consumed
            }
            UiEvent::PointerCancel | UiEvent::WindowFocus(false) if self.dragging => {
                self.dragging = false;
                self.value = self.drag_start_value;
                cx.release_capture = true;
                if let Some(g) = self.active_gesture.take() {
                    cx.emit(HostEditCommand::Cancel { gesture: g });
                }
                cx.mark(Dirty::PAINT_AND_SEMANTICS);
                Handled::Consumed
            }
            UiEvent::KeyDown { key, mods, .. } if self.focused => match key {
                KeyCode::ArrowLeft | KeyCode::ArrowRight => {
                    let dir = if matches!(key, KeyCode::ArrowRight) {
                        1.0
                    } else {
                        -1.0
                    };
                    let step = self.spec.step * if mods.shift { 0.1 } else { 1.0 };
                    let next = (self.value + dir * step).clamp(self.spec.min, self.spec.max);
                    if (next - self.value).abs() > 1e-6 {
                        let g = alloc_gesture();
                        cx.emit(HostEditCommand::BeginEdit {
                            target: self.spec.target,
                            gesture: g,
                            baseline_value: self.value,
                        });
                        self.value = next;
                        cx.emit(HostEditCommand::Preview {
                            gesture: g,
                            value: next,
                        });
                        cx.emit(HostEditCommand::Commit { gesture: g });
                        cx.mark(Dirty::PAINT_AND_SEMANTICS);
                    }
                    Handled::Consumed
                }
                KeyCode::Enter | KeyCode::NumpadEnter => {
                    let g = alloc_gesture();
                    self.active_gesture = Some(g);
                    self.drag_start_value = self.value;
                    cx.emit(HostEditCommand::BeginEdit {
                        target: self.spec.target,
                        gesture: g,
                        baseline_value: self.value,
                    });
                    let mut ti = TextInput::new(self.id.child(999), "");
                    ti.rect = self.rect;
                    ti.set_text(format!("{:.2}", self.value));
                    ti.select_all();
                    ti.focused = true;
                    self.inline_edit = Some(ti);
                    cx.wants_ime = Some(self.rect);
                    cx.mark(Dirty::PAINT_AND_SEMANTICS);
                    Handled::Consumed
                }
                _ => Handled::Ignored,
            },
            _ => Handled::Ignored,
        }
    }

    /// Paints the scrubber: visual elevation and inline editing both strictly respect `clip_rect` (Audit B11 & §6.2)!
    pub fn paint_into(
        &self,
        chunk: &mut PaintChunk,
        overlay_chunk: &mut PaintChunk,
        theme: &UiTheme,
    ) {
        if let Some(ref editor) = self.inline_edit {
            if !self.clip_rect.is_empty() {
                overlay_chunk.push(PaintOp::PushClip(ClipRegion::rect(self.clip_rect)));
            }
            editor.paint_into(overlay_chunk, theme);
            if !self.clip_rect.is_empty() {
                overlay_chunk.push(PaintOp::PopClip);
            }
            return;
        }

        let elevated = self.hovered || self.dragging;
        let target_chunk = if elevated { overlay_chunk } else { chunk };

        // Strictly apply parent scroll/panel clip even on the elevated overlay layer (Audit B11!)
        if !self.clip_rect.is_empty() {
            target_chunk.push(PaintOp::PushClip(ClipRegion::rect(self.clip_rect)));
        }

        let draw_rect = if elevated {
            Rect::new(
                self.rect.x - 2.0,
                self.rect.y - 2.0,
                self.rect.width + 4.0,
                self.rect.height + 4.0,
            )
        } else {
            self.rect
        };

        if elevated {
            target_chunk.push(PaintOp::RectShadow {
                rect: draw_rect,
                radii: CornerRadii::uniform(6.0),
                color: Color::rgba(0.0, 0.0, 0.0, 0.45),
                sigma: 4.5,
                offset: [0.0, 2.0],
            });
        }

        let bg = if self.dragging {
            Color::from_rgba8(32, 42, 62, 255)
        } else if self.hovered {
            theme.bg_surface_hover
        } else {
            theme.bg_surface
        };
        let border = if self.dragging || self.focused {
            Some(theme.border_focus)
        } else {
            Some(theme.border_subtle)
        };
        target_chunk.rounded_rect(draw_rect, CornerRadii::uniform(6.0), bg, 1.0, border);

        // Progress fill bar clipped to pill interior
        let t = ((self.value - self.spec.min) / (self.spec.max - self.spec.min).max(1e-5))
            .clamp(0.0, 1.0);
        if t > 0.002 {
            target_chunk.rounded_rect(
                Rect::new(
                    draw_rect.x + 1.0,
                    draw_rect.y + 1.0,
                    (draw_rect.width - 2.0) * t,
                    (draw_rect.height - 2.0).max(1.0),
                ),
                CornerRadii::uniform(5.0),
                if self.dragging {
                    Color::from_rgba8(74, 134, 232, 130)
                } else {
                    Color::from_rgba8(64, 114, 204, 85)
                },
                0.0,
                None,
            );
        }

        // Override badge dot
        let mut label_x = draw_rect.x + 10.0;
        if self.spec.has_override {
            target_chunk.push(PaintOp::Ellipse {
                rect: Rect::new(label_x, draw_rect.y + (draw_rect.height - 6.0) * 0.5, 6.0, 6.0),
                paint: Paint::Solid(theme.override_dot),
                border_width: 0.0,
                border_color: None,
            });
            label_x += 10.0;
        }

        let text_y = centered_text_y(draw_rect, 11.5);
        target_chunk.text(
            label_x,
            text_y,
            self.spec.label.clone(),
            11.5,
            theme.text_primary,
            Some((draw_rect.width * 0.58).max(40.0)),
        );

        let val_str = format!("{:.1}{}", self.value, self.spec.unit_suffix);
        let val_w = val_str.len() as f32 * 7.2 + 8.0;
        target_chunk.text_styled(
            (draw_rect.max_x() - val_w).max(label_x + 40.0),
            text_y,
            val_str,
            11.5,
            if self.dragging {
                Color::WHITE
            } else {
                theme.text_muted
            },
            None,
            false,
            true,
        );

        if !self.clip_rect.is_empty() {
            target_chunk.push(PaintOp::PopClip);
        }
    }
}

impl<T: Copy + PartialEq> Component for Scrubber<T> {
    type Props = ScrubberProps<T>;
    type Action = HostEditCommand<T>;

    fn update(&mut self, props: &Self::Props) -> Dirty {
        let mut dirty = Dirty::NONE;
        if self.spec != props.spec {
            self.spec = props.spec.clone();
            dirty = Dirty::ALL;
        }
        if self.clip_rect != props.clip_rect {
            self.clip_rect = props.clip_rect;
            dirty = dirty.union(Dirty::PAINT);
        }
        dirty.union(self.set_value_external(props.value))
    }

    fn measure(&mut self, constraints: Constraints, cx: &mut LayoutCx) -> Size {
        cx.measure_calls += 1;
        let (lw, _) = cx.measure_text_width(&self.spec.label, 11.5, false);
        constraints.clamp(Size::new((lw + 92.0).max(160.0), 28.0))
    }

    fn arrange(&mut self, rect: Rect, cx: &mut LayoutCx) {
        if self.rect != rect {
            cx.arrange_calls += 1;
            self.rect = rect;
            if let Some(ref mut ed) = self.inline_edit {
                ed.rect = rect;
            }
        }
    }

    fn event(&mut self, routed: RoutedEvent, cx: &mut EventCx<Self::Action>) -> Handled {
        if !routed.is_focused
            && (self.focused || self.inline_edit.is_some())
            && !matches!(routed.event, UiEvent::PointerDown { .. })
        {
            self.set_focused(false, cx);
        } else if routed.is_focused {
            self.focused = true;
        }
        let mut seq = self.local_gesture_seq;
        let res = self.handle_event(
            &routed.event,
            &mut || {
                let id = GestureId(seq.max(1));
                seq = seq.wrapping_add(1).max(1);
                id
            },
            cx,
        );
        self.local_gesture_seq = seq;
        res
    }

    fn paint(&mut self, cx: &mut PaintCx) {
        let theme = cx.theme;
        if self.inline_edit.is_some() || self.hovered || self.dragging {
            let mut base_dummy = PaintChunk::new(PaintChunkId(self.id.0), 1, 10);
            let overlay = cx.chunk_mut(PaintChunkId(self.id.0 ^ 0x8000_0000), 1, 50);
            self.paint_into(&mut base_dummy, overlay, &theme);
        } else {
            let mut overlay_dummy = PaintChunk::new(PaintChunkId(self.id.0 ^ 0x8000_0000), 1, 50);
            let base = cx.chunk_mut(PaintChunkId(self.id.0), 1, 10);
            self.paint_into(base, &mut overlay_dummy, &theme);
        }
        cx.refresh_ops_telemetry();
    }
}
