use std::cell::RefCell;

use accesskit::{Action, Role};
use primat_gpu::{Rect, clamp_scale_factor_f32};
use primat_render2d::{
    CachedTextLayout, ClipRegion, Color, CornerRadii, PaintChunk, PaintChunkId, PaintOp,
    TextEngine, hash_text_layout_key,
};

use crate::component::{
    Component, Constraints, Dirty, EventCx, Handled, LayoutCx, PaintCx, Size, WidgetId,
};
use crate::input::{ImeEvent, KeyCode, PointerButton, RoutedEvent, UiEvent};
use crate::layout::centered_text_y;
use crate::semantics::SemanticNodeDesc;

use super::theme::UiTheme;

thread_local! {
    static FALLBACK_TEXT_ENGINE: RefCell<Option<TextEngine>> = const { RefCell::new(None) };
}

fn shape_line_layout(
    text: &str,
    font_size: f32,
    monospace: bool,
    scale_factor: f32,
    external_engine: Option<&mut TextEngine>,
) -> CachedTextLayout {
    let scale = clamp_scale_factor_f32(scale_factor);
    let key = hash_text_layout_key(text, font_size, None, false, monospace);
    if let Some(eng) = external_engine {
        return eng
            .shape_text(key, text, font_size, None, false, monospace, scale)
            .clone();
    }
    FALLBACK_TEXT_ENGINE.with(|cell| {
        let mut borrow = cell.borrow_mut();
        let eng = borrow.get_or_insert_with(TextEngine::new);
        eng.shape_text(key, text, font_size, None, false, monospace, scale)
            .clone()
    })
}

#[derive(Debug, Clone, PartialEq)]
pub struct TextInputProps {
    pub text: String,
    pub placeholder: String,
    pub font_size: f32,
    pub monospace: bool,
    pub disabled: bool,
}

impl Default for TextInputProps {
    fn default() -> Self {
        Self {
            text: String::new(),
            placeholder: String::new(),
            font_size: 12.0,
            monospace: true,
            disabled: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum TextInputAction {
    Changed(String),
    Submitted(String),
    Cancelled,
}

#[derive(Debug, Clone)]
pub struct TextInput {
    pub id: WidgetId,
    pub rect: Rect,
    pub placeholder: String,
    pub text: String,
    pub caret_byte: usize,
    pub selection_anchor: Option<usize>,
    pub ime_preedit: Option<String>,
    pub focused: bool,
    pub hovered: bool,
    pub caret_visible: bool,
    pub font_size: f32,
    pub monospace: bool,
    pub disabled: bool,
    pub scroll_x: f32,
    dragging_selection: bool,
}

impl TextInput {
    pub fn new(id: WidgetId, placeholder: impl Into<String>) -> Self {
        Self {
            id,
            rect: Rect::ZERO,
            placeholder: placeholder.into(),
            text: String::new(),
            caret_byte: 0,
            selection_anchor: None,
            ime_preedit: None,
            focused: false,
            hovered: false,
            caret_visible: true,
            font_size: 12.0,
            monospace: true,
            disabled: false,
            scroll_x: 0.0,
            dragging_selection: false,
        }
    }

    pub fn set_text(&mut self, value: impl Into<String>) {
        self.text = value.into();
        self.caret_byte = self.text.len();
        self.selection_anchor = None;
        self.ime_preedit = None;
        self.ensure_caret_visible_internal(None, 1.0);
    }

    pub fn select_all(&mut self) {
        self.selection_anchor = Some(0);
        self.caret_byte = self.text.len();
        self.ensure_caret_visible_internal(None, 1.0);
    }

    pub fn selection_range(&self) -> Option<(usize, usize)> {
        let a = self.selection_anchor?;
        let lo = a.min(self.caret_byte).min(self.text.len());
        let hi = a.max(self.caret_byte).min(self.text.len());
        if lo == hi { None } else { Some((lo, hi)) }
    }

    fn delete_selection(&mut self) -> bool {
        if let Some((lo, hi)) = self.selection_range() {
            self.text.replace_range(lo..hi, "");
            self.caret_byte = lo;
            self.selection_anchor = None;
            true
        } else {
            false
        }
    }

    pub fn insert_str(&mut self, s: &str) {
        self.delete_selection();
        let idx = self.caret_byte.min(self.text.len());
        self.text.insert_str(idx, s);
        self.caret_byte = idx + s.len();
        self.ensure_caret_visible_internal(None, 1.0);
    }

    fn build_display_text(&self) -> (String, usize) {
        let caret_clamped = self.caret_byte.min(self.text.len());
        if let Some(ref pre) = self.ime_preedit
            && !pre.is_empty()
        {
            let mut combined = String::with_capacity(self.text.len() + pre.len());
            combined.push_str(&self.text[..caret_clamped]);
            combined.push_str(pre);
            combined.push_str(&self.text[caret_clamped..]);
            (combined, caret_clamped + pre.len())
        } else {
            (self.text.clone(), caret_clamped)
        }
    }

    fn ensure_caret_visible_internal(
        &mut self,
        external_engine: Option<&mut TextEngine>,
        scale_factor: f32,
    ) {
        if self.rect.width <= 16.0 {
            self.scroll_x = 0.0;
            return;
        }
        let usable_w = (self.rect.width - 16.0).max(8.0);
        let (disp, disp_caret) = self.build_display_text();
        let layout = shape_line_layout(
            &disp,
            self.font_size,
            self.monospace,
            scale_factor,
            external_engine,
        );
        let caret_x = layout.caret_x_logical(disp_caret);
        let max_scroll = (layout.width_logical - usable_w + 4.0).max(0.0);
        if caret_x < self.scroll_x {
            self.scroll_x = caret_x;
        } else if caret_x > self.scroll_x + usable_w - 2.0 {
            self.scroll_x = caret_x - (usable_w - 2.0);
        }
        self.scroll_x = self.scroll_x.clamp(0.0, max_scroll);
    }

    pub fn semantic_node(&self) -> SemanticNodeDesc {
        SemanticNodeDesc {
            id: self.id,
            role: Role::TextInput,
            label: self.placeholder.clone(),
            bounds: self.rect,
            value: Some(self.text.clone()),
            numeric_value: None,
            min_value: None,
            max_value: None,
            disabled: self.disabled,
            actions: if self.disabled {
                Vec::new()
            } else {
                vec![Action::Focus, Action::SetValue]
            },
        }
    }

    pub fn paint_into(&self, chunk: &mut PaintChunk, theme: &UiTheme) {
        self.paint_into_inner(chunk, theme, None, 1.0);
    }

    pub fn paint_into_with_text(
        &self,
        chunk: &mut PaintChunk,
        theme: &UiTheme,
        text_engine: &mut TextEngine,
        scale_factor: f32,
    ) {
        self.paint_into_inner(chunk, theme, Some(text_engine), scale_factor);
    }

    fn paint_into_inner(
        &self,
        chunk: &mut PaintChunk,
        theme: &UiTheme,
        external_engine: Option<&mut TextEngine>,
        scale_factor: f32,
    ) {
        let bg = if self.disabled {
            Color::from_rgba8(18, 20, 26, 175)
        } else if self.focused {
            Color::from_rgba8(20, 24, 34, 255)
        } else if self.hovered {
            theme.bg_surface_hover
        } else {
            theme.bg_surface
        };
        let border = if self.focused && !self.disabled {
            Some(theme.border_focus)
        } else {
            Some(theme.border_subtle)
        };
        chunk.rounded_rect(self.rect, CornerRadii::uniform(5.0), bg, 1.0, border);
        chunk.push(PaintOp::PushClip(ClipRegion::rounded(
            self.rect.expand(-2.0),
            CornerRadii::uniform(4.0),
        )));

        let (display_text, disp_caret_byte) = self.build_display_text();
        let fsz = self.font_size.max(8.0);
        let layout = shape_line_layout(
            &display_text,
            fsz,
            self.monospace,
            scale_factor,
            external_engine,
        );

        let tx = self.rect.x + 8.0 - self.scroll_x;
        let ty = centered_text_y(self.rect, fsz);

        // Selection highlight positioned via shaped glyph advances
        if self.focused
            && let Some((lo, hi)) = self.selection_range()
        {
            let x0 = tx + layout.caret_x_logical(lo);
            let x1 = tx + layout.caret_x_logical(hi);
            let left = x0.min(x1);
            let right = x0.max(x1);
            chunk.solid_rect(
                Rect::new(
                    left,
                    self.rect.y + 4.0,
                    (right - left).max(2.0),
                    (self.rect.height - 8.0).max(4.0),
                ),
                theme.accent_soft,
            );
        }

        if display_text.is_empty() {
            chunk.text(
                self.rect.x + 8.0,
                ty,
                self.placeholder.clone(),
                fsz,
                theme.text_muted,
                None,
            );
        } else {
            chunk.text_styled(
                tx,
                ty,
                display_text,
                fsz,
                if self.disabled {
                    theme.text_muted
                } else {
                    theme.text_primary
                },
                None,
                false,
                self.monospace,
            );
        }

        // IME preedit underline indicator positioned via shaped glyph advances
        if let Some(ref pre) = self.ime_preedit
            && !pre.is_empty()
        {
            let pre_start = self.caret_byte.min(self.text.len());
            let x0 = tx + layout.caret_x_logical(pre_start);
            let x1 = tx + layout.caret_x_logical(pre_start + pre.len());
            chunk.solid_rect(
                Rect::new(
                    x0.min(x1),
                    self.rect.max_y() - 5.0,
                    (x1 - x0).abs().max(6.0),
                    1.5,
                ),
                theme.accent,
            );
        }

        // Caret positioned via shaped glyph advances
        if self.focused && self.caret_visible && !self.disabled {
            let cx_px = tx + layout.caret_x_logical(disp_caret_byte);
            chunk.solid_rect(
                Rect::new(
                    cx_px,
                    self.rect.y + 5.0,
                    1.5,
                    (self.rect.height - 10.0).max(8.0),
                ),
                theme.border_focus,
            );
        }

        chunk.push(PaintOp::PopClip);
    }

    pub fn handle_event(&mut self, ev: &UiEvent, cx: &mut EventCx<TextInputAction>) -> Handled {
        self.handle_event_inner(ev, None, 1.0, cx)
    }

    pub fn handle_event_with_text(
        &mut self,
        ev: &UiEvent,
        text_engine: &mut TextEngine,
        scale_factor: f32,
        cx: &mut EventCx<TextInputAction>,
    ) -> Handled {
        self.handle_event_inner(ev, Some(text_engine), scale_factor, cx)
    }

    fn handle_event_inner(
        &mut self,
        ev: &UiEvent,
        mut external_engine: Option<&mut TextEngine>,
        scale_factor: f32,
        cx: &mut EventCx<TextInputAction>,
    ) -> Handled {
        if self.disabled {
            return Handled::Ignored;
        }
        match ev {
            UiEvent::PointerDown {
                x,
                button: PointerButton::Left,
                click_count,
                mods,
                ..
            } => {
                self.focused = true;
                self.caret_visible = true;
                cx.request_focus = Some(self.id);
                cx.wants_ime = Some(self.rect);
                if *click_count >= 2 {
                    self.select_all();
                    self.dragging_selection = false;
                } else {
                    let layout = shape_line_layout(
                        &self.text,
                        self.font_size,
                        self.monospace,
                        scale_factor,
                        external_engine.as_deref_mut(),
                    );
                    let local_x = (*x - (self.rect.x + 8.0)) + self.scroll_x;
                    let byte = layout.hit_test_byte_index(&self.text, local_x);
                    if mods.shift {
                        if self.selection_anchor.is_none() {
                            self.selection_anchor = Some(self.caret_byte);
                        }
                    } else {
                        self.selection_anchor = Some(byte);
                    }
                    self.caret_byte = byte;
                    self.dragging_selection = true;
                    cx.request_capture = Some(self.id);
                    self.ensure_caret_visible_internal(external_engine, scale_factor);
                }
                cx.mark(Dirty::PAINT_AND_SEMANTICS);
                Handled::Consumed
            }
            UiEvent::PointerMove { x, .. } if self.dragging_selection => {
                let layout = shape_line_layout(
                    &self.text,
                    self.font_size,
                    self.monospace,
                    scale_factor,
                    external_engine.as_deref_mut(),
                );
                let local_x = (*x - (self.rect.x + 8.0)) + self.scroll_x;
                let byte = layout.hit_test_byte_index(&self.text, local_x);
                if byte != self.caret_byte {
                    self.caret_byte = byte;
                    self.ensure_caret_visible_internal(external_engine, scale_factor);
                    cx.mark(Dirty::PAINT);
                }
                Handled::Consumed
            }
            UiEvent::PointerUp {
                button: PointerButton::Left,
                ..
            } if self.dragging_selection => {
                self.dragging_selection = false;
                if self.selection_anchor == Some(self.caret_byte) {
                    self.selection_anchor = None;
                }
                cx.release_capture = true;
                Handled::Consumed
            }
            UiEvent::Ime(ime) if self.focused => {
                match ime {
                    ImeEvent::Preedit { text, .. } => {
                        self.ime_preedit = if text.is_empty() {
                            None
                        } else {
                            Some(text.clone())
                        };
                    }
                    ImeEvent::Commit(committed) => {
                        self.ime_preedit = None;
                        self.insert_str(committed);
                        cx.emit(TextInputAction::Changed(self.text.clone()));
                    }
                    ImeEvent::Disabled => {
                        self.ime_preedit = None;
                    }
                    ImeEvent::Enabled => {}
                }
                self.ensure_caret_visible_internal(external_engine, scale_factor);
                cx.mark(Dirty::PAINT_AND_SEMANTICS);
                Handled::Consumed
            }
            UiEvent::Paste(s) if self.focused => {
                self.insert_str(s);
                self.ensure_caret_visible_internal(external_engine, scale_factor);
                cx.emit(TextInputAction::Changed(self.text.clone()));
                cx.mark(Dirty::PAINT_AND_SEMANTICS);
                Handled::Consumed
            }
            UiEvent::KeyDown { key, text, mods } if self.focused => {
                if mods.meta || mods.ctrl {
                    match key {
                        KeyCode::Char('a') | KeyCode::Char('A') => {
                            self.select_all();
                            cx.mark(Dirty::PAINT);
                            return Handled::Consumed;
                        }
                        KeyCode::Char('c') | KeyCode::Char('C') => {
                            if let Some((lo, hi)) = self.selection_range() {
                                cx.clipboard_write = Some(self.text[lo..hi].to_string());
                            }
                            return Handled::Consumed;
                        }
                        KeyCode::Char('x') | KeyCode::Char('X') => {
                            if let Some((lo, hi)) = self.selection_range() {
                                cx.clipboard_write = Some(self.text[lo..hi].to_string());
                                self.delete_selection();
                                self.ensure_caret_visible_internal(external_engine, scale_factor);
                                cx.emit(TextInputAction::Changed(self.text.clone()));
                                cx.mark(Dirty::PAINT_AND_SEMANTICS);
                            }
                            return Handled::Consumed;
                        }
                        _ => {}
                    }
                }
                match key {
                    KeyCode::Escape => {
                        self.ime_preedit = None;
                        self.focused = false;
                        self.dragging_selection = false;
                        cx.clear_focus = true;
                        cx.emit(TextInputAction::Cancelled);
                        cx.mark(Dirty::PAINT_AND_SEMANTICS);
                        Handled::Consumed
                    }
                    KeyCode::Enter | KeyCode::NumpadEnter => {
                        self.ime_preedit = None;
                        cx.emit(TextInputAction::Submitted(self.text.clone()));
                        cx.mark(Dirty::PAINT_AND_SEMANTICS);
                        Handled::Consumed
                    }
                    KeyCode::Backspace => {
                        if !self.delete_selection()
                            && self.caret_byte > 0
                            && let Some((prev_idx, _)) =
                                self.text[..self.caret_byte].char_indices().next_back()
                        {
                            self.text.replace_range(prev_idx..self.caret_byte, "");
                            self.caret_byte = prev_idx;
                        }
                        self.ensure_caret_visible_internal(external_engine, scale_factor);
                        cx.emit(TextInputAction::Changed(self.text.clone()));
                        cx.mark(Dirty::PAINT_AND_SEMANTICS);
                        Handled::Consumed
                    }
                    KeyCode::Delete => {
                        if !self.delete_selection()
                            && self.caret_byte < self.text.len()
                            && let Some((_, ch)) = self.text[self.caret_byte..].char_indices().next()
                        {
                            let end = self.caret_byte + ch.len_utf8();
                            self.text.replace_range(self.caret_byte..end, "");
                        }
                        self.ensure_caret_visible_internal(external_engine, scale_factor);
                        cx.emit(TextInputAction::Changed(self.text.clone()));
                        cx.mark(Dirty::PAINT_AND_SEMANTICS);
                        Handled::Consumed
                    }
                    KeyCode::ArrowLeft => {
                        if mods.shift && self.selection_anchor.is_none() {
                            self.selection_anchor = Some(self.caret_byte);
                        } else if !mods.shift {
                            if let Some((lo, _)) = self.selection_range() {
                                self.caret_byte = lo;
                                self.selection_anchor = None;
                                self.ensure_caret_visible_internal(external_engine, scale_factor);
                                cx.mark(Dirty::PAINT);
                                return Handled::Consumed;
                            }
                            self.selection_anchor = None;
                        }
                        if self.caret_byte > 0
                            && let Some((prev, _)) =
                                self.text[..self.caret_byte].char_indices().next_back()
                        {
                            self.caret_byte = prev;
                        }
                        self.ensure_caret_visible_internal(external_engine, scale_factor);
                        cx.mark(Dirty::PAINT);
                        Handled::Consumed
                    }
                    KeyCode::ArrowRight => {
                        if mods.shift && self.selection_anchor.is_none() {
                            self.selection_anchor = Some(self.caret_byte);
                        } else if !mods.shift {
                            if let Some((_, hi)) = self.selection_range() {
                                self.caret_byte = hi;
                                self.selection_anchor = None;
                                self.ensure_caret_visible_internal(external_engine, scale_factor);
                                cx.mark(Dirty::PAINT);
                                return Handled::Consumed;
                            }
                            self.selection_anchor = None;
                        }
                        if self.caret_byte < self.text.len()
                            && let Some((_, ch)) = self.text[self.caret_byte..].char_indices().next()
                        {
                            self.caret_byte += ch.len_utf8();
                        }
                        self.ensure_caret_visible_internal(external_engine, scale_factor);
                        cx.mark(Dirty::PAINT);
                        Handled::Consumed
                    }
                    KeyCode::Home => {
                        if mods.shift && self.selection_anchor.is_none() {
                            self.selection_anchor = Some(self.caret_byte);
                        } else if !mods.shift {
                            self.selection_anchor = None;
                        }
                        self.caret_byte = 0;
                        self.ensure_caret_visible_internal(external_engine, scale_factor);
                        cx.mark(Dirty::PAINT);
                        Handled::Consumed
                    }
                    KeyCode::End => {
                        if mods.shift && self.selection_anchor.is_none() {
                            self.selection_anchor = Some(self.caret_byte);
                        } else if !mods.shift {
                            self.selection_anchor = None;
                        }
                        self.caret_byte = self.text.len();
                        self.ensure_caret_visible_internal(external_engine, scale_factor);
                        cx.mark(Dirty::PAINT);
                        Handled::Consumed
                    }
                    _ => {
                        if !mods.ctrl
                            && !mods.meta
                            && let Some(t) = text
                            && !t.is_empty()
                            && t.chars().all(|c| !c.is_control())
                        {
                            self.delete_selection();
                            let idx = self.caret_byte.min(self.text.len());
                            self.text.insert_str(idx, t);
                            self.caret_byte = idx + t.len();
                            self.ensure_caret_visible_internal(external_engine, scale_factor);
                            cx.emit(TextInputAction::Changed(self.text.clone()));
                            cx.mark(Dirty::PAINT_AND_SEMANTICS);
                            Handled::Consumed
                        } else {
                            Handled::Ignored
                        }
                    }
                }
            }
            UiEvent::WindowFocus(false) | UiEvent::PointerCancel => {
                if self.dragging_selection {
                    self.dragging_selection = false;
                    cx.release_capture = true;
                }
                if self.focused {
                    self.ime_preedit = None;
                    self.focused = false;
                    cx.clear_focus = true;
                    cx.mark(Dirty::PAINT_AND_SEMANTICS);
                }
                Handled::Ignored
            }
            _ => Handled::Ignored,
        }
    }
}

impl Component for TextInput {
    type Props = TextInputProps;
    type Action = TextInputAction;

    fn update(&mut self, props: &Self::Props) -> Dirty {
        let mut dirty = Dirty::NONE;
        if self.placeholder != props.placeholder {
            self.placeholder = props.placeholder.clone();
            dirty = dirty.union(Dirty::PAINT_AND_SEMANTICS);
        }
        if (self.font_size - props.font_size).abs() > 1e-4 || self.monospace != props.monospace {
            self.font_size = props.font_size.max(8.0);
            self.monospace = props.monospace;
            dirty = Dirty::ALL;
        }
        if self.disabled != props.disabled {
            self.disabled = props.disabled;
            if self.disabled {
                self.focused = false;
                self.hovered = false;
                self.dragging_selection = false;
            }
            dirty = dirty.union(Dirty::PAINT_AND_SEMANTICS);
        }
        if !self.focused && self.text != props.text {
            self.set_text(props.text.clone());
            dirty = dirty.union(Dirty::PAINT_AND_SEMANTICS);
        }
        dirty
    }

    fn measure(&mut self, constraints: Constraints, cx: &mut LayoutCx) -> Size {
        cx.measure_calls += 1;
        let sample = if self.text.is_empty() {
            &self.placeholder
        } else {
            &self.text
        };
        let (tw, th) = cx.measure_text_width(sample, self.font_size, self.monospace);
        constraints.clamp(Size::new((tw + 20.0).max(80.0), (th + 12.0).max(28.0)))
    }

    fn arrange(&mut self, rect: Rect, cx: &mut LayoutCx) {
        if self.rect != rect {
            cx.arrange_calls += 1;
            self.rect = rect;
            self.ensure_caret_visible_internal(cx.text.as_deref_mut(), cx.scale_factor);
        }
    }

    fn event(&mut self, routed: RoutedEvent, cx: &mut EventCx<Self::Action>) -> Handled {
        if !routed.is_focused && self.focused && !matches!(routed.event, UiEvent::PointerDown { .. })
        {
            self.focused = false;
            self.ime_preedit = None;
            cx.mark(Dirty::PAINT_AND_SEMANTICS);
        }
        self.handle_event(&routed.event, cx)
    }

    fn paint(&mut self, cx: &mut PaintCx) {
        let theme = cx.theme;
        let scale = cx.scale_factor;
        let chunk = cx.chunk_mut(PaintChunkId(self.id.0), 1, 10);
        self.paint_into_inner(chunk, &theme, None, scale);
        cx.refresh_ops_telemetry();
    }
}
