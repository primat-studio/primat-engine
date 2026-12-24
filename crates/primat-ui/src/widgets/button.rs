use accesskit::{Action, Role};
use primat_gpu::Rect;
use primat_render2d::{
    Color, CornerRadii, IconAsset, PaintChunk, PaintChunkId, paint_icon_asset,
};

use crate::component::{
    Component, Constraints, Dirty, EventCx, Handled, LayoutCx, PaintCx, Size, WidgetId,
};
use crate::input::{KeyCode, PointerButton, RoutedEvent, UiEvent};
use crate::layout::centered_text_y;
use crate::semantics::SemanticNodeDesc;

use super::theme::UiTheme;

#[derive(Debug, Clone, PartialEq)]
pub struct ButtonProps {
    pub label: String,
    pub icon: Option<IconAsset>,
    pub active: bool,
    pub disabled: bool,
    pub tooltip: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ButtonAction {
    Clicked(WidgetId),
}

#[derive(Debug, Clone)]
pub struct Button {
    pub id: WidgetId,
    pub rect: Rect,
    pub props: ButtonProps,
    pub hovered: bool,
    pub pressed: bool,
    pub focused: bool,
    cached_size: Option<(Constraints, Size)>,
}

impl Button {
    pub fn new(id: WidgetId, props: ButtonProps) -> Self {
        Self {
            id,
            rect: Rect::ZERO,
            props,
            hovered: false,
            pressed: false,
            focused: false,
            cached_size: None,
        }
    }

    pub fn set_hovered(&mut self, hovered: bool) -> Dirty {
        let effective = if self.props.disabled { false } else { hovered };
        if self.hovered != effective {
            self.hovered = effective;
            Dirty::PAINT_AND_SEMANTICS
        } else {
            Dirty::NONE
        }
    }

    pub fn semantic_node(&self) -> SemanticNodeDesc {
        SemanticNodeDesc {
            id: self.id,
            role: Role::Button,
            label: if !self.props.label.is_empty() {
                self.props.label.clone()
            } else {
                self.props.tooltip.clone().unwrap_or_else(|| "Button".into())
            },
            bounds: self.rect,
            value: if self.props.active {
                Some("active".into())
            } else {
                None
            },
            numeric_value: None,
            min_value: None,
            max_value: None,
            disabled: self.props.disabled,
            actions: if self.props.disabled {
                Vec::new()
            } else {
                vec![Action::Click, Action::Focus]
            },
        }
    }

    pub fn paint_into(&self, chunk: &mut PaintChunk, theme: &UiTheme) {
        let bg = if self.props.disabled {
            Color::from_rgba8(18, 20, 26, 175)
        } else if self.pressed {
            theme.bg_surface_active
        } else if self.props.active {
            Color::from_rgba8(44, 68, 114, 240)
        } else if self.hovered {
            theme.bg_surface_hover
        } else {
            theme.bg_surface
        };

        let border = if self.props.disabled {
            Some(Color::from_rgba8(42, 46, 56, 120))
        } else if self.focused {
            Some(theme.border_focus)
        } else if self.props.active {
            Some(theme.accent)
        } else {
            Some(theme.border_subtle)
        };

        chunk.rounded_rect(self.rect, CornerRadii::uniform(6.0), bg, 1.0, border);

        let fg = if self.props.disabled {
            Color::rgba(0.42, 0.45, 0.52, 0.34)
        } else if self.props.active {
            Color::WHITE
        } else {
            theme.text_primary
        };

        let mut text_x = self.rect.x + 10.0;
        if let Some(icon_asset) = self.props.icon {
            let icon_sz = (self.rect.height - 10.0).clamp(14.0, 22.0);
            let ix = if self.props.label.is_empty() {
                self.rect.x + (self.rect.width - icon_sz) * 0.5
            } else {
                self.rect.x + 8.0
            };
            let iy = self.rect.y + (self.rect.height - icon_sz) * 0.5;
            paint_icon_asset(
                chunk,
                icon_asset,
                Rect::new(ix, iy, icon_sz, icon_sz),
                fg,
                theme.accent,
                theme.text_muted,
                self.props.disabled.then_some(Color::rgba(0.42, 0.45, 0.52, 0.28)),
            );
            text_x = ix + icon_sz + 6.0;
        }
        if !self.props.label.is_empty() {
            chunk.text(
                text_x,
                centered_text_y(self.rect, 12.0),
                self.props.label.clone(),
                12.0,
                fg,
                Some((self.rect.max_x() - text_x - 6.0).max(8.0)),
            );
        }
    }
}

impl Component for Button {
    type Props = ButtonProps;
    type Action = ButtonAction;

    fn update(&mut self, props: &Self::Props) -> Dirty {
        let label_changed = self.props.label != props.label || self.props.icon != props.icon;
        let mut state_changed =
            self.props.active != props.active || self.props.disabled != props.disabled;
        self.props = props.clone();
        if self.props.disabled && (self.hovered || self.pressed || self.focused) {
            self.hovered = false;
            self.pressed = false;
            self.focused = false;
            state_changed = true;
        }
        if label_changed {
            self.cached_size = None;
            Dirty::ALL
        } else if state_changed {
            Dirty::PAINT_AND_SEMANTICS
        } else {
            Dirty::NONE
        }
    }

    fn measure(&mut self, constraints: Constraints, cx: &mut LayoutCx) -> Size {
        if let Some((prev_c, prev_s)) = self.cached_size
            && prev_c == constraints
        {
            return prev_s;
        }
        cx.measure_calls += 1;
        let (tw, _) = if self.props.label.is_empty() {
            (0.0, 14.0)
        } else {
            cx.measure_text_width(&self.props.label, 12.0, false)
        };
        let icon_w = if self.props.icon.is_some() { 22.0 } else { 0.0 };
        let pad_x = if self.props.label.is_empty() { 10.0 } else { 18.0 };
        let size = constraints.clamp(Size::new(tw + icon_w + pad_x, 30.0));
        self.cached_size = Some((constraints, size));
        size
    }

    fn arrange(&mut self, rect: Rect, cx: &mut LayoutCx) {
        if self.rect != rect {
            cx.arrange_calls += 1;
            self.rect = rect;
        }
    }

    fn event(&mut self, routed: RoutedEvent, cx: &mut EventCx<Self::Action>) -> Handled {
        if self.props.disabled {
            return Handled::Ignored;
        }
        match routed.event {
            UiEvent::PointerDown {
                button: PointerButton::Left,
                ..
            } => {
                self.pressed = true;
                cx.request_capture = Some(self.id);
                cx.mark(Dirty::PAINT);
                Handled::Consumed
            }
            UiEvent::PointerUp {
                x,
                y,
                button: PointerButton::Left,
                ..
            } => {
                let was_pressed = self.pressed;
                self.pressed = false;
                cx.release_capture = true;
                cx.mark(Dirty::PAINT);
                if was_pressed && self.rect.contains(x, y) {
                    cx.emit(ButtonAction::Clicked(self.id));
                }
                Handled::Consumed
            }
            UiEvent::PointerCancel => {
                self.pressed = false;
                cx.release_capture = true;
                cx.mark(Dirty::PAINT);
                Handled::Consumed
            }
            UiEvent::KeyDown {
                key: KeyCode::Enter | KeyCode::Space,
                ..
            } if routed.is_focused => {
                cx.emit(ButtonAction::Clicked(self.id));
                Handled::Consumed
            }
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
