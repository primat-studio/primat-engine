use std::time::{Duration, Instant};

use primat_gpu::{Extent2D, clamp_scale_factor_f64};
use primat_ui::{ImeEvent, KeyCode, Modifiers, PointerButton, UiEvent};
use winit::{
    event::{ElementState, Ime, MouseButton, MouseScrollDelta},
    keyboard::{Key, KeyCode as PhysicalCode, NamedKey, NativeKeyCode, PhysicalKey},
};

/// Platform-neutral per-window input, DPI normalization, click-streak, and redraw scheduling state.
///
/// Extracted from `ManagedWindow` so pointer DPI conversion (`[0.5, 8.0]`), double/triple click streaks,
/// wheel deltas, IME/modifier state, and coalesced damage scheduling can be verified headlessly on all targets.
#[derive(Debug, Clone)]
pub struct WindowInputState {
    pub extent_px: Extent2D,
    pub scale_factor: f64,
    pub focused: bool,
    pub minimized: bool,
    pub redraw_pending: bool,
    pub redraw_deferred_busy: bool,
    pub redraw_retry_on_deadline: bool,
    pub last_pointer_logical: [f32; 2],
    pub last_click_time: Instant,
    pub last_click_pos: [f32; 2],
    pub click_streak: u8,
    pub modifiers: Modifiers,
}

impl WindowInputState {
    pub fn new(extent_px: Extent2D, scale_factor: f64) -> Self {
        Self {
            extent_px,
            scale_factor: clamp_scale_factor_f64(scale_factor),
            focused: true,
            minimized: extent_px.is_empty(),
            redraw_pending: false,
            redraw_deferred_busy: false,
            redraw_retry_on_deadline: false,
            last_pointer_logical: [0.0, 0.0],
            last_click_time: Instant::now() - Duration::from_secs(10),
            last_click_pos: [0.0, 0.0],
            click_streak: 0,
            modifiers: Modifiers::default(),
        }
    }

    pub fn set_extent_px(&mut self, extent_px: Extent2D) {
        self.extent_px = extent_px;
        self.minimized = extent_px.is_empty();
    }

    pub fn set_scale_factor(&mut self, scale_factor: f64) -> f64 {
        let clamped = clamp_scale_factor_f64(scale_factor);
        self.scale_factor = clamped;
        clamped
    }

    /// Requests a coalesced redraw, returning `true` only when transitioning `redraw_pending` from
    /// `false -> true` while the window is not minimized.
    pub fn request_redraw_coalesced(&mut self) -> bool {
        if self.minimized || self.redraw_pending {
            return false;
        }
        self.redraw_pending = true;
        true
    }

    pub fn clear_redraw_flags_for_frame(&mut self) {
        self.redraw_pending = false;
        self.redraw_deferred_busy = false;
        self.redraw_retry_on_deadline = false;
    }

    pub fn handle_cursor_moved(&mut self, phys_x: f64, phys_y: f64) -> UiEvent {
        let scale = clamp_scale_factor_f64(self.scale_factor);
        let x = (phys_x / scale) as f32;
        let y = (phys_y / scale) as f32;
        let dx = x - self.last_pointer_logical[0];
        let dy = y - self.last_pointer_logical[1];
        self.last_pointer_logical = [x, y];
        UiEvent::PointerMove {
            x,
            y,
            dx,
            dy,
            mods: self.modifiers,
        }
    }

    pub fn handle_mouse_input(
        &mut self,
        state: ElementState,
        button: MouseButton,
        now: Instant,
    ) -> Option<UiEvent> {
        let btn = match button {
            MouseButton::Left => PointerButton::Left,
            MouseButton::Right => PointerButton::Right,
            MouseButton::Middle => PointerButton::Middle,
            _ => return None,
        };
        let [x, y] = self.last_pointer_logical;
        Some(match state {
            ElementState::Pressed => {
                let dist_sq =
                    (x - self.last_click_pos[0]).powi(2) + (y - self.last_click_pos[1]).powi(2);
                if now.saturating_duration_since(self.last_click_time) <= Duration::from_millis(380)
                    && dist_sq <= 36.0
                {
                    self.click_streak = self.click_streak.saturating_add(1).min(3);
                } else {
                    self.click_streak = 1;
                }
                self.last_click_time = now;
                self.last_click_pos = [x, y];
                UiEvent::PointerDown {
                    x,
                    y,
                    button: btn,
                    click_count: self.click_streak,
                    mods: self.modifiers,
                }
            }
            ElementState::Released => UiEvent::PointerUp {
                x,
                y,
                button: btn,
                mods: self.modifiers,
            },
        })
    }

    pub fn handle_mouse_wheel(&self, delta: MouseScrollDelta) -> UiEvent {
        let scale = clamp_scale_factor_f64(self.scale_factor);
        let (dx, dy) = match delta {
            MouseScrollDelta::LineDelta(lx, ly) => (lx * 24.0, ly * 24.0),
            MouseScrollDelta::PixelDelta(p) => ((p.x / scale) as f32, (p.y / scale) as f32),
        };
        UiEvent::Scroll {
            x: self.last_pointer_logical[0],
            y: self.last_pointer_logical[1],
            delta_x: dx,
            delta_y: dy,
            mods: self.modifiers,
        }
    }
}

/// Maps `winit` logical + physical key identifiers onto `primat-ui`'s `KeyCode` enum.
pub fn map_winit_key_with_physical(logical: &Key, physical: &PhysicalKey) -> Option<KeyCode> {
    if let PhysicalKey::Code(pcode) = physical {
        let numpad = match pcode {
            PhysicalCode::Numpad0 => Some(KeyCode::Numpad0),
            PhysicalCode::Numpad1 => Some(KeyCode::Numpad1),
            PhysicalCode::Numpad2 => Some(KeyCode::Numpad2),
            PhysicalCode::Numpad3 => Some(KeyCode::Numpad3),
            PhysicalCode::Numpad4 => Some(KeyCode::Numpad4),
            PhysicalCode::Numpad5 => Some(KeyCode::Numpad5),
            PhysicalCode::Numpad6 => Some(KeyCode::Numpad6),
            PhysicalCode::Numpad7 => Some(KeyCode::Numpad7),
            PhysicalCode::Numpad8 => Some(KeyCode::Numpad8),
            PhysicalCode::Numpad9 => Some(KeyCode::Numpad9),
            PhysicalCode::NumpadAdd => Some(KeyCode::NumpadAdd),
            PhysicalCode::NumpadSubtract => Some(KeyCode::NumpadSubtract),
            PhysicalCode::NumpadMultiply => Some(KeyCode::NumpadMultiply),
            PhysicalCode::NumpadDivide => Some(KeyCode::NumpadDivide),
            PhysicalCode::NumpadDecimal => Some(KeyCode::NumpadDecimal),
            PhysicalCode::NumpadEnter => Some(KeyCode::NumpadEnter),
            _ => None,
        };
        if numpad.is_some() {
            return numpad;
        }
    }

    match logical {
        Key::Named(n) => match n {
            NamedKey::Tab => Some(KeyCode::Tab),
            NamedKey::Enter => Some(KeyCode::Enter),
            NamedKey::Escape => Some(KeyCode::Escape),
            NamedKey::Backspace => Some(KeyCode::Backspace),
            NamedKey::Delete => Some(KeyCode::Delete),
            NamedKey::Insert => Some(KeyCode::Insert),
            NamedKey::ArrowLeft => Some(KeyCode::ArrowLeft),
            NamedKey::ArrowRight => Some(KeyCode::ArrowRight),
            NamedKey::ArrowUp => Some(KeyCode::ArrowUp),
            NamedKey::ArrowDown => Some(KeyCode::ArrowDown),
            NamedKey::Home => Some(KeyCode::Home),
            NamedKey::End => Some(KeyCode::End),
            NamedKey::PageUp => Some(KeyCode::PageUp),
            NamedKey::PageDown => Some(KeyCode::PageDown),
            NamedKey::Space => Some(KeyCode::Space),
            NamedKey::F1 => Some(KeyCode::F1),
            NamedKey::F2 => Some(KeyCode::F2),
            NamedKey::F3 => Some(KeyCode::F3),
            NamedKey::F4 => Some(KeyCode::F4),
            NamedKey::F5 => Some(KeyCode::F5),
            NamedKey::F6 => Some(KeyCode::F6),
            NamedKey::F7 => Some(KeyCode::F7),
            NamedKey::F8 => Some(KeyCode::F8),
            NamedKey::F9 => Some(KeyCode::F9),
            NamedKey::F10 => Some(KeyCode::F10),
            NamedKey::F11 => Some(KeyCode::F11),
            NamedKey::F12 => Some(KeyCode::F12),
            NamedKey::F13 => Some(KeyCode::F13),
            NamedKey::F14 => Some(KeyCode::F14),
            NamedKey::F15 => Some(KeyCode::F15),
            NamedKey::F16 => Some(KeyCode::F16),
            NamedKey::F17 => Some(KeyCode::F17),
            NamedKey::F18 => Some(KeyCode::F18),
            NamedKey::F19 => Some(KeyCode::F19),
            NamedKey::F20 => Some(KeyCode::F20),
            NamedKey::F21 => Some(KeyCode::F21),
            NamedKey::F22 => Some(KeyCode::F22),
            NamedKey::F23 => Some(KeyCode::F23),
            NamedKey::F24 => Some(KeyCode::F24),
            NamedKey::Shift => Some(KeyCode::Shift),
            NamedKey::Control => Some(KeyCode::Control),
            NamedKey::Alt => Some(KeyCode::Alt),
            NamedKey::Super | NamedKey::Meta => Some(KeyCode::Meta),
            NamedKey::CapsLock => Some(KeyCode::CapsLock),
            NamedKey::NumLock => Some(KeyCode::NumLock),
            NamedKey::ScrollLock => Some(KeyCode::ScrollLock),
            NamedKey::PrintScreen => Some(KeyCode::PrintScreen),
            NamedKey::Pause => Some(KeyCode::Pause),
            NamedKey::ContextMenu => Some(KeyCode::ContextMenu),
            _ => map_physical_fallback(physical),
        },
        Key::Character(s) => s
            .chars()
            .next()
            .map(KeyCode::Char)
            .or_else(|| map_physical_fallback(physical)),
        _ => map_physical_fallback(physical),
    }
}

fn map_physical_fallback(physical: &PhysicalKey) -> Option<KeyCode> {
    match physical {
        PhysicalKey::Code(code) => Some(KeyCode::Unidentified(*code as u32)),
        PhysicalKey::Unidentified(nat) => match nat {
            NativeKeyCode::MacOS(sc) => Some(KeyCode::Unidentified(*sc as u32)),
            NativeKeyCode::Windows(sc) => Some(KeyCode::Unidentified(*sc as u32)),
            NativeKeyCode::Xkb(sc) => Some(KeyCode::Unidentified(*sc)),
            NativeKeyCode::Android(sc) => Some(KeyCode::Unidentified(*sc)),
            NativeKeyCode::Unidentified => None,
        },
    }
}

pub fn map_ime_event(ime: Ime) -> ImeEvent {
    match ime {
        Ime::Enabled => ImeEvent::Enabled,
        Ime::Preedit(text, cursor) => ImeEvent::Preedit { text, cursor },
        Ime::Commit(text) => ImeEvent::Commit(text),
        Ime::Disabled => ImeEvent::Disabled,
    }
}
