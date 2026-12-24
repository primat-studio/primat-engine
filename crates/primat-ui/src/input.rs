use std::collections::{HashMap, HashSet};

use primat_gpu::Rect;

use crate::component::WidgetId;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Modifiers {
    pub shift: bool,
    pub ctrl: bool,
    pub alt: bool,
    pub meta: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PointerButton {
    Left,
    Right,
    Middle,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum KeyCode {
    Tab,
    Enter,
    Escape,
    Backspace,
    Delete,
    Insert,
    ArrowLeft,
    ArrowRight,
    ArrowUp,
    ArrowDown,
    Home,
    End,
    PageUp,
    PageDown,
    Space,
    F1,
    F2,
    F3,
    F4,
    F5,
    F6,
    F7,
    F8,
    F9,
    F10,
    F11,
    F12,
    F13,
    F14,
    F15,
    F16,
    F17,
    F18,
    F19,
    F20,
    F21,
    F22,
    F23,
    F24,
    Shift,
    Control,
    Alt,
    Meta,
    CapsLock,
    NumLock,
    ScrollLock,
    PrintScreen,
    Pause,
    ContextMenu,
    Numpad0,
    Numpad1,
    Numpad2,
    Numpad3,
    Numpad4,
    Numpad5,
    Numpad6,
    Numpad7,
    Numpad8,
    Numpad9,
    NumpadAdd,
    NumpadSubtract,
    NumpadMultiply,
    NumpadDivide,
    NumpadDecimal,
    NumpadEnter,
    Char(char),
    /// Platform/physical scan code fallback when no logical key symbol matches.
    Unidentified(u32),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ImeEvent {
    Enabled,
    Preedit {
        text: String,
        cursor: Option<(usize, usize)>,
    },
    Commit(String),
    Disabled,
}

/// Normalized host input event delivered into `EventRouter` (§6.2).
#[derive(Debug, Clone, PartialEq)]
pub enum UiEvent {
    PointerMove {
        x: f32,
        y: f32,
        dx: f32,
        dy: f32,
        mods: Modifiers,
    },
    PointerDown {
        x: f32,
        y: f32,
        button: PointerButton,
        click_count: u8,
        mods: Modifiers,
    },
    PointerUp {
        x: f32,
        y: f32,
        button: PointerButton,
        mods: Modifiers,
    },
    PointerLeave,
    PointerCancel,
    Scroll {
        x: f32,
        y: f32,
        delta_x: f32,
        delta_y: f32,
        mods: Modifiers,
    },
    KeyDown {
        key: KeyCode,
        text: Option<String>,
        mods: Modifiers,
    },
    KeyUp {
        key: KeyCode,
        mods: Modifiers,
    },
    Ime(ImeEvent),
    WindowFocus(bool),
    Paste(String),
}

/// Routed event delivered to a specific `Component`.
#[derive(Debug, Clone, PartialEq)]
pub struct RoutedEvent {
    pub target: WidgetId,
    pub event: UiEvent,
    pub is_captured: bool,
    pub is_focused: bool,
}

/// Hit-testable interactive UI entry registered with its clip bounds and z-order.
#[derive(Debug, Clone, Copy)]
pub struct HitEntry {
    pub id: WidgetId,
    pub rect: Rect,
    pub clip: Rect,
    pub z_layer: i32,
    pub is_modal: bool,
    pub accepts_focus: bool,
}

/// Result of routing a pointer or keyboard event through the deterministic priority stack (§6.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RouteTarget {
    ModalBlocker,
    Widget(WidgetId),
    Viewport,
    None,
}

/// Deterministic event router enforcing:
/// **active modal layer -> capture owner -> UI hit by clip & reverse z-order -> viewport** (§6.2).
#[derive(Debug, Default)]
pub struct EventRouter {
    hits: Vec<HitEntry>,
    disabled_widgets: HashSet<WidgetId>,
    pub modal_active: bool,
    pub capture_owner: Option<WidgetId>,
    pub keyboard_focus: Option<WidgetId>,
    pub text_input_focused: bool,
    pub hovered_widget: Option<WidgetId>,
    pub pointer_pos: [f32; 2],
    cancel_dispatched_for: Option<WidgetId>,
    pub cancel_count: u64,
}

impl EventRouter {
    pub fn begin_hit_registration(&mut self) {
        self.hits.clear();
        self.disabled_widgets.clear();
    }

    pub fn register_hit(&mut self, entry: HitEntry) {
        self.hits.push(entry);
    }

    /// Registers a hit entry alongside its disabled state; disabled widgets are skipped during
    /// pointer hit-testing and keyboard focus traversal so hovering/clicking them produces zero response.
    pub fn register_hit_with_state(&mut self, entry: HitEntry, disabled: bool) {
        if disabled {
            self.disabled_widgets.insert(entry.id);
        } else {
            self.disabled_widgets.remove(&entry.id);
        }
        self.hits.push(entry);
    }

    pub fn set_widget_disabled(&mut self, id: WidgetId, disabled: bool) {
        if disabled {
            self.disabled_widgets.insert(id);
            if self.hovered_widget == Some(id) {
                self.hovered_widget = None;
            }
            if self.keyboard_focus == Some(id) {
                self.keyboard_focus = None;
            }
        } else {
            self.disabled_widgets.remove(&id);
        }
    }

    #[inline]
    pub fn is_widget_disabled(&self, id: WidgetId) -> bool {
        self.disabled_widgets.contains(&id)
    }

    /// Returns whether top-level application shortcuts (like `Space`, `1-4`, `Z`) should be suppressed
    /// because a text input currently owns keyboard focus or a modal dialog is open (§6.2).
    #[inline]
    pub fn suppresses_shortcuts(&self) -> bool {
        self.modal_active || self.text_input_focused
    }

    /// Resolves topmost widget hit at `(x, y)` respecting clip intersection and reverse paint z-order.
    pub fn hit_test(&self, x: f32, y: f32) -> Option<WidgetId> {
        let mut best: Option<(i32, usize, WidgetId)> = None;
        for (idx, h) in self.hits.iter().enumerate() {
            if self.disabled_widgets.contains(&h.id) {
                continue;
            }
            if self.modal_active && !h.is_modal {
                continue;
            }
            let eff = h.rect.intersect(h.clip);
            if eff.contains(x, y) {
                match best {
                    None => best = Some((h.z_layer, idx, h.id)),
                    Some((bz, bidx, _)) if h.z_layer > bz || (h.z_layer == bz && idx > bidx) => {
                        best = Some((h.z_layer, idx, h.id));
                    }
                    _ => {}
                }
            }
        }
        best.map(|(_, _, id)| id)
    }

    /// Routes pointer position and updates `hovered_widget`, returning `(target, hover_changed)`.
    pub fn route_pointer(&mut self, x: f32, y: f32) -> (RouteTarget, bool) {
        self.pointer_pos = [x, y];
        if let Some(cap) = self.capture_owner {
            return (RouteTarget::Widget(cap), false);
        }
        let new_hover = self.hit_test(x, y);
        let changed = new_hover != self.hovered_widget;
        self.hovered_widget = new_hover;
        if let Some(w) = new_hover {
            (RouteTarget::Widget(w), changed)
        } else if self.modal_active {
            (RouteTarget::ModalBlocker, changed)
        } else {
            (RouteTarget::Viewport, changed)
        }
    }

    pub fn set_capture(&mut self, id: WidgetId) {
        self.capture_owner = Some(id);
        self.cancel_dispatched_for = None;
    }

    pub fn release_capture(&mut self, id: WidgetId) {
        if self.capture_owner == Some(id) {
            self.capture_owner = None;
            self.cancel_dispatched_for = None;
        }
    }

    /// Guarantees `PointerCancel` is returned **at most once** per active capture on focus loss,
    /// modal open, layer hide, character switch, or widget disappearance (§6.2).
    pub fn cancel_active_capture(&mut self) -> Option<WidgetId> {
        let owner = self.capture_owner.take()?;
        if self.cancel_dispatched_for == Some(owner) {
            return None;
        }
        self.cancel_dispatched_for = Some(owner);
        self.cancel_count += 1;
        Some(owner)
    }

    /// Verifies that the current capture owner still exists in the registered hit table;
    /// if it vanished (e.g. deleted `VirtualList` key), cancels capture once!
    pub fn reconcile_capture_alive(&mut self) -> Option<WidgetId> {
        let owner = self.capture_owner?;
        let still_exists = self.hits.iter().any(|h| h.id == owner);
        if !still_exists {
            self.cancel_active_capture()
        } else {
            None
        }
    }

    /// Cycles keyboard focus (`Tab` / `Shift+Tab`) among registered focusable widgets.
    pub fn advance_focus(&mut self, backwards: bool) -> Option<WidgetId> {
        let focusables: Vec<WidgetId> = self
            .hits
            .iter()
            .filter(|h| {
                h.accepts_focus
                    && !self.disabled_widgets.contains(&h.id)
                    && (!self.modal_active || h.is_modal)
            })
            .map(|h| h.id)
            .collect();
        if focusables.is_empty() {
            self.keyboard_focus = None;
            return None;
        }
        let next = match self.keyboard_focus.and_then(|f| focusables.iter().position(|&id| id == f)) {
            None => {
                if backwards {
                    *focusables.last().unwrap()
                } else {
                    focusables[0]
                }
            }
            Some(i) => {
                let len = focusables.len();
                if backwards {
                    focusables[(i + len - 1) % len]
                } else {
                    focusables[(i + 1) % len]
                }
            }
        };
        self.keyboard_focus = Some(next);
        Some(next)
    }
}

// ============================================================================
// Typed Host Edit Lifecycle Protocol (§6.2: BeginEdit / Preview / Commit / Cancel)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GestureId(pub u64);

/// Default opaque identifier for an editable application parameter or property.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct OpaqueEditTarget(pub u64);

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum HostEditCommand<T = OpaqueEditTarget> {
    BeginEdit {
        target: T,
        gesture: GestureId,
        baseline_value: f32,
    },
    Preview {
        gesture: GestureId,
        value: f32,
    },
    Commit {
        gesture: GestureId,
    },
    Cancel {
        gesture: GestureId,
    },
}

#[derive(Debug, Clone, Copy)]
struct ActiveGestureState<T> {
    target: T,
    baseline_value: f32,
    latest_value: f32,
    pending_preview: Option<f32>,
}

/// Manages active edit gestures over an application-defined target `T`, coalescing previews,
/// restoring exact baseline on `Cancel`, and emitting an Undo commit ONLY when changed (§6.2).
#[derive(Debug)]
pub struct EditTransactionHost<T = OpaqueEditTarget> {
    next_gesture_id: u64,
    active: HashMap<GestureId, ActiveGestureState<T>>,
    pub undo_commits_emitted: u64,
    pub cancels_executed: u64,
}

impl<T> Default for EditTransactionHost<T> {
    fn default() -> Self {
        Self {
            next_gesture_id: 0,
            active: HashMap::new(),
            undo_commits_emitted: 0,
            cancels_executed: 0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum EditHostOutcome<T = OpaqueEditTarget> {
    NoOp,
    ApplyPreview {
        target: T,
        value: f32,
    },
    CommitUndoStep {
        target: T,
        baseline_value: f32,
        final_value: f32,
    },
    RestoreBaseline {
        target: T,
        baseline_value: f32,
    },
}

impl<T: Copy> EditTransactionHost<T> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn allocate_gesture(&mut self) -> GestureId {
        self.next_gesture_id = self.next_gesture_id.saturating_add(1).max(1);
        GestureId(self.next_gesture_id)
    }

    pub fn handle(&mut self, cmd: HostEditCommand<T>) -> EditHostOutcome<T> {
        match cmd {
            HostEditCommand::BeginEdit {
                target,
                gesture,
                baseline_value,
            } => {
                self.active.insert(
                    gesture,
                    ActiveGestureState {
                        target,
                        baseline_value,
                        latest_value: baseline_value,
                        pending_preview: None,
                    },
                );
                EditHostOutcome::NoOp
            }
            HostEditCommand::Preview { gesture, value } => {
                let Some(st) = self.active.get_mut(&gesture) else {
                    return EditHostOutcome::NoOp;
                };
                if (st.latest_value - value).abs() < 1e-6 {
                    return EditHostOutcome::NoOp;
                }
                st.latest_value = value;
                st.pending_preview = Some(value);
                EditHostOutcome::ApplyPreview {
                    target: st.target,
                    value,
                }
            }
            HostEditCommand::Commit { gesture } => {
                let Some(st) = self.active.remove(&gesture) else {
                    return EditHostOutcome::NoOp;
                };
                if (st.latest_value - st.baseline_value).abs() < 1e-6 {
                    EditHostOutcome::NoOp
                } else {
                    self.undo_commits_emitted += 1;
                    EditHostOutcome::CommitUndoStep {
                        target: st.target,
                        baseline_value: st.baseline_value,
                        final_value: st.latest_value,
                    }
                }
            }
            HostEditCommand::Cancel { gesture } => {
                let Some(st) = self.active.remove(&gesture) else {
                    return EditHostOutcome::NoOp;
                };
                self.cancels_executed += 1;
                EditHostOutcome::RestoreBaseline {
                    target: st.target,
                    baseline_value: st.baseline_value,
                }
            }
        }
    }

    pub fn has_active_gestures(&self) -> bool {
        !self.active.is_empty()
    }

    pub fn cancel_all(&mut self) -> Vec<EditHostOutcome<T>> {
        let ids: Vec<GestureId> = self.active.keys().copied().collect();
        ids.into_iter()
            .map(|g| self.handle(HostEditCommand::Cancel { gesture: g }))
            .collect()
    }
}
