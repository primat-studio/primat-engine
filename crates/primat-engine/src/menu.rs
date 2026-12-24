/// Platform-neutral menu command identifier dispatched identically from OS menu bar and hotkeys (§6.2).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CommandId(pub String);

impl CommandId {
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }
}

/// Declarative menu item spec used by `primat-engine` to construct native macOS `muda` menus.
#[derive(Debug, Clone)]
pub struct MenuEntrySpec {
    pub id: String,
    pub label: String,
    pub enabled: bool,
    pub accelerator: Option<String>,
}

/// Declarative checkable menu item spec used by `primat-engine` to construct native check items.
#[derive(Debug, Clone)]
pub struct CheckMenuEntrySpec {
    pub id: String,
    pub label: String,
    pub enabled: bool,
    pub checked: bool,
    pub accelerator: Option<String>,
}

#[derive(Debug, Clone)]
pub struct SubmenuSpec {
    pub title: String,
    pub items: Vec<MenuItemKind>,
}

#[derive(Debug, Clone)]
pub enum MenuItemKind {
    Action(MenuEntrySpec),
    Check(CheckMenuEntrySpec),
    Separator,
    PredefinedFullscreen,
    PredefinedQuit,
}

/// Native macOS `muda` menu bar host initialized on the OS main thread.
#[cfg(target_os = "macos")]
pub struct NativeMenuBar {
    _root: muda::Menu,
}

#[cfg(target_os = "macos")]
impl NativeMenuBar {
    pub fn install(app_name: &str, submenus: &[SubmenuSpec]) -> Result<Self, String> {
        use muda::{CheckMenuItem, Menu, MenuItem, PredefinedMenuItem, Submenu};

        let root = Menu::new();
        let app_sub = Submenu::new(app_name, true);
        let _ = app_sub.append(&PredefinedMenuItem::about(None, None));
        let _ = app_sub.append(&PredefinedMenuItem::separator());
        let _ = app_sub.append(&PredefinedMenuItem::hide(None));
        let _ = app_sub.append(&PredefinedMenuItem::hide_others(None));
        let _ = app_sub.append(&PredefinedMenuItem::separator());
        let _ = app_sub.append(&PredefinedMenuItem::quit(None));
        let _ = root.append(&app_sub);

        for sub_spec in submenus {
            let sub = Submenu::new(&sub_spec.title, true);
            for item in &sub_spec.items {
                match item {
                    MenuItemKind::Action(entry) => {
                        let accel = entry
                            .accelerator
                            .as_deref()
                            .and_then(|s| s.parse::<muda::accelerator::Accelerator>().ok());
                        let mi = MenuItem::with_id(&entry.id, &entry.label, entry.enabled, accel);
                        let _ = sub.append(&mi);
                    }
                    MenuItemKind::Check(entry) => {
                        let accel = entry
                            .accelerator
                            .as_deref()
                            .and_then(|s| s.parse::<muda::accelerator::Accelerator>().ok());
                        let ci = CheckMenuItem::with_id(
                            &entry.id,
                            &entry.label,
                            entry.enabled,
                            entry.checked,
                            accel,
                        );
                        let _ = sub.append(&ci);
                    }
                    MenuItemKind::Separator => {
                        let _ = sub.append(&PredefinedMenuItem::separator());
                    }
                    MenuItemKind::PredefinedFullscreen => {
                        let _ = sub.append(&PredefinedMenuItem::fullscreen(None));
                    }
                    MenuItemKind::PredefinedQuit => {
                        let _ = sub.append(&PredefinedMenuItem::quit(None));
                    }
                }
            }
            let _ = root.append(&sub);
        }

        root.init_for_nsapp();
        Ok(Self { _root: root })
    }
}
