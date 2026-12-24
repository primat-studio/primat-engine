pub mod app;
pub mod clipboard;
pub mod menu;

pub use primat_gpu as gpu;
pub use primat_render2d as render2d;
pub use primat_render3d as render3d;
pub use primat_ui as ui;
pub use primat_view3d as view3d;

pub use app::{
    AppTickControl, DesktopApp, DesktopWakeup, FrameFailureHandling, ManagedWindow,
    WindowInputState, WindowSpec, classify_frame_error, map_ime_event, map_winit_key_with_physical,
    run_desktop_app,
};
pub use clipboard::{read_clipboard_text, write_clipboard_text};
pub use menu::{CheckMenuEntrySpec, CommandId, MenuEntrySpec, MenuItemKind, SubmenuSpec};
pub use primat_gpu::ProfilingLevel;
pub use winit::event_loop::EventLoopProxy;
pub use winit::window::WindowId;

#[cfg(target_os = "macos")]
pub use menu::NativeMenuBar;
