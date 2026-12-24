use std::time::Instant;

use primat_gpu::{Extent2D, GpuDevice, GpuError, GpuFrameContext, LinearClearColor, Rect};
use primat_render2d::{PaintChunk, Render2dHost};
use primat_ui::{SemanticsTreeBuilder, UiEvent};
use winit::event_loop::EventLoopProxy;
use winit::window::WindowId;

use crate::menu::CommandId;

/// Wakeup signal posted from background threads (autosave, portraits, GPU completion callbacks)
/// via `EventLoopProxy<DesktopWakeup>` so the main loop sleeps with 0% idle spin (§4.1, §7.1).
#[derive(Debug)]
pub enum DesktopWakeup {
    /// A 3D viewport producer completed a GPU frame and published a new `ViewportSource`.
    ViewportReady { view_id: u32 },
    /// A GPU command buffer completed, freeing a host frame slot for any deferred busy redraws (§4.3).
    GpuSlotAvailable,
    /// A background worker (autosave / portrait / IPC) produced results.
    WorkerReady { tag: u32 },
    /// Explicit external redraw request for a window (or all windows when `None`).
    RequestRedraw(Option<WindowId>),
    /// AccessKit accessibility event forwarded by `accesskit_winit`.
    AccessKit(accesskit_winit::Event),
    /// Native menu command triggered outside normal window events.
    MenuCommand(CommandId),
    /// Request graceful application shutdown.
    Quit,
}

impl From<accesskit_winit::Event> for DesktopWakeup {
    fn from(ev: accesskit_winit::Event) -> Self {
        Self::AccessKit(ev)
    }
}

/// Configuration for creating a desktop window.
#[derive(Debug, Clone, PartialEq)]
pub struct WindowSpec {
    pub title: String,
    pub logical_width: f64,
    pub logical_height: f64,
    pub resizable: bool,
    /// Requests a transparent fullsize-content-view titlebar on platforms that support it (macOS).
    /// Neutral engine default: `false`.
    pub transparent_titlebar: bool,
    /// Optional custom titlebar height in logical points for macOS transparent-titlebar windows.
    /// Neutral engine default: `None` (preserves native OS titlebar height).
    pub macos_titlebar_height: Option<f64>,
    /// Optional `[dx, dy]` offset in logical points applied to macOS traffic-light window controls
    /// relative to their native baseline positions when `transparent_titlebar` is `true`.
    /// Neutral engine default: `None` (preserves native OS traffic-light positions).
    pub macos_traffic_light_offset: Option<[f64; 2]>,
    pub always_on_top: bool,
}

impl Default for WindowSpec {
    fn default() -> Self {
        Self {
            title: "PRI'MAT Application".into(),
            logical_width: 1280.0,
            logical_height: 800.0,
            resizable: true,
            transparent_titlebar: false,
            macos_titlebar_height: None,
            macos_traffic_light_offset: None,
            always_on_top: false,
        }
    }
}

/// Action returned by `DesktopApp` callbacks to drive reactive scheduling without polling (§4.1).
#[derive(Debug, Default)]
pub struct AppTickControl {
    pub request_redraw_windows: Vec<WindowId>,
    pub next_deadline: Option<Instant>,
    pub open_windows: Vec<(u64, WindowSpec)>,
    pub close_windows: Vec<WindowId>,
    pub set_window_titles: Vec<(WindowId, String)>,
    pub toggle_fullscreen: Option<WindowId>,
    pub set_ime_window: Option<(WindowId, Option<Rect>)>,
    pub clipboard_write: Option<String>,
    pub exit_app: bool,
}

/// Backend-independent host application trait implemented by desktop applications and engine examples.
///
/// Callbacks receive `&mut dyn GpuDevice`, `&mut dyn Render2dHost`, and `&dyn GpuFrameContext`
/// rather than backend-specific GPU types so desktop applications remain 100% independent of the
/// underlying GPU API (Metal vs Vulkan).
pub trait DesktopApp {
    fn primary_window_spec(&self) -> WindowSpec;

    /// Called once after the primary window and GPU/2D host backends are initialized on the main thread.
    fn on_startup(
        &mut self,
        primary_window: WindowId,
        gpu: &mut dyn GpuDevice,
        r2d: &mut dyn Render2dHost,
        proxy: EventLoopProxy<DesktopWakeup>,
    ) -> AppTickControl;

    /// Called when a secondary window requested via `open_windows` has been created.
    fn on_secondary_window_created(
        &mut self,
        _tag: u64,
        _window_id: WindowId,
        _extent_px: Extent2D,
        _scale_factor: f64,
        _gpu: &mut dyn GpuDevice,
    ) -> AppTickControl {
        AppTickControl::default()
    }

    /// Called when a secondary window is closed by the user.
    fn on_secondary_window_closed(&mut self, _window_id: WindowId, _gpu: &mut dyn GpuDevice) {}

    fn on_window_resized(
        &mut self,
        window_id: WindowId,
        extent_px: Extent2D,
        scale_factor: f64,
        gpu: &mut dyn GpuDevice,
    ) -> AppTickControl;

    fn on_ui_event(
        &mut self,
        window_id: WindowId,
        event: UiEvent,
        gpu: &mut dyn GpuDevice,
        r2d: &mut dyn Render2dHost,
    ) -> AppTickControl;

    fn on_menu_command(
        &mut self,
        cmd: CommandId,
        gpu: &mut dyn GpuDevice,
        r2d: &mut dyn Render2dHost,
    ) -> AppTickControl;

    fn on_wakeup(
        &mut self,
        wakeup: DesktopWakeup,
        gpu: &mut dyn GpuDevice,
        r2d: &mut dyn Render2dHost,
    ) -> AppTickControl;

    /// Invoked only when a scheduled deadline expires (caret blink, animation, autosave flush).
    fn on_deadline(
        &mut self,
        now: Instant,
        gpu: &mut dyn GpuDevice,
        r2d: &mut dyn Render2dHost,
    ) -> AppTickControl;

    /// Returns `true` to allow closing `window_id` immediately, or `false` if deferred.
    fn on_close_requested(&mut self, window_id: WindowId, gpu: &mut dyn GpuDevice) -> bool;

    /// Builds/updates `PaintChunk`s and optional AccessKit semantics strictly on `RedrawRequested`.
    fn render_window(
        &mut self,
        window_id: WindowId,
        extent_px: Extent2D,
        scale_factor: f64,
        gpu: &mut dyn GpuDevice,
        r2d: &mut dyn Render2dHost,
        semantics: &mut SemanticsTreeBuilder,
    ) -> (LinearClearColor, Vec<PaintChunk>, Option<Instant>);

    /// Returns `true` when the app participates in joint 3D+2D encoding inside a single host
    /// `GpuFrameContext` submission (§1, §4.3).
    fn supports_joint_frame(&self) -> bool {
        false
    }

    /// Encodes optional 3D passes into the host-owned `GpuFrameContext` and returns 2D `PaintChunk`s
    /// to composite and present in the exact same GPU submission (§4.3).
    #[allow(clippy::too_many_arguments)]
    fn render_window_joint(
        &mut self,
        window_id: WindowId,
        extent_px: Extent2D,
        scale_factor: f64,
        gpu: &mut dyn GpuDevice,
        r2d: &mut dyn Render2dHost,
        frame: &dyn GpuFrameContext,
        semantics: &mut SemanticsTreeBuilder,
    ) -> Result<(LinearClearColor, Vec<PaintChunk>, Option<Instant>), GpuError> {
        let _ = frame;
        let (c, ch, dl) =
            self.render_window(window_id, extent_px, scale_factor, gpu, r2d, semantics);
        Ok((c, ch, dl))
    }

    /// Called once before the event loop exits to cleanly flush persistence & GPU retirements.
    fn on_shutdown(&mut self, _gpu: &mut dyn GpuDevice) {}

    /// Called when the GPU device is lost during runtime execution.
    ///
    /// Defaults to requesting graceful host shutdown (`exit_app: true`). Applications that
    /// recover the device and recreate their GPU state may return `exit_app: false`.
    fn on_device_lost(
        &mut self,
        _reason: &str,
        _gpu: &mut dyn GpuDevice,
        _r2d: &mut dyn Render2dHost,
    ) -> AppTickControl {
        AppTickControl {
            exit_app: true,
            ..Default::default()
        }
    }
}

/// Host scheduling decision when a window redraw encounters a GPU error.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FrameFailureHandling {
    /// Frame slots are saturated (`WouldBlock`): defer redraw until `GpuSlotAvailable`.
    DeferUntilSlotAvailable,
    /// Temporary drawable unavailability or recoverable frame error: schedule coalesced retry.
    ScheduleRetryRedraw,
    /// GPU device was lost: invoke `DesktopApp::on_device_lost` and propagate through host lifecycle.
    PropagateDeviceLost(String),
}

/// Classifies a `GpuError` encountered during surface/joint frame rendering into a host action.
pub fn classify_frame_error(err: &GpuError) -> FrameFailureHandling {
    match err {
        GpuError::WouldBlock => FrameFailureHandling::DeferUntilSlotAvailable,
        GpuError::DeviceLost(reason) => FrameFailureHandling::PropagateDeviceLost(reason.clone()),
        GpuError::DrawableUnavailable => FrameFailureHandling::ScheduleRetryRedraw,
        _ => FrameFailureHandling::ScheduleRetryRedraw,
    }
}
