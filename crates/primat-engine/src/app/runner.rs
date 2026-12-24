use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use primat_gpu::{
    Extent2D, GpuDevice, GpuError, NativeGpu, SurfaceId, clamp_scale_factor_f64,
};
use primat_render2d::Renderer2d;
use primat_ui::{KeyCode, Modifiers, SemanticsTreeBuilder, UiEvent};
use raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use winit::{
    application::ApplicationHandler,
    dpi::LogicalSize,
    event::{ElementState, StartCause, WindowEvent},
    event_loop::{ActiveEventLoop, ControlFlow, EventLoop, EventLoopProxy},
    window::{Window, WindowAttributes, WindowId},
};

use super::contract::{
    AppTickControl, DesktopApp, DesktopWakeup, FrameFailureHandling, WindowSpec,
    classify_frame_error,
};
use super::input::{WindowInputState, map_ime_event, map_winit_key_with_physical};
use crate::clipboard;
#[cfg(target_os = "macos")]
use crate::menu::CommandId;

/// Per-window host state combining `winit::Window`, `SurfaceId`, DPI, AccessKit adapter, and coalesced damage.
pub struct ManagedWindow {
    pub window: Arc<Window>,
    pub surface_id: SurfaceId,
    pub state: WindowInputState,
    pub accesskit: accesskit_winit::Adapter,
    pub transparent_titlebar: bool,
    pub macos_titlebar_height: Option<f64>,
    pub macos_traffic_light_offset: Option<[f64; 2]>,
    #[cfg(target_os = "macos")]
    traffic_light_baseline: Option<[(f64, f64); 3]>,
}

impl ManagedWindow {
    /// Applies any caller-configured macOS titlebar height and traffic-light offset when
    /// `transparent_titlebar` is active. Performs zero AppKit mutations under default `WindowSpec`.
    pub fn sync_macos_traffic_lights(&mut self) {
        #[cfg(target_os = "macos")]
        {
            super::macos_chrome::sync_transparent_titlebar_chrome(
                &self.window,
                self.transparent_titlebar,
                self.macos_titlebar_height,
                self.macos_traffic_light_offset,
                &mut self.traffic_light_baseline,
            );
        }
    }
}

/// Runs a `DesktopApp` on an event-driven `winit 0.30` loop using the platform-selected native GPU
/// backend (Metal on macOS, Vulkan on Windows & Linux, or Vulkan on macOS with `test-vulkan`).
pub fn run_desktop_app<A: DesktopApp + 'static>(
    app: A,
    adopted_gpu: Option<Box<dyn GpuDevice>>,
) -> Result<(), String> {
    // Validate adopted GPU backend compatibility upfront before creating native OS event loop resources.
    let mut gpu = match adopted_gpu {
        Some(boxed) => {
            let kind = boxed.backend_kind();
            match boxed.into_any().downcast::<NativeGpu>() {
                Ok(native) => *native,
                Err(_) => {
                    return Err(format!(
                        "unsupported adopted GPU backend {:?} for active desktop host",
                        kind
                    ));
                }
            }
        }
        None => NativeGpu::create_system_default().map_err(|e| e.to_string())?,
    };

    let event_loop = EventLoop::<DesktopWakeup>::with_user_event()
        .build()
        .map_err(|e| format!("winit EventLoop creation failed: {e}"))?;
    let proxy = event_loop.create_proxy();

    #[cfg(target_os = "macos")]
    {
        let menu_proxy = std::sync::Mutex::new(proxy.clone());
        muda::MenuEvent::set_event_handler(Some(Arc::new(move |ev: muda::MenuEvent| {
            if let Ok(p) = menu_proxy.lock() {
                let _ = p.send_event(DesktopWakeup::MenuCommand(CommandId(ev.id.0)));
            }
        })));
    }
    let slot_proxy = std::sync::Mutex::new(proxy.clone());
    gpu.set_completion_wakeup(Arc::new(move |_serial| {
        if let Ok(p) = slot_proxy.lock() {
            let _ = p.send_event(DesktopWakeup::GpuSlotAvailable);
        }
    }));
    let r2d = Renderer2d::new(&mut gpu).map_err(|e| e.to_string())?;

    let mut runner = DesktopRunner {
        app,
        gpu,
        r2d,
        proxy,
        windows: HashMap::new(),
        primary_window: None,
        next_deadline: None,
        semantics_scratch: SemanticsTreeBuilder::default(),
        total_engine_submits: 0,
        shutdown_completed: false,
        terminal_error: None,
    };

    event_loop
        .run_app(&mut runner)
        .map_err(|e| format!("winit run_app error: {e}"))?;
    runner.perform_shutdown();
    if let Some(err) = runner.terminal_error {
        return Err(err);
    }
    Ok(())
}

struct DesktopRunner<A: DesktopApp> {
    app: A,
    gpu: NativeGpu,
    r2d: Renderer2d,
    proxy: EventLoopProxy<DesktopWakeup>,
    windows: HashMap<WindowId, ManagedWindow>,
    primary_window: Option<WindowId>,
    next_deadline: Option<Instant>,
    semantics_scratch: SemanticsTreeBuilder,
    total_engine_submits: u64,
    shutdown_completed: bool,
    terminal_error: Option<String>,
}

impl<A: DesktopApp> DesktopRunner<A> {
    fn create_managed_window(
        &mut self,
        event_loop: &ActiveEventLoop,
        spec: &WindowSpec,
    ) -> Result<WindowId, String> {
        let mut attrs = WindowAttributes::default()
            .with_title(spec.title.clone())
            .with_inner_size(LogicalSize::new(spec.logical_width, spec.logical_height))
            .with_resizable(spec.resizable)
            .with_visible(false);

        #[cfg(target_os = "macos")]
        {
            use winit::platform::macos::WindowAttributesExtMacOS;
            if spec.transparent_titlebar {
                attrs = attrs
                    .with_titlebar_transparent(true)
                    .with_title_hidden(true)
                    .with_fullsize_content_view(true);
            }
        }
        if spec.always_on_top {
            attrs = attrs.with_window_level(winit::window::WindowLevel::AlwaysOnTop);
        }

        let window = Arc::new(
            event_loop
                .create_window(attrs)
                .map_err(|e| format!("create_window failed: {e}"))?,
        );
        let accesskit = accesskit_winit::Adapter::with_event_loop_proxy(
            event_loop,
            &window,
            self.proxy.clone(),
        );

        let phys = window.inner_size();
        let scale = clamp_scale_factor_f64(window.scale_factor());
        let extent_px = Extent2D::new(phys.width, phys.height);

        let raw_display = window
            .display_handle()
            .map_err(|e| format!("display_handle error: {e}"))?
            .as_raw();
        let raw_window = window
            .window_handle()
            .map_err(|e| format!("window_handle error: {e}"))?
            .as_raw();
        let surface_id = unsafe {
            self.gpu
                .attach_raw_window(raw_display, raw_window, extent_px, scale, true)
                .map_err(|e| e.to_string())?
        };

        window.set_visible(true);
        let wid = window.id();
        let mut managed = ManagedWindow {
            window,
            surface_id,
            state: WindowInputState::new(extent_px, scale),
            accesskit,
            transparent_titlebar: spec.transparent_titlebar,
            macos_titlebar_height: spec.macos_titlebar_height,
            macos_traffic_light_offset: spec.macos_traffic_light_offset,
            #[cfg(target_os = "macos")]
            traffic_light_baseline: None,
        };
        managed.sync_macos_traffic_lights();
        self.windows.insert(wid, managed);
        Ok(wid)
    }

    fn apply_control(&mut self, event_loop: &ActiveEventLoop, ctrl: AppTickControl) {
        if let Some(ref text) = ctrl.clipboard_write {
            clipboard::write_clipboard_text(text);
        }
        if let Some((wid, ime_rect)) = ctrl.set_ime_window
            && let Some(mw) = self.windows.get(&wid)
        {
            mw.window.set_ime_allowed(ime_rect.is_some());
            if let Some(r) = ime_rect {
                mw.window.set_ime_cursor_area(
                    winit::dpi::LogicalPosition::new(r.x as f64, r.y as f64),
                    winit::dpi::LogicalSize::new(r.width as f64, r.height as f64),
                );
            }
        }
        for (tag, spec) in ctrl.open_windows {
            if let Ok(wid) = self.create_managed_window(event_loop, &spec) {
                let (ext, scale) = self
                    .windows
                    .get(&wid)
                    .map(|w| (w.state.extent_px, w.state.scale_factor))
                    .unwrap_or((Extent2D::ZERO, 1.0));
                let follow =
                    self.app
                        .on_secondary_window_created(tag, wid, ext, scale, &mut self.gpu);
                self.request_redraw_coalesced(wid);
                self.apply_control(event_loop, follow);
            }
        }
        for close_id in ctrl.close_windows {
            if let Some(mw) = self.windows.remove(&close_id) {
                self.gpu.destroy_surface(mw.surface_id);
            }
        }
        for (wid, title) in ctrl.set_window_titles {
            if let Some(mw) = self.windows.get_mut(&wid) {
                mw.window.set_title(&title);
                mw.sync_macos_traffic_lights();
            }
        }
        if let Some(wid) = ctrl.toggle_fullscreen
            && let Some(mw) = self.windows.get(&wid)
        {
            if mw.window.fullscreen().is_some() {
                mw.window.set_fullscreen(None);
            } else {
                mw.window
                    .set_fullscreen(Some(winit::window::Fullscreen::Borderless(None)));
            }
        }
        for wid in ctrl.request_redraw_windows {
            self.request_redraw_coalesced(wid);
        }
        if let Some(dl) = ctrl.next_deadline {
            self.next_deadline = Some(match self.next_deadline {
                Some(existing) => existing.min(dl),
                None => dl,
            });
        }
        if ctrl.exit_app {
            self.perform_shutdown();
            event_loop.exit();
        }
    }

    /// Idempotently shuts down the application, 2D renderer, window surfaces, and pending GPU retirements.
    fn perform_shutdown(&mut self) {
        if self.shutdown_completed {
            return;
        }
        self.shutdown_completed = true;
        self.app.on_shutdown(&mut self.gpu);
        self.r2d.shutdown(&mut self.gpu);
        for (_, mw) in self.windows.drain() {
            self.gpu.destroy_surface(mw.surface_id);
        }
        self.gpu.wait_for_idle();
    }

    fn handle_frame_error(
        &mut self,
        event_loop: &ActiveEventLoop,
        window_id: WindowId,
        err: GpuError,
    ) {
        match classify_frame_error(&err) {
            FrameFailureHandling::DeferUntilSlotAvailable => {
                if let Some(mw) = self.windows.get_mut(&window_id) {
                    mw.state.redraw_deferred_busy = true;
                }
            }
            FrameFailureHandling::ScheduleRetryRedraw => {
                let has_in_flight =
                    self.gpu.ring().last_submitted_serial() > self.gpu.ring().completed_serial();
                if let Some(mw) = self.windows.get_mut(&window_id) {
                    if has_in_flight {
                        mw.state.redraw_deferred_busy = true;
                    }
                    mw.state.redraw_retry_on_deadline = true;
                }
                let retry_dl = Instant::now() + Duration::from_millis(16);
                self.next_deadline = Some(match self.next_deadline {
                    Some(existing) => existing.min(retry_dl),
                    None => retry_dl,
                });
            }
            FrameFailureHandling::PropagateDeviceLost(reason) => {
                let ctrl = self
                    .app
                    .on_device_lost(&reason, &mut self.gpu, &mut self.r2d);
                if ctrl.exit_app || self.gpu.is_device_lost() {
                    self.terminal_error = Some(format!("GPU device lost: {reason}"));
                    self.perform_shutdown();
                    event_loop.exit();
                } else {
                    self.apply_control(event_loop, ctrl);
                }
            }
        }
    }

    /// Damage creates at most ONE pending `request_redraw()` per window (§4.1).
    fn request_redraw_coalesced(&mut self, wid: WindowId) {
        if let Some(mw) = self.windows.get_mut(&wid)
            && mw.state.request_redraw_coalesced()
        {
            mw.window.request_redraw();
        }
    }

    fn update_control_flow(&mut self, event_loop: &ActiveEventLoop) {
        let any_visible = self.windows.values().any(|w| !w.state.minimized);
        if !any_visible {
            event_loop.set_control_flow(ControlFlow::Wait);
            return;
        }
        if let Some(dl) = self.next_deadline {
            event_loop.set_control_flow(ControlFlow::WaitUntil(dl));
        } else {
            event_loop.set_control_flow(ControlFlow::Wait);
        }
    }
}

impl<A: DesktopApp> ApplicationHandler<DesktopWakeup> for DesktopRunner<A> {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.primary_window.is_none() {
            let spec = self.app.primary_window_spec();
            match self.create_managed_window(event_loop, &spec) {
                Ok(wid) => {
                    self.primary_window = Some(wid);
                    let ctrl = self.app.on_startup(
                        wid,
                        &mut self.gpu,
                        &mut self.r2d,
                        self.proxy.clone(),
                    );
                    self.request_redraw_coalesced(wid);
                    self.apply_control(event_loop, ctrl);
                }
                Err(e) => {
                    eprintln!("[primat-engine] primary window init failed: {e}");
                    event_loop.exit();
                }
            }
        }
        self.update_control_flow(event_loop);
    }

    fn user_event(&mut self, event_loop: &ActiveEventLoop, event: DesktopWakeup) {
        match event {
            DesktopWakeup::Quit => {
                self.perform_shutdown();
                event_loop.exit();
                return;
            }
            DesktopWakeup::GpuSlotAvailable => {
                self.gpu.ring_mut().collect_completed_retirements();
                if let Some(reason) = self.gpu.ring().async_device_lost_reason() {
                    let wid = self.primary_window.unwrap_or_else(WindowId::dummy);
                    self.handle_frame_error(event_loop, wid, GpuError::DeviceLost(reason));
                    self.update_control_flow(event_loop);
                    return;
                }
                let deferred: Vec<WindowId> = self
                    .windows
                    .iter_mut()
                    .filter_map(|(&wid, mw)| {
                        if mw.state.redraw_deferred_busy {
                            mw.state.redraw_deferred_busy = false;
                            mw.state.redraw_retry_on_deadline = false;
                            Some(wid)
                        } else {
                            None
                        }
                    })
                    .collect();
                for wid in deferred {
                    self.request_redraw_coalesced(wid);
                }
            }
            DesktopWakeup::RequestRedraw(opt_wid) => {
                if let Some(wid) = opt_wid {
                    self.request_redraw_coalesced(wid);
                } else {
                    let ids: Vec<WindowId> = self.windows.keys().copied().collect();
                    for wid in ids {
                        self.request_redraw_coalesced(wid);
                    }
                }
            }
            DesktopWakeup::MenuCommand(cmd) => {
                let ctrl = self.app.on_menu_command(cmd, &mut self.gpu, &mut self.r2d);
                self.apply_control(event_loop, ctrl);
            }
            other => {
                let ctrl = self.app.on_wakeup(other, &mut self.gpu, &mut self.r2d);
                self.apply_control(event_loop, ctrl);
            }
        }
        self.update_control_flow(event_loop);
    }

    fn new_events(&mut self, event_loop: &ActiveEventLoop, cause: StartCause) {
        if matches!(cause, StartCause::ResumeTimeReached { .. }) {
            let now = Instant::now();
            self.next_deadline = None;
            let retry_wids: Vec<WindowId> = self
                .windows
                .iter_mut()
                .filter_map(|(&wid, mw)| {
                    if mw.state.redraw_retry_on_deadline {
                        mw.state.redraw_retry_on_deadline = false;
                        Some(wid)
                    } else {
                        None
                    }
                })
                .collect();
            for wid in retry_wids {
                self.request_redraw_coalesced(wid);
            }
            let ctrl = self.app.on_deadline(now, &mut self.gpu, &mut self.r2d);
            self.apply_control(event_loop, ctrl);
        }
        self.update_control_flow(event_loop);
    }

    fn exiting(&mut self, _event_loop: &ActiveEventLoop) {
        self.perform_shutdown();
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        window_id: WindowId,
        event: WindowEvent,
    ) {
        if let Some(mw) = self.windows.get_mut(&window_id) {
            mw.accesskit.process_event(&mw.window, &event);
        }

        match event {
            WindowEvent::CloseRequested => {
                if self.app.on_close_requested(window_id, &mut self.gpu) {
                    if Some(window_id) == self.primary_window {
                        self.perform_shutdown();
                        event_loop.exit();
                    } else if let Some(mw) = self.windows.remove(&window_id) {
                        self.app.on_secondary_window_closed(window_id, &mut self.gpu);
                        self.gpu.destroy_surface(mw.surface_id);
                    }
                }
            }
            WindowEvent::Resized(phys) => {
                let ext = Extent2D::new(phys.width, phys.height);
                let (surf_id, scale) = match self.windows.get_mut(&window_id) {
                    Some(mw) => {
                        mw.state.set_extent_px(ext);
                        mw.sync_macos_traffic_lights();
                        (mw.surface_id, mw.state.scale_factor)
                    }
                    None => return,
                };
                let _ = self.gpu.resize_surface(surf_id, ext, scale);
                let ctrl = self
                    .app
                    .on_window_resized(window_id, ext, scale, &mut self.gpu);
                self.apply_control(event_loop, ctrl);
                if !ext.is_empty() {
                    self.request_redraw_coalesced(window_id);
                }
            }
            WindowEvent::ScaleFactorChanged { scale_factor, .. } => {
                let (surf_id, ext, clamped_scale) = match self.windows.get_mut(&window_id) {
                    Some(mw) => {
                        let s = mw.state.set_scale_factor(scale_factor);
                        let phys = mw.window.inner_size();
                        mw.state.set_extent_px(Extent2D::new(phys.width, phys.height));
                        mw.sync_macos_traffic_lights();
                        (mw.surface_id, mw.state.extent_px, s)
                    }
                    None => return,
                };
                let _ = self.gpu.resize_surface(surf_id, ext, clamped_scale);
                let ctrl =
                    self.app
                        .on_window_resized(window_id, ext, clamped_scale, &mut self.gpu);
                self.apply_control(event_loop, ctrl);
                self.request_redraw_coalesced(window_id);
            }
            WindowEvent::Focused(focused) => {
                if let Some(mw) = self.windows.get_mut(&window_id) {
                    mw.state.focused = focused;
                    mw.sync_macos_traffic_lights();
                }
                let ctrl = self.app.on_ui_event(
                    window_id,
                    UiEvent::WindowFocus(focused),
                    &mut self.gpu,
                    &mut self.r2d,
                );
                self.apply_control(event_loop, ctrl);
            }
            WindowEvent::ModifiersChanged(m) => {
                if let Some(mw) = self.windows.get_mut(&window_id) {
                    let st = m.state();
                    mw.state.modifiers = Modifiers {
                        shift: st.shift_key(),
                        ctrl: st.control_key(),
                        alt: st.alt_key(),
                        meta: st.super_key(),
                    };
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                let ui_ev = {
                    let Some(mw) = self.windows.get_mut(&window_id) else {
                        return;
                    };
                    mw.state.handle_cursor_moved(position.x, position.y)
                };
                let ctrl = self
                    .app
                    .on_ui_event(window_id, ui_ev, &mut self.gpu, &mut self.r2d);
                self.apply_control(event_loop, ctrl);
            }
            WindowEvent::CursorLeft { .. } => {
                let ctrl = self.app.on_ui_event(
                    window_id,
                    UiEvent::PointerLeave,
                    &mut self.gpu,
                    &mut self.r2d,
                );
                self.apply_control(event_loop, ctrl);
            }
            WindowEvent::MouseInput { state, button, .. } => {
                let Some(ui_ev) = self
                    .windows
                    .get_mut(&window_id)
                    .and_then(|mw| mw.state.handle_mouse_input(state, button, Instant::now()))
                else {
                    return;
                };
                let ctrl = self
                    .app
                    .on_ui_event(window_id, ui_ev, &mut self.gpu, &mut self.r2d);
                self.apply_control(event_loop, ctrl);
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let Some(ui_ev) = self
                    .windows
                    .get(&window_id)
                    .map(|mw| mw.state.handle_mouse_wheel(delta))
                else {
                    return;
                };
                let ctrl = self
                    .app
                    .on_ui_event(window_id, ui_ev, &mut self.gpu, &mut self.r2d);
                self.apply_control(event_loop, ctrl);
            }
            WindowEvent::KeyboardInput { event, .. } => {
                let mods = self
                    .windows
                    .get(&window_id)
                    .map(|w| w.state.modifiers)
                    .unwrap_or_default();
                let Some(key) =
                    map_winit_key_with_physical(&event.logical_key, &event.physical_key)
                else {
                    return;
                };
                if event.state == ElementState::Pressed
                    && (mods.meta || mods.ctrl)
                    && matches!(key, KeyCode::Char('v') | KeyCode::Char('V'))
                    && let Some(clip) = clipboard::read_clipboard_text()
                {
                    let ctrl = self.app.on_ui_event(
                        window_id,
                        UiEvent::Paste(clip),
                        &mut self.gpu,
                        &mut self.r2d,
                    );
                    self.apply_control(event_loop, ctrl);
                    self.update_control_flow(event_loop);
                    return;
                }
                let ui_ev = match event.state {
                    ElementState::Pressed => UiEvent::KeyDown {
                        key,
                        text: event.text.map(|s| s.to_string()),
                        mods,
                    },
                    ElementState::Released => UiEvent::KeyUp { key, mods },
                };
                let ctrl = self
                    .app
                    .on_ui_event(window_id, ui_ev, &mut self.gpu, &mut self.r2d);
                self.apply_control(event_loop, ctrl);
            }
            WindowEvent::Ime(ime) => {
                let mapped = map_ime_event(ime);
                let ctrl = self.app.on_ui_event(
                    window_id,
                    UiEvent::Ime(mapped),
                    &mut self.gpu,
                    &mut self.r2d,
                );
                self.apply_control(event_loop, ctrl);
            }
            WindowEvent::RedrawRequested => {
                let (surf_id, ext, scale, minimized) = match self.windows.get_mut(&window_id) {
                    Some(mw) => {
                        mw.state.clear_redraw_flags_for_frame();
                        mw.sync_macos_traffic_lights();
                        (
                            mw.surface_id,
                            mw.state.extent_px,
                            mw.state.scale_factor,
                            mw.state.minimized,
                        )
                    }
                    None => return,
                };
                if minimized || ext.is_empty() {
                    return;
                }
                if self.app.supports_joint_frame() {
                    let tx = match self.gpu.try_begin_frame() {
                        Ok(tx) => tx,
                        Err(err) => {
                            self.handle_frame_error(event_loop, window_id, err);
                            self.update_control_flow(event_loop);
                            return;
                        }
                    };
                    let (clear, chunks, maybe_deadline) = match self.app.render_window_joint(
                        window_id,
                        ext,
                        scale,
                        &mut self.gpu,
                        &mut self.r2d,
                        &tx,
                        &mut self.semantics_scratch,
                    ) {
                        Ok(res) => res,
                        Err(err) => {
                            self.gpu.cancel_frame(tx);
                            self.handle_frame_error(event_loop, window_id, err);
                            self.update_control_flow(event_loop);
                            return;
                        }
                    };
                    if let Some(dl) = maybe_deadline {
                        self.next_deadline = Some(match self.next_deadline {
                            Some(old) => old.min(dl),
                            None => dl,
                        });
                    }
                    self.r2d
                        .compile_for_target(&self.gpu, &chunks, ext, scale as f32, tx.serial());
                    let surface_frame = match self.gpu.acquire_surface_frame(surf_id) {
                        Ok(sf) => sf,
                        Err(err) => {
                            self.gpu.cancel_frame(tx);
                            self.handle_frame_error(event_loop, window_id, err);
                            self.update_control_flow(event_loop);
                            return;
                        }
                    };
                    let surf_ext = surface_frame.extent_px();
                    if let Err(err) = self.r2d.encode_compiled_into_surface(
                        &mut self.gpu,
                        &tx,
                        &surface_frame,
                        surf_ext,
                        scale as f32,
                        clear,
                    ) {
                        self.gpu.cancel_frame(tx);
                        self.handle_frame_error(event_loop, window_id, err);
                        self.update_control_flow(event_loop);
                        return;
                    }
                    let _diag = self.gpu.commit_frame_present(tx, Some(surface_frame), false);
                    self.total_engine_submits += 1;
                } else {
                    let (clear, chunks, maybe_deadline) = self.app.render_window(
                        window_id,
                        ext,
                        scale,
                        &mut self.gpu,
                        &mut self.r2d,
                        &mut self.semantics_scratch,
                    );
                    if let Some(dl) = maybe_deadline {
                        self.next_deadline = Some(match self.next_deadline {
                            Some(old) => old.min(dl),
                            None => dl,
                        });
                    }
                    match self
                        .r2d
                        .render_to_surface(&mut self.gpu, surf_id, clear, &chunks)
                    {
                        Ok(_diag) => {
                            self.total_engine_submits += 1;
                        }
                        Err(err) => {
                            self.handle_frame_error(event_loop, window_id, err);
                        }
                    }
                }
                if let Some(mw) = self.windows.get_mut(&window_id)
                    && !self.semantics_scratch.nodes.is_empty()
                {
                    let tree_update = self.semantics_scratch.build_tree_update(scale);
                    mw.accesskit.update_if_active(|| tree_update);
                }
            }
            _ => {}
        }

        self.update_control_flow(event_loop);
    }
}
