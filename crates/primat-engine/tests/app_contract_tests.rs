use std::time::{Duration, Instant};

use primat_engine::{
    AppTickControl, CommandId, DesktopApp, DesktopWakeup, EventLoopProxy, FrameFailureHandling,
     ProfilingLevel, WindowId, WindowInputState, WindowSpec, classify_frame_error, gpu,
    map_ime_event, map_winit_key_with_physical, render2d, render3d, run_desktop_app, ui, view3d,
};
use primat_gpu::{
    DeviceId, Extent2D, GpuBackendKind, GpuDevice, GpuError, GpuFrameContext, LinearClearColor,
    RecordingDevice, Rect, TextureDesc, TextureFormat, TextureUsage,
};
use primat_render2d::{Color, PaintChunk, PaintChunkId, RecordingRender2d, Render2dHost, SpriteSheetId};
use primat_ui::{ImeEvent, KeyCode, Modifiers, SemanticsTreeBuilder, UiEvent};
use winit::{
    dpi::PhysicalPosition,
    event::{ElementState, Ime, MouseButton, MouseScrollDelta},
    keyboard::{Key, KeyCode as PhysicalCode, NamedKey, NativeKeyCode, PhysicalKey},
};

#[derive(Default)]
struct NeutralTestApp {
    resized_to: Option<Extent2D>,
    ui_events: usize,
    menu_cmds: usize,
    wakeups: usize,
    deadlines: usize,
    joint_frames: usize,
    shutdown_called: bool,
}

impl DesktopApp for NeutralTestApp {
    fn primary_window_spec(&self) -> WindowSpec {
        WindowSpec::default()
    }

    fn on_startup(
        &mut self,
        primary_window: WindowId,
        _gpu: &mut dyn GpuDevice,
        _r2d: &mut dyn Render2dHost,
        _proxy: EventLoopProxy<DesktopWakeup>,
    ) -> AppTickControl {
        AppTickControl {
            request_redraw_windows: vec![primary_window],
            ..Default::default()
        }
    }

    fn on_window_resized(
        &mut self,
        _window_id: WindowId,
        extent_px: Extent2D,
        _scale_factor: f64,
        _gpu: &mut dyn GpuDevice,
    ) -> AppTickControl {
        self.resized_to = Some(extent_px);
        AppTickControl::default()
    }

    fn on_ui_event(
        &mut self,
        _window_id: WindowId,
        _event: UiEvent,
        _gpu: &mut dyn GpuDevice,
        _r2d: &mut dyn Render2dHost,
    ) -> AppTickControl {
        self.ui_events += 1;
        AppTickControl::default()
    }

    fn on_menu_command(
        &mut self,
        _cmd: CommandId,
        _gpu: &mut dyn GpuDevice,
        _r2d: &mut dyn Render2dHost,
    ) -> AppTickControl {
        self.menu_cmds += 1;
        AppTickControl::default()
    }

    fn on_wakeup(
        &mut self,
        _wakeup: DesktopWakeup,
        _gpu: &mut dyn GpuDevice,
        _r2d: &mut dyn Render2dHost,
    ) -> AppTickControl {
        self.wakeups += 1;
        AppTickControl::default()
    }

    fn on_deadline(
        &mut self,
        _now: Instant,
        _gpu: &mut dyn GpuDevice,
        _r2d: &mut dyn Render2dHost,
    ) -> AppTickControl {
        self.deadlines += 1;
        AppTickControl::default()
    }

    fn on_close_requested(&mut self, _window_id: WindowId, _gpu: &mut dyn GpuDevice) -> bool {
        true
    }

    fn supports_joint_frame(&self) -> bool {
        true
    }

    fn render_window(
        &mut self,
        _window_id: WindowId,
        extent_px: Extent2D,
        _scale_factor: f64,
        gpu: &mut dyn GpuDevice,
        r2d: &mut dyn Render2dHost,
        _semantics: &mut SemanticsTreeBuilder,
    ) -> (LinearClearColor, Vec<PaintChunk>, Option<Instant>) {
        assert_eq!(gpu.backend_kind(), GpuBackendKind::Recording);
        assert_eq!(r2d.backend_kind(), GpuBackendKind::Recording);
        let mut chunk = PaintChunk::new(PaintChunkId(1), 1, 0);
        chunk.solid_rect(
            Rect::new(0.0, 0.0, extent_px.width as f32, extent_px.height as f32),
            Color::from_rgba8(32, 48, 64, 255),
        );
        (LinearClearColor::DARK_DEFAULT, vec![chunk], None)
    }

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
        assert_eq!(frame.backend_kind(), GpuBackendKind::Recording);
        self.joint_frames += 1;
        let (c, ch, dl) =
            self.render_window(window_id, extent_px, scale_factor, gpu, r2d, semantics);
        Ok((c, ch, dl))
    }

    fn on_shutdown(&mut self, _gpu: &mut dyn GpuDevice) {
        self.shutdown_called = true;
    }
}

#[test]
fn umbrella_reexports_all_engine_subsystems_without_wrappers() {
    let dev = gpu::RecordingDevice::new(gpu::DeviceId(1));
    assert_eq!(dev.profiling_level(), ProfilingLevel::Off);

    let r2d = render2d::RecordingRender2d::new();
    assert_eq!(
        render2d::Render2dHost::backend_kind(&r2d),
        gpu::GpuBackendKind::Recording
    );

    let delta = view3d::SceneDelta3D::new(view3d::SceneId::PRIMARY, 1);
    assert!(delta.is_empty());

    let sh = render3d::uniform_white_sh_irradiance();
    assert_eq!(sh.len(), 9);

    let btn = ui::Button::new(
        ui::WidgetId::from_label("umbrella_btn"),
        ui::ButtonProps {
            label: "OK".into(),
            icon: None,
            active: false,
            disabled: false,
            tooltip: None,
        },
    );
    assert_eq!(btn.props.label, "OK");

    let spec = WindowSpec::default();
    let cmd = CommandId::new("engine.test");
    assert!(spec.resizable);
    assert_eq!(cmd.0, "engine.test");

    // Verify automatic platform NativeGpu, Renderer2d, and Renderer3d availability across all targets
    let _: fn() -> Result<gpu::NativeGpu, gpu::GpuError> = gpu::NativeGpu::create_system_default;
    let _: fn(&mut gpu::NativeGpu) -> Result<render2d::Renderer2d, gpu::GpuError> =
        render2d::Renderer2d::new;
    let _: fn(&mut gpu::NativeGpu) -> Result<render3d::Renderer3d, gpu::GpuError> =
        render3d::Renderer3d::new;
}

#[test]
fn window_spec_defaults_are_neutral_and_free_of_studio_chrome_assumptions() {
    let spec = WindowSpec::default();
    assert!(!spec.transparent_titlebar);
    assert_eq!(spec.macos_titlebar_height, None);
    assert_eq!(spec.macos_traffic_light_offset, None);
    assert!(!spec.always_on_top);
    assert!(spec.resizable);
}

#[test]
fn desktop_app_contract_executes_against_backend_neutral_recording_hosts() {
    let mut app = NeutralTestApp::default();
    let mut gpu = RecordingDevice::new(DeviceId(101));
    let mut r2d = RecordingRender2d::new();
    let wid = WindowId::dummy();

    app.on_window_resized(wid, Extent2D::new(1280, 800), 2.0, &mut gpu);
    app.on_ui_event(wid, UiEvent::WindowFocus(true), &mut gpu, &mut r2d);
    app.on_menu_command(CommandId::new("file.save"), &mut gpu, &mut r2d);
    app.on_wakeup(DesktopWakeup::WorkerReady { tag: 1 }, &mut gpu, &mut r2d);
    app.on_deadline(Instant::now(), &mut gpu, &mut r2d);

    let frame = gpu.try_begin_recording_frame().unwrap();
    let mut sem = SemanticsTreeBuilder::default();
    let (_clear, chunks, dl) = app
        .render_window_joint(
            wid,
            Extent2D::new(1280, 800),
            2.0,
            &mut gpu,
            &mut r2d,
            &frame,
            &mut sem,
        )
        .unwrap();
    gpu.commit_recording_frame(frame, true);

    assert_eq!(chunks.len(), 1);
    assert!(dl.is_none());
    assert_eq!(app.resized_to, Some(Extent2D::new(1280, 800)));
    assert_eq!(app.ui_events, 1);
    assert_eq!(app.menu_cmds, 1);
    assert_eq!(app.wakeups, 1);
    assert_eq!(app.deadlines, 1);
    assert_eq!(app.joint_frames, 1);
    assert!(app.on_close_requested(wid, &mut gpu));
    app.on_shutdown(&mut gpu);
    assert!(app.shutdown_called);
}

#[test]
fn run_desktop_app_rejects_unsupported_backend_explicitly() {
    let rec_gpu = Box::new(RecordingDevice::new(DeviceId(55)));
    let err = run_desktop_app(NeutralTestApp::default(), Some(rec_gpu))
        .expect_err("RecordingDevice is not a window-presenting desktop backend");
    assert!(
        err.contains("unsupported") || err.contains("no supported"),
        "unexpected error message: {err}"
    );
}

#[test]
fn p2_desktop_frame_error_classification_and_device_loss_lifecycle() {
    assert_eq!(
        classify_frame_error(&GpuError::WouldBlock),
        FrameFailureHandling::DeferUntilSlotAvailable
    );
    assert_eq!(
        classify_frame_error(&GpuError::DrawableUnavailable),
        FrameFailureHandling::ScheduleRetryRedraw
    );
    assert_eq!(
        classify_frame_error(&GpuError::Backend("transient".into())),
        FrameFailureHandling::ScheduleRetryRedraw
    );
    assert_eq!(
        classify_frame_error(&GpuError::DeviceLost("eGPU unplugged".into())),
        FrameFailureHandling::PropagateDeviceLost("eGPU unplugged".into())
    );

    let mut app = NeutralTestApp::default();
    let mut gpu = RecordingDevice::new(DeviceId(202));
    let mut r2d = RecordingRender2d::new();
    r2d.register_sprite_sheet_rgba8(&mut gpu, SpriteSheetId(3), Extent2D::new(4, 4), &[255; 64])
        .unwrap();
    let (target, _) = gpu
        .create_texture(TextureDesc {
            extent_px: Extent2D::new(64, 64),
            format: TextureFormat::Bgra8UnormSrgb,
            usage: TextureUsage::RENDER_TARGET,
            samples: 1,
        })
        .unwrap();
    let (_, chunks, _) = app.render_window(
        WindowId::dummy(),
        Extent2D::new(64, 64),
        1.0,
        &mut gpu,
        &mut r2d,
        &mut SemanticsTreeBuilder::default(),
    );
    r2d.render_to_offscreen(
        &mut gpu,
        target,
        Extent2D::new(64, 64),
        1.0,
        LinearClearColor::DARK_DEFAULT,
        &chunks,
        true,
    )
    .unwrap();
    assert!(gpu.cache_budget.used_bytes() > 0);

    gpu.simulate_device_loss();
    let loss_ctrl = app.on_device_lost("simulated loss", &mut gpu, &mut r2d);
    assert!(loss_ctrl.exit_app);

    // Host shutdown sequence cleans up both application and 2D renderer deterministically
    app.on_shutdown(&mut gpu);
    Render2dHost::shutdown(&mut r2d, &mut gpu);
    gpu.destroy_texture_deferred(target).unwrap();
    gpu.collect_completed_retirements();
    assert!(app.shutdown_called);
    assert_eq!(gpu.cache_budget.used_bytes(), 0);
    assert_eq!(gpu.registry().active_texture_count(), 0);
}

#[test]
fn p3_headless_window_input_dpi_click_streak_key_mapping_and_redraw_coalescing() {
    // 1. Sub-1.0 (`0.75`), Retina (`2.0`), and invalid (`0.0`, `NaN`) DPI clamping consistency
    let mut st = WindowInputState::new(Extent2D::new(600, 450), 0.75);
    assert!((st.scale_factor - 0.75).abs() < 1e-6);
    let mv = st.handle_cursor_moved(75.0, 150.0);
    assert_eq!(
        mv,
        UiEvent::PointerMove {
            x: 100.0,
            y: 200.0,
            dx: 100.0,
            dy: 200.0,
            mods: Modifiers::default(),
        }
    );
    let wheel = st.handle_mouse_wheel(MouseScrollDelta::PixelDelta(PhysicalPosition::new(
        15.0, -30.0,
    )));
    assert_eq!(
        wheel,
        UiEvent::Scroll {
            x: 100.0,
            y: 200.0,
            delta_x: 20.0,
            delta_y: -40.0,
            mods: Modifiers::default(),
        }
    );
    assert!((st.set_scale_factor(f64::NAN) - 1.0).abs() < 1e-6);
    assert!((st.set_scale_factor(0.1) - 0.5).abs() < 1e-6);
    assert!((st.set_scale_factor(2.0) - 2.0).abs() < 1e-6);

    // 2. Click-streak progression (1 -> 2 -> 3 -> capped at 3) + distance & timeout resets
    let t0 = Instant::now();
    let down1 = st
        .handle_mouse_input(ElementState::Pressed, MouseButton::Left, t0)
        .unwrap();
    assert!(matches!(down1, UiEvent::PointerDown { click_count: 1, .. }));
    let _ = st.handle_mouse_input(
        ElementState::Released,
        MouseButton::Left,
        t0 + Duration::from_millis(40),
    );

    let down2 = st
        .handle_mouse_input(
            ElementState::Pressed,
            MouseButton::Left,
            t0 + Duration::from_millis(180),
        )
        .unwrap();
    assert!(matches!(down2, UiEvent::PointerDown { click_count: 2, .. }));

    let down3 = st
        .handle_mouse_input(
            ElementState::Pressed,
            MouseButton::Left,
            t0 + Duration::from_millis(320),
        )
        .unwrap();
    assert!(matches!(down3, UiEvent::PointerDown { click_count: 3, .. }));

    // Moving > 6pt away resets streak to 1 even within 380ms
    st.handle_cursor_moved(300.0, 300.0);
    let down_moved = st
        .handle_mouse_input(
            ElementState::Pressed,
            MouseButton::Left,
            t0 + Duration::from_millis(400),
        )
        .unwrap();
    assert!(matches!(down_moved, UiEvent::PointerDown { click_count: 1, .. }));

    // Waiting > 380ms resets streak to 1
    let down_late = st
        .handle_mouse_input(
            ElementState::Pressed,
            MouseButton::Left,
            t0 + Duration::from_millis(900),
        )
        .unwrap();
    assert!(matches!(down_late, UiEvent::PointerDown { click_count: 1, .. }));

    // 3. Coalesced redraw scheduling & minimized window suppression
    assert!(st.request_redraw_coalesced());
    assert!(
        !st.request_redraw_coalesced(),
        "duplicate damage before RedrawRequested must coalesce"
    );
    st.clear_redraw_flags_for_frame();
    assert!(st.request_redraw_coalesced());
    st.clear_redraw_flags_for_frame();
    st.set_extent_px(Extent2D::ZERO);
    assert!(st.minimized);
    assert!(
        !st.request_redraw_coalesced(),
        "minimized 0x0 window must not schedule redraws"
    );

    // 4. Expanded `KeyCode` mapping & IME
    let phys_unid = PhysicalKey::Unidentified(NativeKeyCode::Unidentified);
    assert_eq!(
        map_winit_key_with_physical(&Key::Named(NamedKey::F1), &phys_unid),
        Some(KeyCode::F1)
    );
    assert_eq!(
        map_winit_key_with_physical(&Key::Named(NamedKey::F12), &phys_unid),
        Some(KeyCode::F12)
    );
    assert_eq!(
        map_winit_key_with_physical(&Key::Named(NamedKey::PageUp), &phys_unid),
        Some(KeyCode::PageUp)
    );
    assert_eq!(
        map_winit_key_with_physical(&Key::Named(NamedKey::PageDown), &phys_unid),
        Some(KeyCode::PageDown)
    );
    assert_eq!(
        map_winit_key_with_physical(&Key::Named(NamedKey::Insert), &phys_unid),
        Some(KeyCode::Insert)
    );
    assert_eq!(
        map_winit_key_with_physical(&Key::Named(NamedKey::Shift), &phys_unid),
        Some(KeyCode::Shift)
    );
    assert_eq!(
        map_winit_key_with_physical(
            &Key::Character("5".into()),
            &PhysicalKey::Code(PhysicalCode::Numpad5),
        ),
        Some(KeyCode::Numpad5)
    );
    assert_eq!(
        map_winit_key_with_physical(
            &Key::Named(NamedKey::Enter),
            &PhysicalKey::Code(PhysicalCode::NumpadEnter),
        ),
        Some(KeyCode::NumpadEnter)
    );
    assert_eq!(
        map_winit_key_with_physical(
            &Key::Unidentified(winit::keyboard::NativeKey::MacOS(0x35)),
            &PhysicalKey::Unidentified(NativeKeyCode::MacOS(0x35)),
        ),
        Some(KeyCode::Unidentified(0x35))
    );
    assert_eq!(
        map_ime_event(Ime::Preedit("šč".into(), Some((0, 4)))),
        ImeEvent::Preedit {
            text: "šč".into(),
            cursor: Some((0, 4)),
        }
    );
}
