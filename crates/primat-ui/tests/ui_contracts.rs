use primat_gpu::Rect;
use primat_render2d::{PaintChunk, PaintChunkId};
use primat_ui::*;

#[test]
fn m2_virtual_list_10000_rows_has_same_render_ops_as_50_rows_and_preserves_focus() {
    let vp = Rect::new(0.0, 0.0, 280.0, 300.0);
    let small_keys: Vec<u64> = (0..50).collect();
    let big_keys: Vec<u64> = (0..10_000).collect();

    let mut list_small = VirtualList::new(WidgetId::from_label("v_small"), 28.0);
    list_small.set_bounds(vp, small_keys.len());
    let mut c_small = PaintChunk::new(PaintChunkId(1), 1, 0);
    let mut r_small = EventRouter::default();
    list_small.paint_and_register(
        &small_keys,
        |i, k| format!("Item #{i} (id={k})"),
        &mut c_small,
        &mut r_small,
        0,
    );

    let mut list_big = VirtualList::new(WidgetId::from_label("v_big"), 28.0);
    list_big.set_bounds(vp, big_keys.len());
    let mut c_big = PaintChunk::new(PaintChunkId(2), 1, 0);
    let mut r_big = EventRouter::default();
    list_big.paint_and_register(
        &big_keys,
        |i, k| format!("Item #{i} (id={k})"),
        &mut c_big,
        &mut r_big,
        0,
    );

    // Hard §8 M2 invariant: 10,000 rows renders the EXACT same visible+overscan count as 50 rows!
    assert_eq!(list_small.last_rendered_rows, list_big.last_rendered_rows);
    assert!(list_big.last_rendered_rows <= 18);

    // Select & focus stable key 4200, then reorder keys -> key 4200 stays focused & scrolled into view!
    list_big.focused_key = Some(4200);
    list_big.selected_key = Some(4200);
    let mut reordered = big_keys;
    reordered.reverse();
    list_big.reconcile_keys(&reordered);
    assert_eq!(list_big.focused_key, Some(4200));
    assert!(list_big.scroll.scroll_y > 100_000.0);
}

#[test]
fn m2_scrubber_down_preview_commit_and_cancel_with_single_undo_and_zero_hover_mutations() {
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum AppProperty {
        ExposureEv,
        CameraFovDeg,
    }

    let mut host = EditTransactionHost::<AppProperty>::default();
    let mut scrubber = Scrubber::new(
        WidgetId::from_label("fov_deg"),
        ScrubberSpec {
            label: "Camera FOV".into(),
            unit_suffix: " deg".into(),
            min: 20.0,
            max: 90.0,
            default_value: 52.0,
            step: 1.0,
            target: AppProperty::CameraFovDeg,
            has_override: false,
        },
        52.0,
    );
    scrubber.rect = Rect::new(10.0, 10.0, 220.0, 28.0);
    scrubber.clip_rect = Rect::new(0.0, 0.0, 260.0, 400.0);

    // Hover changes only PAINT|SEMANTICS and performs 0 edit commands
    assert_eq!(scrubber.set_hovered(true), Dirty::PAINT_AND_SEMANTICS);
    assert_eq!(host.undo_commits_emitted, 0);

    // Down -> Shift fine drag Preview* -> Up (Commit) produces EXACTLY 1 Undo commit
    let mut cx = EventCx::default();
    scrubber.handle_event(
        &UiEvent::PointerDown {
            x: 100.0,
            y: 20.0,
            button: PointerButton::Left,
            click_count: 1,
            mods: Modifiers::default(),
        },
        &mut || host.allocate_gesture(),
        &mut cx,
    );
    scrubber.handle_event(
        &UiEvent::PointerMove {
            x: 140.0,
            y: 20.0,
            dx: 40.0,
            dy: 0.0,
            mods: Modifiers {
                shift: true,
                ..Default::default()
            },
        },
        &mut || host.allocate_gesture(),
        &mut cx,
    );
    scrubber.handle_event(
        &UiEvent::PointerUp {
            x: 140.0,
            y: 20.0,
            button: PointerButton::Left,
            mods: Modifiers::default(),
        },
        &mut || host.allocate_gesture(),
        &mut cx,
    );
    let mut commits = 0;
    for cmd in cx.actions {
        if let EditHostOutcome::CommitUndoStep { target, .. } = host.handle(cmd) {
            assert_eq!(target, AppProperty::CameraFovDeg);
            assert_ne!(target, AppProperty::ExposureEv);
            commits += 1;
        }
    }
    assert_eq!(commits, 1);
    assert_eq!(host.undo_commits_emitted, 1);
    let committed_val = scrubber.value;
    assert!(
        committed_val > 52.0 && committed_val < 56.0,
        "Shift drag should be fine-grained: {committed_val}"
    );

    // Second drag cancelled via Escape restores baseline cleanly with 0 new Undo commits!
    let mut cx2 = EventCx::default();
    scrubber.handle_event(
        &UiEvent::PointerDown {
            x: 100.0,
            y: 20.0,
            button: PointerButton::Left,
            click_count: 1,
            mods: Modifiers::default(),
        },
        &mut || host.allocate_gesture(),
        &mut cx2,
    );
    scrubber.handle_event(
        &UiEvent::PointerMove {
            x: 180.0,
            y: 20.0,
            dx: 80.0,
            dy: 0.0,
            mods: Modifiers::default(),
        },
        &mut || host.allocate_gesture(),
        &mut cx2,
    );
    scrubber.handle_event(
        &UiEvent::KeyDown {
            key: KeyCode::Escape,
            text: None,
            mods: Modifiers::default(),
        },
        &mut || host.allocate_gesture(),
        &mut cx2,
    );
    for cmd in cx2.actions {
        host.handle(cmd);
    }
    assert!((scrubber.value - committed_val).abs() < 1e-5);
    assert_eq!(host.undo_commits_emitted, 1);
    assert_eq!(host.cancels_executed, 1);
}

#[test]
fn m2_text_input_ime_preedit_commit_and_router_focus_cancel() {
    let mut router = EventRouter::default();
    let wid = WidgetId::from_label("search_box");
    let mut input = TextInput::new(wid, "Search...");
    input.rect = Rect::new(10.0, 10.0, 200.0, 28.0);
    router.register_hit(HitEntry {
        id: wid,
        rect: input.rect,
        clip: Rect::new(0.0, 0.0, 400.0, 400.0),
        z_layer: 1,
        is_modal: false,
        accepts_focus: true,
    });

    let mut cx = EventCx::default();
    input.handle_event(
        &UiEvent::PointerDown {
            x: 20.0,
            y: 20.0,
            button: PointerButton::Left,
            click_count: 1,
            mods: Modifiers::default(),
        },
        &mut cx,
    );
    router.text_input_focused = input.focused;
    assert!(router.suppresses_shortcuts());

    input.handle_event(
        &UiEvent::Ime(ImeEvent::Preedit {
            text: "č".into(),
            cursor: Some((0, 2)),
        }),
        &mut cx,
    );
    assert_eq!(input.ime_preedit.as_deref(), Some("č"));

    input.handle_event(&UiEvent::Ime(ImeEvent::Commit("človek".into())), &mut cx);
    assert_eq!(input.ime_preedit, None);
    assert_eq!(input.text, "človek");

    // Capture cancel guarantees at most one cancel dispatch on focus loss
    router.set_capture(wid);
    assert_eq!(router.cancel_active_capture(), Some(wid));
    assert_eq!(router.cancel_active_capture(), None);
    assert_eq!(router.cancel_count, 1);

    // AccessKit tree export
    let mut sem = SemanticsTreeBuilder::default();
    sem.clear("Test Window", Rect::new(0.0, 0.0, 800.0, 600.0));
    sem.push(input.semantic_node());
    sem.focused = Some(wid);
    let update = sem.build_tree_update(2.0);
    assert_eq!(update.nodes.len(), 2);
    assert_eq!(update.focus, wid.accesskit_id());
}

#[test]
fn track_aligned_slider_row_and_disabled_controls() {
    // TrackAlignedSliderRow shares exact vertical centerline across icon, track, and trailing readout
    let row =
        TrackAlignedSliderRow::build(12.0, 256.0, 100.0, 24.0, 12.0, 20.0, Some((42.0, 28.0, 8.0)));
    let icon_cy = row.icon_rect.y + row.icon_rect.height * 0.5;
    let track_cy = row.track_rect.y + row.track_rect.height * 0.5;
    let trail = row.trailing_rect.expect("trailing rect");
    let trail_cy = trail.y + trail.height * 0.5;
    assert!((icon_cy - 100.0).abs() < 1e-4);
    assert!((track_cy - 100.0).abs() < 1e-4);
    assert!((trail_cy - 100.0).abs() < 1e-4);

    let cy = centered_text_y(Rect::new(0.0, 10.0, 100.0, 24.0), 12.0);
    assert!((cy - (10.0 + (24.0 - 12.0 * TEXT_LINE_HEIGHT_RATIO) * 0.5)).abs() < 1e-4);

    // Disabled Button ignores hover, clears interactive flags on update, and omits Action::Click
    let mut btn = Button::new(
        WidgetId::from_label("undo_btn"),
        ButtonProps {
            label: "Undo".into(),
            icon: None,
            active: false,
            disabled: false,
            tooltip: None,
        },
    );
    assert_eq!(btn.set_hovered(true), Dirty::PAINT_AND_SEMANTICS);
    btn.pressed = true;
    btn.focused = true;
    let mut disabled_props = btn.props.clone();
    disabled_props.disabled = true;
    assert_eq!(btn.update(&disabled_props), Dirty::PAINT_AND_SEMANTICS);
    assert!(!btn.hovered && !btn.pressed && !btn.focused);
    assert_eq!(btn.set_hovered(true), Dirty::NONE);
    assert!(!btn.hovered);
    assert!(btn.semantic_node().actions.is_empty());

    // EventRouter skips disabled widgets on hit_test and focus traversal
    let mut router = EventRouter::default();
    let wid = WidgetId::from_label("disabled_ctrl");
    router.register_hit_with_state(
        HitEntry {
            id: wid,
            rect: Rect::new(0.0, 0.0, 40.0, 40.0),
            clip: Rect::new(0.0, 0.0, 200.0, 200.0),
            z_layer: 1,
            is_modal: false,
            accepts_focus: true,
        },
        true,
    );
    assert_eq!(router.hit_test(20.0, 20.0), None);
    assert_eq!(router.advance_focus(false), None);
}

#[test]
fn generic_icon_button_and_configurable_discrete_timeline_support_arbitrary_domains() {
    use primat_render2d::{
        IconAsset, LineCap, LineJoin, PaintOp, PathCmd, SpriteRegion, SpriteSheetId,
        StaticVectorIcon, StaticVectorLayer, StyleColorSlot,
    };

    static ICON_CMDS: &[PathCmd] = &[
        PathCmd::MoveTo(2.0, 2.0),
        PathCmd::LineTo(14.0, 8.0),
        PathCmd::LineTo(2.0, 14.0),
        PathCmd::Close,
    ];
    static ICON_LAYERS: &[StaticVectorLayer] = &[StaticVectorLayer {
        commands: ICON_CMDS,
        fill_rule: None,
        fill_rgba8: [0, 0, 0, 0],
        stroke_rgba8: [255, 255, 255, 255],
        stroke_width: 1.5,
        stroke_cap: LineCap::Round,
        stroke_join: LineJoin::Round,
        stroke_miter: 4.0,
        color_slot: StyleColorSlot::Foreground,
    }];
    static PLAY_ICON: StaticVectorIcon = StaticVectorIcon {
        name: "play",
        viewbox: [0.0, 0.0, 16.0, 16.0],
        layers: ICON_LAYERS,
        has_raster_fallback: false,
    };

    let mut vec_btn = Button::new(
        WidgetId::from_label("play_vec"),
        ButtonProps {
            label: "Play".into(),
            icon: Some(IconAsset::Vector(&PLAY_ICON)),
            active: false,
            disabled: false,
            tooltip: None,
        },
    );
    vec_btn.rect = Rect::new(0.0, 0.0, 80.0, 28.0);
    let mut sprite_btn = Button::new(
        WidgetId::from_label("play_spr"),
        ButtonProps {
            label: String::new(),
            icon: Some(IconAsset::Sprite(SpriteRegion::from_sheet(
                SpriteSheetId(7),
                [0.0, 0.0, 0.5, 0.5],
                [16.0, 16.0],
            ))),
            active: true,
            disabled: false,
            tooltip: Some("Sprite Button".into()),
        },
    );
    sprite_btn.rect = Rect::new(90.0, 0.0, 32.0, 28.0);

    let theme = UiTheme::default();
    let mut chunk = PaintChunk::new(PaintChunkId(1), 1, 0);
    vec_btn.paint_into(&mut chunk, &theme);
    sprite_btn.paint_into(&mut chunk, &theme);
    assert!(
        chunk
            .ops
            .iter()
            .any(|op| matches!(op, PaintOp::PathStroke { .. })),
        "Vector IconAsset button must emit PathStroke"
    );
    assert!(
        chunk.ops.iter().any(|op| matches!(op, PaintOp::Sprite { .. })),
        "Sprite IconAsset button must emit Sprite"
    );

    let mut tl = DiscreteTimeline::new(
        WidgetId::from_label("anim_frames"),
        DiscreteTimelineSpec {
            min_step: 10,
            max_step: 250,
            major_step_interval: 30,
            track_padding: 20.0,
        },
        130,
    );
    tl.rect = Rect::new(0.0, 40.0, 520.0, 48.0);
    tl.marked_steps = vec![10, 70, 190];
    assert_eq!(tl.step_from_x(tl.x_for_step(10)), 10);
    assert_eq!(tl.step_from_x(tl.x_for_step(130)), 130);
    assert_eq!(tl.step_from_x(tl.x_for_step(250)), 250);
    tl.paint_into(&mut chunk, &theme);
}

#[test]
fn p3_component_unification_shaped_text_input_scrubber_focus_loss_and_batching() {
    use primat_gpu::{Extent2D, SubmissionSerial};
    use primat_render2d::{CompiledRender2dFrame, PaintOp, Render2dCompiler, TextEngine};

    fn drive_component_measure_arrange<C: Component>(
        comp: &mut C,
        props: &C::Props,
        rect: Rect,
        cx: &mut LayoutCx,
    ) -> Size {
        let _ = comp.update(props);
        let s = comp.measure(Constraints::loose(rect.width, rect.height), cx);
        comp.arrange(rect, cx);
        s
    }

    let mut text_eng = TextEngine::new();
    let mut lcx = LayoutCx::new(2.0, Some(&mut text_eng));

    // 1. All 5 widgets (`Button`, `TextInput`, `Scrubber`, `DiscreteTimeline`, `VirtualList`) implement `Component`!
    let mut ti = TextInput::new(WidgetId::from_label("ti_p3"), "Enter name");
    let ti_props = TextInputProps {
        text: "iiiiWWWW".into(),
        placeholder: "Enter name".into(),
        font_size: 14.0,
        monospace: false, // proportional font!
        disabled: false,
    };
    let ti_sz = drive_component_measure_arrange(
        &mut ti,
        &ti_props,
        Rect::new(10.0, 10.0, 90.0, 28.0),
        &mut lcx,
    );
    assert!(ti_sz.width >= 80.0 && ti_sz.height >= 28.0);

    let mut scrub = Scrubber::new(
        WidgetId::from_label("sc_p3"),
        ScrubberSpec {
            label: "Gain".into(),
            unit_suffix: " dB".into(),
            min: -12.0,
            max: 12.0,
            default_value: 0.0,
            step: 0.5,
            target: OpaqueEditTarget(1),
            has_override: false,
        },
        0.0,
    );
    let sc_props = ScrubberProps {
        spec: scrub.spec.clone(),
        value: 1.5,
        clip_rect: Rect::new(0.0, 0.0, 200.0, 100.0),
    };
    drive_component_measure_arrange(
        &mut scrub,
        &sc_props,
        Rect::new(10.0, 44.0, 180.0, 28.0),
        &mut lcx,
    );

    let mut tl = DiscreteTimeline::new(
        WidgetId::from_label("tl_p3"),
        DiscreteTimelineSpec::default(),
        20,
    );
    let tl_props = DiscreteTimelineProps {
        spec: DiscreteTimelineSpec::default(),
        active_step: 25,
        marked_steps: vec![10, 50],
    };
    drive_component_measure_arrange(
        &mut tl,
        &tl_props,
        Rect::new(10.0, 80.0, 300.0, 44.0),
        &mut lcx,
    );
    assert_eq!(tl.active_step, 25);

    let mut vl = VirtualList::new(WidgetId::from_label("vl_p3"), 24.0);
    let vl_props = VirtualListProps {
        keys: (100u32..200u32).collect(),
        row_height: 24.0,
    };
    drive_component_measure_arrange(
        &mut vl,
        &vl_props,
        Rect::new(10.0, 130.0, 240.0, 160.0),
        &mut lcx,
    );
    assert_eq!(vl.index_of_key(&vl_props.keys, 142), Some(42));

    let mut pcx = PaintCx::new(Rect::new(0.0, 0.0, 400.0, 400.0), 2.0);
    ti.paint(&mut pcx);
    scrub.paint(&mut pcx);
    tl.paint(&mut pcx);
    vl.paint(&mut pcx);
    assert!(
        pcx.paint_ops_emitted > 0,
        "PaintCx::paint_ops_emitted must track emitted ops"
    );

    // 2. `TextInput`: `Shift+Home` & `Shift+End` selection + `scroll_x` auto-scrolling on long strings!
    let mut ecx = EventCx::default();
    ti.set_text("hello_world_long_identifier_0123456789");
    assert!(
        ti.scroll_x > 0.0,
        "long string exceeding 90pt TextInput width must scroll horizontally, scroll_x={}",
        ti.scroll_x
    );
    ti.focused = true;
    // Caret is at end; `Shift+Home` must select `[0..len]` and scroll back to `0.0`!
    ti.handle_event(
        &UiEvent::KeyDown {
            key: KeyCode::Home,
            text: None,
            mods: Modifiers {
                shift: true,
                ..Default::default()
            },
        },
        &mut ecx,
    );
    assert_eq!(ti.selection_range(), Some((0, ti.text.len())));
    assert_eq!(ti.scroll_x, 0.0);

    // Collapse to 0, then `Shift+End` must select `[0..len]`!
    ti.selection_anchor = None;
    ti.caret_byte = 0;
    ti.handle_event(
        &UiEvent::KeyDown {
            key: KeyCode::End,
            text: None,
            mods: Modifiers {
                shift: true,
                ..Default::default()
            },
        },
        &mut ecx,
    );
    assert_eq!(ti.selection_range(), Some((0, ti.text.len())));

    // 3. `Scrubber` inline-edit: outside click & focus-loss commit/cancel + `clip_rect` enforcement!
    let mut host = EditTransactionHost::default();
    let mut sc_cx = EventCx::default();
    // Double-click to enter inline edit (baseline = 1.5)
    scrub.handle_event(
        &UiEvent::PointerDown {
            x: 50.0,
            y: 55.0,
            button: PointerButton::Left,
            click_count: 2,
            mods: Modifiers::default(),
        },
        &mut || host.allocate_gesture(),
        &mut sc_cx,
    );
    assert!(scrub.is_inline_editing());

    // Verify `Scrubber::paint_into` wraps `inline_edit` in `PushClip(self.clip_rect)`!
    let mut base_ch = PaintChunk::new(PaintChunkId(1), 1, 0);
    let mut over_ch = PaintChunk::new(PaintChunkId(2), 1, 1);
    scrub.paint_into(&mut base_ch, &mut over_ch, &UiTheme::default());
    assert!(
        matches!(over_ch.ops.first(), Some(PaintOp::PushClip(_)))
            && matches!(over_ch.ops.last(), Some(PaintOp::PopClip)),
        "Scrubber inline editor must be clipped to `clip_rect`"
    );

    // Type "7.5" then click OUTSIDE `scrub.rect` -> must commit 7.5 and close inline edit!
    scrub.handle_event(
        &UiEvent::KeyDown {
            key: KeyCode::Char('7'),
            text: Some("7.5".into()),
            mods: Modifiers::default(),
        },
        &mut || host.allocate_gesture(),
        &mut sc_cx,
    );
    let out_click = scrub.handle_event(
        &UiEvent::PointerDown {
            x: 300.0,
            y: 300.0,
            button: PointerButton::Left,
            click_count: 1,
            mods: Modifiers::default(),
        },
        &mut || host.allocate_gesture(),
        &mut sc_cx,
    );
    assert_eq!(out_click, Handled::Ignored);
    assert!(!scrub.is_inline_editing());
    for cmd in sc_cx.actions.drain(..) {
        host.handle(cmd);
    }
    assert!((scrub.value - 7.5).abs() < 1e-4);
    assert_eq!(host.undo_commits_emitted, 1);

    // Re-open inline edit, type invalid "nan_bad", then lose focus -> must cancel & restore 7.5!
    scrub.focused = true;
    scrub.handle_event(
        &UiEvent::KeyDown {
            key: KeyCode::Enter,
            text: None,
            mods: Modifiers::default(),
        },
        &mut || host.allocate_gesture(),
        &mut sc_cx,
    );
    scrub.handle_event(
        &UiEvent::KeyDown {
            key: KeyCode::Char('x'),
            text: Some("bad_num".into()),
            mods: Modifiers::default(),
        },
        &mut || host.allocate_gesture(),
        &mut sc_cx,
    );
    scrub.set_focused(false, &mut sc_cx);
    assert!(!scrub.is_inline_editing());
    for cmd in sc_cx.actions.drain(..) {
        host.handle(cmd);
    }
    assert!((scrub.value - 7.5).abs() < 1e-4);
    assert_eq!(host.cancels_executed, 1);

    // 4. Non-interleaved draw batching: `VirtualList` (10+ rows) & `DiscreteTimeline` (100 ticks)
    // must each compile to <= 3 GPU draw calls instead of 20-30 interleaved batches!
    let mut compiler = Render2dCompiler::new();
    let mut compiled = CompiledRender2dFrame::default();
    let mut vl_chunk = PaintChunk::new(PaintChunkId(10), 1, 0);
    let mut router = EventRouter::default();
    vl.paint_and_register(
        &vl_props.keys,
        |i, k| format!("Item {i}: {k}"),
        &mut vl_chunk,
        &mut router,
        0,
    );
    compiler.compile_chunks(
        &[vl_chunk],
        Extent2D::new(400, 400),
        1.0,
        SubmissionSerial(1),
        SubmissionSerial(0),
        &mut compiled,
    );
    assert!(
        compiled.draw_call_count() <= 3,
        "VirtualList must batch all row rects and all row texts without interleaving, got {} draw calls",
        compiled.draw_call_count()
    );

    let mut tl_chunk = PaintChunk::new(PaintChunkId(11), 1, 0);
    tl.paint_into(&mut tl_chunk, &UiTheme::default());
    compiler.compile_chunks(
        &[tl_chunk],
        Extent2D::new(400, 400),
        1.0,
        SubmissionSerial(2),
        SubmissionSerial(1),
        &mut compiled,
    );
    assert!(
        compiled.draw_call_count() <= 2,
        "DiscreteTimeline must batch all ticks and all labels without interleaving, got {} draw calls",
        compiled.draw_call_count()
    );
}

#[test]
fn widgets_submodules_expose_identical_public_types() {
    let _: widgets::theme::UiTheme = UiTheme::default();
    let _: widgets::button::Button = Button::new(
        WidgetId::from_label("mod_btn"),
        widgets::button::ButtonProps {
            label: "Test".into(),
            icon: None,
            active: false,
            disabled: false,
            tooltip: None,
        },
    );
    let _: widgets::text_input::TextInput = TextInput::new(WidgetId::from_label("mod_ti"), "");
    let _: widgets::scrubber::Scrubber = Scrubber::new(
        WidgetId::from_label("mod_sc"),
        widgets::scrubber::ScrubberSpec {
            label: "Val".into(),
            unit_suffix: String::new(),
            min: 0.0,
            max: 1.0,
            default_value: 0.5,
            step: 0.1,
            target: OpaqueEditTarget(0),
            has_override: false,
        },
        0.5,
    );
    let _: widgets::discrete_timeline::DiscreteTimeline = DiscreteTimeline::new(
        WidgetId::from_label("mod_tl"),
        widgets::discrete_timeline::DiscreteTimelineSpec::default(),
        0,
    );
}
