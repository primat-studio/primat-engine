use primat_gpu::{
    AlphaMode, ColorEncoding, DEFAULT_RENDER2D_CACHE_BUDGET_BYTES, Extent2D, GpuDependency,
    LinearClearColor, NativeGpu, Rect, SampleLeaseId, TextureDesc, TextureFormat, TextureOrigin,
    TextureRegion, TextureUsage, ViewportId, ViewportSource,
};
use primat_render2d::{
    Affine2D, ClipRegion, Color, CornerRadii, FillRule, GradientStop, Paint, PaintChunk,
    PaintChunkId, PaintOp, PathCmd, PathTessellationCache, Render2dHost, Renderer2d, SpriteRegion,
    SpriteSheetId, StrokeStyle, build_m1_reference_scene, hash_text_layout_key, linear_to_srgb,
    srgb_to_linear,
};

#[test]
fn m1_golden_accuracy_premul_alpha_clips_evenodd_text_4viewports_and_scales() {
    let mut gpu = NativeGpu::create_system_default().unwrap();
    let mut r2d = Renderer2d::new(&mut gpu).unwrap();

    // Prepare 4 distinct GPU ViewportSources to verify simultaneous 4-viewport composition!
    let vp_colors = [
        LinearClearColor {
            r: 0.75,
            g: 0.04,
            b: 0.04,
            a: 1.0,
        },
        LinearClearColor {
            r: 0.04,
            g: 0.72,
            b: 0.06,
            a: 1.0,
        },
        LinearClearColor {
            r: 0.05,
            g: 0.14,
            b: 0.80,
            a: 1.0,
        },
        LinearClearColor {
            r: 0.78,
            g: 0.62,
            b: 0.04,
            a: 1.0,
        },
    ];
    let vp_ext = Extent2D::new(64, 48);
    let mut vp_tex_ids = Vec::with_capacity(4);
    let mut vp_sources = Vec::with_capacity(4);
    for (idx, clear) in vp_colors.iter().enumerate() {
        let (tex_id, view_id) = gpu
            .create_texture(
                TextureDesc {
                    extent_px: vp_ext,
                    format: TextureFormat::Bgra8UnormSrgb,
                    usage: TextureUsage::RENDER_TARGET | TextureUsage::SAMPLED,
                    samples: 1,
                },
                false,
            )
            .unwrap();
        let diag = r2d
            .render_to_offscreen_texture(
                &mut gpu,
                tex_id,
                vp_ext,
                1.0,
                *clear,
                &[],
                true,
            )
            .unwrap();
        vp_tex_ids.push(tex_id);
        vp_sources.push(ViewportSource {
            slot: ViewportId(idx as u32),
            output: view_id,
            extent_px: vp_ext,
            content_revision: 1,
            target_generation: 1,
            color: ColorEncoding::Srgb,
            alpha: AlphaMode::Opaque,
            origin: TextureOrigin::TopLeft,
            source_uv: Rect::UNIT_UV,
            ready: GpuDependency::CompletedSubmission(diag.serial),
            lease: SampleLeaseId(0),
        });
    }

    for &scale in &[1.0f32, 1.5, 2.0] {
        let w = (600.0 * scale).round() as u32;
        let h = (500.0 * scale).round() as u32;
        let extent = Extent2D::new(w, h);
        let (target_tex, _) = gpu
            .create_texture(
                TextureDesc {
                    extent_px: extent,
                    format: TextureFormat::Bgra8UnormSrgb,
                    usage: TextureUsage::RENDER_TARGET | TextureUsage::TRANSFER_SRC,
                    samples: 1,
                },
                false,
            )
            .unwrap();

        let chunks = build_m1_reference_scene(&vp_sources);
        let diag = r2d
            .render_to_offscreen_texture(
                &mut gpu,
                target_tex,
                extent,
                scale,
                LinearClearColor::DARK_DEFAULT,
                &chunks,
                true,
            )
            .unwrap();
        assert!(diag.draw_calls > 0);
        assert!(gpu.cache_budget.used_bytes() <= DEFAULT_RENDER2D_CACHE_BUDGET_BYTES);

        let rgba = gpu.readback_texture_rgba8_for_test(target_tex).unwrap();
        let sample_px = |lx: f32, ly: f32| -> [u8; 4] {
            let x = ((lx * scale).round() as u32).min(w - 1) as usize;
            let y = ((ly * scale).round() as u32).min(h - 1) as usize;
            let i = (y * w as usize + x) * 4;
            [rgba[i], rgba[i + 1], rgba[i + 2], rgba[i + 3]]
        };

        // 1. Flat SDR interior accuracy <= 2/255 (§8)
        let flat = sample_px(30.0, 30.0);
        assert!(
            (flat[0] as i32 - 64).abs() <= 2,
            "R mismatch at scale {scale}: {flat:?}"
        );
        assert!(
            (flat[1] as i32 - 128).abs() <= 2,
            "G mismatch at scale {scale}: {flat:?}"
        );
        assert!(
            (flat[2] as i32 - 220).abs() <= 2,
            "B mismatch at scale {scale}: {flat:?}"
        );

        // 2. Linear premultiplied 50% alpha blend over blue tile (exact analytical linear blend <= 2/255!)
        let blend = sample_px(80.0, 50.0);
        let a = 128.0 / 255.0;
        let exp_r = (linear_to_srgb(
            srgb_to_linear(240.0 / 255.0) * a + srgb_to_linear(64.0 / 255.0) * (1.0 - a),
        ) * 255.0)
            .round() as i32;
        let exp_g = (linear_to_srgb(
            srgb_to_linear(80.0 / 255.0) * a + srgb_to_linear(128.0 / 255.0) * (1.0 - a),
        ) * 255.0)
            .round() as i32;
        let exp_b = (linear_to_srgb(
            srgb_to_linear(60.0 / 255.0) * a + srgb_to_linear(220.0 / 255.0) * (1.0 - a),
        ) * 255.0)
            .round() as i32;
        assert!(
            (blend[0] as i32 - exp_r).abs() <= 2,
            "blend R mismatch {blend:?} vs {exp_r}"
        );
        assert!(
            (blend[1] as i32 - exp_g).abs() <= 2,
            "blend G mismatch {blend:?} vs {exp_g}"
        );
        assert!(
            (blend[2] as i32 - exp_b).abs() <= 2,
            "blend B mismatch {blend:?} vs {exp_b}"
        );

        // 3. Nested clip: yellow inside inner clip (80, 150), teal in outer clip (36, 150), dark outside (17, 117) rounded corner
        let inner = sample_px(80.0, 150.0);
        assert!((inner[0] as i32 - 230).abs() <= 2 && (inner[1] as i32 - 190).abs() <= 2);
        let outer = sample_px(36.0, 150.0);
        assert!((outer[0] as i32 - 28).abs() <= 2 && (outer[1] as i32 - 150).abs() <= 2);
        let clipped_corner = sample_px(17.0, 117.0);
        assert!(
            clipped_corner[1] < 40,
            "rounded clip corner must exclude teal: {clipped_corner:?}"
        );

        // 4. NonZero donut center is filled green; EvenOdd donut center has a hole (dark studio clear!)
        let nz_center = sample_px(240.0, 162.0);
        assert!(
            (nz_center[1] as i32 - 200).abs() <= 3,
            "NonZero center must be filled: {nz_center:?}"
        );
        let eo_center = sample_px(336.0, 162.0);
        assert!(
            eo_center[0] < 30 && eo_center[1] < 30,
            "EvenOdd center must be hollow: {eo_center:?}"
        );
        let eo_ring = sample_px(364.0, 162.0);
        assert!(
            (eo_ring[0] as i32 - 230).abs() <= 3,
            "EvenOdd ring must be coral: {eo_ring:?}"
        );

        // 5. Radial gradient lens center brighter than outer rim
        let lens_center = sample_px(440.0, 154.0);
        let lens_rim = sample_px(412.0, 154.0);
        assert!(
            lens_center[2] > lens_rim[2] + 40,
            "radial gradient center must be brighter than rim: center={lens_center:?}, rim={lens_rim:?}"
        );

        // 6. Slovak diacritics & mixed bidi text rows contain crisp bright glyph strokes
        let y_start = (226.0 * scale).round() as u32;
        let y_end = (274.0 * scale).round() as u32;
        let x_end = (520.0 * scale).round() as u32;
        let mut bright_glyph_px = 0usize;
        for py in y_start..y_end {
            for px in ((16.0 * scale) as u32)..x_end {
                let idx = ((py * w + px) * 4) as usize;
                if rgba[idx] > 140 && rgba[idx + 1] > 150 && rgba[idx + 2] > 170 {
                    bright_glyph_px += 1;
                }
            }
        }
        assert!(
            bright_glyph_px >= 60,
            "Slovak diacritics & mixed bidi text must render visible glyphs at scale {scale}, got {bright_glyph_px}"
        );

        // 7. All 4 composited viewports match their distinct colors (and rounded corners clip!)
        let vp0 = sample_px(82.0, 332.0);
        let vp1 = sample_px(226.0, 332.0);
        let vp2 = sample_px(82.0, 428.0);
        let vp3 = sample_px(226.0, 428.0);
        assert!(vp0[0] > 200 && vp0[1] < 80, "vp0 red mismatch: {vp0:?}");
        assert!(vp1[1] > 200 && vp1[0] < 80, "vp1 green mismatch: {vp1:?}");
        assert!(vp2[2] > 200 && vp2[0] < 90, "vp2 blue mismatch: {vp2:?}");
        assert!(
            vp3[0] > 200 && vp3[1] > 180 && vp3[2] < 80,
            "vp3 gold mismatch: {vp3:?}"
        );
        let vp0_clipped_corner = sample_px(16.5, 290.5);
        assert!(
            vp0_clipped_corner[0] < 80,
            "viewport rounded corner must clip red content: {vp0_clipped_corner:?}"
        );

        gpu.destroy_texture_deferred(target_tex).unwrap();
    }

    for id in vp_tex_ids {
        gpu.destroy_texture_deferred(id).unwrap();
    }
    r2d.shutdown(&mut gpu);
    gpu.wait_for_idle();
    assert_eq!(gpu.registry().active_texture_count(), 0);
    assert_eq!(gpu.cache_budget.used_bytes(), 0);
}

#[test]
fn r1_joint_transaction_encodes_3d_pass_and_2d_composite_in_single_cb() {
    let mut gpu = NativeGpu::create_system_default().unwrap();
    let mut r2d = Renderer2d::new(&mut gpu).unwrap();

    let vp_ext = Extent2D::new(64, 64);
    let out_ext = Extent2D::new(128, 128);
    let (vp_tex, vp_view) = gpu
        .create_texture(
            TextureDesc {
                extent_px: vp_ext,
                format: TextureFormat::Bgra8UnormSrgb,
                usage: TextureUsage::RENDER_TARGET | TextureUsage::SAMPLED,
                samples: 1,
            },
            false,
        )
        .unwrap();
    let (out_tex, _) = gpu
        .create_texture(
            TextureDesc {
                extent_px: out_ext,
                format: TextureFormat::Bgra8UnormSrgb,
                usage: TextureUsage::RENDER_TARGET | TextureUsage::TRANSFER_SRC,
                samples: 1,
            },
            false,
        )
        .unwrap();

    let tx = gpu.try_begin_frame().unwrap();
    // Simulated 3D pass rendering bright linear green into `vp_tex` inside the SAME transaction
    r2d.compile_for_target(&gpu, &[], vp_ext, 1.0, tx.serial());
    r2d.encode_compiled_into_offscreen_texture(
        &mut gpu,
        &tx,
        vp_tex,
        vp_ext,
        1.0,
        LinearClearColor {
            r: 0.02,
            g: 0.60,
            b: 0.04,
            a: 1.0,
        },
    )
    .unwrap();

    // Compose viewport with SameSubmissionSerial(tx.serial()) via compile_for_target + encode_compiled_into_offscreen_texture
    let mut chunk = PaintChunk::new(PaintChunkId(1), 1, 0);
    chunk.push(PaintOp::CompositeViewport {
        rect: Rect::new(16.0, 16.0, 64.0, 64.0),
        radii: CornerRadii::ZERO,
        source: ViewportSource {
            slot: ViewportId(0),
            output: vp_view,
            extent_px: vp_ext,
            content_revision: 1,
            target_generation: 1,
            color: ColorEncoding::Srgb,
            alpha: AlphaMode::Opaque,
            origin: TextureOrigin::TopLeft,
            source_uv: Rect::UNIT_UV,
            ready: GpuDependency::SameSubmissionSerial(tx.serial()),
            lease: SampleLeaseId(0),
        },
    });

    r2d.compile_for_target(&gpu, &[chunk], out_ext, 1.0, tx.serial());
    let (_upload_bytes, draw_calls) = r2d
        .encode_compiled_into_offscreen_texture(
            &mut gpu,
            &tx,
            out_tex,
            out_ext,
            1.0,
            LinearClearColor::DARK_DEFAULT,
        )
        .unwrap();
    assert!(draw_calls >= 1);
    gpu.commit_frame(tx, None, true);

    let rgba = gpu.readback_texture_rgba8_for_test(out_tex).unwrap();
    let inside = (48 * 128 + 48) * 4;
    assert!(
        rgba[inside + 1] > 180 && rgba[inside] < 60,
        "expected bright green joint viewport pixel, got {:?}",
        &rgba[inside..inside + 4]
    );
    let outside = (4 * 128 + 4) * 4;
    assert!(
        rgba[outside + 1] < 30,
        "expected dark studio clear outside viewport, got {:?}",
        &rgba[outside..outside + 4]
    );

    gpu.destroy_texture_deferred(vp_tex).unwrap();
    gpu.destroy_texture_deferred(out_tex).unwrap();
    r2d.shutdown(&mut gpu);
    gpu.wait_for_idle();
    assert_eq!(gpu.registry().active_texture_count(), 0);
}

#[test]
fn caller_sprite_sheet_registration_avoids_unconditional_atlas_and_renders_region() {
    let mut gpu = NativeGpu::create_system_default().unwrap();
    let mut r2d = Renderer2d::new(&mut gpu).unwrap();

    let base_budget = gpu.cache_budget.used_bytes();
    let expected_core_budget =
        r2d.compiler.text.atlas_memory_bytes() + (r2d.compiler.gradients.extent().pixel_count() * 4);
    assert_eq!(
        base_budget, expected_core_budget,
        "Renderer2d::new must not allocate any application sprite atlas by default"
    );
    let sheet_id = SpriteSheetId(42);
    assert!(!r2d.has_sprite_sheet(sheet_id));

    let sheet_ext = Extent2D::new(4, 4);
    let mut sheet_rgba = Vec::with_capacity(4 * 4 * 4);
    for _ in 0..16 {
        sheet_rgba.extend_from_slice(&[24, 210, 240, 255]);
    }
    let view = r2d
        .register_sprite_sheet_rgba8(&mut gpu, sheet_id, sheet_ext, &sheet_rgba)
        .unwrap();
    assert!(r2d.has_sprite_sheet(sheet_id));
    assert_eq!(r2d.sprite_sheet_view(sheet_id), Some(view));
    assert_eq!(gpu.cache_budget.used_bytes(), base_budget + 64);

    let out_ext = Extent2D::new(64, 64);
    let (out_tex, _) = gpu
        .create_texture(
            TextureDesc {
                extent_px: out_ext,
                format: TextureFormat::Bgra8UnormSrgb,
                usage: TextureUsage::RENDER_TARGET | TextureUsage::TRANSFER_SRC,
                samples: 1,
            },
            false,
        )
        .unwrap();

    let mut chunk = PaintChunk::new(PaintChunkId(1), 1, 0);
    let region = SpriteRegion::from_sheet(sheet_id, [0.0, 0.0, 1.0, 1.0], [32.0, 32.0]);
    chunk.sprite_fitted(region, Rect::new(16.0, 16.0, 32.0, 32.0), Color::WHITE);
    r2d.render_to_offscreen_texture(
        &mut gpu,
        out_tex,
        out_ext,
        1.0,
        LinearClearColor::DARK_DEFAULT,
        &[chunk.clone()],
        true,
    )
    .unwrap();

    let rgba = gpu.readback_texture_rgba8_for_test(out_tex).unwrap();
    let center = (32 * 64 + 32) * 4;
    assert!((rgba[center] as i32 - 24).abs() <= 2);
    assert!((rgba[center + 1] as i32 - 210).abs() <= 2);
    assert!((rgba[center + 2] as i32 - 240).abs() <= 2);

    // Unregistering releases budget and rejects draws to that sheet ID
    assert!(r2d.unregister_sprite_sheet(&mut gpu, sheet_id).unwrap());
    assert_eq!(gpu.cache_budget.used_bytes(), base_budget);
    assert!(
        r2d.render_to_offscreen_texture(
            &mut gpu,
            out_tex,
            out_ext,
            1.0,
            LinearClearColor::DARK_DEFAULT,
            &[chunk],
            true,
        )
        .is_err()
    );

    gpu.destroy_texture_deferred(out_tex).unwrap();
    r2d.shutdown(&mut gpu);
    gpu.wait_for_idle();
    assert_eq!(gpu.registry().active_texture_count(), 0);
}

#[test]
fn p2_cancel_frame_after_encoding_glyph_and_gradient_uploads_preserves_pixels() {
    let mut gpu = NativeGpu::create_system_default().unwrap();
    let mut r2d = Renderer2d::new(&mut gpu).unwrap();
    let mut r2d_ref = Renderer2d::new(&mut gpu).unwrap();
    gpu.wait_for_idle();

    let ext = Extent2D::new(240, 120);
    let mk_out = |gpu: &mut NativeGpu| {
        gpu.create_texture(
            TextureDesc {
                extent_px: ext,
                format: TextureFormat::Bgra8UnormSrgb,
                usage: TextureUsage::RENDER_TARGET | TextureUsage::TRANSFER_SRC,
                samples: 1,
            },
            false,
        )
        .unwrap()
        .0
    };
    let out_cancelled = mk_out(&mut gpu);
    let out_recovered = mk_out(&mut gpu);
    let out_ref = mk_out(&mut gpu);

    let build_scene = |text: &str| {
        let mut chunk = PaintChunk::new(PaintChunkId(1), 1, 0);
        chunk.push(PaintOp::RoundedRect {
            rect: Rect::new(8.0, 8.0, 224.0, 44.0),
            radii: CornerRadii::uniform(6.0),
            paint: Paint::LinearGradient {
                start: [8.0, 8.0],
                end: [232.0, 8.0],
                stops: vec![
                    GradientStop {
                        offset: 0.0,
                        color: Color::from_rgba8(240, 40, 40, 255),
                    },
                    GradientStop {
                        offset: 0.35,
                        color: Color::from_rgba8(40, 220, 80, 255),
                    },
                    GradientStop {
                        offset: 0.70,
                        color: Color::from_rgba8(40, 100, 245, 255),
                    },
                    GradientStop {
                        offset: 1.0,
                        color: Color::from_rgba8(245, 210, 40, 255),
                    },
                ],
            },
            border_width: 0.0,
            border_color: None,
        });
        chunk.text_styled(
            12.0,
            64.0,
            text.to_string(),
            18.0,
            Color::WHITE,
            None,
            false,
            true,
        );
        vec![chunk]
    };

    let chunks_a = build_scene("GLYPH_TX_CANCEL_0123");
    // Attempt 1: compile AND encode uploads into `tx1`, then CANCEL `tx1`!
    {
        let tx1 = gpu.try_begin_frame().unwrap();
        r2d.compile_for_target(&gpu, &chunks_a, ext, 1.0, tx1.serial());
        assert!(
            !r2d.last_frame().atlas_uploads.is_empty()
                && !r2d.last_frame().gradient_lut_uploads.is_empty(),
            "first unseen glyph & 4-stop gradient must stage uploads"
        );
        let (up_bytes, _) = r2d
            .encode_compiled_into_offscreen_texture(
                &mut gpu,
                &tx1,
                out_cancelled,
                ext,
                1.0,
                LinearClearColor::DARK_DEFAULT,
            )
            .unwrap();
        assert!(up_bytes > 0);
        gpu.cancel_frame(tx1);
    }

    // Attempt 2: compile additional unseen glyphs (`XYZ_89`) and cancel BEFORE encoding!
    let chunks_b = build_scene("GLYPH_TX_CANCEL_0123 XYZ_89");
    {
        let tx2 = gpu.try_begin_frame().unwrap();
        r2d.compile_for_target(&gpu, &chunks_b, ext, 1.0, tx2.serial());
        gpu.cancel_frame(tx2);
    }

    // Attempt 3: commit real render of `chunks_b` and compare pixel-for-pixel against clean `r2d_ref`!
    let diag = r2d
        .render_to_offscreen_texture(
            &mut gpu,
            out_recovered,
            ext,
            1.0,
            LinearClearColor::DARK_DEFAULT,
            &chunks_b,
            true,
        )
        .unwrap();
    assert!(
        diag.upload_bytes > 0,
        "recovered frame after cancellations must re-upload pending glyphs and LUT rows"
    );
    r2d_ref
        .render_to_offscreen_texture(
            &mut gpu,
            out_ref,
            ext,
            1.0,
            LinearClearColor::DARK_DEFAULT,
            &chunks_b,
            true,
        )
        .unwrap();

    let px_got = gpu.readback_texture_rgba8_for_test(out_recovered).unwrap();
    let px_ref = gpu.readback_texture_rgba8_for_test(out_ref).unwrap();
    assert_eq!(
        px_got, px_ref,
        "rendering after cancelled glyph & gradient uploads must match clean reference exactly"
    );

    let mut bright_text_px = 0usize;
    for y in 64..92u32 {
        for x in 12..228u32 {
            let idx = ((y * ext.width + x) * 4) as usize;
            if px_got[idx] > 150 && px_got[idx + 1] > 150 && px_got[idx + 2] > 150 {
                bright_text_px += 1;
            }
        }
    }
    assert!(
        bright_text_px >= 40,
        "expected visible white glyph strokes after cancel recovery, got {bright_text_px} bright px"
    );

    for t in [out_cancelled, out_recovered, out_ref] {
        gpu.destroy_texture_deferred(t).unwrap();
    }
    r2d.shutdown(&mut gpu);
    r2d_ref.shutdown(&mut gpu);
    gpu.wait_for_idle();
    assert_eq!(gpu.registry().active_texture_count(), 0);
    assert_eq!(gpu.cache_budget.used_bytes(), 0);
}

#[test]
fn p2_multiple_render2d_instances_coexist_and_shutdown_independently() {
    let mut gpu = NativeGpu::create_system_default().unwrap();
    let mut r2d_a = Renderer2d::new(&mut gpu).unwrap();
    let mut r2d_b = Renderer2d::new(&mut gpu).unwrap();
    assert_ne!(r2d_a.instance_id(), r2d_b.instance_id());

    let single_core = r2d_a.compiler.text.atlas_memory_bytes()
        + (r2d_a.compiler.gradients.extent().pixel_count() * 4);
    assert_eq!(
        gpu.cache_budget.used_bytes(),
        single_core * 2,
        "two Renderer2d instances must track distinct non-colliding cache budget entries"
    );

    let mut red_sheet = Vec::with_capacity(64);
    let mut green_sheet = Vec::with_capacity(64);
    for _ in 0..16 {
        red_sheet.extend_from_slice(&[240, 20, 20, 255]);
        green_sheet.extend_from_slice(&[20, 235, 40, 255]);
    }
    r2d_a
        .register_sprite_sheet_rgba8(
            &mut gpu,
            SpriteSheetId(1),
            Extent2D::new(4, 4),
            &red_sheet,
        )
        .unwrap();
    let host_b: &mut dyn Render2dHost = &mut r2d_b;
    host_b
        .register_sprite_sheet_rgba8(
            &mut gpu,
            SpriteSheetId(1),
            Extent2D::new(4, 4),
            &green_sheet,
        )
        .unwrap();
    assert_eq!(gpu.cache_budget.used_bytes(), single_core * 2 + 128);

    // Shut down `r2d_a`: `r2d_b`'s core budget and `SpriteSheetId(1)` MUST stay intact and render green!
    r2d_a.shutdown(&mut gpu);
    gpu.wait_for_idle();
    assert_eq!(gpu.cache_budget.used_bytes(), single_core + 64);

    let (out_tex, _) = gpu
        .create_texture(
            TextureDesc {
                extent_px: Extent2D::new(32, 32),
                format: TextureFormat::Bgra8UnormSrgb,
                usage: TextureUsage::RENDER_TARGET | TextureUsage::TRANSFER_SRC,
                samples: 1,
            },
            false,
        )
        .unwrap();
    let mut chunk = PaintChunk::new(PaintChunkId(1), 1, 0);
    chunk.sprite_fitted(
        SpriteRegion::from_sheet(SpriteSheetId(1), [0.0, 0.0, 1.0, 1.0], [16.0, 16.0]),
        Rect::new(8.0, 8.0, 16.0, 16.0),
        Color::WHITE,
    );
    let host_b: &mut dyn Render2dHost = &mut r2d_b;
    host_b
        .render_to_offscreen(
            &mut gpu,
            out_tex,
            Extent2D::new(32, 32),
            1.0,
            LinearClearColor::DARK_DEFAULT,
            &[chunk],
            true,
        )
        .unwrap();
    let rgba = gpu.readback_texture_rgba8_for_test(out_tex).unwrap();
    let c = (16 * 32 + 16) * 4;
    assert!(rgba[c + 1] > 220 && rgba[c] < 40);

    gpu.destroy_texture_deferred(out_tex).unwrap();
    host_b.shutdown(&mut gpu);
    gpu.wait_for_idle();
    assert_eq!(gpu.registry().active_texture_count(), 0);
    assert_eq!(gpu.cache_budget.used_bytes(), 0);
    assert_eq!(gpu.ring().pending_retirement_count(), 0);
}

#[test]
fn p2_nonblocking_ordered_queue_viewport_composite_and_inflight_sprite_retirement() {
    let mut gpu = NativeGpu::create_system_default().unwrap();
    let mut r2d = Renderer2d::new(&mut gpu).unwrap();

    let vp_ext = Extent2D::new(64, 64);
    let out_ext = Extent2D::new(96, 96);
    let (vp_tex, vp_view) = gpu
        .create_texture(
            TextureDesc {
                extent_px: vp_ext,
                format: TextureFormat::Bgra8UnormSrgb,
                usage: TextureUsage::RENDER_TARGET | TextureUsage::SAMPLED,
                samples: 1,
            },
            false,
        )
        .unwrap();
    let (out_tex, _) = gpu
        .create_texture(
            TextureDesc {
                extent_px: out_ext,
                format: TextureFormat::Bgra8UnormSrgb,
                usage: TextureUsage::RENDER_TARGET | TextureUsage::TRANSFER_SRC,
                samples: 1,
            },
            false,
        )
        .unwrap();

    let mut sprite_rgba = Vec::with_capacity(64);
    for _ in 0..16 {
        sprite_rgba.extend_from_slice(&[250, 120, 20, 255]);
    }
    r2d.register_sprite_sheet_rgba8(&mut gpu, SpriteSheetId(5), Extent2D::new(4, 4), &sprite_rgba)
        .unwrap();
    gpu.wait_for_idle();

    // Frame 1: produce `vp_tex` WITHOUT waiting (`wait_for_completion = false`)!
    let prod_serial = r2d
        .render_to_offscreen_texture(
            &mut gpu,
            vp_tex,
            vp_ext,
            1.0,
            LinearClearColor {
                r: 0.02,
                g: 0.55,
                b: 0.05,
                a: 1.0,
            },
            &[],
            false,
        )
        .unwrap()
        .serial;

    // Frame 2: immediately composite `vp_view` via `OrderedQueueSubmission` + `SpriteSheetId(5)` in `tx2`!
    let tx2 = gpu.try_begin_frame().unwrap();
    let mut chunk = PaintChunk::new(PaintChunkId(1), 1, 0);
    chunk.push(PaintOp::CompositeViewport {
        rect: Rect::new(8.0, 8.0, 64.0, 64.0),
        radii: CornerRadii::ZERO,
        source: ViewportSource {
            slot: ViewportId(0),
            output: vp_view,
            extent_px: vp_ext,
            content_revision: 1,
            target_generation: 1,
            color: ColorEncoding::Srgb,
            alpha: AlphaMode::Opaque,
            origin: TextureOrigin::TopLeft,
            source_uv: Rect::UNIT_UV,
            ready: GpuDependency::OrderedQueueSubmission {
                queue_id: gpu.queue_id(),
                serial: prod_serial,
            },
            lease: SampleLeaseId(0),
        },
    });
    chunk.sprite_fitted(
        SpriteRegion::from_sheet(SpriteSheetId(5), [0.0, 0.0, 1.0, 1.0], [16.0, 16.0]),
        Rect::new(76.0, 76.0, 16.0, 16.0),
        Color::WHITE,
    );
    r2d.compile_for_target(&gpu, &[chunk], out_ext, 1.0, tx2.serial());
    r2d.encode_compiled_into_offscreen_texture(
        &mut gpu,
        &tx2,
        out_tex,
        out_ext,
        1.0,
        LinearClearColor::DARK_DEFAULT,
    )
    .unwrap();

    // Unregister `SpriteSheetId(5)` WHILE `tx2` is active -> must stay deferred until `tx2` completes!
    assert!(r2d.unregister_sprite_sheet(&mut gpu, SpriteSheetId(5)).unwrap());
    assert!(gpu.ring().pending_retirement_count() >= 1);

    gpu.commit_frame(tx2, None, true);
    assert_eq!(gpu.ring().pending_retirement_count(), 0);

    let rgba = gpu.readback_texture_rgba8_for_test(out_tex).unwrap();
    let vp_px = (32 * 96 + 32) * 4;
    assert!(rgba[vp_px + 1] > 170 && rgba[vp_px] < 60);
    let sp_px = (84 * 96 + 84) * 4;
    assert!(rgba[sp_px] > 230 && rgba[sp_px + 1] > 100 && rgba[sp_px + 2] < 40);

    gpu.destroy_texture_deferred(vp_tex).unwrap();
    gpu.destroy_texture_deferred(out_tex).unwrap();
    r2d.shutdown(&mut gpu);
    gpu.wait_for_idle();
}

#[test]
fn p3_msaa_paths_fragment_gradients_isolated_blurred_layers_and_lut_growth() {
    let mut gpu = NativeGpu::create_system_default().unwrap();
    let mut r2d = Renderer2d::new(&mut gpu).unwrap();
    gpu.wait_for_idle();

    let ext = Extent2D::new(256, 192);
    let (out_tex, _) = gpu
        .create_texture(
            TextureDesc {
                extent_px: ext,
                format: TextureFormat::Bgra8UnormSrgb,
                usage: TextureUsage::RENDER_TARGET | TextureUsage::TRANSFER_SRC,
                samples: 1,
            },
            false,
        )
        .unwrap();

    let mut chunk = PaintChunk::new(PaintChunkId(1), 1, 0);

    // 1. Diagonal PathStroke over pure black -> 4x MSAA must produce intermediate anti-aliased edge coverage!
    chunk.push(PaintOp::PathStroke {
        cache_key: 0x5101,
        commands: vec![PathCmd::MoveTo(8.0, 8.0), PathCmd::LineTo(68.0, 38.0)],
        transform: Affine2D::IDENTITY,
        stroke: StrokeStyle {
            width: 4.0,
            ..Default::default()
        },
        paint: Paint::Solid(Color::WHITE),
    });

    // 2. Coarse 2-triangle PathFill with a sharp 3-stop horizontal gradient -> evaluated per-fragment!
    chunk.push(PaintOp::PathFill {
        cache_key: 0,
        commands: vec![
            PathCmd::MoveTo(80.0, 8.0),
            PathCmd::LineTo(160.0, 8.0),
            PathCmd::LineTo(160.0, 40.0),
            PathCmd::LineTo(80.0, 40.0),
            PathCmd::Close,
        ],
        transform: Affine2D::IDENTITY,
        fill_rule: FillRule::NonZero,
        paint: Paint::LinearGradient {
            start: [80.0, 24.0],
            end: [160.0, 24.0],
            stops: vec![
                GradientStop {
                    offset: 0.0,
                    color: Color::BLACK,
                },
                GradientStop {
                    offset: 0.5,
                    color: Color::from_rgba8(0, 255, 0, 255),
                },
                GradientStop {
                    offset: 1.0,
                    color: Color::BLACK,
                },
            ],
        },
    });

    // 3. 2-stop gradient with non-[0,1] offsets [0.25, 0.75] on x = 168..248
    chunk.push(PaintOp::SolidRect {
        rect: Rect::new(168.0, 8.0, 80.0, 32.0),
        paint: Paint::LinearGradient {
            start: [168.0, 24.0],
            end: [248.0, 24.0],
            stops: vec![
                GradientStop {
                    offset: 0.25,
                    color: Color::from_rgba8(255, 0, 0, 255),
                },
                GradientStop {
                    offset: 0.75,
                    color: Color::from_rgba8(0, 0, 255, 255),
                },
            ],
        },
    });

    // 4. Isolated `PushLayer { opacity: 0.5, blur_sigma: 0.0 }` with TWO overlapping white opaque rects
    chunk.push(PaintOp::PushLayer {
        bounds: Rect::new(8.0, 52.0, 84.0, 44.0),
        opacity: 0.5,
        blur_sigma: 0.0,
    });
    chunk.solid_rect(Rect::new(12.0, 56.0, 48.0, 36.0), Color::WHITE);
    chunk.solid_rect(Rect::new(36.0, 56.0, 48.0, 36.0), Color::WHITE);
    chunk.push(PaintOp::PopLayer);

    // 5. Blurred `PushLayer { opacity: 1.0, blur_sigma: 4.0 }` -> spreads energy outside hard rect [120..152, 60..88]!
    chunk.push(PaintOp::PushLayer {
        bounds: Rect::new(104.0, 48.0, 64.0, 56.0),
        opacity: 1.0,
        blur_sigma: 4.0,
    });
    chunk.solid_rect(Rect::new(120.0, 60.0, 32.0, 28.0), Color::WHITE);
    chunk.push(PaintOp::PopLayer);

    // 6. 3-level nested rounded `PushClip` chain!
    chunk.push(PaintOp::PushClip(ClipRegion::rounded(
        Rect::new(180.0, 52.0, 64.0, 48.0),
        CornerRadii::uniform(18.0),
    )));
    chunk.push(PaintOp::PushClip(ClipRegion::rounded(
        Rect::new(184.0, 54.0, 56.0, 44.0),
        CornerRadii::uniform(16.0),
    )));
    chunk.push(PaintOp::PushClip(ClipRegion::rounded(
        Rect::new(188.0, 56.0, 48.0, 40.0),
        CornerRadii::uniform(14.0),
    )));
    chunk.solid_rect(
        Rect::new(176.0, 48.0, 72.0, 56.0),
        Color::from_rgba8(240, 200, 40, 255),
    );
    chunk.push(PaintOp::PopClip);
    chunk.push(PaintOp::PopClip);
    chunk.push(PaintOp::PopClip);

    // 7. Push > 70 unique 3-stop gradients in ONE frame to force `GradientLutCache` growth (64 -> 128)
    for i in 0..72u32 {
        let gx = 8.0 + (i as f32) * 3.0;
        chunk.push(PaintOp::SolidRect {
            rect: Rect::new(gx, 120.0, 2.0, 24.0),
            paint: Paint::LinearGradient {
                start: [gx, 120.0],
                end: [gx, 144.0],
                stops: vec![
                    GradientStop {
                        offset: 0.0,
                        color: Color::from_rgba8((i * 3) as u8, 20, 40, 255),
                    },
                    GradientStop {
                        offset: 0.5,
                        color: Color::from_rgba8(40, (i * 3 + 17) as u8, 120, 255),
                    },
                    GradientStop {
                        offset: 1.0,
                        color: Color::from_rgba8(200, 80, (i * 2 + 5) as u8, 255),
                    },
                ],
            },
        });
    }
    chunk.text_styled(
        8.0,
        154.0,
        "COALESCED_BLIT_TEST_012345",
        14.0,
        Color::WHITE,
        None,
        false,
        true,
    );

    gpu.reset_blit_encoder_count();
    r2d.render_to_offscreen_texture(
        &mut gpu,
        out_tex,
        ext,
        1.0,
        LinearClearColor::TRANSPARENT,
        &[chunk],
        true,
    )
    .unwrap();
    assert_eq!(
        gpu.blit_encoder_count(),
        1,
        "all glyph + resized gradient LUT uploads must coalesce into 1 UploadEncoder"
    );
    assert!(
        r2d.compiler.gradients.max_rows >= 128,
        "GradientLutCache must dynamically grow past 64 rows without clobbering"
    );

    let rgba = gpu.readback_texture_rgba8_for_test(out_tex).unwrap();
    let px = |x: u32, y: u32| -> [u8; 4] {
        let idx = ((y * ext.width + x) * 4) as usize;
        [rgba[idx], rgba[idx + 1], rgba[idx + 2], rgba[idx + 3]]
    };

    if gpu.capabilities().supports_msaa_4x {
        let mut intermediate = 0usize;
        for y in 8..40 {
            for x in 8..68 {
                let a = px(x, y)[3];
                if (20..=235).contains(&a) {
                    intermediate += 1;
                }
            }
        }
        assert!(
            intermediate >= 12,
            "4x MSAA diagonal path stroke must produce smooth fractional edge pixels, got {intermediate}"
        );
    }

    let path_mid = px(120, 24);
    assert!(
        path_mid[1] > 220 && path_mid[0] < 20,
        "fragment path gradient midpoint must be bright green (and survive LUT resize), got {path_mid:?}"
    );

    let g_left = px(176, 24);
    let g_right = px(240, 24);
    assert!(
        g_left[0] > 245 && g_left[2] < 8,
        "t < 0.25 must clamp to stop 0 red: {g_left:?}"
    );
    assert!(
        g_right[2] > 245 && g_right[0] < 8,
        "t > 0.75 must clamp to stop 1 blue: {g_right:?}"
    );

    let solo = px(20, 72);
    let overlap = px(48, 72);
    assert!(
        (solo[3] as i32 - overlap[3] as i32).abs() <= 2 && (124..=132).contains(&overlap[3]),
        "isolated layer opacity=0.5 must not double-blend overlapping children: solo={solo:?}, overlap={overlap:?}"
    );

    let halo = px(117, 74);
    let blur_center = px(136, 74);
    assert!(
        halo[3] > 20 && halo[3] < blur_center[3],
        "blurred PushLayer must spread Gaussian halo outside source rect: halo={halo:?}, center={blur_center:?}"
    );

    assert_eq!(px(181, 53)[3], 0, "outside outer rounded clip must be clipped");
    assert!(
        px(189, 57)[3] < 40,
        "corner outside 3rd nested rounded clip (188,56,r=14) must be clipped, got {:?}",
        px(189, 57)
    );
    assert!(
        px(212, 76)[0] > 220,
        "interior of 3-level nested rounded clip must render: {:?}",
        px(212, 76)
    );

    gpu.destroy_texture_deferred(out_tex).unwrap();
    r2d.shutdown(&mut gpu);
    gpu.wait_for_idle();
    assert_eq!(gpu.registry().active_texture_count(), 0);
}

#[test]
fn p3_straight_alpha_premul_filtering_viewport_color_encoding_and_lru_caches() {
    let mut gpu = NativeGpu::create_system_default().unwrap();
    let mut r2d = Renderer2d::new(&mut gpu).unwrap();

    let (icon_tex, icon_view) = gpu
        .create_texture(
            TextureDesc {
                extent_px: Extent2D::new(2, 1),
                format: TextureFormat::Rgba8UnormSrgb,
                usage: TextureUsage::SAMPLED | TextureUsage::TRANSFER_DST,
                samples: 1,
            },
            false,
        )
        .unwrap();
    let (vp_tex, vp_view) = gpu
        .create_texture(
            TextureDesc {
                extent_px: Extent2D::new(4, 4),
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::SAMPLED | TextureUsage::TRANSFER_DST,
                samples: 1,
            },
            false,
        )
        .unwrap();
    let (out_tex, _) = gpu
        .create_texture(
            TextureDesc {
                extent_px: Extent2D::new(64, 64),
                format: TextureFormat::Bgra8UnormSrgb,
                usage: TextureUsage::RENDER_TARGET | TextureUsage::TRANSFER_SRC,
                samples: 1,
            },
            false,
        )
        .unwrap();

    {
        let tx = gpu.try_begin_frame().unwrap();
        let mut enc = gpu.begin_upload_encoder(&tx).unwrap();
        gpu.encode_texture_upload_in_batch(
            &mut enc,
            icon_tex,
            TextureRegion::full(Extent2D::new(2, 1)),
            8,
            &[255, 255, 255, 255, 0, 0, 0, 0],
        )
        .unwrap();
        gpu.encode_texture_upload_in_batch(
            &mut enc,
            vp_tex,
            TextureRegion::full(Extent2D::new(4, 4)),
            16,
            &[188u8; 64],
        )
        .unwrap();
        gpu.finish_upload_encoder(enc).unwrap();
        gpu.commit_frame(tx, None, true);
    }

    let mut chunk = PaintChunk::new(PaintChunkId(1), 1, 0);
    chunk.solid_rect(Rect::new(0.0, 0.0, 32.0, 32.0), Color::WHITE);
    chunk.push(PaintOp::Image {
        rect: Rect::new(0.0, 0.0, 32.0, 32.0),
        texture: icon_view,
        uv: Rect::UNIT_UV,
        tint: Color::WHITE,
        premultiplied: false,
        origin: TextureOrigin::TopLeft,
    });
    chunk.push(PaintOp::CompositeViewport {
        rect: Rect::new(32.0, 0.0, 32.0, 32.0),
        radii: CornerRadii::ZERO,
        source: ViewportSource {
            slot: ViewportId(0),
            output: vp_view,
            extent_px: Extent2D::new(4, 4),
            content_revision: 1,
            target_generation: 1,
            color: ColorEncoding::Srgb,
            alpha: AlphaMode::Opaque,
            origin: TextureOrigin::TopLeft,
            source_uv: Rect::UNIT_UV,
            ready: GpuDependency::CompletedSubmission(gpu.ring().completed_serial()),
            lease: SampleLeaseId(0),
        },
    });

    r2d.render_to_offscreen_texture(
        &mut gpu,
        out_tex,
        Extent2D::new(64, 64),
        1.0,
        LinearClearColor::DARK_DEFAULT,
        &[chunk],
        true,
    )
    .unwrap();
    let rgba = gpu.readback_texture_rgba8_for_test(out_tex).unwrap();
    let mid_icon = ((16 * 64 + 16) * 4) as usize;
    assert!(
        rgba[mid_icon] >= 252 && rgba[mid_icon + 1] >= 252 && rgba[mid_icon + 2] >= 252,
        "straight-alpha white icon over white must have zero dark bilinear fringe, got {:?}",
        &rgba[mid_icon..mid_icon + 4]
    );
    let vp_px = ((16 * 64 + 48) * 4) as usize;
    assert!(
        (rgba[vp_px] as i32 - 188).abs() <= 3,
        "CompositeViewport must honor ColorEncoding::Srgb on non-sRGB textures, got {}",
        rgba[vp_px]
    );

    r2d.compiler.text.set_max_layouts(32);
    for i in 0..33u64 {
        let s = format!("item_{i}");
        let k = hash_text_layout_key(&s, 13.0, None, false, true);
        r2d.compiler
            .text
            .shape_text(k, &s, 13.0, None, false, true, 1.0);
    }
    assert!(
        r2d.compiler.text.layout_cache_len() >= 24,
        "TextEngine layout cache must evict oldest quarter rather than clearing to 0, got {}",
        r2d.compiler.text.layout_cache_len()
    );

    let mut pcache = PathTessellationCache::new(32);
    for i in 1..=33u64 {
        pcache.get_or_tessellate_fill(
            i,
            &[
                PathCmd::MoveTo(0.0, 0.0),
                PathCmd::QuadTo(5.0, 10.0, 10.0, 0.0),
                PathCmd::Close,
            ],
            FillRule::NonZero,
            Affine2D::IDENTITY,
            1.0,
        );
    }
    assert!(
        pcache.entry_count() >= 24,
        "PathTessellationCache must evict oldest quarter rather than clearing to 0, got {}",
        pcache.entry_count()
    );

    let probe = "ABCD";
    let pk = hash_text_layout_key(probe, 16.0, None, false, true);
    let layout = r2d
        .compiler
        .text
        .shape_text(pk, probe, 16.0, None, false, true, 1.0)
        .clone();
    let w_total = layout.width_logical;
    assert_eq!(layout.hit_test_byte_index(probe, 0.0), 0);
    assert_eq!(layout.hit_test_byte_index(probe, w_total * 0.92), 4);
    assert!((layout.caret_x_logical(4) - w_total).abs() < 0.5);

    for t in [icon_tex, vp_tex, out_tex] {
        gpu.destroy_texture_deferred(t).unwrap();
    }
    r2d.shutdown(&mut gpu);
    gpu.wait_for_idle();
}

#[cfg(target_os = "macos")]
#[test]
fn headless_swapchain_render_to_surface_and_encode_compiled_into_surface() {
    let mut gpu = NativeGpu::create_system_default().unwrap();
    let mut r2d = Renderer2d::new(&mut gpu).unwrap();

    let surf_ext = Extent2D::new(160, 120);
    let surface_id = gpu
        .create_headless_test_surface(surf_ext, 2.0, false)
        .unwrap();

    let chunks = build_m1_reference_scene(&[]);
    let diag = r2d
        .render_to_surface(
            &mut gpu,
            surface_id,
            LinearClearColor::DARK_DEFAULT,
            &chunks,
        )
        .unwrap();
    assert!(diag.draw_calls >= 1);

    // Also explicitly test `encode_compiled_into_surface`
    {
        gpu.wait_for_next_slot_if_blocking();
        let tx = gpu.try_begin_frame().unwrap();
        r2d.compile_for_target(&gpu, &chunks, surf_ext, 2.0, tx.serial());
        let sf = gpu.acquire_surface_frame(surface_id).unwrap();
        let (_, draws) = r2d
            .encode_compiled_into_surface(
                &mut gpu,
                &tx,
                &sf,
                surf_ext,
                2.0,
                LinearClearColor::DARK_DEFAULT,
            )
            .unwrap();
        assert!(draws >= 1);
        #[cfg(all(target_os = "macos", not(feature = "test-vulkan")))]
        gpu.commit_frame(tx, Some(sf.drawable()), true);
        #[cfg(any(not(target_os = "macos"), feature = "test-vulkan"))]
        gpu.commit_frame(tx, Some(sf), true);
    }

    gpu.wait_for_idle();
    gpu.destroy_surface(surface_id);
    r2d.shutdown(&mut gpu);
    gpu.wait_for_idle();
    assert_eq!(gpu.registry().active_texture_count(), 0);
    assert_eq!(gpu.cache_budget.used_bytes(), 0);
}

#[test]
#[allow(clippy::type_complexity)]
fn renderer2d_unified_contract_external_sprite_bind_and_descriptor_pool_chaining() {
    // Compile-time signature verification of the unified `Renderer2d` inherent contract
    let _fn_new: fn(&mut NativeGpu) -> Result<Renderer2d, primat_gpu::GpuError> = Renderer2d::new;
    let _fn_id: fn(&Renderer2d) -> u32 = Renderer2d::instance_id;
    let _fn_shutdown: fn(&mut Renderer2d, &mut NativeGpu) = Renderer2d::shutdown;
    let _fn_reg: fn(
        &mut Renderer2d,
        &mut NativeGpu,
        SpriteSheetId,
        Extent2D,
        &[u8],
    ) -> Result<primat_gpu::TextureViewId, primat_gpu::GpuError> =
        Renderer2d::register_sprite_sheet_rgba8;
    let _fn_bind: fn(
        &mut Renderer2d,
        &mut NativeGpu,
        SpriteSheetId,
        primat_gpu::TextureViewId,
    ) -> Result<(), primat_gpu::GpuError> = Renderer2d::bind_sprite_sheet_texture;
    let _fn_unreg: fn(
        &mut Renderer2d,
        &mut NativeGpu,
        SpriteSheetId,
    ) -> Result<bool, primat_gpu::GpuError> = Renderer2d::unregister_sprite_sheet;
    let _fn_has: fn(&Renderer2d, SpriteSheetId) -> bool = Renderer2d::has_sprite_sheet;
    let _fn_view: fn(&Renderer2d, SpriteSheetId) -> Option<primat_gpu::TextureViewId> =
        Renderer2d::sprite_sheet_view;
    let _fn_compile: fn(
        &mut Renderer2d,
        &NativeGpu,
        &[PaintChunk],
        Extent2D,
        f32,
        primat_gpu::SubmissionSerial,
    ) = Renderer2d::compile_for_target;
    let _fn_enc_surf: fn(
        &mut Renderer2d,
        &mut NativeGpu,
        &primat_gpu::FrameTransaction,
        &primat_gpu::SurfaceFrame,
        Extent2D,
        f32,
        LinearClearColor,
    ) -> Result<(usize, u32), primat_gpu::GpuError> = Renderer2d::encode_compiled_into_surface;
    let _fn_enc_off: fn(
        &mut Renderer2d,
        &mut NativeGpu,
        &primat_gpu::FrameTransaction,
        primat_gpu::TextureId,
        Extent2D,
        f32,
        LinearClearColor,
    ) -> Result<(usize, u32), primat_gpu::GpuError> =
        Renderer2d::encode_compiled_into_offscreen_texture;
    let _fn_surf: fn(
        &mut Renderer2d,
        &mut NativeGpu,
        primat_gpu::SurfaceId,
        LinearClearColor,
        &[PaintChunk],
    ) -> Result<primat_gpu::FrameDiagnostics, primat_gpu::GpuError> =
        Renderer2d::render_to_surface;
    let _fn_off: fn(
        &mut Renderer2d,
        &mut NativeGpu,
        primat_gpu::TextureId,
        Extent2D,
        f32,
        LinearClearColor,
        &[PaintChunk],
        bool,
    ) -> Result<primat_gpu::FrameDiagnostics, primat_gpu::GpuError> =
        Renderer2d::render_to_offscreen_texture;
    let _fn_last: fn(&Renderer2d) -> &primat_render2d::CompiledRender2dFrame =
        Renderer2d::last_frame;

    let mut gpu = NativeGpu::create_system_default().unwrap();
    let mut r2d = Renderer2d::new(&mut gpu).unwrap();

    // Bind an externally owned texture as a sprite sheet + draw >180 distinct scissor batches
    // to exercise chained descriptor pool growth and subsequent slot resets!
    let (ext_tex, ext_view) = gpu
        .create_texture(
            TextureDesc {
                extent_px: Extent2D::new(2, 2),
                format: TextureFormat::Rgba8UnormSrgb,
                usage: TextureUsage::SAMPLED | TextureUsage::TRANSFER_DST,
                samples: 1,
            },
            false,
        )
        .unwrap();
    {
        let tx = gpu.try_begin_frame().unwrap();
        let mut enc = gpu.begin_upload_encoder(&tx).unwrap();
        gpu.encode_texture_upload_in_batch(
            &mut enc,
            ext_tex,
            TextureRegion::full(Extent2D::new(2, 2)),
            8,
            &[40, 220, 180, 255, 40, 220, 180, 255, 40, 220, 180, 255, 40, 220, 180, 255],
        )
        .unwrap();
        gpu.finish_upload_encoder(enc).unwrap();
        gpu.commit_frame(tx, None, true);
    }

    r2d.bind_sprite_sheet_texture(&mut gpu, SpriteSheetId(99), ext_view)
        .unwrap();
    assert_eq!(r2d.sprite_sheet_view(SpriteSheetId(99)), Some(ext_view));

    let out_ext = Extent2D::new(384, 64);
    let (out_tex, _) = gpu
        .create_texture(
            TextureDesc {
                extent_px: out_ext,
                format: TextureFormat::Bgra8UnormSrgb,
                usage: TextureUsage::RENDER_TARGET | TextureUsage::TRANSFER_SRC,
                samples: 1,
            },
            false,
        )
        .unwrap();

    let mut chunk = PaintChunk::new(PaintChunkId(1), 1, 0);
    for i in 0..180u32 {
        let x = (i * 2) as f32;
        chunk.push(PaintOp::PushClip(ClipRegion::rect(Rect::new(
            x, 0.0, 2.0, 32.0,
        ))));
        chunk.sprite(
            SpriteRegion::from_sheet(SpriteSheetId(99), [0.0, 0.0, 1.0, 1.0], [2.0, 32.0]),
            Rect::new(x, 0.0, 2.0, 32.0),
            Color::WHITE,
        );
        chunk.push(PaintOp::PopClip);
    }

    for _ in 0..4 {
        let diag = r2d
            .render_to_offscreen_texture(
                &mut gpu,
                out_tex,
                out_ext,
                1.0,
                LinearClearColor::DARK_DEFAULT,
                &[chunk.clone()],
                true,
            )
            .unwrap();
        assert_eq!(diag.draw_calls, 180);
    }

    let rgba = gpu.readback_texture_rgba8_for_test(out_tex).unwrap();
    let sample = (16 * 384 + 350) * 4;
    assert!((rgba[sample] as i32 - 40).abs() <= 2);
    assert!((rgba[sample + 1] as i32 - 220).abs() <= 2);
    assert!((rgba[sample + 2] as i32 - 180).abs() <= 2);

    gpu.destroy_texture_deferred(ext_tex).unwrap();
    gpu.destroy_texture_deferred(out_tex).unwrap();
    r2d.shutdown(&mut gpu);
    gpu.wait_for_idle();
    assert_eq!(gpu.registry().active_texture_count(), 0);
    assert_eq!(gpu.cache_budget.used_bytes(), 0);
}
