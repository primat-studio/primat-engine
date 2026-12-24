pub mod analytic;
pub mod assets;
pub mod batch;
pub mod host;
pub mod paint;
pub mod path;
pub mod text;

#[cfg(all(target_os = "macos", not(feature = "test-vulkan")))]
pub mod metal;

#[cfg(any(not(target_os = "macos"), feature = "test-vulkan"))]
pub mod vulkan;

pub use analytic::{
    GradientLutCache, MAX_GRADIENT_LUT_ROWS, hit_test_ellipse, hit_test_polygon,
    hit_test_rounded_rect, sd_ellipse_cpu, sd_rounded_box_cpu,
};
pub use assets::{
    IconAsset, SpriteRegion, SpriteSheetId, SpriteSource, StaticVectorIcon, StaticVectorLayer,
    StyleColorSlot, paint_icon_asset, paint_static_icon,
};
pub use batch::{
    CompiledLayerPass, CompiledRender2dFrame, Render2dBatch, Render2dCompiler,
    TextureSourceBinding,
};
pub use host::{RecordingRender2d, Render2dHost};
pub use paint::{
    Affine2D, AnalyticInstance, BlurParams, ClipRegion, Color, CornerRadii, FillRule, GlyphRunOp,
    GradientStop, LineCap, LineJoin, Paint, PaintChunk, PaintChunkId, PaintOp, PathCmd,
    PathPaintUniforms, PathVertex, PhysicalScissor, Render2dUniforms, StrokeStyle,
    hash_text_layout_key, linear_to_srgb, logical_to_physical_rect, logical_to_physical_rect_exact,
    pack_clip_chain_flags, pack_f16x2, srgb_to_linear,
};
pub use path::{BASE_PHYSICAL_FLATTEN_TOLERANCE_PX, PathTessellationCache, TessellatedPath};
pub use text::{
    AtlasDirtyUpload, AtlasGlyphEntry, CachedTextLayout, PositionedGlyph, TextEngine,
    load_system_bold_font,
};

#[cfg(all(target_os = "macos", not(feature = "test-vulkan")))]
pub use metal::MetalRender2d;
#[cfg(all(target_os = "macos", not(feature = "test-vulkan")))]
pub type Renderer2d = MetalRender2d;

#[cfg(any(not(target_os = "macos"), feature = "test-vulkan"))]
pub use vulkan::VulkanRender2d;
#[cfg(any(not(target_os = "macos"), feature = "test-vulkan"))]
pub type Renderer2d = VulkanRender2d;

/// Builds the deterministic M1 golden test scene (§8 M1):
/// physical edges & premultiplied alpha, nested scissor & rounded clips, rounded rects & ellipses,
/// Bezier paths with both `NonZero` and `EvenOdd` fill rules, multi-stop linear & radial gradients,
/// Slovak diacritics + mixed bidi text, small & large shadows, and optional 1-4 GPU Viewports!
pub fn build_m1_reference_scene(viewports: &[primat_gpu::ViewportSource]) -> Vec<PaintChunk> {
    use primat_gpu::Rect;

    let mut chunk = PaintChunk::new(PaintChunkId(1), 1, 0);

    // 1. Exact flat SDR color tile + premultiplied 50% alpha overlay tile (interior error <= 2/255!)
    chunk.solid_rect(
        Rect::new(16.0, 16.0, 96.0, 64.0),
        Color::from_rgba8(64, 128, 220, 255),
    );
    chunk.solid_rect(
        Rect::new(48.0, 32.0, 96.0, 64.0),
        Color::from_rgba8(240, 80, 60, 128),
    );

    // 2. Small & large drop shadows + rounded rect with border
    chunk.push(PaintOp::RectShadow {
        rect: Rect::new(172.0, 24.0, 120.0, 64.0),
        radii: CornerRadii::uniform(12.0),
        color: Color::rgba(0.0, 0.0, 0.0, 0.65),
        sigma: 3.0,
        offset: [0.0, 4.0],
    });
    chunk.rounded_rect(
        Rect::new(172.0, 24.0, 120.0, 64.0),
        CornerRadii::uniform(12.0),
        Color::from_rgba8(34, 40, 52, 255),
        1.5,
        Some(Color::from_rgba8(110, 168, 254, 255)),
    );

    chunk.push(PaintOp::RectShadow {
        rect: Rect::new(320.0, 24.0, 140.0, 64.0),
        radii: CornerRadii::uniform(16.0),
        color: Color::rgba(0.0, 0.0, 0.0, 0.55),
        sigma: 10.0,
        offset: [0.0, 8.0],
    });
    // Multi-stop linear gradient (3 stops -> LUT)
    chunk.push(PaintOp::RoundedRect {
        rect: Rect::new(320.0, 24.0, 140.0, 64.0),
        radii: CornerRadii::uniform(16.0),
        paint: Paint::LinearGradient {
            start: [320.0, 24.0],
            end: [460.0, 88.0],
            stops: vec![
                GradientStop {
                    offset: 0.0,
                    color: Color::from_rgba8(52, 112, 236, 255),
                },
                GradientStop {
                    offset: 0.5,
                    color: Color::from_rgba8(142, 72, 214, 255),
                },
                GradientStop {
                    offset: 1.0,
                    color: Color::from_rgba8(236, 94, 122, 255),
                },
            ],
        },
        border_width: 0.0,
        border_color: None,
    });

    // 3. Nested clip (scissor + rounded clip)
    chunk.push(PaintOp::PushClip(ClipRegion::rounded(
        Rect::new(16.0, 116.0, 160.0, 92.0),
        CornerRadii::uniform(18.0),
    )));
    chunk.solid_rect(
        Rect::new(0.0, 100.0, 220.0, 140.0),
        Color::from_rgba8(28, 150, 120, 255),
    );
    chunk.push(PaintOp::PushClip(ClipRegion::rect(Rect::new(
        56.0, 132.0, 80.0, 60.0,
    ))));
    chunk.solid_rect(
        Rect::new(16.0, 116.0, 160.0, 92.0),
        Color::from_rgba8(230, 190, 64, 255),
    );
    chunk.push(PaintOp::PopClip);
    chunk.push(PaintOp::PopClip);

    // 4. Bezier concentric donut rendered with NonZero (solid) vs EvenOdd (hole!)
    let mut ring_cmds = Vec::new();
    let circle_cmds = |cx: f32, cy: f32, r: f32, cw: bool| -> Vec<PathCmd> {
        let k = 0.5522848 * r;
        if cw {
            vec![
                PathCmd::MoveTo(cx + r, cy),
                PathCmd::CubicTo(cx + r, cy + k, cx + k, cy + r, cx, cy + r),
                PathCmd::CubicTo(cx - k, cy + r, cx - r, cy + k, cx - r, cy),
                PathCmd::CubicTo(cx - r, cy - k, cx - k, cy - r, cx, cy - r),
                PathCmd::CubicTo(cx + k, cy - r, cx + r, cy - k, cx + r, cy),
                PathCmd::Close,
            ]
        } else {
            vec![
                PathCmd::MoveTo(cx + r, cy),
                PathCmd::CubicTo(cx + r, cy - k, cx + k, cy - r, cx, cy - r),
                PathCmd::CubicTo(cx - k, cy - r, cx - r, cy - k, cx - r, cy),
                PathCmd::CubicTo(cx - r, cy + k, cx - k, cy + r, cx, cy + r),
                PathCmd::CubicTo(cx + k, cy + r, cx + r, cy + k, cx + r, cy),
                PathCmd::Close,
            ]
        }
    };
    ring_cmds.extend(circle_cmds(240.0, 162.0, 38.0, true));
    ring_cmds.extend(circle_cmds(240.0, 162.0, 18.0, true)); // same winding!

    chunk.push(PaintOp::PathFill {
        cache_key: 0xAA01,
        commands: ring_cmds.clone(),
        transform: Affine2D::IDENTITY,
        fill_rule: FillRule::NonZero,
        paint: Paint::Solid(Color::from_rgba8(80, 200, 140, 255)),
    });
    chunk.push(PaintOp::PathFill {
        cache_key: 0xAA02,
        commands: ring_cmds,
        transform: Affine2D::translate(96.0, 0.0),
        fill_rule: FillRule::EvenOdd,
        paint: Paint::Solid(Color::from_rgba8(230, 110, 80, 255)),
    });

    // 5. Generic radial-gradient lens badge & vector compass gizmo
    chunk.push(PaintOp::Ellipse {
        rect: Rect::new(404.0, 118.0, 72.0, 72.0),
        paint: Paint::RadialGradient {
            center: [440.0, 154.0],
            inner_radius: 4.0,
            outer_radius: 36.0,
            stops: vec![
                GradientStop {
                    offset: 0.0,
                    color: Color::rgba(0.55, 0.82, 0.98, 1.0),
                },
                GradientStop {
                    offset: 0.72,
                    color: Color::rgba(0.22, 0.48, 0.76, 1.0),
                },
                GradientStop {
                    offset: 1.0,
                    color: Color::rgba(0.08, 0.16, 0.28, 1.0),
                },
            ],
        },
        border_width: 1.5,
        border_color: Some(Color::rgba(0.75, 0.88, 1.0, 0.85)),
    });
    chunk.push(PaintOp::Ellipse {
        rect: Rect::new(504.0, 118.0, 76.0, 76.0),
        paint: Paint::Solid(Color::from_rgba8(26, 28, 32, 255)),
        border_width: 1.0,
        border_color: Some(Color::from_rgba8(66, 71, 83, 180)),
    });
    let diamond_cmds = vec![
        PathCmd::MoveTo(542.0, 128.0),
        PathCmd::LineTo(558.0, 156.0),
        PathCmd::LineTo(542.0, 184.0),
        PathCmd::LineTo(526.0, 156.0),
        PathCmd::Close,
    ];
    chunk.push(PaintOp::PathFill {
        cache_key: 0xAA03,
        commands: diamond_cmds,
        transform: Affine2D::IDENTITY,
        fill_rule: FillRule::NonZero,
        paint: Paint::Solid(Color::from_rgba8(109, 130, 255, 230)),
    });

    // 6. Slovak diacritics + mixed bidi + monospace deterministic text (§8 M1)
    chunk.text_styled(
        16.0,
        228.0,
        "PRI'MAT · Príliš žluťoučký kůň úpěl ďábelské ódy · ľščťžýáíéúäňô",
        14.0,
        Color::from_rgba8(236, 240, 248, 255),
        Some(560.0),
        false,
        true,
    );
    chunk.text_styled(
        16.0,
        254.0,
        "Mixed Bidi: Studio 1234 مرحبا עברית OK",
        13.0,
        Color::from_rgba8(180, 206, 245, 255),
        Some(560.0),
        false,
        false,
    );

    // 7. Up to 4 GPU ViewportSources composited directly from GPU textures
    for (idx, vp) in viewports.iter().take(4).enumerate() {
        let col = (idx % 2) as f32;
        let row = (idx / 2) as f32;
        let rect = Rect::new(16.0 + col * 144.0, 290.0 + row * 96.0, 132.0, 84.0);
        chunk.push(PaintOp::CompositeViewport {
            rect,
            radii: CornerRadii::uniform(8.0),
            source: *vp,
        });
    }

    vec![chunk]
}

#[cfg(test)]
mod tests {
    use super::*;
    use primat_gpu::{Extent2D, Rect, SubmissionSerial};

    #[test]
    fn m1_cpu_batching_color_change_reuses_text_shaping_and_path_tessellation() {
        let mut compiler = Render2dCompiler::new();
        let mut frame = CompiledRender2dFrame::default();
        let ext = Extent2D::new(640, 480);

        let mut c1 = PaintChunk::new(PaintChunkId(1), 1, 0);
        c1.solid_rect(Rect::new(0.0, 0.0, 100.0, 40.0), Color::WHITE);
        c1.solid_rect(Rect::new(110.0, 0.0, 100.0, 40.0), Color::BLACK);
        c1.text(10.0, 10.0, "Hlava / Head", 14.0, Color::WHITE, None);
        c1.push(PaintOp::PathFill {
            cache_key: 77,
            commands: vec![
                PathCmd::MoveTo(0.0, 0.0),
                PathCmd::CubicTo(10.0, 0.0, 20.0, 10.0, 20.0, 20.0),
                PathCmd::LineTo(0.0, 20.0),
                PathCmd::Close,
            ],
            transform: Affine2D::IDENTITY,
            fill_rule: FillRule::NonZero,
            paint: Paint::Solid(Color::WHITE),
        });

        compiler.compile_chunks(
            &[c1],
            ext,
            2.0,
            SubmissionSerial(1),
            SubmissionSerial(0),
            &mut frame,
        );
        assert_eq!(compiler.text.shaping_count, 1);
        assert_eq!(compiler.paths.tessellation_count, 1);
        // Adjacent two SolidRects merged into 1 analytic batch!
        assert!(frame.batches.len() <= 3);

        // Second frame changes ONLY colors -> 0 new shapings and 0 new tessellations!
        let mut c2 = PaintChunk::new(PaintChunkId(1), 2, 0);
        c2.text(
            10.0,
            10.0,
            "Hlava / Head",
            14.0,
            Color::from_rgba8(255, 100, 50, 255),
            None,
        );
        c2.push(PaintOp::PathFill {
            cache_key: 77,
            commands: vec![
                PathCmd::MoveTo(0.0, 0.0),
                PathCmd::CubicTo(10.0, 0.0, 20.0, 10.0, 20.0, 20.0),
                PathCmd::LineTo(0.0, 20.0),
                PathCmd::Close,
            ],
            transform: Affine2D::IDENTITY,
            fill_rule: FillRule::NonZero,
            paint: Paint::Solid(Color::from_rgba8(10, 200, 120, 255)),
        });
        compiler.compile_chunks(
            &[c2],
            ext,
            2.0,
            SubmissionSerial(2),
            SubmissionSerial(1),
            &mut frame,
        );
        assert_eq!(
            compiler.text.shaping_count, 1,
            "color change must reuse TextLayout"
        );
        assert_eq!(
            compiler.paths.tessellation_count, 1,
            "color change must reuse tessellation"
        );
    }

    #[test]
    fn m1_polygon_hit_test_matches_rotated_convex_quads() {
        for idx in 0..16usize {
            let angle = (idx as f32) * (std::f32::consts::TAU / 16.0);
            let cx = 130.0 + angle.cos() * 80.0;
            let cy = 110.0 + angle.sin() * 60.0;
            let (s, c) = angle.sin_cos();
            let hw = 10.0;
            let hh = 6.0;
            let corners = [[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]]
                .map(|[lx, ly]| [cx + lx * c - ly * s, cy + lx * s + ly * c]);
            assert!(
                hit_test_polygon(cx, cy, &corners, 0.0),
                "center of rotated quad {idx} must hit inside polygon"
            );
            assert!(
                !hit_test_polygon(cx + 90.0, cy + 90.0, &corners, 0.0),
                "distant point must miss rotated quad {idx}"
            );
        }
    }
}
