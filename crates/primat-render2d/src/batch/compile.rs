use primat_gpu::{
    AlphaMode, ColorEncoding, Extent2D, Rect, ResourceRegistry, SubmissionSerial, TextureOrigin,
    TextureUsage, TransactionId,
};

use crate::assets::SpriteSource;
use crate::paint::{
    Affine2D, AnalyticInstance, ClipRegion, FLAG_FLIP_V, FLAG_SRGB_DECODE, FLAG_SRGB_ENCODE_UNDO,
    FLAG_STROKE_BORDER, GradientStop, KIND_ELLIPSE, KIND_RECT_SHADOW, KIND_ROUNDED_RECT,
    KIND_SOLID_RECT, KIND_TEXTURED_QUAD, PAINT_LINEAR_GRAD2, PAINT_LUT_LINEAR, PAINT_LUT_RADIAL,
    PAINT_RADIAL_GRAD2, PAINT_SAMPLE_OPAQUE, PAINT_SAMPLE_R8_COVERAGE, PAINT_SAMPLE_RGBA_PREMUL,
    PAINT_SAMPLE_RGBA_STRAIGHT, PAINT_SOLID, Paint, PaintOp, PathPaintUniforms, PathVertex,
    PhysicalScissor, logical_to_physical_rect, logical_to_physical_rect_exact,
    pack_clip_chain_flags, pack_f16x2,
};

use super::{
    ActiveTargetState, ClipFrame, CompiledLayerPass, CompiledRender2dFrame, Render2dBatch,
    Render2dCompiler, TextureSourceBinding,
};

impl Render2dCompiler {
    pub(super) fn finish_layer(&mut self, out: &mut CompiledRender2dFrame) {
        if self.target_stack.len() <= 1 {
            return;
        }
        let finished = self.target_stack.pop().unwrap();
        if finished.culled || finished.batches.is_empty() || finished.opacity <= 1e-4 {
            return;
        }
        let layer_index = out.offscreen_layers.len();
        let layer_origin = finished.origin_px;
        let layer_extent = finished.extent_px;
        let op_alpha = finished.opacity;
        out.offscreen_layers.push(CompiledLayerPass {
            layer_index,
            origin_px: layer_origin,
            extent_px: layer_extent,
            blur_sigma_px: finished.blur_sigma_px,
            batches: finished.batches,
        });

        let parent = self.current_target();
        if parent.culled {
            return;
        }
        let parent_origin = parent.origin_px;
        let (sc, cr, crad, cstart, ccount) = parent
            .clip_stack
            .last()
            .expect("clip stack has root")
            .primary_and_chain();
        let inst = AnalyticInstance {
            rect_px: [
                layer_origin[0] - parent_origin[0],
                layer_origin[1] - parent_origin[1],
                layer_extent.width as f32,
                layer_extent.height as f32,
            ],
            radii_px: [0.0, 0.0, 1.0, 1.0],
            color0_linear: [op_alpha, op_alpha, op_alpha, op_alpha],
            color1_linear: [0.0; 4],
            grad_params: [0.0; 4],
            clip_rect_px: cr,
            clip_radii_px: crad,
            kind_flags: [
                KIND_TEXTURED_QUAD,
                PAINT_SAMPLE_RGBA_PREMUL,
                pack_clip_chain_flags(0, cstart, ccount),
                0,
            ],
        };
        Self::push_analytic_into(
            &mut self.current_target_mut().batches,
            &mut out.analytic_instances,
            sc,
            TextureSourceBinding::OffscreenLayer(layer_index),
            inst,
        );
    }

    pub(super) fn push_analytic_into(
        batches: &mut Vec<Render2dBatch>,
        analytic_instances: &mut Vec<AnalyticInstance>,
        scissor: PhysicalScissor,
        source: TextureSourceBinding,
        inst: AnalyticInstance,
    ) {
        if scissor.width == 0 || scissor.height == 0 {
            return;
        }
        let idx = analytic_instances.len();
        analytic_instances.push(inst);

        // Merge with previous batch if pipeline, texture source, and scissor match (§5.1)
        if let Some(Render2dBatch::Analytic {
            scissor: prev_sc,
            source: prev_src,
            instance_range,
        }) = batches.last_mut()
            && *prev_sc == scissor
            && *prev_src == source
            && instance_range.end == idx
        {
            instance_range.end = idx + 1;
            return;
        }

        batches.push(Render2dBatch::Analytic {
            scissor,
            source,
            instance_range: idx..(idx + 1),
        });
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn push_path_triangles_into(
        batches: &mut Vec<Render2dBatch>,
        path_vertices: &mut Vec<PathVertex>,
        path_indices: &mut Vec<u32>,
        scissor: PhysicalScissor,
        clip_rect_px: [f32; 4],
        clip_radii_px: [f32; 4],
        paint_uniforms: PathPaintUniforms,
        verts: &[PathVertex],
        indices: &[u32],
    ) {
        if scissor.width == 0 || scissor.height == 0 || indices.is_empty() {
            return;
        }
        let base_v = path_vertices.len() as u32;
        let v_start = path_vertices.len();
        let i_start = path_indices.len();
        path_vertices.extend_from_slice(verts);
        path_indices.extend(indices.iter().map(|&i| i + base_v));
        let v_end = path_vertices.len();
        let i_end = path_indices.len();

        if let Some(Render2dBatch::PathTriangles {
            scissor: prev_sc,
            clip_rect_px: prev_cr,
            clip_radii_px: prev_rad,
            paint_uniforms: prev_pu,
            vertex_range,
            index_range,
        }) = batches.last_mut()
            && *prev_sc == scissor
            && *prev_cr == clip_rect_px
            && *prev_rad == clip_radii_px
            && *prev_pu == paint_uniforms
            && vertex_range.end == v_start
            && index_range.end == i_start
        {
            vertex_range.end = v_end;
            index_range.end = i_end;
            return;
        }

        batches.push(Render2dBatch::PathTriangles {
            scissor,
            clip_rect_px,
            clip_radii_px,
            paint_uniforms,
            vertex_range: v_start..v_end,
            index_range: i_start..i_end,
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn resolve_paint(
        &mut self,
        paint: &Paint,
        scale: f32,
        origin_px: [f32; 2],
        active_tx: Option<(TransactionId, SubmissionSerial)>,
        current_serial: SubmissionSerial,
        completed_serial: SubmissionSerial,
    ) -> (u32, [f32; 4], [f32; 4], [f32; 4], u32) {
        match paint {
            Paint::Solid(c) => (
                PAINT_SOLID,
                c.to_linear_premultiplied(),
                [0.0; 4],
                [0.0; 4],
                0,
            ),
            Paint::LinearGradient { start, end, stops } => {
                let p = [
                    start[0] * scale - origin_px[0],
                    start[1] * scale - origin_px[1],
                    end[0] * scale - origin_px[0],
                    end[1] * scale - origin_px[1],
                ];
                self.resolve_gradient_stops(
                    PAINT_LINEAR_GRAD2,
                    PAINT_LUT_LINEAR,
                    p,
                    stops,
                    active_tx,
                    current_serial,
                    completed_serial,
                )
            }
            Paint::RadialGradient {
                center,
                inner_radius,
                outer_radius,
                stops,
            } => {
                let p = [
                    center[0] * scale - origin_px[0],
                    center[1] * scale - origin_px[1],
                    inner_radius * scale,
                    outer_radius * scale,
                ];
                self.resolve_gradient_stops(
                    PAINT_RADIAL_GRAD2,
                    PAINT_LUT_RADIAL,
                    p,
                    stops,
                    active_tx,
                    current_serial,
                    completed_serial,
                )
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn resolve_gradient_stops(
        &mut self,
        grad2_mode: u32,
        lut_mode: u32,
        params: [f32; 4],
        stops: &[GradientStop],
        active_tx: Option<(TransactionId, SubmissionSerial)>,
        current_serial: SubmissionSerial,
        completed_serial: SubmissionSerial,
    ) -> (u32, [f32; 4], [f32; 4], [f32; 4], u32) {
        if stops.is_empty() {
            return (PAINT_SOLID, [0.0; 4], [0.0; 4], [0.0; 4], 0);
        }
        if stops.len() == 1 {
            return (
                PAINT_SOLID,
                stops[0].color.to_linear_premultiplied(),
                [0.0; 4],
                [0.0; 4],
                0,
            );
        }
        if stops.len() == 2 {
            let (s0, s1) = if stops[0].offset <= stops[1].offset {
                (stops[0], stops[1])
            } else {
                (stops[1], stops[0])
            };
            let o0 = s0.offset.clamp(0.0, 1.0);
            let o1 = s1.offset.clamp(0.0, 1.0);
            let c0 = s0.color.to_linear_premultiplied();
            let c1 = s1.color.to_linear_premultiplied();
            if o1 <= 1e-5 {
                // Step at t <= 0 -> constant c1 everywhere in [0, 1]
                return (PAINT_SOLID, c1, [0.0; 4], [0.0; 4], 0);
            }
            if o0 >= 1.0 - 1e-5 {
                // Step at t >= 1 -> constant c0 everywhere in [0, 1)
                return (PAINT_SOLID, c0, [0.0; 4], [0.0; 4], 0);
            }
            let aux = if o0 <= 1e-5 && (o1 - 1.0).abs() <= 1e-5 {
                0
            } else {
                pack_f16x2(o0, o1)
            };
            return (grad2_mode, c0, c1, params, aux);
        }
        let row = self.gradients.get_or_bake_transactional(
            stops,
            active_tx,
            current_serial,
            completed_serial,
        );
        (lut_mode, [1.0; 4], [0.0; 4], params, (row as f32).to_bits())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn compile_op(
        &mut self,
        op: &PaintOp,
        scale: f32,
        active_tx: Option<(TransactionId, SubmissionSerial)>,
        current_serial: SubmissionSerial,
        completed_serial: SubmissionSerial,
        registry: Option<&ResourceRegistry>,
        out: &mut CompiledRender2dFrame,
    ) {
        match op {
            PaintOp::PushLayer {
                bounds,
                opacity,
                blur_sigma,
            } => {
                let parent_culled = self.current_target().culled;
                let parent_origin = self.current_target().origin_px;
                let parent_ext = self.current_target().extent_px;
                let op_alpha = if opacity.is_finite() {
                    opacity.clamp(0.0, 1.0)
                } else {
                    1.0
                };
                if parent_culled || op_alpha <= 1e-4 {
                    self.target_stack.push(ActiveTargetState {
                        origin_px: parent_origin,
                        extent_px: Extent2D::new(1, 1),
                        opacity: 0.0,
                        blur_sigma_px: 0.0,
                        culled: true,
                        clip_stack: vec![ClipFrame::root(Extent2D::new(1, 1))],
                        batches: Vec::new(),
                    });
                    return;
                }

                let sigma_px = if blur_sigma.is_finite() && *blur_sigma > 0.05 {
                    (blur_sigma * scale).min(48.0)
                } else {
                    0.0
                };
                let pad = if sigma_px > 0.0 {
                    (sigma_px * 3.0).ceil()
                } else {
                    2.0
                };
                let raw_px = logical_to_physical_rect_exact(*bounds, scale);
                let p_min_x = parent_origin[0];
                let p_min_y = parent_origin[1];
                let p_max_x = parent_origin[0] + parent_ext.width as f32;
                let p_max_y = parent_origin[1] + parent_ext.height as f32;

                let min_x = (raw_px[0] - pad).floor().max(p_min_x);
                let min_y = (raw_px[1] - pad).floor().max(p_min_y);
                let max_x = (raw_px[0] + raw_px[2] + pad).ceil().min(p_max_x);
                let max_y = (raw_px[1] + raw_px[3] + pad).ceil().min(p_max_y);

                if max_x <= min_x || max_y <= min_y {
                    self.target_stack.push(ActiveTargetState {
                        origin_px: parent_origin,
                        extent_px: Extent2D::new(1, 1),
                        opacity: 0.0,
                        blur_sigma_px: 0.0,
                        culled: true,
                        clip_stack: vec![ClipFrame::root(Extent2D::new(1, 1))],
                        batches: Vec::new(),
                    });
                    return;
                }

                let layer_ext = Extent2D::new((max_x - min_x) as u32, (max_y - min_y) as u32);
                self.target_stack.push(ActiveTargetState {
                    origin_px: [min_x, min_y],
                    extent_px: layer_ext,
                    opacity: op_alpha,
                    blur_sigma_px: sigma_px,
                    culled: false,
                    clip_stack: vec![ClipFrame::root(layer_ext)],
                    batches: Vec::with_capacity(8),
                });
                return;
            }
            PaintOp::PopLayer => {
                self.finish_layer(out);
                return;
            }
            _ => {}
        }

        if self.current_target().culled {
            // Still maintain balanced PushClip / PopClip inside a culled layer
            match op {
                PaintOp::PushClip(_) => {
                    let top = self.current_target().clip_stack.last().unwrap().clone();
                    self.current_target_mut().clip_stack.push(top);
                }
                PaintOp::PopClip => {
                    let cs = &mut self.current_target_mut().clip_stack;
                    if cs.len() > 1 {
                        cs.pop();
                    }
                }
                _ => {}
            }
            return;
        }

        let origin_px = self.current_target().origin_px;
        let target_ext = self.current_target().extent_px;

        match op {
            PaintOp::PushClip(ClipRegion { rect, radii }) => {
                let parent_clip = self
                    .current_target()
                    .clip_stack
                    .last()
                    .expect("clip stack has root")
                    .clone();
                let mut rect_px = logical_to_physical_rect_exact(*rect, scale);
                rect_px[0] -= origin_px[0];
                rect_px[1] -= origin_px[1];
                let sc = parent_clip
                    .scissor
                    .intersect(PhysicalScissor::from_rect_clamped(rect_px, target_ext));
                let is_fractional = (rect_px[0] - rect_px[0].round()).abs() > 0.01
                    || (rect_px[1] - rect_px[1].round()).abs() > 0.01
                    || (rect_px[2] - rect_px[2].round()).abs() > 0.01
                    || (rect_px[3] - rect_px[3].round()).abs() > 0.01;
                let mut analytic_clips = parent_clip.analytic_clips;
                let chain_tail = if !radii.is_zero() || is_fractional {
                    let r = radii.scale(scale);
                    if analytic_clips.len() < 256 {
                        analytic_clips.push((rect_px, r));
                    }
                    if analytic_clips.len() >= 2 {
                        Self::intern_clip_slice(out, &analytic_clips[1..])
                    } else {
                        (0, 0)
                    }
                } else {
                    parent_clip.chain_tail
                };
                self.current_target_mut().clip_stack.push(ClipFrame {
                    scissor: sc,
                    analytic_clips,
                    chain_tail,
                });
            }
            PaintOp::PopClip => {
                let cs = &mut self.current_target_mut().clip_stack;
                if cs.len() > 1 {
                    cs.pop();
                }
            }
            PaintOp::PushLayer { .. } | PaintOp::PopLayer => unreachable!(),
            PaintOp::SolidRect { rect, paint } => {
                let (sc, cr, crad, cstart, ccount) = self
                    .current_target()
                    .clip_stack
                    .last()
                    .unwrap()
                    .primary_and_chain();
                let (pmode, c0, c1, gp, aux) = self.resolve_paint(
                    paint,
                    scale,
                    origin_px,
                    active_tx,
                    current_serial,
                    completed_serial,
                );
                let mut rect_px = logical_to_physical_rect(*rect, scale);
                rect_px[0] -= origin_px[0];
                rect_px[1] -= origin_px[1];
                let inst = AnalyticInstance {
                    rect_px,
                    radii_px: [0.0; 4],
                    color0_linear: c0,
                    color1_linear: c1,
                    grad_params: gp,
                    clip_rect_px: cr,
                    clip_radii_px: crad,
                    kind_flags: [
                        KIND_SOLID_RECT,
                        pmode,
                        pack_clip_chain_flags(0, cstart, ccount),
                        aux,
                    ],
                };
                Self::push_analytic_into(
                    &mut self.current_target_mut().batches,
                    &mut out.analytic_instances,
                    sc,
                    TextureSourceBinding::None,
                    inst,
                );
            }
            PaintOp::RoundedRect {
                rect,
                radii,
                paint,
                border_width,
                border_color,
            } => {
                let (sc, cr, crad, cstart, ccount) = self
                    .current_target()
                    .clip_stack
                    .last()
                    .unwrap()
                    .primary_and_chain();
                let mut rect_px = logical_to_physical_rect(*rect, scale);
                rect_px[0] -= origin_px[0];
                rect_px[1] -= origin_px[1];
                let radii_px = radii.scale(scale);
                let (pmode, c0, c1, gp, aux) = self.resolve_paint(
                    paint,
                    scale,
                    origin_px,
                    active_tx,
                    current_serial,
                    completed_serial,
                );
                if c0[3] > 0.0 || pmode != PAINT_SOLID {
                    let inst = AnalyticInstance {
                        rect_px,
                        radii_px,
                        color0_linear: c0,
                        color1_linear: c1,
                        grad_params: gp,
                        clip_rect_px: cr,
                        clip_radii_px: crad,
                        kind_flags: [
                            KIND_ROUNDED_RECT,
                            pmode,
                            pack_clip_chain_flags(0, cstart, ccount),
                            aux,
                        ],
                    };
                    Self::push_analytic_into(
                        &mut self.current_target_mut().batches,
                        &mut out.analytic_instances,
                        sc,
                        TextureSourceBinding::None,
                        inst,
                    );
                }
                if *border_width > 0.0
                    && let Some(bc) = border_color
                    && bc.a > 0.0
                {
                    let inst = AnalyticInstance {
                        rect_px,
                        radii_px,
                        color0_linear: bc.to_linear_premultiplied(),
                        color1_linear: [0.0; 4],
                        grad_params: [border_width * scale, 0.0, 0.0, 0.0],
                        clip_rect_px: cr,
                        clip_radii_px: crad,
                        kind_flags: [
                            KIND_ROUNDED_RECT,
                            PAINT_SOLID,
                            pack_clip_chain_flags(FLAG_STROKE_BORDER, cstart, ccount),
                            0,
                        ],
                    };
                    Self::push_analytic_into(
                        &mut self.current_target_mut().batches,
                        &mut out.analytic_instances,
                        sc,
                        TextureSourceBinding::None,
                        inst,
                    );
                }
            }
            PaintOp::Ellipse {
                rect,
                paint,
                border_width,
                border_color,
            } => {
                let (sc, cr, crad, cstart, ccount) = self
                    .current_target()
                    .clip_stack
                    .last()
                    .unwrap()
                    .primary_and_chain();
                let mut rect_px = logical_to_physical_rect_exact(*rect, scale);
                rect_px[0] -= origin_px[0];
                rect_px[1] -= origin_px[1];
                let (pmode, c0, c1, gp, aux) = self.resolve_paint(
                    paint,
                    scale,
                    origin_px,
                    active_tx,
                    current_serial,
                    completed_serial,
                );
                if c0[3] > 0.0 || pmode != PAINT_SOLID {
                    let inst = AnalyticInstance {
                        rect_px,
                        radii_px: [0.0; 4],
                        color0_linear: c0,
                        color1_linear: c1,
                        grad_params: gp,
                        clip_rect_px: cr,
                        clip_radii_px: crad,
                        kind_flags: [
                            KIND_ELLIPSE,
                            pmode,
                            pack_clip_chain_flags(0, cstart, ccount),
                            aux,
                        ],
                    };
                    Self::push_analytic_into(
                        &mut self.current_target_mut().batches,
                        &mut out.analytic_instances,
                        sc,
                        TextureSourceBinding::None,
                        inst,
                    );
                }
                if *border_width > 0.0
                    && let Some(bc) = border_color
                    && bc.a > 0.0
                {
                    let inst = AnalyticInstance {
                        rect_px,
                        radii_px: [0.0; 4],
                        color0_linear: bc.to_linear_premultiplied(),
                        color1_linear: [0.0; 4],
                        grad_params: [border_width * scale, 0.0, 0.0, 0.0],
                        clip_rect_px: cr,
                        clip_radii_px: crad,
                        kind_flags: [
                            KIND_ELLIPSE,
                            PAINT_SOLID,
                            pack_clip_chain_flags(FLAG_STROKE_BORDER, cstart, ccount),
                            0,
                        ],
                    };
                    Self::push_analytic_into(
                        &mut self.current_target_mut().batches,
                        &mut out.analytic_instances,
                        sc,
                        TextureSourceBinding::None,
                        inst,
                    );
                }
            }
            PaintOp::RectShadow {
                rect,
                radii,
                color,
                sigma,
                offset,
            } => {
                let (sc, cr, crad, cstart, ccount) = self
                    .current_target()
                    .clip_stack
                    .last()
                    .unwrap()
                    .primary_and_chain();
                let shifted = Rect::new(
                    rect.x + offset[0],
                    rect.y + offset[1],
                    rect.width,
                    rect.height,
                );
                let mut rect_px = logical_to_physical_rect_exact(shifted, scale);
                rect_px[0] -= origin_px[0];
                rect_px[1] -= origin_px[1];
                let inst = AnalyticInstance {
                    rect_px,
                    radii_px: radii.scale(scale),
                    color0_linear: color.to_linear_premultiplied(),
                    color1_linear: [0.0; 4],
                    grad_params: [0.0, (sigma * scale).max(0.5), 0.0, 0.0],
                    clip_rect_px: cr,
                    clip_radii_px: crad,
                    kind_flags: [
                        KIND_RECT_SHADOW,
                        PAINT_SOLID,
                        pack_clip_chain_flags(0, cstart, ccount),
                        0,
                    ],
                };
                Self::push_analytic_into(
                    &mut self.current_target_mut().batches,
                    &mut out.analytic_instances,
                    sc,
                    TextureSourceBinding::None,
                    inst,
                );
            }
            PaintOp::PathFill {
                cache_key,
                commands,
                transform,
                fill_rule,
                paint,
            } => {
                let (sc, cr, crad, cstart, ccount) = self
                    .current_target()
                    .clip_stack
                    .last()
                    .unwrap()
                    .primary_and_chain();
                let (pmode, c0, c1, gp, aux) = self.resolve_paint(
                    paint,
                    scale,
                    origin_px,
                    active_tx,
                    current_serial,
                    completed_serial,
                );
                let mesh = self.paths.get_or_tessellate_fill(
                    *cache_key,
                    commands,
                    *fill_rule,
                    *transform,
                    scale,
                );
                if mesh.is_empty() {
                    return;
                }
                let v_color = if pmode == PAINT_SOLID { c0 } else { [1.0; 4] };
                let verts =
                    transform_path_vertices(&mesh.positions, *transform, scale, origin_px, v_color);
                let indices = mesh.indices.clone();
                let paint_uniforms = if pmode == PAINT_SOLID {
                    PathPaintUniforms {
                        color0_linear: [1.0; 4],
                        color1_linear: [0.0; 4],
                        grad_params: [0.0; 4],
                        kind_flags: [cstart, PAINT_SOLID, ccount, 0],
                    }
                } else {
                    PathPaintUniforms {
                        color0_linear: c0,
                        color1_linear: c1,
                        grad_params: gp,
                        kind_flags: [cstart, pmode, ccount, aux],
                    }
                };
                Self::push_path_triangles_into(
                    &mut self.current_target_mut().batches,
                    &mut out.path_vertices,
                    &mut out.path_indices,
                    sc,
                    cr,
                    crad,
                    paint_uniforms,
                    &verts,
                    &indices,
                );
            }
            PaintOp::PathStroke {
                cache_key,
                commands,
                transform,
                stroke,
                paint,
            } => {
                let (sc, cr, crad, cstart, ccount) = self
                    .current_target()
                    .clip_stack
                    .last()
                    .unwrap()
                    .primary_and_chain();
                let (pmode, c0, c1, gp, aux) = self.resolve_paint(
                    paint,
                    scale,
                    origin_px,
                    active_tx,
                    current_serial,
                    completed_serial,
                );
                let mesh = self.paths.get_or_tessellate_stroke(
                    *cache_key,
                    commands,
                    *stroke,
                    *transform,
                    scale,
                );
                if mesh.is_empty() {
                    return;
                }
                let v_color = if pmode == PAINT_SOLID { c0 } else { [1.0; 4] };
                let verts =
                    transform_path_vertices(&mesh.positions, *transform, scale, origin_px, v_color);
                let indices = mesh.indices.clone();
                let paint_uniforms = if pmode == PAINT_SOLID {
                    PathPaintUniforms {
                        color0_linear: [1.0; 4],
                        color1_linear: [0.0; 4],
                        grad_params: [0.0; 4],
                        kind_flags: [cstart, PAINT_SOLID, ccount, 0],
                    }
                } else {
                    PathPaintUniforms {
                        color0_linear: c0,
                        color1_linear: c1,
                        grad_params: gp,
                        kind_flags: [cstart, pmode, ccount, aux],
                    }
                };
                Self::push_path_triangles_into(
                    &mut self.current_target_mut().batches,
                    &mut out.path_vertices,
                    &mut out.path_indices,
                    sc,
                    cr,
                    crad,
                    paint_uniforms,
                    &verts,
                    &indices,
                );
            }
            PaintOp::GlyphRun(run) => {
                let (sc, cr, crad, cstart, ccount) = self
                    .current_target()
                    .clip_stack
                    .last()
                    .unwrap()
                    .primary_and_chain();
                let color_lin = run.color.to_linear_premultiplied();
                let origin_x_px = (run.origin[0] * scale).round() - origin_px[0];
                let origin_y_px = (run.origin[1] * scale).round() - origin_px[1];

                // Shape (or reuse cached layout) into reusable scratch buffer (zero per-run heap Vec!)
                self.glyph_scratch.clear();
                {
                    let layout = self.text.shape_text(
                        run.layout_key,
                        &run.text,
                        run.font_size,
                        run.max_width,
                        run.bold,
                        run.monospace,
                        scale,
                    );
                    self.glyph_scratch.extend_from_slice(&layout.glyphs);
                }

                let packed_clip = pack_clip_chain_flags(0, cstart, ccount);
                for i in 0..self.glyph_scratch.len() {
                    let g = self.glyph_scratch[i];
                    let Some(entry) = self.text.resolve_glyph_transactional(
                        g.cache_key,
                        active_tx,
                        current_serial,
                        completed_serial,
                    ) else {
                        continue;
                    };
                    let gx = origin_x_px + g.x_px + entry.placement_left as f32;
                    let gy = origin_y_px + g.line_y_px + g.y_px - entry.placement_top as f32;
                    let uv = self.text.atlas_uv(&entry);
                    let (src_binding, paint_mode, tint) = if entry.is_color {
                        let a = run.color.a.clamp(0.0, 1.0);
                        (
                            TextureSourceBinding::GlyphColorAtlas,
                            PAINT_SAMPLE_RGBA_STRAIGHT,
                            [a, a, a, a],
                        )
                    } else {
                        (
                            TextureSourceBinding::GlyphMaskAtlas,
                            PAINT_SAMPLE_R8_COVERAGE,
                            color_lin,
                        )
                    };
                    let inst = AnalyticInstance {
                        rect_px: [
                            gx,
                            gy,
                            entry.atlas_rect.width as f32,
                            entry.atlas_rect.height as f32,
                        ],
                        radii_px: [uv.x, uv.y, uv.width, uv.height],
                        color0_linear: tint,
                        color1_linear: [0.0; 4],
                        grad_params: [0.0; 4],
                        clip_rect_px: cr,
                        clip_radii_px: crad,
                        kind_flags: [KIND_TEXTURED_QUAD, paint_mode, packed_clip, 0],
                    };
                    Self::push_analytic_into(
                        &mut self.current_target_mut().batches,
                        &mut out.analytic_instances,
                        sc,
                        src_binding,
                        inst,
                    );
                }
            }
            PaintOp::Image {
                rect,
                texture,
                uv,
                tint,
                premultiplied,
                origin,
            } => {
                let (sc, cr, crad, cstart, ccount) = self
                    .current_target()
                    .clip_stack
                    .last()
                    .unwrap()
                    .primary_and_chain();
                let base_flags = if *origin == TextureOrigin::BottomLeft {
                    FLAG_FLIP_V
                } else {
                    0
                };
                let pmode = if *premultiplied {
                    PAINT_SAMPLE_RGBA_PREMUL
                } else {
                    PAINT_SAMPLE_RGBA_STRAIGHT
                };
                let mut rect_px = logical_to_physical_rect(*rect, scale);
                rect_px[0] -= origin_px[0];
                rect_px[1] -= origin_px[1];
                let inst = AnalyticInstance {
                    rect_px,
                    radii_px: [uv.x, uv.y, uv.width, uv.height],
                    color0_linear: tint.to_linear_premultiplied(),
                    color1_linear: [0.0; 4],
                    grad_params: [0.0; 4],
                    clip_rect_px: cr,
                    clip_radii_px: crad,
                    kind_flags: [
                        KIND_TEXTURED_QUAD,
                        pmode,
                        pack_clip_chain_flags(base_flags, cstart, ccount),
                        0,
                    ],
                };
                Self::push_analytic_into(
                    &mut self.current_target_mut().batches,
                    &mut out.analytic_instances,
                    sc,
                    TextureSourceBinding::ExternalOrImage(*texture),
                    inst,
                );
            }
            PaintOp::Sprite {
                rect,
                source,
                uv,
                tint,
                premultiplied,
                origin,
            } => {
                let (sc, cr, crad, cstart, ccount) = self
                    .current_target()
                    .clip_stack
                    .last()
                    .unwrap()
                    .primary_and_chain();
                let src_binding = match *source {
                    SpriteSource::Sheet(sheet_id) => TextureSourceBinding::SpriteSheet(sheet_id),
                    SpriteSource::Texture(view_id) => TextureSourceBinding::ExternalOrImage(view_id),
                };
                let pmode = if *premultiplied {
                    PAINT_SAMPLE_RGBA_PREMUL
                } else {
                    PAINT_SAMPLE_RGBA_STRAIGHT
                };
                let base_flags = if *origin == TextureOrigin::BottomLeft {
                    FLAG_FLIP_V
                } else {
                    0
                };
                let mut rect_px = logical_to_physical_rect_exact(*rect, scale);
                rect_px[0] -= origin_px[0];
                rect_px[1] -= origin_px[1];
                let inst = AnalyticInstance {
                    rect_px,
                    radii_px: *uv,
                    color0_linear: tint.to_linear_premultiplied(),
                    color1_linear: [0.0; 4],
                    grad_params: [0.0; 4],
                    clip_rect_px: cr,
                    clip_radii_px: crad,
                    kind_flags: [
                        KIND_TEXTURED_QUAD,
                        pmode,
                        pack_clip_chain_flags(base_flags, cstart, ccount),
                        0,
                    ],
                };
                Self::push_analytic_into(
                    &mut self.current_target_mut().batches,
                    &mut out.analytic_instances,
                    sc,
                    src_binding,
                    inst,
                );
            }
            PaintOp::CompositeViewport {
                rect,
                radii,
                source,
            } => {
                let top_clip = self
                    .current_target()
                    .clip_stack
                    .last()
                    .expect("clip stack has root")
                    .clone();
                let mut rect_px = logical_to_physical_rect(*rect, scale);
                rect_px[0] -= origin_px[0];
                rect_px[1] -= origin_px[1];

                // Combine viewport's own rounded corners with all active parent analytic clips!
                let (clip_rect_px, clip_radii_px, cstart, ccount) = if !radii.is_zero() {
                    let vp_rad = radii.scale(scale);
                    if top_clip.analytic_clips.is_empty() {
                        (rect_px, vp_rad, 0, 0)
                    } else {
                        let (st, cnt) = Self::intern_clip_slice(out, &top_clip.analytic_clips);
                        (rect_px, vp_rad, st, cnt)
                    }
                } else {
                    let (_, cr, crad, st, cnt) = top_clip.primary_and_chain();
                    (cr, crad, st, cnt)
                };

                let mut base_flags = if source.origin == TextureOrigin::BottomLeft {
                    FLAG_FLIP_V
                } else {
                    0
                };
                if let Some(reg) = registry
                    && let Ok(meta) = reg.validate_view(source.output, TextureUsage::SAMPLED, None)
                {
                    let hw_srgb = meta.desc_ex.format.is_srgb();
                    match (hw_srgb, source.color) {
                        (false, ColorEncoding::Srgb) => base_flags |= FLAG_SRGB_DECODE,
                        (true, ColorEncoding::Linear) => base_flags |= FLAG_SRGB_ENCODE_UNDO,
                        _ => {}
                    }
                }

                let pmode = match source.alpha {
                    AlphaMode::Opaque => PAINT_SAMPLE_OPAQUE,
                    AlphaMode::Premultiplied => PAINT_SAMPLE_RGBA_PREMUL,
                    AlphaMode::Straight => PAINT_SAMPLE_RGBA_STRAIGHT,
                };
                out.sampled_viewports.push(*source);
                let inst = AnalyticInstance {
                    rect_px,
                    radii_px: [
                        source.source_uv.x,
                        source.source_uv.y,
                        source.source_uv.width,
                        source.source_uv.height,
                    ],
                    color0_linear: [1.0, 1.0, 1.0, 1.0],
                    color1_linear: [0.0; 4],
                    grad_params: [0.0; 4],
                    clip_rect_px,
                    clip_radii_px,
                    kind_flags: [
                        KIND_TEXTURED_QUAD,
                        pmode,
                        pack_clip_chain_flags(base_flags, cstart, ccount),
                        0,
                    ],
                };
                Self::push_analytic_into(
                    &mut self.current_target_mut().batches,
                    &mut out.analytic_instances,
                    top_clip.scissor,
                    TextureSourceBinding::ExternalOrImage(source.output),
                    inst,
                );
            }
        }
    }
}

fn transform_path_vertices(
    positions: &[[f32; 2]],
    transform: Affine2D,
    scale: f32,
    origin_px: [f32; 2],
    color_linear: [f32; 4],
) -> Vec<PathVertex> {
    let mut verts = Vec::with_capacity(positions.len());
    for &[lx, ly] in positions {
        let (wx, wy) = transform.transform_point(lx, ly);
        let px = wx * scale - origin_px[0];
        let py = wy * scale - origin_px[1];
        verts.push(PathVertex {
            pos_px: [px, py],
            uv: [0.0, 0.0],
            color_linear,
        });
    }
    verts
}
