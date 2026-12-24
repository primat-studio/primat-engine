use primat_gpu::metal_sys::objc2::Message;
use primat_gpu::metal_sys::objc2::rc::Retained;
use primat_gpu::metal_sys::objc2::runtime::ProtocolObject;
use primat_gpu::metal_sys::objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLIndexType, MTLPrimitiveType,
    MTLRenderCommandEncoder, MTLSamplerState, MTLScissorRect, MTLTexture, MTLViewport,
};
use primat_gpu::{
    Extent2D, FrameTransaction, GpuError, LinearClearColor, MetalGpu, TextureDesc, TextureDescEx,
    TextureFormat, TextureId, TextureRegion, TextureUsage, make_clear_render_pass,
};

use crate::batch::{Render2dBatch, TextureSourceBinding, pass_needs_msaa4};
use crate::paint::{AnalyticInstance, BlurParams, Render2dUniforms};

use super::MetalRender2d;
use super::pipeline::make_msaa_resolve_render_pass;

impl MetalRender2d {
    /// Validates sampled viewports and encodes the compiled 2D frame into a host-owned
    /// `FrameTransaction`, marking staged glyph and gradient LUT uploads as encoded into `tx`
    /// only after command encoding succeeds (§1, §4.3).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_compiled_into_transaction(
        &mut self,
        gpu: &mut MetalGpu,
        tx: &FrameTransaction,
        target_mtl: &ProtocolObject<dyn MTLTexture>,
        extent_px: Extent2D,
        scale_factor: f32,
        clear_color: LinearClearColor,
    ) -> Result<(usize, u32), GpuError> {
        if self.is_shut_down {
            return Err(GpuError::Backend("MetalRender2d has been shut down".into()));
        }
        if tx.device_id() != gpu.device_id() {
            return Err(GpuError::DeviceMismatch {
                expected: gpu.device_id(),
                got: tx.device_id(),
            });
        }
        if tx.queue_id() != gpu.queue_id() {
            return Err(GpuError::QueueMismatch {
                expected: gpu.queue_id(),
                got: tx.queue_id(),
            });
        }
        let Some(active) = gpu.ring().active_reservation() else {
            return Err(GpuError::Backend(
                "encode_compiled_into_transaction requires an active FrameTransaction".into(),
            ));
        };
        if active.tx_id != tx.tx_id() || active.serial != tx.serial() {
            return Err(GpuError::Backend(
                "FrameTransaction does not match active device reservation".into(),
            ));
        }

        // Pre-validate viewports AND all sprite/image texture bindings across layers & root BEFORE encoding!
        gpu.validate_viewports(&self.frame_scratch.sampled_viewports, tx.serial())?;
        let mut touched_sprite_keys = Vec::new();
        for batch in self
            .frame_scratch
            .offscreen_layers
            .iter()
            .flat_map(|l| l.batches.iter())
            .chain(self.frame_scratch.batches.iter())
        {
            if let Render2dBatch::Analytic {
                source,
                instance_range,
                ..
            } = batch
            {
                if instance_range.is_empty() {
                    continue;
                }
                match source {
                    TextureSourceBinding::SpriteSheet(sheet_id) => {
                        let Some(sheet) = self.sprite_sheets.get(sheet_id) else {
                            return Err(GpuError::Backend(format!(
                                "render2d sampled unregistered SpriteSheetId({})",
                                sheet_id.0
                            )));
                        };
                        gpu.registry()
                            .validate_view(sheet.view, TextureUsage::SAMPLED, None)?;
                        if let Some((_, bk)) = sheet.owned_texture {
                            touched_sprite_keys.push(bk);
                        }
                    }
                    TextureSourceBinding::ExternalOrImage(view_id) => {
                        gpu.registry()
                            .validate_view(*view_id, TextureUsage::SAMPLED, None)?;
                    }
                    _ => {}
                }
            }
        }

        let upload_bytes = self.encode_into_target(
            gpu,
            tx,
            target_mtl,
            extent_px,
            scale_factor,
            clear_color,
        )?;

        let core_key = self.core_budget_key();
        let tx_id = tx.tx_id();
        let serial = tx.serial();
        let ring_ptr: *const _ = gpu.ring();
        unsafe {
            gpu.cache_budget
                .touch_in_transaction(core_key, tx_id, serial, &*ring_ptr);
            for bk in touched_sprite_keys {
                gpu.cache_budget
                    .touch_in_transaction(bk, tx_id, serial, &*ring_ptr);
            }
        }
        self.compiler.mark_uploads_encoded(tx_id, serial);

        Ok((upload_bytes, self.frame_scratch.draw_call_count()))
    }

    fn ensure_layer_texture(
        &mut self,
        gpu: &mut MetalGpu,
        layer_index: usize,
        extent_px: Extent2D,
    ) -> Result<TextureId, GpuError> {
        while self.layer_pool.len() <= layer_index {
            let (tex_id, _) = gpu.create_texture(
                TextureDesc {
                    extent_px,
                    format: TextureFormat::Bgra8UnormSrgb,
                    usage: TextureUsage::SAMPLED | TextureUsage::RENDER_TARGET,
                    samples: 1,
                },
                false,
            )?;
            self.layer_pool.push((tex_id, extent_px));
        }
        if self.layer_pool[layer_index].1 != extent_px {
            let old_tex = self.layer_pool[layer_index].0;
            let (new_tex, _) = gpu.create_texture(
                TextureDesc {
                    extent_px,
                    format: TextureFormat::Bgra8UnormSrgb,
                    usage: TextureUsage::SAMPLED | TextureUsage::RENDER_TARGET,
                    samples: 1,
                },
                false,
            )?;
            let _ = gpu.destroy_texture_deferred(old_tex);
            self.layer_pool[layer_index] = (new_tex, extent_px);
        }
        Ok(self.layer_pool[layer_index].0)
    }

    fn ensure_blur_scratch_texture(
        &mut self,
        gpu: &mut MetalGpu,
        extent_px: Extent2D,
    ) -> Result<TextureId, GpuError> {
        if let Some((tex_id, cur_ext)) = self.blur_scratch
            && cur_ext == extent_px
        {
            return Ok(tex_id);
        }
        let (new_tex, _) = gpu.create_texture(
            TextureDesc {
                extent_px,
                format: TextureFormat::Bgra8UnormSrgb,
                usage: TextureUsage::SAMPLED | TextureUsage::RENDER_TARGET,
                samples: 1,
            },
            false,
        )?;
        if let Some((old_tex, _)) = self.blur_scratch.replace((new_tex, extent_px)) {
            let _ = gpu.destroy_texture_deferred(old_tex);
        }
        Ok(new_tex)
    }

    fn ensure_msaa4_texture(
        &mut self,
        gpu: &mut MetalGpu,
        extent_px: Extent2D,
    ) -> Result<TextureId, GpuError> {
        if let Some(&(tex_id, _)) = self.msaa_pool.iter().find(|&&(_, ext)| ext == extent_px) {
            return Ok(tex_id);
        }
        if self.msaa_pool.len() >= 4 {
            let (evicted, _) = self.msaa_pool.remove(0);
            let _ = gpu.destroy_texture_deferred(evicted);
        }
        let (tex_id, _) = gpu.create_texture_ex(
            TextureDescEx {
                extent_px,
                format: TextureFormat::Bgra8UnormSrgb,
                usage: TextureUsage::RENDER_TARGET,
                samples: 4,
                mip_levels: 1,
                array_layers: 1,
                is_cube: false,
                memoryless_allowed: true,
            },
            false,
        )?;
        self.msaa_pool.push((tex_id, extent_px));
        Ok(tex_id)
    }

    fn encode_into_target(
        &mut self,
        gpu: &mut MetalGpu,
        tx: &FrameTransaction,
        target_mtl: &ProtocolObject<dyn MTLTexture>,
        extent_px: Extent2D,
        scale_factor: f32,
        clear_color: LinearClearColor,
    ) -> Result<usize, GpuError> {
        let cmd_buf = tx.command_buffer();
        let frame_slot = tx.slot();
        let mut upload_bytes = 0usize;

        // 0. Dynamically resize GPU gradient LUT texture if `GradientLutCache` grew!
        if self.gradient_lut_generation != self.compiler.gradients.generation() {
            let new_ext = self.compiler.gradients.extent();
            let (new_lut_tex, _) = gpu.create_texture(
                TextureDesc {
                    extent_px: new_ext,
                    format: TextureFormat::Rgba8Unorm,
                    usage: TextureUsage::SAMPLED | TextureUsage::TRANSFER_DST,
                    samples: 1,
                },
                false,
            )?;
            let _ = gpu.destroy_texture_deferred(self.gradient_lut_tex);
            self.gradient_lut_tex = new_lut_tex;
            self.gradient_lut_generation = self.compiler.gradients.generation();
            let atlas_bytes = self.compiler.text.atlas_memory_bytes() + (new_ext.pixel_count() * 4);
            gpu.cache_budget.record_allocation(
                self.core_budget_key(),
                atlas_bytes,
                true,
                gpu.ring().last_submitted_serial(),
            );
        }

        // 1. Coalesced blit uploads: ALL dirty glyph regions + gradient LUT rows share ONE UploadEncoder!
        if !self.frame_scratch.atlas_uploads.is_empty()
            || !self.frame_scratch.gradient_lut_uploads.is_empty()
        {
            let mut upload_enc = gpu.begin_upload_encoder(tx)?;
            let blit_res = (|| -> Result<(), GpuError> {
                for up in &self.frame_scratch.atlas_uploads {
                    let dst = if up.is_color {
                        self.glyph_color_tex
                    } else {
                        self.glyph_mask_tex
                    };
                    upload_bytes += up.data.len();
                    gpu.encode_texture_upload_in_batch(
                        &mut upload_enc,
                        dst,
                        up.region,
                        up.bytes_per_row,
                        &up.data,
                    )?;
                }
                let w = self.compiler.gradients.width;
                for (row, bytes) in &self.frame_scratch.gradient_lut_uploads {
                    upload_bytes += bytes.len();
                    gpu.encode_texture_upload_in_batch(
                        &mut upload_enc,
                        self.gradient_lut_tex,
                        TextureRegion {
                            x: 0,
                            y: *row,
                            width: w,
                            height: 1,
                        },
                        w * 4,
                        bytes,
                    )?;
                }
                Ok(())
            })();
            let finish_res = gpu.finish_upload_encoder(upload_enc);
            blit_res?;
            finish_res?;
        }

        // 2. Stage vertex/index/instance/clip-chain buffers into the frame slot's shared upload ring
        let analytic_buf = if !self.frame_scratch.analytic_instances.is_empty() {
            let bytes = bytemuck::cast_slice(&self.frame_scratch.analytic_instances);
            upload_bytes += bytes.len();
            Some(gpu.stage_bytes(frame_slot, bytes, 16)?)
        } else {
            None
        };
        let path_vb = if !self.frame_scratch.path_vertices.is_empty() {
            let bytes = bytemuck::cast_slice(&self.frame_scratch.path_vertices);
            upload_bytes += bytes.len();
            Some(gpu.stage_bytes(frame_slot, bytes, 16)?)
        } else {
            None
        };
        let path_ib = if !self.frame_scratch.path_indices.is_empty() {
            let bytes = bytemuck::cast_slice(&self.frame_scratch.path_indices);
            upload_bytes += bytes.len();
            Some(gpu.stage_bytes(frame_slot, bytes, 16)?)
        } else {
            None
        };
        let dummy_clip_pair = [[0.0_f32; 4]; 2];
        let clip_chain_buf = if !self.frame_scratch.clip_chain_data.is_empty() {
            let bytes = bytemuck::cast_slice(&self.frame_scratch.clip_chain_data);
            upload_bytes += bytes.len();
            gpu.stage_bytes(frame_slot, bytes, 16)?
        } else {
            gpu.stage_bytes(frame_slot, bytemuck::cast_slice(&dummy_clip_pair), 16)?
        };

        // 3. Ensure offscreen layer textures (and optional blur scratch) BEFORE encoding passes
        let layer_count = self.frame_scratch.offscreen_layers.len();
        for li in 0..layer_count {
            let lext = self.frame_scratch.offscreen_layers[li].extent_px;
            let blur_s = self.frame_scratch.offscreen_layers[li].blur_sigma_px;
            self.ensure_layer_texture(gpu, li, lext)?;
            if blur_s > 0.0 {
                self.ensure_blur_scratch_texture(gpu, lext)?;
            }
            if pass_needs_msaa4(&self.frame_scratch.offscreen_layers[li].batches)
                && self.path_msaa4_pipeline.is_some()
            {
                self.ensure_msaa4_texture(gpu, lext)?;
            }
        }
        let root_use_msaa4 = pass_needs_msaa4(&self.frame_scratch.batches)
            && self.path_msaa4_pipeline.is_some()
            && target_mtl.sampleCount() == 1;
        let root_msaa_id = if root_use_msaa4 {
            Some(self.ensure_msaa4_texture(gpu, extent_px)?)
        } else {
            None
        };

        // 4. Execute bottom-up offscreen `PushLayer` passes (+ separable Gaussian blur if requested)
        for li in 0..layer_count {
            let layer_ext = self.frame_scratch.offscreen_layers[li].extent_px;
            let blur_sigma_px = self.frame_scratch.offscreen_layers[li].blur_sigma_px;
            let layer_tex_id = self.layer_pool[li].0;
            let layer_mtl = gpu.mtl_texture(layer_tex_id)?.retain();
            let layer_msaa_id =
                if pass_needs_msaa4(&self.frame_scratch.offscreen_layers[li].batches)
                    && self.path_msaa4_pipeline.is_some()
                {
                    Some(self.ensure_msaa4_texture(gpu, layer_ext)?)
                } else {
                    None
                };
            let layer_batches = self.frame_scratch.offscreen_layers[li].batches.clone();
            self.encode_batch_pass(
                gpu,
                cmd_buf,
                frame_slot,
                &layer_mtl,
                layer_msaa_id,
                layer_ext,
                scale_factor,
                LinearClearColor::TRANSPARENT,
                &layer_batches,
                &analytic_buf,
                &path_vb,
                &path_ib,
                &clip_chain_buf,
            )?;

            if blur_sigma_px > 0.0 {
                let scratch_id = self.blur_scratch.unwrap().0;
                let scratch_mtl = gpu.mtl_texture(scratch_id)?.retain();
                let radius = (blur_sigma_px * 3.0).ceil().clamp(1.0, 24.0) as i32;
                let sampler = gpu.linear_sampler();

                // Horizontal pass: `layer_mtl` -> `scratch_mtl`
                let h_params = BlurParams {
                    texel_step: [1.0 / layer_ext.width.max(1) as f32, 0.0],
                    sigma: blur_sigma_px,
                    radius,
                    tint_linear: [1.0; 4],
                };
                self.encode_blur_pass(
                    cmd_buf,
                    &layer_mtl,
                    &scratch_mtl,
                    layer_ext,
                    &h_params,
                    sampler,
                )?;

                // Vertical pass: `scratch_mtl` -> `layer_mtl`
                let v_params = BlurParams {
                    texel_step: [0.0, 1.0 / layer_ext.height.max(1) as f32],
                    sigma: blur_sigma_px,
                    radius,
                    tint_linear: [1.0; 4],
                };
                self.encode_blur_pass(
                    cmd_buf,
                    &scratch_mtl,
                    &layer_mtl,
                    layer_ext,
                    &v_params,
                    sampler,
                )?;
            }
        }

        // 5. Execute root composition + UI render pass onto `target_mtl`
        let root_batches = std::mem::take(&mut self.frame_scratch.batches);
        let root_res = self.encode_batch_pass(
            gpu,
            cmd_buf,
            frame_slot,
            target_mtl,
            root_msaa_id,
            extent_px,
            scale_factor,
            clear_color,
            &root_batches,
            &analytic_buf,
            &path_vb,
            &path_ib,
            &clip_chain_buf,
        );
        self.frame_scratch.batches = root_batches;
        root_res?;

        Ok(upload_bytes)
    }

    fn encode_blur_pass(
        &self,
        cmd_buf: &ProtocolObject<dyn MTLCommandBuffer>,
        src_mtl: &ProtocolObject<dyn MTLTexture>,
        dst_mtl: &ProtocolObject<dyn MTLTexture>,
        extent_px: Extent2D,
        params: &BlurParams,
        sampler: &ProtocolObject<dyn MTLSamplerState>,
    ) -> Result<(), GpuError> {
        let rpd = make_clear_render_pass(dst_mtl, LinearClearColor::TRANSPARENT);
        let enc = cmd_buf
            .renderCommandEncoderWithDescriptor(&rpd)
            .ok_or_else(|| GpuError::Backend("render2d blur encoder creation failed".into()))?;
        enc.setViewport(MTLViewport {
            originX: 0.0,
            originY: 0.0,
            width: extent_px.width as f64,
            height: extent_px.height as f64,
            znear: 0.0,
            zfar: 1.0,
        });
        enc.setScissorRect(MTLScissorRect {
            x: 0,
            y: 0,
            width: extent_px.width as usize,
            height: extent_px.height as usize,
        });
        enc.setRenderPipelineState(&self.blur_pipeline);
        let p_bytes = bytemuck::bytes_of(params);
        unsafe {
            enc.setFragmentBytes_length_atIndex(
                std::ptr::NonNull::new_unchecked(p_bytes.as_ptr() as *mut _),
                p_bytes.len(),
                0,
            );
            enc.setFragmentTexture_atIndex(Some(src_mtl), 0);
            enc.setFragmentSamplerState_atIndex(Some(sampler), 0);
            enc.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, 3);
        }
        enc.endEncoding();
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_batch_pass(
        &self,
        gpu: &mut MetalGpu,
        cmd_buf: &ProtocolObject<dyn MTLCommandBuffer>,
        frame_slot: usize,
        target_mtl: &ProtocolObject<dyn MTLTexture>,
        msaa_tex_id: Option<TextureId>,
        extent_px: Extent2D,
        scale_factor: f32,
        clear_color: LinearClearColor,
        batches: &[Render2dBatch],
        analytic_buf: &Option<(Retained<ProtocolObject<dyn MTLBuffer>>, usize)>,
        path_vb: &Option<(Retained<ProtocolObject<dyn MTLBuffer>>, usize)>,
        path_ib: &Option<(Retained<ProtocolObject<dyn MTLBuffer>>, usize)>,
        clip_chain_buf: &(Retained<ProtocolObject<dyn MTLBuffer>>, usize),
    ) -> Result<(), GpuError> {
        let lut_width = self.compiler.gradients.width as f32;
        let lut_height = self.compiler.gradients.max_rows as f32;
        let base_uniforms = Render2dUniforms {
            viewport_size_px: [extent_px.width as f32, extent_px.height as f32],
            scale_factor,
            lut_height,
            global_clip_px: [0.0; 4],
            extra0: [0.0; 4],
            extra1: [lut_width, 0.0, 0.0, 0.0],
        };
        let (ub_buf, ub_off) =
            gpu.stage_bytes(frame_slot, bytemuck::bytes_of(&base_uniforms), 16)?;

        let use_msaa4 = msaa_tex_id.is_some()
            && self.analytic_msaa4_pipeline.is_some()
            && self.path_msaa4_pipeline.is_some();
        let rpd = if let Some(msaa_id) = msaa_tex_id
            && use_msaa4
        {
            let msaa_mtl = gpu.mtl_texture(msaa_id)?;
            make_msaa_resolve_render_pass(msaa_mtl, target_mtl, clear_color)
        } else {
            make_clear_render_pass(target_mtl, clear_color)
        };

        let enc = cmd_buf
            .renderCommandEncoderWithDescriptor(&rpd)
            .ok_or_else(|| GpuError::Backend("render2d encoder creation failed".into()))?;
        enc.setViewport(MTLViewport {
            originX: 0.0,
            originY: 0.0,
            width: extent_px.width as f64,
            height: extent_px.height as f64,
            znear: 0.0,
            zfar: 1.0,
        });

        let analytic_pso = if use_msaa4 {
            self.analytic_msaa4_pipeline.as_ref().unwrap()
        } else {
            &self.analytic_pipeline
        };
        let path_pso = if use_msaa4 {
            self.path_msaa4_pipeline.as_ref().unwrap()
        } else {
            &self.path_pipeline
        };

        let dummy_tex = gpu.mtl_texture(self.dummy_white_tex)?;
        let glyph_mask_mtl = gpu.mtl_texture(self.glyph_mask_tex)?;
        let glyph_color_mtl = gpu.mtl_texture(self.glyph_color_tex)?;
        let grad_lut_mtl = gpu.mtl_texture(self.gradient_lut_tex)?;
        let sampler = gpu.linear_sampler();
        let (cc_buf, cc_off) = clip_chain_buf;

        for batch in batches {
            match batch {
                Render2dBatch::Analytic {
                    scissor,
                    source,
                    instance_range,
                } => {
                    let Some((inst_buf, inst_base_off)) = analytic_buf else {
                        continue;
                    };
                    let count = instance_range.len();
                    if count == 0 {
                        continue;
                    }
                    let src_tex = match source {
                        TextureSourceBinding::None => dummy_tex,
                        TextureSourceBinding::GlyphMaskAtlas => glyph_mask_mtl,
                        TextureSourceBinding::GlyphColorAtlas => glyph_color_mtl,
                        TextureSourceBinding::OffscreenLayer(idx) => {
                            let Some(&(layer_id, _)) = self.layer_pool.get(*idx) else {
                                enc.endEncoding();
                                return Err(GpuError::Backend(format!(
                                    "render2d sampled invalid OffscreenLayer({idx})"
                                )));
                            };
                            match gpu.mtl_texture(layer_id) {
                                Ok(tex) => tex,
                                Err(err) => {
                                    enc.endEncoding();
                                    return Err(err);
                                }
                            }
                        }
                        TextureSourceBinding::SpriteSheet(sheet_id) => {
                            let Some(sheet) = self.sprite_sheets.get(sheet_id) else {
                                enc.endEncoding();
                                return Err(GpuError::Backend(format!(
                                    "render2d sampled unregistered SpriteSheetId({})",
                                    sheet_id.0
                                )));
                            };
                            match gpu.mtl_texture_for_view(sheet.view, TextureUsage::SAMPLED) {
                                Ok(tex) => tex,
                                Err(err) => {
                                    enc.endEncoding();
                                    return Err(err);
                                }
                            }
                        }
                        TextureSourceBinding::ExternalOrImage(view_id) => {
                            match gpu.mtl_texture_for_view(*view_id, TextureUsage::SAMPLED) {
                                Ok(tex) => tex,
                                Err(err) => {
                                    enc.endEncoding();
                                    return Err(err);
                                }
                            }
                        }
                    };
                    enc.setScissorRect(MTLScissorRect {
                        x: scissor.x as usize,
                        y: scissor.y as usize,
                        width: scissor.width as usize,
                        height: scissor.height as usize,
                    });
                    enc.setRenderPipelineState(analytic_pso);
                    let byte_off = inst_base_off
                        + instance_range.start * std::mem::size_of::<AnalyticInstance>();
                    unsafe {
                        enc.setVertexBuffer_offset_atIndex(Some(&ub_buf), ub_off, 0);
                        enc.setVertexBuffer_offset_atIndex(Some(inst_buf), byte_off, 1);
                        enc.setFragmentBuffer_offset_atIndex(Some(&ub_buf), ub_off, 0);
                        enc.setFragmentBuffer_offset_atIndex(Some(inst_buf), byte_off, 1);
                        enc.setFragmentBuffer_offset_atIndex(Some(cc_buf), *cc_off, 2);
                        enc.setFragmentTexture_atIndex(Some(src_tex), 0);
                        enc.setFragmentTexture_atIndex(Some(grad_lut_mtl), 1);
                        enc.setFragmentSamplerState_atIndex(Some(sampler), 0);
                        enc.drawPrimitives_vertexStart_vertexCount_instanceCount(
                            MTLPrimitiveType::Triangle,
                            0,
                            6,
                            count,
                        );
                    }
                }
                Render2dBatch::PathTriangles {
                    scissor,
                    clip_rect_px,
                    clip_radii_px,
                    paint_uniforms,
                    vertex_range: _,
                    index_range,
                } => {
                    let (Some((vb, vb_off)), Some((ib, ib_off))) = (path_vb, path_ib) else {
                        continue;
                    };
                    if index_range.is_empty() {
                        continue;
                    }
                    let path_u = Render2dUniforms {
                        viewport_size_px: [extent_px.width as f32, extent_px.height as f32],
                        scale_factor,
                        lut_height,
                        global_clip_px: *clip_rect_px,
                        extra0: *clip_radii_px,
                        extra1: [lut_width, 0.0, 0.0, 0.0],
                    };
                    let path_u_bytes = bytemuck::bytes_of(&path_u);
                    let paint_u_bytes = bytemuck::bytes_of(paint_uniforms);
                    enc.setScissorRect(MTLScissorRect {
                        x: scissor.x as usize,
                        y: scissor.y as usize,
                        width: scissor.width as usize,
                        height: scissor.height as usize,
                    });
                    enc.setRenderPipelineState(path_pso);
                    let idx_byte_off = ib_off + index_range.start * std::mem::size_of::<u32>();
                    unsafe {
                        enc.setVertexBytes_length_atIndex(
                            std::ptr::NonNull::new_unchecked(path_u_bytes.as_ptr() as *mut _),
                            path_u_bytes.len(),
                            0,
                        );
                        enc.setVertexBuffer_offset_atIndex(Some(vb), *vb_off, 1);
                        enc.setFragmentBytes_length_atIndex(
                            std::ptr::NonNull::new_unchecked(path_u_bytes.as_ptr() as *mut _),
                            path_u_bytes.len(),
                            0,
                        );
                        enc.setFragmentBytes_length_atIndex(
                            std::ptr::NonNull::new_unchecked(paint_u_bytes.as_ptr() as *mut _),
                            paint_u_bytes.len(),
                            1,
                        );
                        enc.setFragmentBuffer_offset_atIndex(Some(cc_buf), *cc_off, 2);
                        enc.setFragmentTexture_atIndex(Some(grad_lut_mtl), 0);
                        enc.setFragmentSamplerState_atIndex(Some(sampler), 0);
                        enc.drawIndexedPrimitives_indexCount_indexType_indexBuffer_indexBufferOffset(
                            MTLPrimitiveType::Triangle,
                            index_range.len(),
                            MTLIndexType::UInt32,
                            ib,
                            idx_byte_off,
                        );
                    }
                }
            }
        }

        enc.endEncoding();
        Ok(())
    }
}
