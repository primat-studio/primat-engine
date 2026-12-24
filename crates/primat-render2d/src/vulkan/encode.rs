use primat_gpu::vulkan_sys::vk;
use primat_gpu::{
    Extent2D, FrameTransaction, GpuError, LinearClearColor, SurfaceFrame, TextureDesc,
    TextureDescEx, TextureFormat, TextureId, TextureRegion, TextureUsage, TextureViewId,
    VulkanGpu,
};

use crate::batch::{Render2dBatch, TextureSourceBinding, pass_needs_msaa4};
use crate::paint::{BlurParams, PathPaintUniforms, Render2dUniforms};

use super::VulkanRender2d;
use super::pipeline::FormatPipelines;

enum RootTarget<'a> {
    Offscreen {
        tex_id: TextureId,
        view: vk::ImageView,
        format: TextureFormat,
        vk_format: vk::Format,
        attachment_extent: Extent2D,
        samples: vk::SampleCountFlags,
    },
    Surface {
        sf: &'a SurfaceFrame,
    },
}

#[derive(Clone, Copy)]
struct StagedSlice {
    buffer: vk::Buffer,
    offset: usize,
    size_bytes: usize,
}

impl VulkanRender2d {
    pub(super) fn encode_compiled_surface_impl(
        &mut self,
        gpu: &mut VulkanGpu,
        tx: &FrameTransaction,
        surface_frame: &SurfaceFrame,
        extent_px: Extent2D,
        scale_factor: f32,
        clear_color: LinearClearColor,
    ) -> Result<(usize, u32), GpuError> {
        self.encode_compiled_common(
            gpu,
            tx,
            RootTarget::Surface { sf: surface_frame },
            extent_px,
            scale_factor,
            clear_color,
        )
    }

    pub(super) fn encode_compiled_offscreen_impl(
        &mut self,
        gpu: &mut VulkanGpu,
        tx: &FrameTransaction,
        target_tex: TextureId,
        extent_px: Extent2D,
        scale_factor: f32,
        clear_color: LinearClearColor,
    ) -> Result<(usize, u32), GpuError> {
        gpu.registry()
            .validate_texture(target_tex, TextureUsage::RENDER_TARGET, None)?;
        let info = gpu.vk_image_info(target_tex)?;
        self.encode_compiled_common(
            gpu,
            tx,
            RootTarget::Offscreen {
                tex_id: target_tex,
                view: info.default_view,
                format: info.format,
                vk_format: info.vk_format,
                attachment_extent: info.extent_px,
                samples: info.samples,
            },
            extent_px,
            scale_factor,
            clear_color,
        )
    }

    fn encode_compiled_common(
        &mut self,
        gpu: &mut VulkanGpu,
        tx: &FrameTransaction,
        root_target: RootTarget<'_>,
        extent_px: Extent2D,
        scale_factor: f32,
        clear_color: LinearClearColor,
    ) -> Result<(usize, u32), GpuError> {
        if self.is_shut_down {
            return Err(GpuError::Backend("VulkanRender2d has been shut down".into()));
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
                "VulkanRender2d encoding requires an active FrameTransaction".into(),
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

        let upload_bytes =
            self.encode_into_target(gpu, tx, root_target, extent_px, scale_factor, clear_color)?;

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
        gpu: &mut VulkanGpu,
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
        gpu: &mut VulkanGpu,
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
        gpu: &mut VulkanGpu,
        extent_px: Extent2D,
        format: TextureFormat,
    ) -> Result<TextureId, GpuError> {
        if let Some(&(tex_id, _, _)) = self
            .msaa_pool
            .iter()
            .find(|&&(_, ext, fmt)| ext == extent_px && fmt == format)
        {
            return Ok(tex_id);
        }
        if self.msaa_pool.len() >= 4 {
            let (evicted, _, _) = self.msaa_pool.remove(0);
            let _ = gpu.destroy_texture_deferred(evicted);
        }
        let (tex_id, _) = gpu.create_texture_ex(
            TextureDescEx {
                extent_px,
                format,
                usage: TextureUsage::RENDER_TARGET,
                samples: 4,
                mip_levels: 1,
                array_layers: 1,
                is_cube: false,
                memoryless_allowed: true,
            },
            false,
        )?;
        self.msaa_pool.push((tex_id, extent_px, format));
        Ok(tex_id)
    }

    fn ensure_texture_shader_read(
        gpu: &mut VulkanGpu,
        cmd_buf: vk::CommandBuffer,
        tex_id: TextureId,
    ) -> Result<(), GpuError> {
        if gpu.tracked_image_layout(tex_id, 0, 0)
            != Some(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        {
            gpu.transition_image(cmd_buf, tex_id, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)?;
        }
        Ok(())
    }

    fn ensure_view_shader_read(
        gpu: &mut VulkanGpu,
        cmd_buf: vk::CommandBuffer,
        view_id: TextureViewId,
    ) -> Result<vk::ImageView, GpuError> {
        let info = gpu.vk_view_info(view_id, TextureUsage::SAMPLED)?;
        if info.current_layout != vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
            && gpu
                .transition_image(
                    cmd_buf,
                    info.texture_id,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                )
                .is_err()
        {
            gpu.cmd_transition_vk_image(
                cmd_buf,
                info.image,
                info.aspect_mask,
                info.current_layout,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                0,
                info.mip_levels,
                0,
                info.array_layers,
            );
            gpu.set_tracked_image_layout(
                info.texture_id,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            );
        }
        Ok(info.view)
    }

    fn prepare_pass_sampled_layouts(
        &self,
        gpu: &mut VulkanGpu,
        cmd_buf: vk::CommandBuffer,
        batches: &[Render2dBatch],
    ) -> Result<(), GpuError> {
        for batch in batches {
            let Render2dBatch::Analytic {
                source,
                instance_range,
                ..
            } = batch
            else {
                continue;
            };
            if instance_range.is_empty() {
                continue;
            }
            match source {
                TextureSourceBinding::None
                | TextureSourceBinding::GlyphMaskAtlas
                | TextureSourceBinding::GlyphColorAtlas => {}
                TextureSourceBinding::OffscreenLayer(idx) => {
                    let &(layer_id, _) = self.layer_pool.get(*idx).ok_or_else(|| {
                        GpuError::Backend(format!("render2d sampled invalid OffscreenLayer({idx})"))
                    })?;
                    Self::ensure_texture_shader_read(gpu, cmd_buf, layer_id)?;
                }
                TextureSourceBinding::SpriteSheet(sheet_id) => {
                    let sheet = self.sprite_sheets.get(sheet_id).ok_or_else(|| {
                        GpuError::Backend(format!(
                            "render2d sampled unregistered SpriteSheetId({})",
                            sheet_id.0
                        ))
                    })?;
                    let _ = Self::ensure_view_shader_read(gpu, cmd_buf, sheet.view)?;
                }
                TextureSourceBinding::ExternalOrImage(view_id) => {
                    let _ = Self::ensure_view_shader_read(gpu, cmd_buf, *view_id)?;
                }
            }
        }
        Ok(())
    }

    fn encode_into_target(
        &mut self,
        gpu: &mut VulkanGpu,
        tx: &FrameTransaction,
        root_target: RootTarget<'_>,
        extent_px: Extent2D,
        scale_factor: f32,
        clear_color: LinearClearColor,
    ) -> Result<usize, GpuError> {
        let cmd_buf = tx.command_buffer();
        let frame_slot = tx.slot();
        let tx_id = tx.tx_id();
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

        // 1. Coalesced uploads: ALL dirty glyph regions + gradient LUT rows share ONE UploadEncoder!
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

        // Ensure all core sampled atlases are in SHADER_READ_ONLY_OPTIMAL before any descriptor binds them.
        Self::ensure_texture_shader_read(gpu, cmd_buf, self.dummy_white_tex)?;
        Self::ensure_texture_shader_read(gpu, cmd_buf, self.glyph_mask_tex)?;
        Self::ensure_texture_shader_read(gpu, cmd_buf, self.glyph_color_tex)?;
        Self::ensure_texture_shader_read(gpu, cmd_buf, self.gradient_lut_tex)?;

        // 2. Stage vertex/index/instance/clip-chain buffers into the frame slot's shared upload ring
        let analytic_buf = if !self.frame_scratch.analytic_instances.is_empty() {
            let bytes = bytemuck::cast_slice(&self.frame_scratch.analytic_instances);
            upload_bytes += bytes.len();
            let (buffer, offset) = gpu.stage_bytes(frame_slot, bytes, self.ssbo_align)?;
            Some(StagedSlice {
                buffer,
                offset,
                size_bytes: bytes.len(),
            })
        } else {
            None
        };
        let path_vb = if !self.frame_scratch.path_vertices.is_empty() {
            let bytes = bytemuck::cast_slice(&self.frame_scratch.path_vertices);
            upload_bytes += bytes.len();
            let (buffer, offset) = gpu.stage_bytes(frame_slot, bytes, self.ssbo_align)?;
            Some(StagedSlice {
                buffer,
                offset,
                size_bytes: bytes.len(),
            })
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
            let (buffer, offset) = gpu.stage_bytes(frame_slot, bytes, self.ssbo_align)?;
            StagedSlice {
                buffer,
                offset,
                size_bytes: bytes.len(),
            }
        } else {
            let bytes = bytemuck::cast_slice(&dummy_clip_pair);
            let (buffer, offset) = gpu.stage_bytes(frame_slot, bytes, self.ssbo_align)?;
            StagedSlice {
                buffer,
                offset,
                size_bytes: bytes.len(),
            }
        };

        let (root_vk_format, root_tex_format, root_is_1x) = match &root_target {
            RootTarget::Offscreen {
                format,
                vk_format,
                samples,
                ..
            } => (*vk_format, *format, *samples == vk::SampleCountFlags::TYPE_1),
            RootTarget::Surface { sf } => (sf.vk_format(), sf.format(), true),
        };

        let (layer_pipes, root_pipes) = {
            let objs = self
                .vk_objs
                .as_mut()
                .ok_or_else(|| GpuError::Backend("VulkanRender2d has been shut down".into()))?;
            let device_clone = objs.device.clone();
            objs.slot_arenas[frame_slot].begin_transaction(&device_clone, tx_id)?;
            let lp = objs.ensure_pipelines_for_format(gpu, vk::Format::B8G8R8A8_SRGB)?;
            let rp = objs.ensure_pipelines_for_format(gpu, root_vk_format)?;
            (lp, rp)
        };

        // 3. Ensure offscreen layer textures (and optional blur/MSAA4 scratch) BEFORE encoding passes
        let layer_count = self.frame_scratch.offscreen_layers.len();
        for li in 0..layer_count {
            let lext = self.frame_scratch.offscreen_layers[li].extent_px;
            let blur_s = self.frame_scratch.offscreen_layers[li].blur_sigma_px;
            self.ensure_layer_texture(gpu, li, lext)?;
            if blur_s > 0.0 {
                self.ensure_blur_scratch_texture(gpu, lext)?;
            }
            if pass_needs_msaa4(&self.frame_scratch.offscreen_layers[li].batches)
                && layer_pipes.supports_msaa4()
            {
                self.ensure_msaa4_texture(gpu, lext, TextureFormat::Bgra8UnormSrgb)?;
            }
        }
        let root_use_msaa4 = pass_needs_msaa4(&self.frame_scratch.batches)
            && root_pipes.supports_msaa4()
            && root_is_1x;
        let root_msaa_id = if root_use_msaa4 {
            Some(self.ensure_msaa4_texture(gpu, extent_px, root_tex_format)?)
        } else {
            None
        };

        // 4. Execute bottom-up offscreen `PushLayer` passes (+ separable Gaussian blur if requested)
        for li in 0..layer_count {
            let layer_ext = self.frame_scratch.offscreen_layers[li].extent_px;
            let blur_sigma_px = self.frame_scratch.offscreen_layers[li].blur_sigma_px;
            let layer_tex_id = self.layer_pool[li].0;
            let layer_msaa_id =
                if pass_needs_msaa4(&self.frame_scratch.offscreen_layers[li].batches)
                    && layer_pipes.supports_msaa4()
                {
                    Some(self.ensure_msaa4_texture(
                        gpu,
                        layer_ext,
                        TextureFormat::Bgra8UnormSrgb,
                    )?)
                } else {
                    None
                };
            let layer_batches = self.frame_scratch.offscreen_layers[li].batches.clone();

            self.prepare_pass_sampled_layouts(gpu, cmd_buf, &layer_batches)?;
            gpu.transition_image(
                cmd_buf,
                layer_tex_id,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            )?;
            if let Some(msaa_id) = layer_msaa_id {
                gpu.transition_image(
                    cmd_buf,
                    msaa_id,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                )?;
            }
            let layer_view = gpu.vk_image_info(layer_tex_id)?.default_view;
            let layer_msaa_view = match layer_msaa_id {
                Some(id) => Some(gpu.vk_image_info(id)?.default_view),
                None => None,
            };

            self.encode_batch_pass(
                gpu,
                cmd_buf,
                frame_slot,
                layer_view,
                layer_msaa_view,
                layer_pipes,
                layer_ext,
                layer_ext,
                scale_factor,
                LinearClearColor::TRANSPARENT,
                &layer_batches,
                analytic_buf,
                path_vb,
                path_ib,
                clip_chain_buf,
            )?;

            if blur_sigma_px > 0.0 {
                let scratch_id = self.blur_scratch.unwrap().0;
                let scratch_view = gpu.vk_image_info(scratch_id)?.default_view;
                let radius = (blur_sigma_px * 3.0).ceil().clamp(1.0, 24.0) as i32;

                // Horizontal pass: `layer_tex_id` -> `scratch_id`
                gpu.transition_image(
                    cmd_buf,
                    layer_tex_id,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                )?;
                gpu.transition_image(
                    cmd_buf,
                    scratch_id,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                )?;
                let h_params = BlurParams {
                    texel_step: [1.0 / layer_ext.width.max(1) as f32, 0.0],
                    sigma: blur_sigma_px,
                    radius,
                    tint_linear: [1.0; 4],
                };
                self.encode_blur_pass(
                    gpu,
                    cmd_buf,
                    frame_slot,
                    layer_view,
                    scratch_view,
                    layer_pipes.blur_1x,
                    layer_ext,
                    &h_params,
                )?;

                // Vertical pass: `scratch_id` -> `layer_tex_id`
                gpu.transition_image(
                    cmd_buf,
                    scratch_id,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                )?;
                gpu.transition_image(
                    cmd_buf,
                    layer_tex_id,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                )?;
                let v_params = BlurParams {
                    texel_step: [0.0, 1.0 / layer_ext.height.max(1) as f32],
                    sigma: blur_sigma_px,
                    radius,
                    tint_linear: [1.0; 4],
                };
                self.encode_blur_pass(
                    gpu,
                    cmd_buf,
                    frame_slot,
                    scratch_view,
                    layer_view,
                    layer_pipes.blur_1x,
                    layer_ext,
                    &v_params,
                )?;
            }
        }

        // 5. Execute root composition + UI render pass onto `root_target`
        let root_batches = std::mem::take(&mut self.frame_scratch.batches);
        let root_res = (|| -> Result<(), GpuError> {
            self.prepare_pass_sampled_layouts(gpu, cmd_buf, &root_batches)?;
            if let Some(msaa_id) = root_msaa_id {
                gpu.transition_image(
                    cmd_buf,
                    msaa_id,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                )?;
            }
            let root_msaa_view = match root_msaa_id {
                Some(id) => Some(gpu.vk_image_info(id)?.default_view),
                None => None,
            };

            match &root_target {
                RootTarget::Offscreen {
                    tex_id,
                    view,
                    attachment_extent,
                    ..
                } => {
                    gpu.transition_image(
                        cmd_buf,
                        *tex_id,
                        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    )?;
                    self.encode_batch_pass(
                        gpu,
                        cmd_buf,
                        frame_slot,
                        *view,
                        root_msaa_view,
                        root_pipes,
                        extent_px,
                        *attachment_extent,
                        scale_factor,
                        clear_color,
                        &root_batches,
                        analytic_buf,
                        path_vb,
                        path_ib,
                        clip_chain_buf,
                    )?;
                }
                RootTarget::Surface { sf } => {
                    gpu.transition_surface_for_render(cmd_buf, sf);
                    self.encode_batch_pass(
                        gpu,
                        cmd_buf,
                        frame_slot,
                        sf.image_view(),
                        root_msaa_view,
                        root_pipes,
                        extent_px,
                        sf.extent_px(),
                        scale_factor,
                        clear_color,
                        &root_batches,
                        analytic_buf,
                        path_vb,
                        path_ib,
                        clip_chain_buf,
                    )?;
                    gpu.transition_surface_for_present(cmd_buf, sf);
                }
            }
            Ok(())
        })();
        self.frame_scratch.batches = root_batches;
        root_res?;

        Ok(upload_bytes)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_blur_pass(
        &mut self,
        gpu: &mut VulkanGpu,
        cmd_buf: vk::CommandBuffer,
        frame_slot: usize,
        src_view: vk::ImageView,
        dst_view: vk::ImageView,
        blur_pipeline: vk::Pipeline,
        extent_px: Extent2D,
        params: &BlurParams,
    ) -> Result<(), GpuError> {
        let p_bytes = bytemuck::bytes_of(params);
        let (p_buf, p_off) = gpu.stage_bytes(frame_slot, p_bytes, self.ubo_align)?;
        let sampler = gpu.linear_clamp_sampler();

        let (device, blur_layout, desc_set) = {
            let objs = self
                .vk_objs
                .as_mut()
                .ok_or_else(|| GpuError::Backend("VulkanRender2d has been shut down".into()))?;
            let dev = objs.device.clone();
            let set = objs.slot_arenas[frame_slot].allocate_set(&dev, objs.blur_set_layout)?;
            (dev, objs.blur_layout, set)
        };

        let ubo_info = [vk::DescriptorBufferInfo {
            buffer: p_buf,
            offset: p_off as u64,
            range: p_bytes.len() as u64,
        }];
        let img_info = [vk::DescriptorImageInfo {
            sampler,
            image_view: src_view,
            image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        }];
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(desc_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .buffer_info(&ubo_info),
            vk::WriteDescriptorSet::default()
                .dst_set(desc_set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&img_info),
        ];
        unsafe {
            device.update_descriptor_sets(&writes, &[]);
        }

        let att = [vk::RenderingAttachmentInfo::default()
            .image_view(dst_view)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(vk::ClearValue {
                color: vk::ClearColorValue {
                    float32: [0.0, 0.0, 0.0, 0.0],
                },
            })];
        let render_info = vk::RenderingInfo::default()
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D {
                    width: extent_px.width,
                    height: extent_px.height,
                },
            })
            .layer_count(1)
            .color_attachments(&att);

        let viewport = [vk::Viewport {
            x: 0.0,
            y: extent_px.height as f32,
            width: extent_px.width as f32,
            height: -(extent_px.height as f32),
            min_depth: 0.0,
            max_depth: 1.0,
        }];
        let scissor = [vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D {
                width: extent_px.width,
                height: extent_px.height,
            },
        }];

        unsafe {
            device.cmd_begin_rendering(cmd_buf, &render_info);
            device.cmd_set_viewport(cmd_buf, 0, &viewport);
            device.cmd_set_scissor(cmd_buf, 0, &scissor);
            device.cmd_bind_pipeline(cmd_buf, vk::PipelineBindPoint::GRAPHICS, blur_pipeline);
            device.cmd_bind_descriptor_sets(
                cmd_buf,
                vk::PipelineBindPoint::GRAPHICS,
                blur_layout,
                0,
                &[desc_set],
                &[],
            );
            device.cmd_draw(cmd_buf, 3, 1, 0, 0);
            device.cmd_end_rendering(cmd_buf);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_batch_pass(
        &mut self,
        gpu: &mut VulkanGpu,
        cmd_buf: vk::CommandBuffer,
        frame_slot: usize,
        target_view: vk::ImageView,
        msaa_view: Option<vk::ImageView>,
        pipes: FormatPipelines,
        extent_px: Extent2D,
        attachment_extent: Extent2D,
        scale_factor: f32,
        clear_color: LinearClearColor,
        batches: &[Render2dBatch],
        analytic_buf: Option<StagedSlice>,
        path_vb: Option<StagedSlice>,
        path_ib: Option<(vk::Buffer, usize)>,
        clip_chain_buf: StagedSlice,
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
        let base_ub_bytes = bytemuck::bytes_of(&base_uniforms);
        let (ub_buf, ub_off) = gpu.stage_bytes(frame_slot, base_ub_bytes, self.ubo_align)?;

        let dummy_view = gpu.vk_image_info(self.dummy_white_tex)?.default_view;
        let glyph_mask_view = gpu.vk_image_info(self.glyph_mask_tex)?.default_view;
        let glyph_color_view = gpu.vk_image_info(self.glyph_color_tex)?.default_view;
        let grad_lut_view = gpu.vk_image_info(self.gradient_lut_tex)?.default_view;
        let sampler = gpu.linear_clamp_sampler();

        // Pre-resolve descriptor sets & per-batch uniform slices BEFORE opening `vkCmdBeginRendering`
        // so any error cleanly aborts before starting a Vulkan render pass!
        enum PreparedBatch {
            Analytic {
                scissor: vk::Rect2D,
                desc_set: vk::DescriptorSet,
                first_instance: u32,
                instance_count: u32,
            },
            Path {
                scissor: vk::Rect2D,
                desc_set: vk::DescriptorSet,
                index_byte_offset: u64,
                index_count: u32,
            },
        }

        let fb_w = extent_px.width.min(attachment_extent.width);
        let fb_h = extent_px.height.min(attachment_extent.height);
        if fb_w == 0 || fb_h == 0 {
            return Ok(());
        }

        let clamp_scissor = |sc: crate::paint::PhysicalScissor| -> Option<vk::Rect2D> {
            let x = sc.x.min(fb_w);
            let y = sc.y.min(fb_h);
            let w = sc.width.min(fb_w.saturating_sub(x));
            let h = sc.height.min(fb_h.saturating_sub(y));
            (w > 0 && h > 0).then_some(vk::Rect2D {
                offset: vk::Offset2D {
                    x: x as i32,
                    y: y as i32,
                },
                extent: vk::Extent2D {
                    width: w,
                    height: h,
                },
            })
        };

        let mut prepared = Vec::with_capacity(batches.len());
        for batch in batches {
            match batch {
                Render2dBatch::Analytic {
                    scissor,
                    source,
                    instance_range,
                } => {
                    let Some(inst_slice) = analytic_buf else {
                        continue;
                    };
                    if instance_range.is_empty() {
                        continue;
                    }
                    let Some(vk_sc) = clamp_scissor(*scissor) else {
                        continue;
                    };
                    let src_view = match source {
                        TextureSourceBinding::None => dummy_view,
                        TextureSourceBinding::GlyphMaskAtlas => glyph_mask_view,
                        TextureSourceBinding::GlyphColorAtlas => glyph_color_view,
                        TextureSourceBinding::OffscreenLayer(idx) => {
                            let &(layer_id, _) = self.layer_pool.get(*idx).ok_or_else(|| {
                                GpuError::Backend(format!(
                                    "render2d sampled invalid OffscreenLayer({idx})"
                                ))
                            })?;
                            gpu.vk_image_info(layer_id)?.default_view
                        }
                        TextureSourceBinding::SpriteSheet(sheet_id) => {
                            let sheet = self.sprite_sheets.get(sheet_id).ok_or_else(|| {
                                GpuError::Backend(format!(
                                    "render2d sampled unregistered SpriteSheetId({})",
                                    sheet_id.0
                                ))
                            })?;
                            gpu.vk_view_info(sheet.view, TextureUsage::SAMPLED)?.view
                        }
                        TextureSourceBinding::ExternalOrImage(view_id) => {
                            gpu.vk_view_info(*view_id, TextureUsage::SAMPLED)?.view
                        }
                    };

                    let (dev, desc_set) = {
                        let objs = self.vk_objs.as_mut().unwrap();
                        let d = objs.device.clone();
                        let s = objs.slot_arenas[frame_slot]
                            .allocate_set(&d, objs.analytic_set_layout)?;
                        (d, s)
                    };

                    let b0 = [vk::DescriptorBufferInfo {
                        buffer: ub_buf,
                        offset: ub_off as u64,
                        range: base_ub_bytes.len() as u64,
                    }];
                    let b1 = [vk::DescriptorBufferInfo {
                        buffer: inst_slice.buffer,
                        offset: inst_slice.offset as u64,
                        range: inst_slice.size_bytes as u64,
                    }];
                    let b2 = [vk::DescriptorBufferInfo {
                        buffer: clip_chain_buf.buffer,
                        offset: clip_chain_buf.offset as u64,
                        range: clip_chain_buf.size_bytes as u64,
                    }];
                    let i3 = [vk::DescriptorImageInfo {
                        sampler,
                        image_view: src_view,
                        image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    }];
                    let i4 = [vk::DescriptorImageInfo {
                        sampler,
                        image_view: grad_lut_view,
                        image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    }];
                    let writes = [
                        vk::WriteDescriptorSet::default()
                            .dst_set(desc_set)
                            .dst_binding(0)
                            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                            .buffer_info(&b0),
                        vk::WriteDescriptorSet::default()
                            .dst_set(desc_set)
                            .dst_binding(1)
                            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                            .buffer_info(&b1),
                        vk::WriteDescriptorSet::default()
                            .dst_set(desc_set)
                            .dst_binding(2)
                            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                            .buffer_info(&b2),
                        vk::WriteDescriptorSet::default()
                            .dst_set(desc_set)
                            .dst_binding(3)
                            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                            .image_info(&i3),
                        vk::WriteDescriptorSet::default()
                            .dst_set(desc_set)
                            .dst_binding(4)
                            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                            .image_info(&i4),
                    ];
                    unsafe {
                        dev.update_descriptor_sets(&writes, &[]);
                    }

                    prepared.push(PreparedBatch::Analytic {
                        scissor: vk_sc,
                        desc_set,
                        first_instance: instance_range.start as u32,
                        instance_count: instance_range.len() as u32,
                    });
                }
                Render2dBatch::PathTriangles {
                    scissor,
                    clip_rect_px,
                    clip_radii_px,
                    paint_uniforms,
                    vertex_range: _,
                    index_range,
                } => {
                    let (Some(vb_slice), Some((_, ib_off))) = (path_vb, path_ib) else {
                        continue;
                    };
                    if index_range.is_empty() {
                        continue;
                    }
                    let Some(vk_sc) = clamp_scissor(*scissor) else {
                        continue;
                    };

                    let path_u = Render2dUniforms {
                        viewport_size_px: [extent_px.width as f32, extent_px.height as f32],
                        scale_factor,
                        lut_height,
                        global_clip_px: *clip_rect_px,
                        extra0: *clip_radii_px,
                        extra1: [lut_width, 0.0, 0.0, 0.0],
                    };
                    let path_u_bytes = bytemuck::bytes_of(&path_u);
                    let (pu_buf, pu_off) =
                        gpu.stage_bytes(frame_slot, path_u_bytes, self.ubo_align)?;
                    let paint_u_bytes = bytemuck::bytes_of::<PathPaintUniforms>(paint_uniforms);
                    let (pp_buf, pp_off) =
                        gpu.stage_bytes(frame_slot, paint_u_bytes, self.ubo_align)?;

                    let (dev, desc_set) = {
                        let objs = self.vk_objs.as_mut().unwrap();
                        let d = objs.device.clone();
                        let s =
                            objs.slot_arenas[frame_slot].allocate_set(&d, objs.path_set_layout)?;
                        (d, s)
                    };

                    let b0 = [vk::DescriptorBufferInfo {
                        buffer: pu_buf,
                        offset: pu_off as u64,
                        range: path_u_bytes.len() as u64,
                    }];
                    let b1 = [vk::DescriptorBufferInfo {
                        buffer: vb_slice.buffer,
                        offset: vb_slice.offset as u64,
                        range: vb_slice.size_bytes as u64,
                    }];
                    let b2 = [vk::DescriptorBufferInfo {
                        buffer: pp_buf,
                        offset: pp_off as u64,
                        range: paint_u_bytes.len() as u64,
                    }];
                    let b3 = [vk::DescriptorBufferInfo {
                        buffer: clip_chain_buf.buffer,
                        offset: clip_chain_buf.offset as u64,
                        range: clip_chain_buf.size_bytes as u64,
                    }];
                    let i4 = [vk::DescriptorImageInfo {
                        sampler,
                        image_view: grad_lut_view,
                        image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    }];
                    let writes = [
                        vk::WriteDescriptorSet::default()
                            .dst_set(desc_set)
                            .dst_binding(0)
                            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                            .buffer_info(&b0),
                        vk::WriteDescriptorSet::default()
                            .dst_set(desc_set)
                            .dst_binding(1)
                            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                            .buffer_info(&b1),
                        vk::WriteDescriptorSet::default()
                            .dst_set(desc_set)
                            .dst_binding(2)
                            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                            .buffer_info(&b2),
                        vk::WriteDescriptorSet::default()
                            .dst_set(desc_set)
                            .dst_binding(3)
                            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                            .buffer_info(&b3),
                        vk::WriteDescriptorSet::default()
                            .dst_set(desc_set)
                            .dst_binding(4)
                            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                            .image_info(&i4),
                    ];
                    unsafe {
                        dev.update_descriptor_sets(&writes, &[]);
                    }

                    let idx_byte_off =
                        (ib_off + index_range.start * std::mem::size_of::<u32>()) as u64;
                    prepared.push(PreparedBatch::Path {
                        scissor: vk_sc,
                        desc_set,
                        index_byte_offset: idx_byte_off,
                        index_count: index_range.len() as u32,
                    });
                }
            }
        }

        let objs = self.vk_objs.as_ref().unwrap();
        let device = &objs.device;
        let analytic_layout = objs.analytic_layout;
        let path_layout = objs.path_layout;

        let use_msaa4 = msaa_view.is_some() && pipes.supports_msaa4();
        let clear_val = vk::ClearValue {
            color: vk::ClearColorValue {
                float32: [clear_color.r, clear_color.g, clear_color.b, clear_color.a],
            },
        };
        let color_att = if let Some(msaa_iv) = msaa_view
            && use_msaa4
        {
            [vk::RenderingAttachmentInfo::default()
                .image_view(msaa_iv)
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .resolve_mode(vk::ResolveModeFlags::AVERAGE)
                .resolve_image_view(target_view)
                .resolve_image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::DONT_CARE)
                .clear_value(clear_val)]
        } else {
            [vk::RenderingAttachmentInfo::default()
                .image_view(target_view)
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(clear_val)]
        };

        let render_info = vk::RenderingInfo::default()
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D {
                    width: fb_w,
                    height: fb_h,
                },
            })
            .layer_count(1)
            .color_attachments(&color_att);

        let viewport = [vk::Viewport {
            x: 0.0,
            y: extent_px.height as f32,
            width: extent_px.width as f32,
            height: -(extent_px.height as f32),
            min_depth: 0.0,
            max_depth: 1.0,
        }];

        let analytic_pso = if use_msaa4 {
            pipes.analytic_msaa4.unwrap()
        } else {
            pipes.analytic_1x
        };
        let path_pso = if use_msaa4 {
            pipes.path_msaa4.unwrap()
        } else {
            pipes.path_1x
        };

        unsafe {
            device.cmd_begin_rendering(cmd_buf, &render_info);
            device.cmd_set_viewport(cmd_buf, 0, &viewport);

            let mut bound_pso = vk::Pipeline::null();
            for pb in &prepared {
                match *pb {
                    PreparedBatch::Analytic {
                        scissor,
                        desc_set,
                        first_instance,
                        instance_count,
                    } => {
                        device.cmd_set_scissor(cmd_buf, 0, &[scissor]);
                        if bound_pso != analytic_pso {
                            device.cmd_bind_pipeline(
                                cmd_buf,
                                vk::PipelineBindPoint::GRAPHICS,
                                analytic_pso,
                            );
                            bound_pso = analytic_pso;
                        }
                        device.cmd_bind_descriptor_sets(
                            cmd_buf,
                            vk::PipelineBindPoint::GRAPHICS,
                            analytic_layout,
                            0,
                            &[desc_set],
                            &[],
                        );
                        device.cmd_draw(cmd_buf, 6, instance_count, 0, first_instance);
                    }
                    PreparedBatch::Path {
                        scissor,
                        desc_set,
                        index_byte_offset,
                        index_count,
                    } => {
                        let (ib_buf, _) = path_ib.unwrap();
                        device.cmd_set_scissor(cmd_buf, 0, &[scissor]);
                        if bound_pso != path_pso {
                            device.cmd_bind_pipeline(
                                cmd_buf,
                                vk::PipelineBindPoint::GRAPHICS,
                                path_pso,
                            );
                            bound_pso = path_pso;
                        }
                        device.cmd_bind_descriptor_sets(
                            cmd_buf,
                            vk::PipelineBindPoint::GRAPHICS,
                            path_layout,
                            0,
                            &[desc_set],
                            &[],
                        );
                        device.cmd_bind_index_buffer(
                            cmd_buf,
                            ib_buf,
                            index_byte_offset,
                            vk::IndexType::UINT32,
                        );
                        device.cmd_draw_indexed(cmd_buf, index_count, 1, 0, 0, 0);
                    }
                }
            }

            device.cmd_end_rendering(cmd_buf);
        }

        Ok(())
    }
}
