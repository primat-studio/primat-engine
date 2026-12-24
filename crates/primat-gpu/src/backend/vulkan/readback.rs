use ash::vk;

use super::VulkanGpu;
use crate::backend::f16_to_f32;
use crate::frame::{FrameDiagnostics, LinearClearColor};
use crate::resource::{
    BufferId, BufferUsage, Extent2D, GpuError, TextureDesc, TextureFormat, TextureId, TextureUsage,
};

const M0_TRI_VERT_SPV: &[u8] = include_bytes!("shaders/m0_tri.vert.spv");
const M0_TRI_FRAG_SPV: &[u8] = include_bytes!("shaders/m0_tri.frag.spv");
const M0_BLIT_VERT_SPV: &[u8] = include_bytes!("shaders/m0_blit.vert.spv");
const M0_BLIT_FRAG_SPV: &[u8] = include_bytes!("shaders/m0_blit.frag.spv");

impl VulkanGpu {
    /// Encodes a dynamic-rendering clear (and optional MSAA resolve) pass onto `tx` for `target`.
    pub fn encode_clear_color_target(
        &mut self,
        tx: &super::FrameTransaction,
        target: TextureId,
        resolve_target: Option<TextureId>,
        clear: LinearClearColor,
    ) -> Result<(), GpuError> {
        self.check_operational()?;
        self.registry
            .validate_texture(target, TextureUsage::RENDER_TARGET, None)?;
        if let Some(res_id) = resolve_target {
            self.registry
                .validate_texture(res_id, TextureUsage::RENDER_TARGET, None)?;
        }

        let cmd = tx.command_buffer();
        self.transition_image(cmd, target, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)?;
        if let Some(res_id) = resolve_target {
            self.transition_image(cmd, res_id, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)?;
        }

        let target_info = self.vk_image_info(target)?;
        let mut att = vk::RenderingAttachmentInfo::default()
            .image_view(target_info.default_view)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .clear_value(vk::ClearValue {
                color: vk::ClearColorValue {
                    float32: [clear.r, clear.g, clear.b, clear.a],
                },
            });

        if let Some(res_id) = resolve_target {
            let res_info = self.vk_image_info(res_id)?;
            att = att
                .store_op(vk::AttachmentStoreOp::DONT_CARE)
                .resolve_mode(vk::ResolveModeFlags::AVERAGE)
                .resolve_image_view(res_info.default_view)
                .resolve_image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL);
        } else {
            att = att.store_op(vk::AttachmentStoreOp::STORE);
        }

        let color_atts = [att];
        let render_info = vk::RenderingInfo::default()
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D {
                    width: target_info.extent_px.width,
                    height: target_info.extent_px.height,
                },
            })
            .layer_count(1)
            .color_attachments(&color_atts);

        unsafe {
            self.core.device.cmd_begin_rendering(cmd, &render_info);
            self.core.device.cmd_end_rendering(cmd);
        }
        Ok(())
    }

    /// Copies `size` bytes between two GPU buffers in a single synchronous submission strictly for tests.
    pub fn copy_buffer_for_test(
        &mut self,
        src: BufferId,
        dst: BufferId,
        size: usize,
    ) -> Result<(), GpuError> {
        self.registry.validate_buffer(src, BufferUsage::TRANSFER_SRC)?;
        self.registry.validate_buffer(dst, BufferUsage::TRANSFER_DST)?;
        if !self.ring.is_next_slot_ready() {
            self.wait_for_next_slot_if_blocking();
        }
        let tx = self.try_begin_frame()?;
        let res: Result<(), GpuError> = (|| {
            let src_buf = self.vk_buffer(src)?;
            let dst_buf = self.vk_buffer(dst)?;
            let regions = [vk::BufferCopy {
                src_offset: 0,
                dst_offset: 0,
                size: size as u64,
            }];
            let mem_barrier = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                .dst_access_mask(vk::AccessFlags2::HOST_READ)];
            let dep = vk::DependencyInfo::default().memory_barriers(&mem_barrier);
            unsafe {
                self.core
                    .device
                    .cmd_copy_buffer(tx.command_buffer(), src_buf, dst_buf, &regions);
                self.core
                    .device
                    .cmd_pipeline_barrier2(tx.command_buffer(), &dep);
            }
            Ok(())
        })();
        if let Err(e) = res {
            self.cancel_frame(tx);
            return Err(e);
        }
        self.commit_frame(tx, None, true);
        Ok(())
    }

    /// Reads `len` bytes from a CPU-visible (`HOST_VISIBLE`) buffer strictly for tests.
    pub fn read_buffer_bytes_for_test(&self, id: BufferId, len: usize) -> Result<Vec<u8>, GpuError> {
        self.registry.validate_buffer(id, BufferUsage::default())?;
        let obj = self.buffers.get(&id.slot).ok_or(GpuError::InvalidHandle {
            kind: "VkBuffer",
            slot: id.slot,
        })?;
        if obj.is_private {
            return Err(GpuError::Backend(
                "cannot directly CPU-read DEVICE_LOCAL private buffer".into(),
            ));
        }
        if len > obj.logical_size_bytes {
            return Err(GpuError::Backend(
                "read_buffer_bytes_for_test out of bounds".into(),
            ));
        }
        let mut out = vec![0u8; len];
        if len > 0 {
            let ptr = obj
                .mapped_ptr
                .ok_or_else(|| GpuError::Backend("missing mapped_ptr".into()))?
                .as_ptr();
            unsafe {
                std::ptr::copy_nonoverlapping(ptr, out.as_mut_ptr(), len);
            }
        }
        Ok(out)
    }

    /// Reads raw bytes of mip 0, slice 0 of any non-memoryless texture strictly for tests (§8.1, §8.2).
    pub fn readback_texture_raw_bytes_for_test(
        &mut self,
        id: TextureId,
    ) -> Result<Vec<u8>, GpuError> {
        self.readback_texture_mip_slice_raw_bytes_for_test(id, 0, 0)
    }

    /// Reads raw pixel bytes of a specific mip level and slice strictly for tests (BRDF / IBL / HDR checks).
    pub fn readback_texture_mip_slice_raw_bytes_for_test(
        &mut self,
        id: TextureId,
        mip_level: u32,
        slice: u32,
    ) -> Result<Vec<u8>, GpuError> {
        let meta = self
            .registry
            .validate_texture(id, TextureUsage::default(), None)?
            .clone();
        if meta.desc_ex.is_effectively_memoryless() {
            return Err(GpuError::Backend(
                "cannot read back a Memoryless render target".into(),
            ));
        }

        let w = (meta.desc_ex.extent_px.width >> mip_level).max(1);
        let h = (meta.desc_ex.extent_px.height >> mip_level).max(1);
        let bpp = meta.desc_ex.format.bytes_per_pixel();
        let total = (w as usize) * (h as usize) * bpp;

        // Allocate temporary host-visible readback buffer without polluting ResourceRegistry accounting.
        let buf_info = vk::BufferCreateInfo::default()
            .size(total.max(16) as u64)
            .usage(vk::BufferUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let rb_buf = unsafe { self.core.device.create_buffer(&buf_info, None) }
            .map_err(|e| GpuError::Backend(format!("vkCreateBuffer(readback) failed: {e}")))?;
        let mem_reqs = unsafe { self.core.device.get_buffer_memory_requirements(rb_buf) };
        let Some(mem_type) = self.core.find_memory_type(
            mem_reqs.memory_type_bits,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            vk::MemoryPropertyFlags::HOST_CACHED,
        ) else {
            unsafe { self.core.device.destroy_buffer(rb_buf, None) };
            return Err(GpuError::Backend(
                "no HOST_VISIBLE | HOST_COHERENT memory type for readback".into(),
            ));
        };
        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(mem_reqs.size)
            .memory_type_index(mem_type);
        let rb_mem = match unsafe { self.core.device.allocate_memory(&alloc_info, None) } {
            Ok(m) => m,
            Err(e) => {
                unsafe { self.core.device.destroy_buffer(rb_buf, None) };
                return Err(GpuError::Backend(format!(
                    "vkAllocateMemory(readback) failed: {e}"
                )));
            }
        };
        if let Err(e) = unsafe { self.core.device.bind_buffer_memory(rb_buf, rb_mem, 0) } {
            unsafe {
                self.core.device.destroy_buffer(rb_buf, None);
                self.core.device.free_memory(rb_mem, None);
            }
            return Err(GpuError::Backend(format!(
                "vkBindBufferMemory(readback) failed: {e}"
            )));
        }

        if !self.ring.is_next_slot_ready() {
            self.wait_for_next_slot_if_blocking();
        }
        let tx = match self.try_begin_frame() {
            Ok(t) => t,
            Err(e) => {
                unsafe {
                    self.core.device.destroy_buffer(rb_buf, None);
                    self.core.device.free_memory(rb_mem, None);
                }
                return Err(e);
            }
        };

        let encode_res: Result<(), GpuError> = (|| {
            let cmd = tx.command_buffer();
            let prev_layout = self
                .tracked_image_layout(id, mip_level, slice)
                .unwrap_or(vk::ImageLayout::UNDEFINED);
            self.transition_image_subresource(
                cmd,
                id,
                mip_level,
                1,
                slice,
                1,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            )?;
            let img_info = self.vk_image_info(id)?;
            let region = [vk::BufferImageCopy {
                buffer_offset: 0,
                buffer_row_length: 0,
                buffer_image_height: 0,
                image_subresource: vk::ImageSubresourceLayers {
                    aspect_mask: img_info.aspect_mask,
                    mip_level,
                    base_array_layer: slice,
                    layer_count: 1,
                },
                image_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
                image_extent: vk::Extent3D {
                    width: w,
                    height: h,
                    depth: 1,
                },
            }];
            unsafe {
                self.core.device.cmd_copy_image_to_buffer(
                    cmd,
                    img_info.image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    rb_buf,
                    &region,
                );
            }
            // Restore useful post-readback layout if previously initialized.
            if prev_layout != vk::ImageLayout::UNDEFINED
                && prev_layout != vk::ImageLayout::TRANSFER_SRC_OPTIMAL
            {
                self.transition_image_subresource(cmd, id, mip_level, 1, slice, 1, prev_layout)?;
            }
            let host_barrier = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                .dst_access_mask(vk::AccessFlags2::HOST_READ)];
            let dep = vk::DependencyInfo::default().memory_barriers(&host_barrier);
            unsafe {
                self.core.device.cmd_pipeline_barrier2(cmd, &dep);
            }
            Ok(())
        })();

        if let Err(e) = encode_res {
            self.cancel_frame(tx);
            unsafe {
                self.core.device.destroy_buffer(rb_buf, None);
                self.core.device.free_memory(rb_mem, None);
            }
            return Err(e);
        }

        self.commit_frame(tx, None, true);

        let mut out = vec![0u8; total];
        if total > 0 {
            let ptr = unsafe {
                self.core.device.map_memory(
                    rb_mem,
                    0,
                    total as u64,
                    vk::MemoryMapFlags::empty(),
                )
            };
            match ptr {
                Ok(p) => unsafe {
                    std::ptr::copy_nonoverlapping(p as *const u8, out.as_mut_ptr(), total);
                    self.core.device.unmap_memory(rb_mem);
                },
                Err(e) => {
                    unsafe {
                        self.core.device.destroy_buffer(rb_buf, None);
                        self.core.device.free_memory(rb_mem, None);
                    }
                    return Err(GpuError::Backend(format!(
                        "vkMapMemory(readback) failed: {e}"
                    )));
                }
            }
        }
        unsafe {
            self.core.device.destroy_buffer(rb_buf, None);
            self.core.device.free_memory(rb_mem, None);
        }
        Ok(out)
    }

    /// Reads back an `Rgba16Float` HDR texture as linear `[f32; 4]` pixels strictly for numerical tests (§8.2).
    pub fn readback_texture_f16_for_test(
        &mut self,
        id: TextureId,
    ) -> Result<Vec<[f32; 4]>, GpuError> {
        let meta = self
            .registry
            .validate_texture(id, TextureUsage::default(), Some(TextureFormat::Rgba16Float))?
            .clone();
        let raw = self.readback_texture_raw_bytes_for_test(id)?;
        let count = meta.desc.extent_px.pixel_count();
        let mut out = Vec::with_capacity(count);
        for px in raw.as_chunks::<8>().0 {
            let r = f16_to_f32(u16::from_le_bytes([px[0], px[1]]));
            let g = f16_to_f32(u16::from_le_bytes([px[2], px[3]]));
            let b = f16_to_f32(u16::from_le_bytes([px[4], px[5]]));
            let a = f16_to_f32(u16::from_le_bytes([px[6], px[7]]));
            out.push([r, g, b, a]);
        }
        Ok(out)
    }

    /// Reads back pixels as RGBA8 bytes strictly for test harnesses (§8).
    /// Supports `Rgba8Unorm`, `Rgba8UnormSrgb`, `Bgra8Unorm`, `Bgra8UnormSrgb`, `R8Unorm`, and `Rgba16Float`.
    pub fn readback_texture_rgba8_for_test(&mut self, id: TextureId) -> Result<Vec<u8>, GpuError> {
        let meta = self
            .registry
            .validate_texture(id, TextureUsage::default(), None)?
            .clone();
        let mut raw = self.readback_texture_raw_bytes_for_test(id)?;
        if meta.desc.format == TextureFormat::Rgba16Float {
            let mut rgba8 = Vec::with_capacity(meta.desc.extent_px.pixel_count() * 4);
            for px in raw.as_chunks::<8>().0 {
                for ch in 0..4 {
                    let bits = u16::from_le_bytes([px[ch * 2], px[ch * 2 + 1]]);
                    let v = (f16_to_f32(bits).clamp(0.0, 1.0) * 255.0).round() as u8;
                    rgba8.push(v);
                }
            }
            return Ok(rgba8);
        }
        if meta.desc.format.is_bgra() {
            for px in raw.as_chunks_mut::<4>().0 {
                px.swap(0, 2);
            }
        }
        Ok(raw)
    }

    /// M0 built-in verification: renders a native colored triangle into an offscreen `DEVICE_LOCAL` texture
    /// via Vulkan 1.3 `vkCmdBeginRendering`, transitions it to `SHADER_READ_ONLY_OPTIMAL`, composites it into
    /// a second sRGB target texture on GPU, and returns RGBA8 readback bytes + `FrameDiagnostics`.
    pub fn run_m0_triangle_and_offscreen_composite_test(
        &mut self,
        extent: Extent2D,
    ) -> Result<(Vec<u8>, FrameDiagnostics), GpuError> {
        self.check_operational()?;
        let desc = TextureDesc {
            extent_px: extent,
            format: TextureFormat::Bgra8UnormSrgb,
            usage: TextureUsage::RENDER_TARGET
                | TextureUsage::SAMPLED
                | TextureUsage::TRANSFER_SRC,
            samples: 1,
        };
        let (offscreen_tex, _off_view) = self.create_texture(desc, false)?;
        let (final_tex, _final_view) = self.create_texture(desc, false)?;

        let tri_vs = self.load_spirv_module(M0_TRI_VERT_SPV)?;
        let tri_fs = match self.load_spirv_module(M0_TRI_FRAG_SPV) {
            Ok(m) => m,
            Err(e) => {
                unsafe { self.core.device.destroy_shader_module(tri_vs, None) };
                let _ = self.destroy_texture_deferred(offscreen_tex);
                let _ = self.destroy_texture_deferred(final_tex);
                return Err(e);
            }
        };
        let blit_vs = match self.load_spirv_module(M0_BLIT_VERT_SPV) {
            Ok(m) => m,
            Err(e) => {
                unsafe {
                    self.core.device.destroy_shader_module(tri_vs, None);
                    self.core.device.destroy_shader_module(tri_fs, None);
                }
                let _ = self.destroy_texture_deferred(offscreen_tex);
                let _ = self.destroy_texture_deferred(final_tex);
                return Err(e);
            }
        };
        let blit_fs = match self.load_spirv_module(M0_BLIT_FRAG_SPV) {
            Ok(m) => m,
            Err(e) => {
                unsafe {
                    self.core.device.destroy_shader_module(tri_vs, None);
                    self.core.device.destroy_shader_module(tri_fs, None);
                    self.core.device.destroy_shader_module(blit_vs, None);
                }
                let _ = self.destroy_texture_deferred(offscreen_tex);
                let _ = self.destroy_texture_deferred(final_tex);
                return Err(e);
            }
        };

        let result = (|| -> Result<(Vec<u8>, FrameDiagnostics), GpuError> {
            let empty_layout_info = vk::PipelineLayoutCreateInfo::default();
            let tri_layout = unsafe {
                self.core
                    .device
                    .create_pipeline_layout(&empty_layout_info, None)
            }
            .map_err(|e| GpuError::Backend(format!("vkCreatePipelineLayout(tri): {e}")))?;

            let bindings = [vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT)];
            let dsl_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
            let blit_dsl = match unsafe {
                self.core.device.create_descriptor_set_layout(&dsl_info, None)
            } {
                Ok(l) => l,
                Err(e) => {
                    unsafe { self.core.device.destroy_pipeline_layout(tri_layout, None) };
                    return Err(GpuError::Backend(format!(
                        "vkCreateDescriptorSetLayout(blit): {e}"
                    )));
                }
            };

            let set_layouts = [blit_dsl];
            let blit_layout_info =
                vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts);
            let blit_layout = match unsafe {
                self.core
                    .device
                    .create_pipeline_layout(&blit_layout_info, None)
            } {
                Ok(l) => l,
                Err(e) => {
                    unsafe {
                        self.core.device.destroy_descriptor_set_layout(blit_dsl, None);
                        self.core.device.destroy_pipeline_layout(tri_layout, None);
                    }
                    return Err(GpuError::Backend(format!(
                        "vkCreatePipelineLayout(blit): {e}"
                    )));
                }
            };

            let tri_pipe = match create_m0_pipeline(
                &self.core.device,
                tri_vs,
                tri_fs,
                tri_layout,
                vk::Format::B8G8R8A8_SRGB,
            ) {
                Ok(p) => p,
                Err(e) => {
                    unsafe {
                        self.core.device.destroy_pipeline_layout(blit_layout, None);
                        self.core.device.destroy_descriptor_set_layout(blit_dsl, None);
                        self.core.device.destroy_pipeline_layout(tri_layout, None);
                    }
                    return Err(e);
                }
            };

            let blit_pipe = match create_m0_pipeline(
                &self.core.device,
                blit_vs,
                blit_fs,
                blit_layout,
                vk::Format::B8G8R8A8_SRGB,
            ) {
                Ok(p) => p,
                Err(e) => {
                    unsafe {
                        self.core.device.destroy_pipeline(tri_pipe, None);
                        self.core.device.destroy_pipeline_layout(blit_layout, None);
                        self.core.device.destroy_descriptor_set_layout(blit_dsl, None);
                        self.core.device.destroy_pipeline_layout(tri_layout, None);
                    }
                    return Err(e);
                }
            };

            let pool_sizes = [vk::DescriptorPoolSize {
                ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                descriptor_count: 1,
            }];
            let pool_info = vk::DescriptorPoolCreateInfo::default()
                .max_sets(1)
                .pool_sizes(&pool_sizes);
            let desc_pool = match unsafe {
                self.core.device.create_descriptor_pool(&pool_info, None)
            } {
                Ok(p) => p,
                Err(e) => {
                    unsafe {
                        self.core.device.destroy_pipeline(blit_pipe, None);
                        self.core.device.destroy_pipeline(tri_pipe, None);
                        self.core.device.destroy_pipeline_layout(blit_layout, None);
                        self.core.device.destroy_descriptor_set_layout(blit_dsl, None);
                        self.core.device.destroy_pipeline_layout(tri_layout, None);
                    }
                    return Err(GpuError::Backend(format!("vkCreateDescriptorPool: {e}")));
                }
            };

            let run_res = (|| -> Result<FrameDiagnostics, GpuError> {
                let alloc_info = vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(desc_pool)
                    .set_layouts(&set_layouts);
                let desc_set = unsafe { self.core.device.allocate_descriptor_sets(&alloc_info) }
                    .map_err(|e| GpuError::Backend(format!("vkAllocateDescriptorSets: {e}")))?[0];

                let off_info = self.vk_image_info(offscreen_tex)?;
                let img_desc = [vk::DescriptorImageInfo::default()
                    .sampler(self.linear_clamp_sampler)
                    .image_view(off_info.default_view)
                    .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
                let writes = [vk::WriteDescriptorSet::default()
                    .dst_set(desc_set)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&img_desc)];
                unsafe {
                    self.core.device.update_descriptor_sets(&writes, &[]);
                }

                if !self.ring.is_next_slot_ready() {
                    self.wait_for_next_slot_if_blocking();
                }
                let tx = self.try_begin_frame()?;
                let encode_res = (|| -> Result<(), GpuError> {
                    let cmd = tx.command_buffer();
                    let viewport = [vk::Viewport {
                        x: 0.0,
                        y: 0.0,
                        width: extent.width as f32,
                        height: extent.height as f32,
                        min_depth: 0.0,
                        max_depth: 1.0,
                    }];
                    let scissor = [vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D {
                            width: extent.width,
                            height: extent.height,
                        },
                    }];

                    // Pass 1: Render RGB triangle into offscreen_tex over DARK_DEFAULT studio clear
                    self.transition_image(
                        cmd,
                        offscreen_tex,
                        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    )?;
                    let off_view = self.vk_image_info(offscreen_tex)?.default_view;
                    let dark = LinearClearColor::DARK_DEFAULT;
                    let att1 = [vk::RenderingAttachmentInfo::default()
                        .image_view(off_view)
                        .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                        .load_op(vk::AttachmentLoadOp::CLEAR)
                        .store_op(vk::AttachmentStoreOp::STORE)
                        .clear_value(vk::ClearValue {
                            color: vk::ClearColorValue {
                                float32: [dark.r, dark.g, dark.b, dark.a],
                            },
                        })];
                    let render1 = vk::RenderingInfo::default()
                        .render_area(scissor[0])
                        .layer_count(1)
                        .color_attachments(&att1);
                    unsafe {
                        self.core.device.cmd_begin_rendering(cmd, &render1);
                        self.core.device.cmd_set_viewport(cmd, 0, &viewport);
                        self.core.device.cmd_set_scissor(cmd, 0, &scissor);
                        self.core.device.cmd_bind_pipeline(
                            cmd,
                            vk::PipelineBindPoint::GRAPHICS,
                            tri_pipe,
                        );
                        self.core.device.cmd_draw(cmd, 3, 1, 0, 0);
                        self.core.device.cmd_end_rendering(cmd);
                    }

                    // Pass 2: Sample offscreen_tex and composite into final_tex
                    self.transition_image(
                        cmd,
                        offscreen_tex,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    )?;
                    self.transition_image(
                        cmd,
                        final_tex,
                        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    )?;
                    let final_view = self.vk_image_info(final_tex)?.default_view;
                    let att2 = [vk::RenderingAttachmentInfo::default()
                        .image_view(final_view)
                        .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                        .load_op(vk::AttachmentLoadOp::CLEAR)
                        .store_op(vk::AttachmentStoreOp::STORE)
                        .clear_value(vk::ClearValue {
                            color: vk::ClearColorValue {
                                float32: [0.0, 0.0, 0.0, 0.0],
                            },
                        })];
                    let render2 = vk::RenderingInfo::default()
                        .render_area(scissor[0])
                        .layer_count(1)
                        .color_attachments(&att2);
                    unsafe {
                        self.core.device.cmd_begin_rendering(cmd, &render2);
                        self.core.device.cmd_set_viewport(cmd, 0, &viewport);
                        self.core.device.cmd_set_scissor(cmd, 0, &scissor);
                        self.core.device.cmd_bind_pipeline(
                            cmd,
                            vk::PipelineBindPoint::GRAPHICS,
                            blit_pipe,
                        );
                        self.core.device.cmd_bind_descriptor_sets(
                            cmd,
                            vk::PipelineBindPoint::GRAPHICS,
                            blit_layout,
                            0,
                            &[desc_set],
                            &[],
                        );
                        self.core.device.cmd_draw(cmd, 3, 1, 0, 0);
                        self.core.device.cmd_end_rendering(cmd);
                    }
                    Ok(())
                })();

                if let Err(e) = encode_res {
                    self.cancel_frame(tx);
                    return Err(e);
                }
                Ok(self.commit_frame(tx, None, true))
            })();

            unsafe {
                self.core.device.destroy_descriptor_pool(desc_pool, None);
                self.core.device.destroy_pipeline(blit_pipe, None);
                self.core.device.destroy_pipeline(tri_pipe, None);
                self.core.device.destroy_pipeline_layout(blit_layout, None);
                self.core.device.destroy_descriptor_set_layout(blit_dsl, None);
                self.core.device.destroy_pipeline_layout(tri_layout, None);
            }

            let diag = run_res?;
            let pixels = self.readback_texture_rgba8_for_test(final_tex)?;
            Ok((pixels, diag))
        })();

        unsafe {
            self.core.device.destroy_shader_module(tri_vs, None);
            self.core.device.destroy_shader_module(tri_fs, None);
            self.core.device.destroy_shader_module(blit_vs, None);
            self.core.device.destroy_shader_module(blit_fs, None);
        }
        let _ = self.destroy_texture_deferred(offscreen_tex);
        let _ = self.destroy_texture_deferred(final_tex);
        self.ring.collect_completed_retirements();
        result
    }
}

fn create_m0_pipeline(
    device: &ash::Device,
    vs: vk::ShaderModule,
    fs: vk::ShaderModule,
    layout: vk::PipelineLayout,
    color_format: vk::Format,
) -> Result<vk::Pipeline, GpuError> {
    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vs)
            .name(c"main"),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(fs)
            .name(c"main"),
    ];
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let raster = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::NONE)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
        .line_width(1.0);
    let multisample = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let blend_att = [vk::PipelineColorBlendAttachmentState::default()
        .blend_enable(false)
        .color_write_mask(vk::ColorComponentFlags::RGBA)];
    let color_blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_att);
    let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dyn_state = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
    let color_formats = [color_format];
    let mut rendering_info =
        vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&color_formats);

    let pipe_info = [vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&input_assembly)
        .viewport_state(&viewport_state)
        .rasterization_state(&raster)
        .multisample_state(&multisample)
        .color_blend_state(&color_blend)
        .dynamic_state(&dyn_state)
        .layout(layout)
        .push_next(&mut rendering_info)];

    let res = unsafe {
        device.create_graphics_pipelines(vk::PipelineCache::null(), &pipe_info, None)
    };
    match res {
        Ok(pipes) => Ok(pipes[0]),
        Err((pipes, e)) => {
            for p in pipes {
                if p != vk::Pipeline::null() {
                    unsafe { device.destroy_pipeline(p, None) };
                }
            }
            Err(GpuError::Backend(format!(
                "vkCreateGraphicsPipelines(m0) failed: {e}"
            )))
        }
    }
}
