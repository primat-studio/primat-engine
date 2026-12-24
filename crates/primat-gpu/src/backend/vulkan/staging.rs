use std::ptr::NonNull;
use std::sync::Arc;

use ash::vk;

use super::VulkanGpu;
use super::transaction::FrameTransaction;
use crate::frame::{FRAME_SLOT_COUNT, RetirementTicket, TextureRegion};
use crate::resource::{BufferId, BufferUsage, GpuError, TextureId, TextureUsage};

pub(super) struct StagingRingBuffer {
    pub(super) buffer: vk::Buffer,
    pub(super) memory: vk::DeviceMemory,
    pub(super) alloc_bytes: u64,
    pub(super) mapped_ptr: NonNull<u8>,
}

unsafe impl Send for StagingRingBuffer {}
unsafe impl Sync for StagingRingBuffer {}

impl StagingRingBuffer {
    pub(super) fn destroy_immediate(self, core: &super::loader::VulkanDeviceCore) {
        unsafe {
            core.device.unmap_memory(self.memory);
            core.device.destroy_buffer(self.buffer, None);
            core.device.free_memory(self.memory, None);
            core.track_free(self.alloc_bytes);
        }
    }
}

/// Coalesced GPU upload batch encoder recording transfer copies onto a Vulkan command buffer
/// and emitting a single synchronized barrier batch on `finish_upload_encoder`.
pub struct UploadEncoder {
    cmd_buf: vk::CommandBuffer,
    frame_slot: usize,
    has_buffer_copies: bool,
    touched_subresources: Vec<(TextureId, u32, u32)>,
    finished: bool,
}

impl UploadEncoder {
    #[inline]
    pub fn frame_slot(&self) -> usize {
        self.frame_slot
    }

    #[inline]
    pub fn command_buffer(&self) -> vk::CommandBuffer {
        self.cmd_buf
    }
}

impl VulkanGpu {
    #[inline]
    pub fn blit_encoder_count(&self) -> u64 {
        self.blit_encoder_count
    }

    #[inline]
    pub fn reset_blit_encoder_count(&mut self) {
        self.blit_encoder_count = 0;
    }

    /// Opens a unified coalesced `UploadEncoder` on `tx`.
    pub fn begin_upload_encoder(&mut self, tx: &FrameTransaction) -> Result<UploadEncoder, GpuError> {
        self.check_operational()?;
        self.blit_encoder_count = self.blit_encoder_count.wrapping_add(1);
        Ok(UploadEncoder {
            cmd_buf: tx.command_buffer(),
            frame_slot: tx.slot(),
            has_buffer_copies: false,
            touched_subresources: Vec::new(),
            finished: false,
        })
    }

    /// Encodes a staged buffer upload inside an open `UploadEncoder` batch.
    pub fn encode_buffer_upload_in_batch(
        &mut self,
        enc: &mut UploadEncoder,
        dst_buf: BufferId,
        dst_offset: usize,
        bytes: &[u8],
    ) -> Result<(), GpuError> {
        self.check_operational()?;
        self.registry
            .validate_buffer(dst_buf, BufferUsage::TRANSFER_DST)?;
        if bytes.is_empty() {
            return Ok(());
        }
        let dst_logical_size = self
            .buffers
            .get(&dst_buf.slot)
            .ok_or(GpuError::InvalidHandle {
                kind: "VkBuffer",
                slot: dst_buf.slot,
            })?
            .logical_size_bytes;
        let end = dst_offset
            .checked_add(bytes.len())
            .ok_or_else(|| GpuError::Backend("encode_buffer_upload offset + len overflow".into()))?;
        if end > dst_logical_size {
            return Err(GpuError::Backend(format!(
                "encode_buffer_upload overflow: {} + {} > {}",
                dst_offset,
                bytes.len(),
                dst_logical_size
            )));
        }

        let (staging_buf, src_offset) = self.stage_bytes(enc.frame_slot, bytes, 16)?;
        let dst_vk = self
            .buffers
            .get(&dst_buf.slot)
            .ok_or(GpuError::InvalidHandle {
                kind: "VkBuffer",
                slot: dst_buf.slot,
            })?
            .buffer;

        let copy_region = [vk::BufferCopy {
            src_offset: src_offset as u64,
            dst_offset: dst_offset as u64,
            size: bytes.len() as u64,
        }];
        unsafe {
            self.core
                .device
                .cmd_copy_buffer(enc.cmd_buf, staging_buf, dst_vk, &copy_region);
        }
        enc.has_buffer_copies = true;

        if let Some(active) = self.ring.active_reservation() {
            self.registry
                .mark_buffer_used_in_tx(dst_buf, active.tx_id, active.serial, &self.ring);
        } else {
            let serial = self.ring.current_retire_serial();
            self.registry.mark_buffer_used(dst_buf, serial);
        }
        Ok(())
    }

    /// Encodes a staged mip-0 texture upload inside an open `UploadEncoder` batch.
    pub fn encode_texture_upload_in_batch(
        &mut self,
        enc: &mut UploadEncoder,
        tex_id: TextureId,
        region: TextureRegion,
        bytes_per_row: u32,
        data: &[u8],
    ) -> Result<(), GpuError> {
        self.encode_texture_upload_ex_in_batch(
            enc,
            tex_id,
            0,
            0,
            region,
            bytes_per_row,
            0,
            data,
        )
    }

    /// Encodes a staged explicit mip/slice texture upload inside an open `UploadEncoder` batch.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_texture_upload_ex_in_batch(
        &mut self,
        enc: &mut UploadEncoder,
        tex_id: TextureId,
        mip_level: u32,
        array_slice: u32,
        region: TextureRegion,
        bytes_per_row: u32,
        bytes_per_image: u32,
        data: &[u8],
    ) -> Result<(), GpuError> {
        self.check_operational()?;
        let meta = self
            .registry
            .validate_texture(tex_id, TextureUsage::TRANSFER_DST, None)?
            .clone();
        if mip_level >= meta.desc_ex.mip_levels.max(1) {
            return Err(GpuError::Backend(format!(
                "encode_texture_upload_ex mip_level {mip_level} >= {}",
                meta.desc_ex.mip_levels.max(1)
            )));
        }
        let total_slices = if meta.desc_ex.is_cube {
            6u32.saturating_mul(meta.desc_ex.array_layers.max(1))
        } else {
            meta.desc_ex.array_layers.max(1)
        };
        if array_slice >= total_slices {
            return Err(GpuError::Backend(format!(
                "encode_texture_upload_ex array_slice {array_slice} >= {total_slices}"
            )));
        }
        if region.width == 0 || region.height == 0 || data.is_empty() {
            return Ok(());
        }
        let mip_w = (meta.desc_ex.extent_px.width >> mip_level).max(1);
        let mip_h = (meta.desc_ex.extent_px.height >> mip_level).max(1);
        if region.x.saturating_add(region.width) > mip_w
            || region.y.saturating_add(region.height) > mip_h
        {
            return Err(GpuError::Backend(format!(
                "encode_texture_upload_ex region {:?} exceeds mip {mip_level} extent {}x{}",
                region, mip_w, mip_h
            )));
        }
        let bpp = meta.desc_ex.format.bytes_per_pixel();
        let min_row_bytes = (region.width as usize).saturating_mul(bpp);
        if (bytes_per_row as usize) < min_row_bytes {
            return Err(GpuError::Backend(format!(
                "encode_texture_upload_ex bytes_per_row {} < min {}",
                bytes_per_row, min_row_bytes
            )));
        }
        let required_data_bytes = (bytes_per_row as usize)
            .saturating_mul(region.height.saturating_sub(1) as usize)
            .saturating_add(min_row_bytes);
        if data.len() < required_data_bytes {
            return Err(GpuError::Backend(format!(
                "encode_texture_upload_ex data length {} < required {}",
                data.len(),
                required_data_bytes
            )));
        }

        // Transition target subresource to TRANSFER_DST_OPTIMAL if not already in TRANSFER_DST_OPTIMAL.
        if self.tracked_image_layout(tex_id, mip_level, array_slice)
            != Some(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
        {
            self.transition_image_subresource(
                enc.cmd_buf,
                tex_id,
                mip_level,
                1,
                array_slice,
                1,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            )?;
        }

        // Vulkan's `buffer_row_length` is in texels; if `bytes_per_row` is not an exact multiple of `bpp`,
        // repack rows tightly into the staging ring so every byte stride is 100% spec-compliant.
        let (staging_buf, src_offset, buffer_row_length, buffer_image_height) =
            if (bytes_per_row as usize) == min_row_bytes {
                let (buf, off) = self.stage_bytes(enc.frame_slot, &data[..required_data_bytes], 256)?;
                (buf, off, 0u32, 0u32)
            } else if (bytes_per_row as usize).is_multiple_of(bpp)
                && (bytes_per_image == 0
                    || (bytes_per_image as usize).is_multiple_of(bytes_per_row as usize))
            {
                let (buf, off) = self.stage_bytes(enc.frame_slot, data, 256)?;
                let row_texels = ((bytes_per_row as usize) / bpp) as u32;
                let img_rows = if bytes_per_image > 0 {
                    bytes_per_image / bytes_per_row
                } else {
                    0
                };
                (buf, off, row_texels, img_rows)
            } else {
                let tight_total = min_row_bytes.saturating_mul(region.height as usize);
                let (buf, off, dst_ptr) =
                    self.allocate_staging_slice(enc.frame_slot, tight_total, 256)?;
                for row in 0..(region.height as usize) {
                    let src_start = row * (bytes_per_row as usize);
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            data.as_ptr().add(src_start),
                            dst_ptr.as_ptr().add(row * min_row_bytes),
                            min_row_bytes,
                        );
                    }
                }
                (buf, off, 0u32, 0u32)
            };

        let (dst_img, aspect_mask) = {
            let obj = self
                .textures
                .get(&tex_id.slot)
                .ok_or(GpuError::InvalidHandle {
                    kind: "VkImage",
                    slot: tex_id.slot,
                })?;
            (obj.image, obj.aspect_mask)
        };

        let copy_region = [vk::BufferImageCopy {
            buffer_offset: src_offset as u64,
            buffer_row_length,
            buffer_image_height,
            image_subresource: vk::ImageSubresourceLayers {
                aspect_mask,
                mip_level,
                base_array_layer: array_slice,
                layer_count: 1,
            },
            image_offset: vk::Offset3D {
                x: region.x as i32,
                y: region.y as i32,
                z: 0,
            },
            image_extent: vk::Extent3D {
                width: region.width,
                height: region.height,
                depth: 1,
            },
        }];

        unsafe {
            self.core.device.cmd_copy_buffer_to_image(
                enc.cmd_buf,
                staging_buf,
                dst_img,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &copy_region,
            );
        }

        let sub = (tex_id, mip_level, array_slice);
        if !enc.touched_subresources.contains(&sub) {
            enc.touched_subresources.push(sub);
        }

        if let Some(active) = self.ring.active_reservation() {
            self.registry
                .mark_texture_used_in_tx(tex_id, active.tx_id, active.serial, &self.ring);
        } else {
            let serial = self.ring.current_retire_serial();
            self.registry.mark_texture_used(tex_id, serial);
        }
        Ok(())
    }

    /// Finalizes a coalesced `UploadEncoder` batch, emitting a single pipeline barrier for buffer writes
    /// and transitioning uploaded sampled textures to `SHADER_READ_ONLY_OPTIMAL`.
    pub fn finish_upload_encoder(&mut self, mut enc: UploadEncoder) -> Result<(), GpuError> {
        if enc.finished {
            return Ok(());
        }
        enc.finished = true;

        if enc.has_buffer_copies {
            let mem_barrier = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(
                    vk::PipelineStageFlags2::VERTEX_INPUT
                        | vk::PipelineStageFlags2::INDEX_INPUT
                        | vk::PipelineStageFlags2::VERTEX_SHADER
                        | vk::PipelineStageFlags2::FRAGMENT_SHADER
                        | vk::PipelineStageFlags2::COMPUTE_SHADER
                        | vk::PipelineStageFlags2::ALL_TRANSFER,
                )
                .dst_access_mask(
                    vk::AccessFlags2::VERTEX_ATTRIBUTE_READ
                        | vk::AccessFlags2::INDEX_READ
                        | vk::AccessFlags2::UNIFORM_READ
                        | vk::AccessFlags2::SHADER_READ
                        | vk::AccessFlags2::SHADER_WRITE
                        | vk::AccessFlags2::TRANSFER_READ,
                )];
            let dep = vk::DependencyInfo::default().memory_barriers(&mem_barrier);
            unsafe {
                self.core.device.cmd_pipeline_barrier2(enc.cmd_buf, &dep);
            }
        }

        for (tex_id, mip, slice) in enc.touched_subresources {
            let is_sampled = self
                .registry
                .validate_texture(tex_id, TextureUsage::SAMPLED, None)
                .is_ok();
            if is_sampled {
                let _ = self.transition_image_subresource(
                    enc.cmd_buf,
                    tex_id,
                    mip,
                    1,
                    slice,
                    1,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                );
            }
        }
        Ok(())
    }

    #[inline]
    pub fn staging_offset(&self, frame_slot: usize) -> usize {
        self.staging_offsets[frame_slot % FRAME_SLOT_COUNT]
    }

    #[inline]
    pub fn staging_capacity(&self, frame_slot: usize) -> usize {
        self.staging_caps[frame_slot % FRAME_SLOT_COUNT]
    }

    /// Reads raw bytes from a slot's shared staging ring buffer strictly for unit/stress verification (§8.1).
    pub fn read_staging_bytes_for_test(
        &self,
        frame_slot: usize,
        offset: usize,
        len: usize,
    ) -> Option<Vec<u8>> {
        let slot = frame_slot % FRAME_SLOT_COUNT;
        let ring_buf = self.staging_rings[slot].as_ref()?;
        if offset.saturating_add(len) > self.staging_caps[slot] {
            return None;
        }
        let mut out = vec![0u8; len];
        if len > 0 {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    ring_buf.mapped_ptr.as_ptr().add(offset),
                    out.as_mut_ptr(),
                    len,
                );
            }
        }
        Some(out)
    }

    /// Allocates an aligned slice inside the active `FrameTransaction`'s host-visible staging ring,
    /// growing capacity by powers of two and deferring retirement of replaced staging buffers.
    pub fn allocate_staging_slice(
        &mut self,
        frame_slot: usize,
        len: usize,
        align: usize,
    ) -> Result<(vk::Buffer, usize, NonNull<u8>), GpuError> {
        self.check_operational()?;
        if frame_slot >= FRAME_SLOT_COUNT {
            return Err(GpuError::Backend(format!(
                "invalid staging frame_slot {frame_slot} >= {FRAME_SLOT_COUNT}"
            )));
        }
        let Some(active) = self.ring.active_reservation() else {
            return Err(GpuError::Backend(
                "stage_bytes requires an active FrameTransaction".into(),
            ));
        };
        if active.slot != frame_slot {
            return Err(GpuError::Backend(format!(
                "staging slot {frame_slot} is not owned by active FrameTransaction slot {}",
                active.slot
            )));
        }
        if align == 0 || !align.is_power_of_two() {
            return Err(GpuError::Backend(format!(
                "invalid staging alignment {align}: must be a non-zero power of two"
            )));
        }

        let eff_align = align.max(16);
        let mask = eff_align - 1;
        let cur_off = self.staging_offsets[frame_slot]
            .checked_add(mask)
            .ok_or_else(|| GpuError::Backend("staging offset overflow".into()))?
            & !mask;
        let needed = cur_off
            .checked_add(len.max(16))
            .ok_or_else(|| GpuError::Backend("staging allocation size overflow".into()))?;

        if self.staging_rings[frame_slot].is_none() || needed > self.staging_caps[frame_slot] {
            let new_cap = needed
                .checked_next_power_of_two()
                .ok_or_else(|| GpuError::Backend("staging capacity overflow".into()))?
                .max(256 * 1024);
            let new_ring = self.create_staging_ring_buffer(new_cap)?;
            if let Some(old_ring) = self.staging_rings[frame_slot].replace(new_ring) {
                let ticket: RetirementTicket = self.ring.current_retire_ticket();
                let core = Arc::clone(&self.core);
                self.ring.defer_retire_ticket(ticket, move || {
                    old_ring.destroy_immediate(&core);
                });
                self.staging_replaced_in_tx[frame_slot] = true;
            }
            self.staging_caps[frame_slot] = new_cap;
            self.staging_offsets[frame_slot] = 0;
        }

        let offset = (self.staging_offsets[frame_slot] + mask) & !mask;
        let end = offset
            .checked_add(len)
            .ok_or_else(|| GpuError::Backend("staging slice bounds overflow".into()))?;
        if end > self.staging_caps[frame_slot] {
            return Err(GpuError::Backend("staging slice exceeds ring capacity".into()));
        }
        let ring_buf = self.staging_rings[frame_slot].as_ref().unwrap();
        let slice_ptr = unsafe { NonNull::new_unchecked(ring_buf.mapped_ptr.as_ptr().add(offset)) };
        self.staging_offsets[frame_slot] = end;
        Ok((ring_buf.buffer, offset, slice_ptr))
    }

    /// Allocates transient upload bytes from the active `FrameTransaction`'s staging ring and copies `bytes`.
    pub fn stage_bytes(
        &mut self,
        frame_slot: usize,
        bytes: &[u8],
        align: usize,
    ) -> Result<(vk::Buffer, usize), GpuError> {
        let (buf, offset, dst_ptr) = self.allocate_staging_slice(frame_slot, bytes.len(), align)?;
        if !bytes.is_empty() {
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst_ptr.as_ptr(), bytes.len());
            }
        }
        Ok((buf, offset))
    }

    fn create_staging_ring_buffer(&self, size_bytes: usize) -> Result<StagingRingBuffer, GpuError> {
        let usage = vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::UNIFORM_BUFFER
            | vk::BufferUsageFlags::VERTEX_BUFFER
            | vk::BufferUsageFlags::INDEX_BUFFER
            | vk::BufferUsageFlags::STORAGE_BUFFER;
        let buf_info = vk::BufferCreateInfo::default()
            .size(size_bytes as u64)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe { self.core.device.create_buffer(&buf_info, None) }
            .map_err(|e| GpuError::Backend(format!("vkCreateBuffer(staging) failed: {e}")))?;
        let mem_reqs = unsafe { self.core.device.get_buffer_memory_requirements(buffer) };
        let Some(memory_type_index) = self.core.find_memory_type(
            mem_reqs.memory_type_bits,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        ) else {
            unsafe { self.core.device.destroy_buffer(buffer, None) };
            return Err(GpuError::Backend(
                "no HOST_VISIBLE | HOST_COHERENT memory type for staging ring".into(),
            ));
        };
        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(mem_reqs.size)
            .memory_type_index(memory_type_index);
        let memory = match unsafe { self.core.device.allocate_memory(&alloc_info, None) } {
            Ok(m) => m,
            Err(e) => {
                unsafe { self.core.device.destroy_buffer(buffer, None) };
                return Err(GpuError::Backend(format!(
                    "vkAllocateMemory(staging) failed: {e}"
                )));
            }
        };
        self.core.track_alloc(mem_reqs.size);
        if let Err(e) = unsafe { self.core.device.bind_buffer_memory(buffer, memory, 0) } {
            unsafe {
                self.core.device.destroy_buffer(buffer, None);
                self.core.device.free_memory(memory, None);
            }
            self.core.track_free(mem_reqs.size);
            return Err(GpuError::Backend(format!(
                "vkBindBufferMemory(staging) failed: {e}"
            )));
        }
        let ptr = match unsafe {
            self.core.device.map_memory(
                memory,
                0,
                size_bytes as u64,
                vk::MemoryMapFlags::empty(),
            )
        } {
            Ok(p) => NonNull::new(p as *mut u8).ok_or_else(|| {
                GpuError::Backend("vkMapMemory(staging) returned null".into())
            })?,
            Err(e) => {
                unsafe {
                    self.core.device.destroy_buffer(buffer, None);
                    self.core.device.free_memory(memory, None);
                }
                self.core.track_free(mem_reqs.size);
                return Err(GpuError::Backend(format!(
                    "vkMapMemory(staging) failed: {e}"
                )));
            }
        };
        Ok(StagingRingBuffer {
            buffer,
            memory,
            alloc_bytes: mem_reqs.size,
            mapped_ptr: ptr,
        })
    }

    /// Encodes a single-shot staged upload into a destination GPU buffer on `cmd_buf`.
    pub fn encode_buffer_upload(
        &mut self,
        cmd_buf: vk::CommandBuffer,
        frame_slot: usize,
        dst_buf: BufferId,
        dst_offset: usize,
        bytes: &[u8],
    ) -> Result<(), GpuError> {
        self.check_operational()?;
        self.registry
            .validate_buffer(dst_buf, BufferUsage::TRANSFER_DST)?;
        if bytes.is_empty() {
            return Ok(());
        }
        self.blit_encoder_count = self.blit_encoder_count.wrapping_add(1);
        let mut enc = UploadEncoder {
            cmd_buf,
            frame_slot,
            has_buffer_copies: false,
            touched_subresources: Vec::new(),
            finished: false,
        };
        let res = self.encode_buffer_upload_in_batch(&mut enc, dst_buf, dst_offset, bytes);
        let _ = self.finish_upload_encoder(enc);
        res
    }

    /// Encodes a single-shot staged mip-0 texture upload on `cmd_buf`.
    pub fn encode_texture_upload(
        &mut self,
        cmd_buf: vk::CommandBuffer,
        frame_slot: usize,
        tex_id: TextureId,
        region: TextureRegion,
        bytes_per_row: u32,
        data: &[u8],
    ) -> Result<(), GpuError> {
        self.encode_texture_upload_ex(
            cmd_buf,
            frame_slot,
            tex_id,
            0,
            0,
            region,
            bytes_per_row,
            0,
            data,
        )
    }

    /// Encodes a single-shot staged explicit mip/slice texture upload on `cmd_buf`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_texture_upload_ex(
        &mut self,
        cmd_buf: vk::CommandBuffer,
        frame_slot: usize,
        tex_id: TextureId,
        mip_level: u32,
        array_slice: u32,
        region: TextureRegion,
        bytes_per_row: u32,
        bytes_per_image: u32,
        data: &[u8],
    ) -> Result<(), GpuError> {
        self.check_operational()?;
        self.registry
            .validate_texture(tex_id, TextureUsage::TRANSFER_DST, None)?;
        if region.width == 0 || region.height == 0 || data.is_empty() {
            return Ok(());
        }
        self.blit_encoder_count = self.blit_encoder_count.wrapping_add(1);
        let mut enc = UploadEncoder {
            cmd_buf,
            frame_slot,
            has_buffer_copies: false,
            touched_subresources: Vec::new(),
            finished: false,
        };
        let res = self.encode_texture_upload_ex_in_batch(
            &mut enc,
            tex_id,
            mip_level,
            array_slice,
            region,
            bytes_per_row,
            bytes_per_image,
            data,
        );
        let _ = self.finish_upload_encoder(enc);
        res
    }
}
