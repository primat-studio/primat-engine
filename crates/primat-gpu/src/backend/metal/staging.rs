use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLBlitCommandEncoder, MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLDevice, MTLOrigin,
    MTLResourceOptions, MTLSize,
};

use super::MetalGpu;
use super::resources::SendRetainedBuffer;
use super::transaction::FrameTransaction;
use crate::frame::{FRAME_SLOT_COUNT, RetirementTicket, TextureRegion};
use crate::resource::{BufferId, BufferUsage, GpuError, TextureId, TextureUsage};

/// Coalesced GPU upload batch encoder wrapping a single `MTLBlitCommandEncoder` on Metal.
pub struct UploadEncoder {
    blit: Retained<ProtocolObject<dyn MTLBlitCommandEncoder>>,
    frame_slot: usize,
    finished: bool,
}

impl UploadEncoder {
    #[inline]
    pub fn frame_slot(&self) -> usize {
        self.frame_slot
    }

    #[inline]
    pub fn mtl_blit_encoder(&self) -> &ProtocolObject<dyn MTLBlitCommandEncoder> {
        &self.blit
    }
}

impl Drop for UploadEncoder {
    fn drop(&mut self) {
        if !self.finished {
            self.blit.endEncoding();
            self.finished = true;
        }
    }
}

impl MetalGpu {
    #[inline]
    pub fn blit_encoder_count(&self) -> u64 {
        self.blit_encoder_count
    }

    #[inline]
    pub fn reset_blit_encoder_count(&mut self) {
        self.blit_encoder_count = 0;
    }

    /// Opens a shared `MTLBlitCommandEncoder` on `cmd_buf` for coalescing multiple buffer/texture uploads.
    pub fn begin_blit_encoder(
        &mut self,
        cmd_buf: &ProtocolObject<dyn MTLCommandBuffer>,
    ) -> Result<Retained<ProtocolObject<dyn MTLBlitCommandEncoder>>, GpuError> {
        self.check_operational()?;
        let blit = cmd_buf
            .blitCommandEncoder()
            .ok_or_else(|| GpuError::Backend("failed creating MTLBlitCommandEncoder".into()))?;
        self.blit_encoder_count = self.blit_encoder_count.wrapping_add(1);
        Ok(blit)
    }

    /// Opens a unified coalesced `UploadEncoder` on `tx`.
    pub fn begin_upload_encoder(&mut self, tx: &FrameTransaction) -> Result<UploadEncoder, GpuError> {
        let blit = self.begin_blit_encoder(tx.command_buffer())?;
        Ok(UploadEncoder {
            blit,
            frame_slot: tx.slot(),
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
        self.encode_buffer_upload_with_encoder(&enc.blit, enc.frame_slot, dst_buf, dst_offset, bytes)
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
        self.encode_texture_upload_with_encoder(
            &enc.blit,
            enc.frame_slot,
            tex_id,
            region,
            bytes_per_row,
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
        self.encode_texture_upload_ex_with_encoder(
            &enc.blit,
            enc.frame_slot,
            tex_id,
            mip_level,
            array_slice,
            region,
            bytes_per_row,
            bytes_per_image,
            data,
        )
    }

    /// Finalizes a coalesced `UploadEncoder` batch.
    pub fn finish_upload_encoder(&mut self, mut enc: UploadEncoder) -> Result<(), GpuError> {
        if !enc.finished {
            enc.blit.endEncoding();
            enc.finished = true;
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
        let buf = self.staging_rings[slot].as_ref()?;
        if offset.saturating_add(len) > self.staging_caps[slot] {
            return None;
        }
        let mut out = vec![0u8; len];
        if len > 0 {
            let src = buf.contents().as_ptr() as *const u8;
            unsafe {
                std::ptr::copy_nonoverlapping(src.add(offset), out.as_mut_ptr(), len);
            }
        }
        Some(out)
    }

    /// Allocates transient upload bytes from the active `FrameTransaction`'s staging ring (`StorageModeShared`),
    /// validating slot index, reservation ownership, alignment, bounds, and growing capacity with
    /// transaction-aware deferred retirement of replaced buffers.
    pub fn stage_bytes(
        &mut self,
        frame_slot: usize,
        bytes: &[u8],
        align: usize,
    ) -> Result<(Retained<ProtocolObject<dyn MTLBuffer>>, usize), GpuError> {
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
            .checked_add(bytes.len().max(16))
            .ok_or_else(|| GpuError::Backend("staging allocation size overflow".into()))?;

        if self.staging_rings[frame_slot].is_none() || needed > self.staging_caps[frame_slot] {
            let new_cap = needed
                .checked_next_power_of_two()
                .ok_or_else(|| GpuError::Backend("staging capacity overflow".into()))?
                .max(256 * 1024);
            let new_buf = self
                .device
                .newBufferWithLength_options(new_cap, MTLResourceOptions::StorageModeShared)
                .ok_or_else(|| GpuError::Backend("failed allocating staging ring buffer".into()))?;
            if let Some(old_buf) = self.staging_rings[frame_slot].replace(new_buf) {
                let ticket: RetirementTicket = self.ring.current_retire_ticket();
                let guard = SendRetainedBuffer(old_buf);
                self.ring.defer_retire_ticket(ticket, move || drop(guard));
                self.staging_replaced_in_tx[frame_slot] = true;
            }
            self.staging_caps[frame_slot] = new_cap;
            self.staging_offsets[frame_slot] = 0;
        }
        let offset = (self.staging_offsets[frame_slot] + mask) & !mask;
        let end = offset
            .checked_add(bytes.len())
            .ok_or_else(|| GpuError::Backend("staging slice bounds overflow".into()))?;
        if end > self.staging_caps[frame_slot] {
            return Err(GpuError::Backend("staging slice exceeds ring capacity".into()));
        }
        let buf = self.staging_rings[frame_slot].as_ref().unwrap().clone();
        if !bytes.is_empty() {
            let dst = buf.contents().as_ptr() as *mut u8;
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst.add(offset), bytes.len());
            }
        }
        self.staging_offsets[frame_slot] = end;
        Ok((buf, offset))
    }

    /// Encodes a staged buffer copy onto an existing shared `MTLBlitCommandEncoder` (zero extra encoder creation).
    pub fn encode_buffer_upload_with_encoder(
        &mut self,
        blit: &ProtocolObject<dyn MTLBlitCommandEncoder>,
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
        let dst_logical_size = self
            .buffers
            .get(&dst_buf.slot)
            .ok_or(GpuError::InvalidHandle {
                kind: "MTLBuffer",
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
        let (staging, src_offset) = self.stage_bytes(frame_slot, bytes, 16)?;
        let dst = self.buffers.get(&dst_buf.slot).ok_or(GpuError::InvalidHandle {
            kind: "MTLBuffer",
            slot: dst_buf.slot,
        })?;
        unsafe {
            blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                &staging,
                src_offset,
                &dst.buffer,
                dst_offset,
                bytes.len(),
            );
        }
        if let Some(active) = self.ring.active_reservation() {
            self.registry
                .mark_buffer_used_in_tx(dst_buf, active.tx_id, active.serial, &self.ring);
        } else {
            let serial = self.ring.current_retire_serial();
            self.registry.mark_buffer_used(dst_buf, serial);
        }
        Ok(())
    }

    /// Encodes a staged blit upload from the frame slot's shared ring into a destination GPU buffer (§4.1).
    pub fn encode_buffer_upload(
        &mut self,
        cmd_buf: &ProtocolObject<dyn MTLCommandBuffer>,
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
        let blit = self.begin_blit_encoder(cmd_buf)?;
        let res =
            self.encode_buffer_upload_with_encoder(&blit, frame_slot, dst_buf, dst_offset, bytes);
        blit.endEncoding();
        res
    }

    /// Encodes a staged texture upload onto an existing shared `MTLBlitCommandEncoder` (zero extra encoder creation).
    pub fn encode_texture_upload_with_encoder(
        &mut self,
        blit: &ProtocolObject<dyn MTLBlitCommandEncoder>,
        frame_slot: usize,
        tex_id: TextureId,
        region: TextureRegion,
        bytes_per_row: u32,
        data: &[u8],
    ) -> Result<(), GpuError> {
        self.encode_texture_upload_ex_with_encoder(
            blit,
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

    /// Encodes a staged texture upload targeting an explicit mip level and array/cube slice onto an existing `MTLBlitCommandEncoder`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_texture_upload_ex_with_encoder(
        &mut self,
        blit: &ProtocolObject<dyn MTLBlitCommandEncoder>,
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
        let (staging, offset, eff_row_bytes, src_bytes_per_image) =
            if (bytes_per_row as usize).is_multiple_of(bpp) {
                let (s, o) = self.stage_bytes(frame_slot, data, 256)?;
                let bpi = if bytes_per_image > 0 {
                    bytes_per_image as usize
                } else {
                    (bytes_per_row as usize).saturating_mul(region.height as usize)
                };
                (s, o, bytes_per_row as usize, bpi)
            } else {
                let mut tight = Vec::with_capacity(min_row_bytes * (region.height as usize));
                for row in 0..(region.height as usize) {
                    let start = row * (bytes_per_row as usize);
                    tight.extend_from_slice(&data[start..start + min_row_bytes]);
                }
                let (s, o) = self.stage_bytes(frame_slot, &tight, 256)?;
                (s, o, min_row_bytes, tight.len())
            };
        let dst_tex = self.textures.get(&tex_id.slot).ok_or(GpuError::InvalidHandle {
            kind: "MTLTexture",
            slot: tex_id.slot,
        })?;
        unsafe {
            blit.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                &staging,
                offset,
                eff_row_bytes,
                src_bytes_per_image,
                MTLSize {
                    width: region.width as usize,
                    height: region.height as usize,
                    depth: 1,
                },
                &dst_tex.texture,
                array_slice as usize,
                mip_level as usize,
                MTLOrigin {
                    x: region.x as usize,
                    y: region.y as usize,
                    z: 0,
                },
            );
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

    /// Encodes a staged blit upload into a Private texture on the given command buffer (§4.2).
    pub fn encode_texture_upload(
        &mut self,
        cmd_buf: &ProtocolObject<dyn MTLCommandBuffer>,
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

    /// Encodes a staged blit upload targeting an explicit mip level and array/cube slice (§4.1).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_texture_upload_ex(
        &mut self,
        cmd_buf: &ProtocolObject<dyn MTLCommandBuffer>,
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
        let blit = self.begin_blit_encoder(cmd_buf)?;
        let res = self.encode_texture_upload_ex_with_encoder(
            &blit,
            frame_slot,
            tex_id,
            mip_level,
            array_slice,
            region,
            bytes_per_row,
            bytes_per_image,
            data,
        );
        blit.endEncoding();
        res
    }
}
