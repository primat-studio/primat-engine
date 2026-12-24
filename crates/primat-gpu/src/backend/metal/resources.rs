use dispatch2::DispatchData;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSRange, NSString};
use objc2_metal::{
    MTLBuffer, MTLDevice, MTLLibrary, MTLResource, MTLResourceOptions, MTLSamplerAddressMode,
    MTLSamplerDescriptor, MTLSamplerMinMagFilter, MTLSamplerState, MTLStorageMode, MTLTexture,
    MTLTextureDescriptor, MTLTextureType, MTLTextureUsage,
};

use super::{MetalGpu, to_mtl_pixel_format};
use crate::registry::ResourceRegistry;
use crate::resource::{
    BufferId, BufferUsage, DeviceId, GpuError, SampleLeaseId, SubmissionSerial, TextureDesc,
    TextureDescEx, TextureId, TextureUsage, TextureViewId, ViewportSource,
};

pub(super) struct MetalTextureObject {
    pub(super) texture: Retained<ProtocolObject<dyn MTLTexture>>,
}

pub(super) struct MetalBufferObject {
    pub(super) buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub(super) logical_size_bytes: usize,
    pub(super) is_private: bool,
}

/// Helper to make `Retained<ProtocolObject<...>>` safely deferred onto the retirement queue.
pub(super) struct SendRetainedTexture(#[allow(dead_code)] pub(super) Retained<ProtocolObject<dyn MTLTexture>>);
unsafe impl Send for SendRetainedTexture {}

pub(super) struct SendRetainedBuffer(#[allow(dead_code)] pub(super) Retained<ProtocolObject<dyn MTLBuffer>>);
unsafe impl Send for SendRetainedBuffer {}

impl MetalGpu {
    /// Creates an owned GPU texture with optimal Metal storage mode (Private for render targets, Shared for CPU-readable test targets).
    pub fn create_texture(
        &mut self,
        desc: TextureDesc,
        cpu_readable: bool,
    ) -> Result<(TextureId, TextureViewId), GpuError> {
        self.create_texture_ex(TextureDescEx::from(desc), cpu_readable)
    }

    /// Creates an owned GPU texture supporting 2D, 2DMultisample, Cube, 2DArray, mip chains,
    /// `ShaderWrite`, and Apple Silicon `MTLStorageMode::Memoryless` (§4.1).
    pub fn create_texture_ex(
        &mut self,
        desc: TextureDescEx,
        cpu_readable: bool,
    ) -> Result<(TextureId, TextureViewId), GpuError> {
        self.check_operational()?;
        if desc.samples > 1 && !self.device.supportsTextureSampleCount(desc.samples as usize) {
            return Err(GpuError::InvalidSampleCount(desc.samples));
        }
        let (tex_id, view_id) = self.registry.allocate_texture_ex(desc)?;

        let tex_type = if desc.samples > 1 {
            MTLTextureType::Type2DMultisample
        } else if desc.is_cube {
            MTLTextureType::TypeCube
        } else if desc.array_layers > 1 {
            MTLTextureType::Type2DArray
        } else {
            MTLTextureType::Type2D
        };

        let mtl_desc = MTLTextureDescriptor::new();
        mtl_desc.setTextureType(tex_type);
        mtl_desc.setPixelFormat(to_mtl_pixel_format(desc.format));
        unsafe {
            mtl_desc.setWidth(desc.extent_px.width as usize);
            mtl_desc.setHeight(desc.extent_px.height as usize);
            mtl_desc.setDepth(1);
            mtl_desc.setMipmapLevelCount(desc.mip_levels.max(1) as usize);
            mtl_desc.setSampleCount(desc.samples.max(1) as usize);
            mtl_desc.setArrayLength(desc.array_layers.max(1) as usize);
        }

        let mut usage = MTLTextureUsage::empty();
        if desc.usage.contains(TextureUsage::SAMPLED) {
            usage |= MTLTextureUsage::ShaderRead;
        }
        if desc.usage.contains(TextureUsage::RENDER_TARGET) {
            usage |= MTLTextureUsage::RenderTarget;
        }
        if desc.usage.contains(TextureUsage::STORAGE_WRITE) {
            usage |= MTLTextureUsage::ShaderWrite;
        }
        mtl_desc.setUsage(usage);

        let use_memoryless = desc.memoryless_allowed
            && desc.usage == TextureUsage::RENDER_TARGET
            && !cpu_readable
            && self.unified_memory;
        let storage = if use_memoryless {
            MTLStorageMode::Memoryless
        } else if cpu_readable && desc.samples <= 1 {
            MTLStorageMode::Shared
        } else {
            MTLStorageMode::Private
        };
        mtl_desc.setStorageMode(storage);

        let texture = match self.device.newTextureWithDescriptor(&mtl_desc) {
            Some(tex) => tex,
            None => {
                let _ = self.registry.release_texture(tex_id);
                return Err(GpuError::Backend(
                    "newTextureWithDescriptor returned nil".into(),
                ));
            }
        };

        self.textures
            .insert(tex_id.slot, MetalTextureObject { texture });
        Ok((tex_id, view_id))
    }

    /// Imports an externally owned Metal texture into this device's registry under an explicit `SampleLeaseId`.
    pub fn import_external_mtl_texture(
        &mut self,
        texture: Retained<ProtocolObject<dyn MTLTexture>>,
        desc: TextureDesc,
    ) -> Result<(TextureViewId, SampleLeaseId), GpuError> {
        self.check_operational()?;
        let source_device = DeviceId(texture.device().registryID());
        if source_device != self.device_id {
            return Err(GpuError::DeviceMismatch {
                expected: self.device_id,
                got: source_device,
            });
        }
        ResourceRegistry::validate_texture_desc(desc)?;
        if texture.width() != desc.extent_px.width as usize
            || texture.height() != desc.extent_px.height as usize
        {
            return Err(GpuError::Backend(format!(
                "imported MTLTexture extent {}x{} != descriptor {}x{}",
                texture.width(),
                texture.height(),
                desc.extent_px.width,
                desc.extent_px.height
            )));
        }
        if texture.sampleCount() != desc.samples.max(1) as usize {
            return Err(GpuError::InvalidSampleCount(texture.sampleCount() as u8));
        }
        if texture.pixelFormat() != to_mtl_pixel_format(desc.format) {
            return Err(GpuError::Backend(format!(
                "imported MTLTexture pixelFormat {:?} != expected {:?}",
                texture.pixelFormat(),
                to_mtl_pixel_format(desc.format)
            )));
        }
        if !texture.usage().contains(MTLTextureUsage::ShaderRead) {
            return Err(GpuError::MissingUsage {
                required: TextureUsage::SAMPLED.0,
                actual: 0,
            });
        }

        let (view_id, lease_id) = self.registry.import_external_texture(source_device, desc)?;
        self.textures
            .insert(view_id.slot, MetalTextureObject { texture });
        Ok((view_id, lease_id))
    }

    /// Releases an imported external texture lease, deferring drop of the `MTLTexture` reference
    /// until all committed GPU reader submissions have completed.
    pub fn release_external_lease(&mut self, lease: SampleLeaseId) -> Result<(), GpuError> {
        let (rec, tex_meta) = self.registry.release_external_lease(lease)?;
        let mut ticket = rec.retirement_ticket(&self.ring);
        if let Some(m) = tex_meta {
            let mt = m.retirement_ticket(&self.ring);
            ticket.committed_serial = ticket.committed_serial.max(mt.committed_serial);
            if ticket.pending_tx.is_none() {
                ticket.pending_tx = mt.pending_tx;
            }
        }
        if let Some(obj) = self.textures.remove(&rec.view.slot) {
            let guard = SendRetainedTexture(obj.texture);
            self.ring.defer_retire_ticket(ticket, move || {
                drop(guard);
            });
        }
        Ok(())
    }

    /// Creates a 2D Metal texture view targeting a specific mip level and slice (array layer or cube face).
    pub fn create_texture_mip_view(
        &self,
        id: TextureId,
        mip_level: u32,
        slice: u32,
    ) -> Result<Retained<ProtocolObject<dyn MTLTexture>>, GpuError> {
        let meta = self
            .registry
            .validate_texture(id, TextureUsage::default(), None)?;
        let mips = meta.desc_ex.mip_levels.max(1);
        if mip_level >= mips {
            return Err(GpuError::Backend(format!(
                "mip_level {mip_level} out of range (mip_levels={mips})"
            )));
        }
        let total_slices = if meta.desc_ex.is_cube {
            6u32.saturating_mul(meta.desc_ex.array_layers.max(1))
        } else {
            meta.desc_ex.array_layers.max(1)
        };
        if slice >= total_slices {
            return Err(GpuError::Backend(format!(
                "slice {slice} out of range (total_slices={total_slices})"
            )));
        }
        let obj = self.textures.get(&id.slot).ok_or(GpuError::InvalidHandle {
            kind: "MTLTexture",
            slot: id.slot,
        })?;
        self.registry.record_texture_access_in_ring(id, &self.ring);
        let view_type = if meta.desc_ex.samples > 1 {
            MTLTextureType::Type2DMultisample
        } else {
            MTLTextureType::Type2D
        };
        let level_range = NSRange::new(mip_level as usize, 1);
        let slice_range = NSRange::new(slice as usize, 1);
        unsafe {
            obj.texture
                .newTextureViewWithPixelFormat_textureType_levels_slices(
                    to_mtl_pixel_format(meta.desc_ex.format),
                    view_type,
                    level_range,
                    slice_range,
                )
        }
        .ok_or_else(|| {
            GpuError::Backend(
                "newTextureViewWithPixelFormat_textureType_levels_slices returned nil".into(),
            )
        })
    }

    pub fn mtl_texture(&self, id: TextureId) -> Result<&ProtocolObject<dyn MTLTexture>, GpuError> {
        self.registry
            .validate_texture(id, TextureUsage::default(), None)?;
        self.registry.record_texture_access_in_ring(id, &self.ring);
        self.textures
            .get(&id.slot)
            .map(|t| t.texture.as_ref())
            .ok_or(GpuError::InvalidHandle {
                kind: "MTLTexture",
                slot: id.slot,
            })
    }

    pub fn mtl_texture_for_view(
        &self,
        view: TextureViewId,
        required_usage: TextureUsage,
    ) -> Result<&ProtocolObject<dyn MTLTexture>, GpuError> {
        self.registry.validate_view(view, required_usage, None)?;
        self.registry.record_view_access_in_ring(view, &self.ring);
        self.textures
            .get(&view.slot)
            .map(|t| t.texture.as_ref())
            .ok_or(GpuError::InvalidHandle {
                kind: "MTLTextureView",
                slot: view.slot,
            })
    }

    pub fn destroy_texture_deferred(&mut self, id: TextureId) -> Result<(), GpuError> {
        let meta = self.registry.release_texture(id)?;
        let ticket = meta.retirement_ticket(&self.ring);
        if let Some(obj) = self.textures.remove(&id.slot) {
            let guard = SendRetainedTexture(obj.texture);
            self.ring.defer_retire_ticket(ticket, move || {
                drop(guard);
            });
        }
        Ok(())
    }

    pub fn create_buffer(
        &mut self,
        size_bytes: usize,
        usage: BufferUsage,
    ) -> Result<BufferId, GpuError> {
        self.check_operational()?;
        let id = self.registry.allocate_buffer(size_bytes, usage)?;
        let aligned = size_bytes.max(16);
        let buffer = match self
            .device
            .newBufferWithLength_options(aligned, MTLResourceOptions::StorageModeShared)
        {
            Some(b) => b,
            None => {
                let _ = self.registry.release_buffer(id);
                return Err(GpuError::Backend("newBufferWithLength returned nil".into()));
            }
        };
        self.buffers.insert(
            id.slot,
            MetalBufferObject {
                buffer,
                logical_size_bytes: size_bytes,
                is_private: false,
            },
        );
        Ok(id)
    }

    /// Creates a GPU-private (`StorageModePrivate`) buffer for static/dynamic 3D mesh streams & indices (§4.1).
    pub fn create_buffer_private(
        &mut self,
        size_bytes: usize,
        usage: BufferUsage,
    ) -> Result<BufferId, GpuError> {
        self.check_operational()?;
        let id = self.registry.allocate_buffer(size_bytes, usage)?;
        let aligned = size_bytes.max(16);
        let buffer = match self
            .device
            .newBufferWithLength_options(aligned, MTLResourceOptions::StorageModePrivate)
        {
            Some(b) => b,
            None => {
                let _ = self.registry.release_buffer(id);
                return Err(GpuError::Backend(
                    "newBufferWithLength(StorageModePrivate) returned nil".into(),
                ));
            }
        };
        self.buffers.insert(
            id.slot,
            MetalBufferObject {
                buffer,
                logical_size_bytes: size_bytes,
                is_private: true,
            },
        );
        Ok(id)
    }

    /// Performs a direct CPU write to an idle `StorageModeShared` buffer, rejecting writes
    /// when the buffer is referenced by an active encoded transaction or an in-flight GPU submission.
    pub fn write_buffer(
        &mut self,
        id: BufferId,
        offset: usize,
        bytes: &[u8],
    ) -> Result<(), GpuError> {
        self.check_operational()?;
        self.registry.validate_buffer(id, BufferUsage::default())?;
        let obj = self.buffers.get(&id.slot).ok_or(GpuError::InvalidHandle {
            kind: "MTLBuffer",
            slot: id.slot,
        })?;
        if obj.is_private {
            return Err(GpuError::Backend(
                "cannot CPU-write a StorageModePrivate buffer; use encode_buffer_upload".into(),
            ));
        }
        if !self.registry.is_buffer_idle(id, &self.ring) {
            return Err(GpuError::ResourceInUse {
                kind: "BufferId",
                slot: id.slot,
            });
        }
        let end = offset
            .checked_add(bytes.len())
            .ok_or_else(|| GpuError::Backend("write_buffer offset + len overflow".into()))?;
        if end > obj.logical_size_bytes {
            return Err(GpuError::Backend(format!(
                "write_buffer overflow: {} + {} > {}",
                offset,
                bytes.len(),
                obj.logical_size_bytes
            )));
        }
        if !bytes.is_empty() {
            let dst = obj.buffer.contents().as_ptr() as *mut u8;
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst.add(offset), bytes.len());
            }
        }
        Ok(())
    }

    pub fn mtl_buffer(&self, id: BufferId) -> Result<&ProtocolObject<dyn MTLBuffer>, GpuError> {
        self.registry.validate_buffer(id, BufferUsage::default())?;
        self.registry.record_buffer_access_in_ring(id, &self.ring);
        self.buffers
            .get(&id.slot)
            .map(|b| b.buffer.as_ref())
            .ok_or(GpuError::InvalidHandle {
                kind: "MTLBuffer",
                slot: id.slot,
            })
    }

    pub fn destroy_buffer_deferred(&mut self, id: BufferId) -> Result<(), GpuError> {
        let meta = self.registry.release_buffer(id)?;
        let ticket = meta.retirement_ticket(&self.ring);
        if let Some(obj) = self.buffers.remove(&id.slot) {
            let guard = SendRetainedBuffer(obj.buffer);
            self.ring.defer_retire_ticket(ticket, move || {
                drop(guard);
            });
        }
        Ok(())
    }

    /// Compiles a Metal library from prebuilt `.metallib` bytecode (§4.3).
    pub fn load_metallib_bytes(
        &self,
        bytes: &[u8],
    ) -> Result<Retained<ProtocolObject<dyn MTLLibrary>>, GpuError> {
        self.check_operational()?;
        let data = DispatchData::from_bytes(bytes);
        self.device
            .newLibraryWithData_error(&data)
            .map_err(|e| GpuError::Backend(format!("newLibraryWithData failed: {e}")))
    }

    /// Compiles a Metal library from MSL source text (used for M0 validation / test shaders).
    pub fn compile_msl_source(
        &self,
        source: &str,
    ) -> Result<Retained<ProtocolObject<dyn MTLLibrary>>, GpuError> {
        self.check_operational()?;
        let ns = NSString::from_str(source);
        self.device
            .newLibraryWithSource_options_error(&ns, None)
            .map_err(|e| GpuError::Backend(format!("MSL compile error: {e}")))
    }

    /// Validates a slice of `ViewportSource` entries before composition against queue, ring, and external leases.
    pub fn validate_viewports(
        &mut self,
        viewports: &[ViewportSource],
        serial: SubmissionSerial,
    ) -> Result<(), GpuError> {
        for vp in viewports {
            self.registry.validate_viewport_source_in_ring(
                vp,
                self.queue_id,
                serial,
                &self.ring,
            )?;
        }
        Ok(())
    }
}

pub(super) fn create_sampler(
    device: &ProtocolObject<dyn MTLDevice>,
    linear: bool,
) -> Result<Retained<ProtocolObject<dyn MTLSamplerState>>, GpuError> {
    let desc = MTLSamplerDescriptor::new();
    let filter = if linear {
        MTLSamplerMinMagFilter::Linear
    } else {
        MTLSamplerMinMagFilter::Nearest
    };
    desc.setMinFilter(filter);
    desc.setMagFilter(filter);
    desc.setSAddressMode(MTLSamplerAddressMode::ClampToEdge);
    desc.setTAddressMode(MTLSamplerAddressMode::ClampToEdge);
    device
        .newSamplerStateWithDescriptor(&desc)
        .ok_or_else(|| GpuError::Backend("newSamplerStateWithDescriptor returned nil".into()))
}
