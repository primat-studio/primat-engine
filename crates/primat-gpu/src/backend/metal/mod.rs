mod readback;
mod resources;
mod staging;
mod surface;
mod timing;
mod transaction;

use std::any::Any;
use std::collections::HashMap;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLClearColor, MTLCommandBuffer, MTLCommandQueue, MTLCounterSet, MTLCreateSystemDefaultDevice,
    MTLDevice, MTLLoadAction, MTLPixelFormat, MTLRenderPassDescriptor, MTLSamplerState,
    MTLStoreAction, MTLTexture,
};

pub use crate::backend::{CompletionWakeup, PassTimingSupport};
use crate::device::{DeviceCapabilities, GpuBackendKind, GpuDevice, GpuFrameContext};
use crate::frame::{FRAME_SLOT_COUNT, FrameSlotRing, LinearClearColor};
use crate::registry::ResourceRegistry;
use crate::resource::{
    BufferId, BufferUsage, CacheBudgetTracker, DeviceId, Extent2D, GpuError, GpuMemoryStats,
    ProfilingLevel, QueueId, SampleLeaseId, SubmissionSerial, SurfaceId, SurfaceInfo, TextureDesc,
    TextureDescEx, TextureFormat, TextureId, TextureViewId, ViewportSource,
};

use self::resources::{MetalBufferObject, MetalTextureObject, create_sampler};
use self::surface::MetalSurfaceObject;
use self::timing::probe_pass_timing_support;

pub use self::staging::UploadEncoder;
pub use self::surface::SurfaceFrame;
pub use self::transaction::FrameTransaction;

/// Downcasts a backend-independent `GpuDevice` reference to `MetalGpu`, returning
/// `GpuError::UnsupportedBackend` if the active device uses a different backend.
#[inline]
pub fn downcast_metal_gpu(gpu: &dyn GpuDevice) -> Result<&MetalGpu, GpuError> {
    gpu.as_any().downcast_ref::<MetalGpu>().ok_or_else(|| {
        GpuError::UnsupportedBackend(format!(
            "expected Metal GPU device, got {:?}",
            gpu.backend_kind()
        ))
    })
}

/// Downcasts a mutable backend-independent `GpuDevice` reference to `MetalGpu`, returning
/// `GpuError::UnsupportedBackend` if the active device uses a different backend.
#[inline]
pub fn downcast_metal_gpu_mut(gpu: &mut dyn GpuDevice) -> Result<&mut MetalGpu, GpuError> {
    let kind = gpu.backend_kind();
    gpu.as_any_mut().downcast_mut::<MetalGpu>().ok_or_else(|| {
        GpuError::UnsupportedBackend(format!("expected Metal GPU device, got {:?}", kind))
    })
}

/// Downcasts a backend-independent `GpuFrameContext` reference to `FrameTransaction`, returning
/// `GpuError::UnsupportedBackend` if the active frame context uses a different backend.
#[inline]
pub fn downcast_metal_frame(frame: &dyn GpuFrameContext) -> Result<&FrameTransaction, GpuError> {
    frame
        .as_any()
        .downcast_ref::<FrameTransaction>()
        .ok_or_else(|| {
            GpuError::UnsupportedBackend(format!(
                "expected Metal FrameTransaction, got {:?}",
                frame.backend_kind()
            ))
        })
}

#[inline]
pub fn downcast_native_gpu(gpu: &dyn GpuDevice) -> Result<&MetalGpu, GpuError> {
    downcast_metal_gpu(gpu)
}

#[inline]
pub fn downcast_native_gpu_mut(gpu: &mut dyn GpuDevice) -> Result<&mut MetalGpu, GpuError> {
    downcast_metal_gpu_mut(gpu)
}

#[inline]
pub fn downcast_native_frame(frame: &dyn GpuFrameContext) -> Result<&FrameTransaction, GpuError> {
    downcast_metal_frame(frame)
}

/// Native macOS Metal GPU backend (`objc2-metal 0.3` / `CAMetalLayer`).
///
/// Owns the single shared physical Metal device and graphics command queue for 3D (`primat-render3d`)
/// and 2D (`primat-render2d`), 2-frame-slot staging rings, completion-serial retirement, and GPU execution timing.
pub struct MetalGpu {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    queue_id: QueueId,
    device_id: DeviceId,
    device_name: String,
    unified_memory: bool,
    registry: ResourceRegistry,
    ring: FrameSlotRing,
    surfaces: HashMap<SurfaceId, MetalSurfaceObject>,
    next_surface_id: u32,
    textures: HashMap<u32, MetalTextureObject>,
    buffers: HashMap<u32, MetalBufferObject>,
    staging_rings:
        [Option<Retained<objc2::runtime::ProtocolObject<dyn objc2_metal::MTLBuffer>>>;
            FRAME_SLOT_COUNT],
    staging_caps: [usize; FRAME_SLOT_COUNT],
    staging_offsets: [usize; FRAME_SLOT_COUNT],
    staging_replaced_in_tx: [bool; FRAME_SLOT_COUNT],
    last_slot_cmd_buffers:
        [Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>>; FRAME_SLOT_COUNT],
    linear_sampler: Retained<ProtocolObject<dyn MTLSamplerState>>,
    nearest_sampler: Retained<ProtocolObject<dyn MTLSamplerState>>,
    pass_timing_support: PassTimingSupport,
    timestamp_counter_set: Option<Retained<ProtocolObject<dyn MTLCounterSet>>>,
    profiling_level: ProfilingLevel,
    timestamp_calibration: Option<(u64, u64)>,
    gpu_ticks_to_ms_scale: f64,
    blit_encoder_count: u64,
    pub cache_budget: CacheBudgetTracker,
    wakeup: Option<CompletionWakeup>,
    pub device_lost: bool,
}

impl MetalGpu {
    /// Creates a Metal GPU instance on the macOS default device.
    pub fn create_system_default() -> Result<Self, GpuError> {
        let device = MTLCreateSystemDefaultDevice()
            .ok_or_else(|| GpuError::Backend("MTLCreateSystemDefaultDevice returned nil".into()))?;
        Self::from_retained_device(device)
    }

    fn from_retained_device(
        device: Retained<ProtocolObject<dyn MTLDevice>>,
    ) -> Result<Self, GpuError> {
        let queue = device
            .newCommandQueue()
            .ok_or_else(|| GpuError::Backend("failed to create MTLCommandQueue".into()))?;
        let queue_id = QueueId::allocate();
        let device_id = DeviceId(device.registryID());
        let device_name = device.name().to_string();
        let unified_memory = device.hasUnifiedMemory();

        let linear_sampler = create_sampler(&device, true)?;
        let nearest_sampler = create_sampler(&device, false)?;
        let (pass_timing_support, timestamp_counter_set) = probe_pass_timing_support(&device);

        Ok(Self {
            device,
            queue,
            queue_id,
            device_id,
            device_name,
            unified_memory,
            registry: ResourceRegistry::new(device_id),
            ring: FrameSlotRing::new(),
            surfaces: HashMap::new(),
            next_surface_id: 1,
            textures: HashMap::new(),
            buffers: HashMap::new(),
            staging_rings: [None, None],
            staging_caps: [0; FRAME_SLOT_COUNT],
            staging_offsets: [0; FRAME_SLOT_COUNT],
            staging_replaced_in_tx: [false; FRAME_SLOT_COUNT],
            last_slot_cmd_buffers: [None, None],
            linear_sampler,
            nearest_sampler,
            pass_timing_support,
            timestamp_counter_set,
            profiling_level: ProfilingLevel::Off,
            timestamp_calibration: None,
            gpu_ticks_to_ms_scale: 1e-6,
            blit_encoder_count: 0,
            cache_budget: CacheBudgetTracker::default(),
            wakeup: None,
            device_lost: false,
        })
    }

    pub fn set_completion_wakeup(&mut self, wakeup: CompletionWakeup) {
        self.wakeup = Some(wakeup);
    }

    /// Reports combined theoretical registry memory and live Metal hardware allocation stats (§4.1).
    pub fn memory_stats(&self) -> GpuMemoryStats {
        let metal_allocated_bytes = self.device.currentAllocatedSize() as u64;
        let recommended_working_set_bytes = self.device.recommendedMaxWorkingSetSize();
        let budget_3d_bytes = if recommended_working_set_bytes > 0 {
            (1280u64 * 1024 * 1024).min(recommended_working_set_bytes / 8)
        } else {
            512u64 * 1024 * 1024
        };
        GpuMemoryStats {
            theoretical_texture_bytes: self.registry.total_texture_bytes(),
            theoretical_buffer_bytes: self.registry.total_buffer_bytes(),
            metal_allocated_bytes,
            recommended_working_set_bytes,
            budget_3d_bytes,
        }
    }

    #[inline]
    pub fn mtl_device(&self) -> &ProtocolObject<dyn MTLDevice> {
        &self.device
    }

    #[inline]
    pub fn mtl_queue(&self) -> &ProtocolObject<dyn MTLCommandQueue> {
        &self.queue
    }

    #[inline]
    pub fn linear_sampler(&self) -> &ProtocolObject<dyn MTLSamplerState> {
        &self.linear_sampler
    }

    #[inline]
    pub fn nearest_sampler(&self) -> &ProtocolObject<dyn MTLSamplerState> {
        &self.nearest_sampler
    }

    #[inline]
    pub fn device_id(&self) -> DeviceId {
        self.device_id
    }

    #[inline]
    pub fn queue_id(&self) -> QueueId {
        self.queue_id
    }

    #[inline]
    pub fn is_device_lost(&self) -> bool {
        self.device_lost || self.ring.async_device_lost_reason().is_some()
    }

    pub(super) fn check_operational(&self) -> Result<(), GpuError> {
        if self.device_lost {
            return Err(GpuError::DeviceLost("Metal device lost".into()));
        }
        if let Some(reason) = self.ring.async_device_lost_reason() {
            return Err(GpuError::DeviceLost(reason));
        }
        Ok(())
    }

    #[inline]
    pub fn is_texture_idle(&self, id: TextureId) -> bool {
        self.registry.is_texture_idle(id, &self.ring)
    }

    #[inline]
    pub fn is_buffer_idle(&self, id: BufferId) -> bool {
        self.registry.is_buffer_idle(id, &self.ring)
    }

    #[inline]
    pub fn registry(&self) -> &ResourceRegistry {
        &self.registry
    }

    #[inline]
    pub fn registry_mut(&mut self) -> &mut ResourceRegistry {
        &mut self.registry
    }

    #[inline]
    pub fn ring(&self) -> &FrameSlotRing {
        &self.ring
    }

    #[inline]
    pub fn ring_mut(&mut self) -> &mut FrameSlotRing {
        &mut self.ring
    }

    pub fn capabilities(&self) -> DeviceCapabilities {
        DeviceCapabilities {
            backend: GpuBackendKind::Metal,
            device_id: self.device_id,
            device_name: self.device_name.clone(),
            unified_memory: self.unified_memory,
            max_texture_dim: 16384,
            supports_msaa_4x: self.device.supportsTextureSampleCount(4),
            preferred_surface_format: TextureFormat::Bgra8UnormSrgb,
        }
    }

    /// Simulates a GPU device-loss event so error handling & recovery paths can be verified (§4.3, §8.1).
    pub fn simulate_device_loss(&mut self) {
        self.device_lost = true;
    }

    /// Recovers from a lost GPU device by acquiring an operational `MTLDevice`, draining old work,
    /// recreating the `MTLCommandQueue` and samplers, invalidating all pre-loss resource handles,
    /// resetting ring/staging/cache-budget state, and clearing `device_lost` (§4.3).
    pub fn recover_device(&mut self) -> Result<(), GpuError> {
        use objc2_metal::MTLCommandBufferStatus;

        for slot_cb in &mut self.last_slot_cmd_buffers {
            if let Some(cb) = slot_cb.take() {
                let st = cb.status();
                if st == MTLCommandBufferStatus::Committed
                    || st == MTLCommandBufferStatus::Scheduled
                {
                    cb.waitUntilCompleted();
                }
            }
        }
        let new_device = MTLCreateSystemDefaultDevice().ok_or_else(|| {
            GpuError::DeviceLost("no operational Metal device available for recovery".into())
        })?;
        let new_queue = new_device.newCommandQueue().ok_or_else(|| {
            GpuError::DeviceLost(
                "failed creating MTLCommandQueue on recovered Metal device".into(),
            )
        })?;
        let linear_sampler = create_sampler(&new_device, true)?;
        let nearest_sampler = create_sampler(&new_device, false)?;
        let (pass_timing_support, timestamp_counter_set) = probe_pass_timing_support(&new_device);
        let new_device_id = DeviceId(new_device.registryID());

        self.ring.reset_after_device_recovery();
        self.registry.reset_for_device_recovery(new_device_id);
        self.textures.clear();
        self.buffers.clear();
        self.cache_budget.clear();
        for slot in 0..FRAME_SLOT_COUNT {
            self.staging_rings[slot] = None;
            self.staging_caps[slot] = 0;
            self.staging_offsets[slot] = 0;
            self.staging_replaced_in_tx[slot] = false;
        }
        for surf in self.surfaces.values_mut() {
            surf.layer.setDevice(Some(&new_device));
            surf.state.needs_reconfigure = true;
        }

        self.device_name = new_device.name().to_string();
        self.unified_memory = new_device.hasUnifiedMemory();
        self.device = new_device;
        self.device_id = new_device_id;
        self.queue = new_queue;
        self.queue_id = QueueId::allocate();
        self.linear_sampler = linear_sampler;
        self.nearest_sampler = nearest_sampler;
        self.pass_timing_support = pass_timing_support;
        self.timestamp_counter_set = timestamp_counter_set;
        self.timestamp_calibration = None;
        self.gpu_ticks_to_ms_scale = 1e-6;
        self.device_lost = false;
        Ok(())
    }
}

pub fn to_mtl_pixel_format(format: TextureFormat) -> MTLPixelFormat {
    match format {
        TextureFormat::R8Unorm => MTLPixelFormat::R8Unorm,
        TextureFormat::Rgba8Unorm => MTLPixelFormat::RGBA8Unorm,
        TextureFormat::Rgba8UnormSrgb => MTLPixelFormat::RGBA8Unorm_sRGB,
        TextureFormat::Bgra8Unorm => MTLPixelFormat::BGRA8Unorm,
        TextureFormat::Bgra8UnormSrgb => MTLPixelFormat::BGRA8Unorm_sRGB,
        TextureFormat::Depth32Float => MTLPixelFormat::Depth32Float,
        TextureFormat::Rgba16Float => MTLPixelFormat::RGBA16Float,
        TextureFormat::Rg16Float => MTLPixelFormat::RG16Float,
        TextureFormat::R32Float => MTLPixelFormat::R32Float,
        TextureFormat::R16Uint => MTLPixelFormat::R16Uint,
    }
}

pub fn make_clear_render_pass(
    target: &ProtocolObject<dyn MTLTexture>,
    clear: LinearClearColor,
) -> Retained<MTLRenderPassDescriptor> {
    let rpd = MTLRenderPassDescriptor::new();
    let att = unsafe { rpd.colorAttachments().objectAtIndexedSubscript(0) };
    att.setTexture(Some(target));
    att.setLoadAction(MTLLoadAction::Clear);
    att.setStoreAction(MTLStoreAction::Store);
    att.setClearColor(MTLClearColor {
        red: clear.r as f64,
        green: clear.g as f64,
        blue: clear.b as f64,
        alpha: clear.a as f64,
    });
    rpd
}

impl GpuDevice for MetalGpu {
    #[inline]
    fn backend_kind(&self) -> GpuBackendKind {
        GpuBackendKind::Metal
    }

    #[inline]
    fn device_id(&self) -> DeviceId {
        self.device_id
    }

    #[inline]
    fn queue_id(&self) -> QueueId {
        self.queue_id
    }

    #[inline]
    fn is_device_lost(&self) -> bool {
        self.is_device_lost()
    }

    fn capabilities(&self) -> DeviceCapabilities {
        self.capabilities()
    }

    fn memory_stats(&self) -> GpuMemoryStats {
        self.memory_stats()
    }

    #[inline]
    fn profiling_level(&self) -> ProfilingLevel {
        self.profiling_level
    }

    fn set_profiling_level(&mut self, level: ProfilingLevel) {
        MetalGpu::set_profiling_level(self, level);
    }

    #[inline]
    fn registry(&self) -> &ResourceRegistry {
        &self.registry
    }

    #[inline]
    fn cache_budget(&self) -> &CacheBudgetTracker {
        &self.cache_budget
    }

    #[inline]
    fn cache_budget_mut(&mut self) -> &mut CacheBudgetTracker {
        &mut self.cache_budget
    }

    #[inline]
    fn completed_serial(&self) -> SubmissionSerial {
        self.ring.completed_serial()
    }

    #[inline]
    fn last_submitted_serial(&self) -> SubmissionSerial {
        self.ring.last_submitted_serial()
    }

    #[inline]
    fn collect_completed_retirements(&mut self) -> usize {
        self.ring.collect_completed_retirements()
    }

    fn create_texture(
        &mut self,
        desc: TextureDesc,
        cpu_readable: bool,
    ) -> Result<(TextureId, TextureViewId), GpuError> {
        self.create_texture(desc, cpu_readable)
    }

    fn create_texture_ex(
        &mut self,
        desc: TextureDescEx,
        cpu_readable: bool,
    ) -> Result<(TextureId, TextureViewId), GpuError> {
        self.create_texture_ex(desc, cpu_readable)
    }

    fn destroy_texture_deferred(&mut self, id: TextureId) -> Result<(), GpuError> {
        self.destroy_texture_deferred(id)
    }

    fn release_external_lease(&mut self, lease: SampleLeaseId) -> Result<(), GpuError> {
        self.release_external_lease(lease)
    }

    fn create_buffer(&mut self, size_bytes: usize, usage: BufferUsage) -> Result<BufferId, GpuError> {
        self.create_buffer(size_bytes, usage)
    }

    fn write_buffer(&mut self, id: BufferId, offset: usize, bytes: &[u8]) -> Result<(), GpuError> {
        MetalGpu::write_buffer(self, id, offset, bytes)
    }

    fn destroy_buffer_deferred(&mut self, id: BufferId) -> Result<(), GpuError> {
        self.destroy_buffer_deferred(id)
    }

    fn resize_surface(
        &mut self,
        id: SurfaceId,
        extent_px: Extent2D,
        scale_factor: f64,
    ) -> Result<Option<u32>, GpuError> {
        self.resize_surface(id, extent_px, scale_factor)
    }

    fn set_surface_visible(&mut self, id: SurfaceId, visible: bool) -> Result<(), GpuError> {
        self.set_surface_visible(id, visible)
    }

    fn surface_info(&self, id: SurfaceId) -> Option<SurfaceInfo> {
        self.surface_info(id)
    }

    fn destroy_surface(&mut self, id: SurfaceId) {
        self.destroy_surface(id);
    }

    fn validate_viewport_source(
        &mut self,
        src: &ViewportSource,
        consumer_serial: SubmissionSerial,
    ) -> Result<(), GpuError> {
        self.registry.validate_viewport_source_in_ring(
            src,
            self.queue_id,
            consumer_serial,
            &self.ring,
        )?;
        Ok(())
    }

    #[inline]
    fn as_any(&self) -> &dyn Any {
        self
    }

    #[inline]
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    #[inline]
    fn into_any(self: Box<Self>) -> Box<dyn Any> {
        self
    }
}
