mod loader;
mod readback;
mod resources;
mod staging;
mod surface;
mod timing;
mod transaction;

use std::any::Any;
use std::collections::HashMap;
use std::sync::Arc;

use ash::vk;

pub use crate::backend::{CompletionWakeup, PassTimingSupport};
use crate::device::{DeviceCapabilities, GpuBackendKind, GpuDevice, GpuFrameContext};
use crate::frame::{FRAME_SLOT_COUNT, FrameSlotRing};
use crate::registry::ResourceRegistry;
use crate::resource::{
    BufferId, BufferUsage, CacheBudgetTracker, DeviceId, Extent2D, GpuError, GpuMemoryStats,
    ProfilingLevel, QueueId, SampleLeaseId, SubmissionSerial, SurfaceId, SurfaceInfo, TextureDesc,
    TextureDescEx, TextureFormat, TextureId, TextureViewId, ViewportSource,
};

use self::loader::VulkanDeviceCore;
use self::resources::{VulkanBufferObject, VulkanTextureObject};
use self::staging::StagingRingBuffer;
use self::surface::VulkanSurfaceObject;
use self::timing::probe_pass_timing_support;
use self::transaction::CompletionWorker;

pub use self::resources::{VkBufferInfo, VkImageInfo, VkViewInfo};
pub use self::staging::UploadEncoder;
pub use self::surface::SurfaceFrame;
pub use self::timing::VulkanTimestampPool;
pub use self::transaction::FrameTransaction;

/// Downcasts a backend-independent `GpuDevice` reference to `VulkanGpu`, returning
/// `GpuError::UnsupportedBackend` if the active device uses a different backend.
#[inline]
pub fn downcast_vulkan_gpu(gpu: &dyn GpuDevice) -> Result<&VulkanGpu, GpuError> {
    gpu.as_any().downcast_ref::<VulkanGpu>().ok_or_else(|| {
        GpuError::UnsupportedBackend(format!(
            "expected Vulkan GPU device, got {:?}",
            gpu.backend_kind()
        ))
    })
}

/// Downcasts a mutable backend-independent `GpuDevice` reference to `VulkanGpu`, returning
/// `GpuError::UnsupportedBackend` if the active device uses a different backend.
#[inline]
pub fn downcast_vulkan_gpu_mut(gpu: &mut dyn GpuDevice) -> Result<&mut VulkanGpu, GpuError> {
    let kind = gpu.backend_kind();
    gpu.as_any_mut().downcast_mut::<VulkanGpu>().ok_or_else(|| {
        GpuError::UnsupportedBackend(format!("expected Vulkan GPU device, got {:?}", kind))
    })
}

/// Downcasts a backend-independent `GpuFrameContext` reference to `FrameTransaction`, returning
/// `GpuError::UnsupportedBackend` if the active frame context uses a different backend.
#[inline]
pub fn downcast_vulkan_frame(frame: &dyn GpuFrameContext) -> Result<&FrameTransaction, GpuError> {
    frame
        .as_any()
        .downcast_ref::<FrameTransaction>()
        .ok_or_else(|| {
            GpuError::UnsupportedBackend(format!(
                "expected Vulkan FrameTransaction, got {:?}",
                frame.backend_kind()
            ))
        })
}

#[inline]
pub fn downcast_native_gpu(gpu: &dyn GpuDevice) -> Result<&VulkanGpu, GpuError> {
    downcast_vulkan_gpu(gpu)
}

#[inline]
pub fn downcast_native_gpu_mut(gpu: &mut dyn GpuDevice) -> Result<&mut VulkanGpu, GpuError> {
    downcast_vulkan_gpu_mut(gpu)
}

#[inline]
pub fn downcast_native_frame(frame: &dyn GpuFrameContext) -> Result<&FrameTransaction, GpuError> {
    downcast_vulkan_frame(frame)
}

/// Production Vulkan 1.3 / 1.4 GPU backend (`ash 0.38` + `libloading 0.8` dynamic loader).
///
/// Owns the single shared physical/logical Vulkan device and graphics+compute queue for 3D (`primat-render3d`)
/// and 2D (`primat-render2d`), 2-frame-slot command pools & staging rings, async fence completion worker,
/// per-subresource `VkImageLayout` tracking, and hardware timestamp queries.
pub struct VulkanGpu {
    core: Arc<VulkanDeviceCore>,
    queue_id: QueueId,
    device_id: DeviceId,
    registry: ResourceRegistry,
    ring: FrameSlotRing,
    completion_worker: CompletionWorker,
    slot_cmd_pools: [vk::CommandPool; FRAME_SLOT_COUNT],
    slot_cmd_buffers: [vk::CommandBuffer; FRAME_SLOT_COUNT],
    slot_fences: [vk::Fence; FRAME_SLOT_COUNT],
    slot_async_serials: [SubmissionSerial; FRAME_SLOT_COUNT],
    frame_timestamp_pool: vk::QueryPool,
    surfaces: HashMap<SurfaceId, VulkanSurfaceObject>,
    next_surface_id: u32,
    textures: HashMap<u32, VulkanTextureObject>,
    buffers: HashMap<u32, VulkanBufferObject>,
    staging_rings: [Option<StagingRingBuffer>; FRAME_SLOT_COUNT],
    staging_caps: [usize; FRAME_SLOT_COUNT],
    staging_offsets: [usize; FRAME_SLOT_COUNT],
    staging_replaced_in_tx: [bool; FRAME_SLOT_COUNT],
    linear_clamp_sampler: vk::Sampler,
    linear_repeat_sampler: vk::Sampler,
    nearest_sampler: vk::Sampler,
    shadow_cmp_sampler: vk::Sampler,
    pass_timing_support: PassTimingSupport,
    profiling_level: ProfilingLevel,
    gpu_ticks_to_ms_scale: f64,
    blit_encoder_count: u64,
    pub cache_budget: CacheBudgetTracker,
    wakeup: Option<CompletionWakeup>,
    pub device_lost: bool,
}

impl VulkanGpu {
    /// Dynamically loads Vulkan and creates a production `VulkanGpu` on the best available device.
    pub fn create_system_default() -> Result<Self, GpuError> {
        let core = VulkanDeviceCore::load_system_default()?;
        Self::from_core(core)
    }

    fn from_core(core: Arc<VulkanDeviceCore>) -> Result<Self, GpuError> {
        let queue_id = QueueId::allocate();
        let device_id = core.device_id;
        let ring = FrameSlotRing::new();
        let (
            slot_cmd_pools,
            slot_cmd_buffers,
            slot_fences,
            frame_timestamp_pool,
            linear_clamp_sampler,
            linear_repeat_sampler,
            nearest_sampler,
            shadow_cmp_sampler,
        ) = create_per_device_objects(&core)?;

        let pass_timing_support = probe_pass_timing_support(&core);
        let gpu_ticks_to_ms_scale = if core.timestamp_period_ns > 0.0 {
            (core.timestamp_period_ns as f64) * 1e-6
        } else {
            1e-6
        };
        let completion_worker = CompletionWorker::spawn(Arc::clone(&core), ring.shared_ledger());

        Ok(Self {
            core,
            queue_id,
            device_id,
            registry: ResourceRegistry::new(device_id),
            ring,
            completion_worker,
            slot_cmd_pools,
            slot_cmd_buffers,
            slot_fences,
            slot_async_serials: [SubmissionSerial(0); FRAME_SLOT_COUNT],
            frame_timestamp_pool,
            surfaces: HashMap::new(),
            next_surface_id: 1,
            textures: HashMap::new(),
            buffers: HashMap::new(),
            staging_rings: [None, None],
            staging_caps: [0; FRAME_SLOT_COUNT],
            staging_offsets: [0; FRAME_SLOT_COUNT],
            staging_replaced_in_tx: [false; FRAME_SLOT_COUNT],
            linear_clamp_sampler,
            linear_repeat_sampler,
            nearest_sampler,
            shadow_cmp_sampler,
            pass_timing_support,
            profiling_level: ProfilingLevel::Off,
            gpu_ticks_to_ms_scale,
            blit_encoder_count: 0,
            cache_budget: CacheBudgetTracker::default(),
            wakeup: None,
            device_lost: false,
        })
    }

    pub fn set_completion_wakeup(&mut self, wakeup: CompletionWakeup) {
        self.wakeup = Some(wakeup);
    }

    #[inline]
    pub fn vk_entry(&self) -> &ash::Entry {
        &self.core.entry
    }

    #[inline]
    pub fn vk_instance(&self) -> &ash::Instance {
        &self.core.instance
    }

    #[inline]
    pub fn vk_physical_device(&self) -> vk::PhysicalDevice {
        self.core.physical_device
    }

    #[inline]
    pub fn vk_device(&self) -> &ash::Device {
        &self.core.device
    }

    #[inline]
    pub fn vk_queue(&self) -> vk::Queue {
        self.core.graphics_queue
    }

    #[inline]
    pub fn graphics_queue_family(&self) -> u32 {
        self.core.graphics_queue_family
    }

    #[inline]
    pub fn linear_clamp_sampler(&self) -> vk::Sampler {
        self.linear_clamp_sampler
    }

    #[inline]
    pub fn linear_sampler(&self) -> vk::Sampler {
        self.linear_clamp_sampler
    }

    #[inline]
    pub fn linear_repeat_sampler(&self) -> vk::Sampler {
        self.linear_repeat_sampler
    }

    #[inline]
    pub fn nearest_sampler(&self) -> vk::Sampler {
        self.nearest_sampler
    }

    #[inline]
    pub fn shadow_cmp_sampler(&self) -> vk::Sampler {
        self.shadow_cmp_sampler
    }

    #[inline]
    pub fn min_ubo_alignment(&self) -> usize {
        self.core.min_ubo_alignment
    }

    #[inline]
    pub fn max_push_constants_size(&self) -> u32 {
        self.core.max_push_constants_size
    }

    /// Creates a `vk::ShaderModule` from SPIR-V bytecode (`bytes` need not be 4-byte aligned).
    pub fn load_spirv_module(&self, bytes: &[u8]) -> Result<vk::ShaderModule, GpuError> {
        self.check_operational()?;
        if bytes.is_empty() || !bytes.len().is_multiple_of(4) {
            return Err(GpuError::Backend(format!(
                "invalid SPIR-V byte length {} (must be non-empty multiple of 4)",
                bytes.len()
            )));
        }
        let words: Vec<u32> = bytes
            .as_chunks::<4>().0.iter()
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let create_info = vk::ShaderModuleCreateInfo::default().code(&words);
        unsafe { self.core.device.create_shader_module(&create_info, None) }
            .map_err(|e| GpuError::Backend(format!("vkCreateShaderModule failed: {e}")))
    }

    pub fn memory_stats(&self) -> GpuMemoryStats {
        let heap = self.core.device_local_heap_bytes;
        let budget_3d_bytes = if heap > 0 {
            (1280u64 * 1024 * 1024).min(heap / 8)
        } else {
            512u64 * 1024 * 1024
        };
        GpuMemoryStats {
            theoretical_texture_bytes: self.registry.total_texture_bytes(),
            theoretical_buffer_bytes: self.registry.total_buffer_bytes(),
            metal_allocated_bytes: self.core.live_allocated_bytes(),
            recommended_working_set_bytes: heap,
            budget_3d_bytes,
        }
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
            return Err(GpuError::DeviceLost("Vulkan device lost".into()));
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
            backend: GpuBackendKind::Vulkan,
            device_id: self.device_id,
            device_name: self.core.device_name.clone(),
            unified_memory: self.core.unified_memory,
            max_texture_dim: self.core.max_texture_dim,
            supports_msaa_4x: self.core.supports_msaa_4x,
            preferred_surface_format: TextureFormat::Bgra8UnormSrgb,
        }
    }

    pub fn simulate_device_loss(&mut self) {
        self.device_lost = true;
    }

    /// Recovers from a lost Vulkan device by draining the worker & old device, destroying all pre-loss
    /// Vulkan handles, acquiring a fresh `VulkanDeviceCore`, invalidating stale handles in `ResourceRegistry`,
    /// resetting ring/staging/cache-budget state, and clearing `device_lost` (§4.3).
    pub fn recover_device(&mut self) -> Result<(), GpuError> {
        let new_core = VulkanDeviceCore::load_system_default()?;
        let (
            new_pools,
            new_bufs,
            new_fences,
            new_ts_pool,
            new_lin_clamp,
            new_lin_repeat,
            new_nearest,
            new_shadow_cmp,
        ) = create_per_device_objects(&new_core)?;

        // Drain old worker & destroy all old device objects before swapping in `new_core`.
        self.teardown_device_owned_resources(true);

        let new_device_id = new_core.device_id;
        self.ring.reset_after_device_recovery();
        self.registry.reset_for_device_recovery(new_device_id);
        self.cache_budget.clear();

        self.pass_timing_support = probe_pass_timing_support(&new_core);
        self.gpu_ticks_to_ms_scale = if new_core.timestamp_period_ns > 0.0 {
            (new_core.timestamp_period_ns as f64) * 1e-6
        } else {
            1e-6
        };
        self.completion_worker =
            CompletionWorker::spawn(Arc::clone(&new_core), self.ring.shared_ledger());
        self.core = new_core;
        self.device_id = new_device_id;
        self.queue_id = QueueId::allocate();
        self.slot_cmd_pools = new_pools;
        self.slot_cmd_buffers = new_bufs;
        self.slot_fences = new_fences;
        self.slot_async_serials = [SubmissionSerial(0); FRAME_SLOT_COUNT];
        self.frame_timestamp_pool = new_ts_pool;
        self.linear_clamp_sampler = new_lin_clamp;
        self.linear_repeat_sampler = new_lin_repeat;
        self.nearest_sampler = new_nearest;
        self.shadow_cmp_sampler = new_shadow_cmp;
        self.device_lost = false;
        Ok(())
    }

    fn teardown_device_owned_resources(&mut self, destroy_surfaces: bool) {
        self.completion_worker.shutdown();
        unsafe {
            let _ = self.core.device.device_wait_idle();
        }
        if destroy_surfaces {
            for (_, surf) in self.surfaces.drain() {
                surf.destroy_immediate(&self.core);
            }
        }
        for (_, tex) in self.textures.drain() {
            tex.destroy_immediate(&self.core);
        }
        for (_, buf) in self.buffers.drain() {
            buf.destroy_immediate(&self.core);
        }
        for slot in 0..FRAME_SLOT_COUNT {
            if let Some(ring_buf) = self.staging_rings[slot].take() {
                ring_buf.destroy_immediate(&self.core);
            }
            self.staging_caps[slot] = 0;
            self.staging_offsets[slot] = 0;
            self.staging_replaced_in_tx[slot] = false;
        }
        self.ring.reset_after_device_recovery();

        unsafe {
            for s in [
                self.linear_clamp_sampler,
                self.linear_repeat_sampler,
                self.nearest_sampler,
                self.shadow_cmp_sampler,
            ] {
                if s != vk::Sampler::null() {
                    self.core.device.destroy_sampler(s, None);
                }
            }
            self.linear_clamp_sampler = vk::Sampler::null();
            self.linear_repeat_sampler = vk::Sampler::null();
            self.nearest_sampler = vk::Sampler::null();
            self.shadow_cmp_sampler = vk::Sampler::null();

            if self.frame_timestamp_pool != vk::QueryPool::null() {
                self.core
                    .device
                    .destroy_query_pool(self.frame_timestamp_pool, None);
                self.frame_timestamp_pool = vk::QueryPool::null();
            }
            for slot in 0..FRAME_SLOT_COUNT {
                if self.slot_fences[slot] != vk::Fence::null() {
                    self.core
                        .device
                        .destroy_fence(self.slot_fences[slot], None);
                    self.slot_fences[slot] = vk::Fence::null();
                }
                if self.slot_cmd_pools[slot] != vk::CommandPool::null() {
                    self.core
                        .device
                        .destroy_command_pool(self.slot_cmd_pools[slot], None);
                    self.slot_cmd_pools[slot] = vk::CommandPool::null();
                    self.slot_cmd_buffers[slot] = vk::CommandBuffer::null();
                }
            }
        }
    }
}

impl Drop for VulkanGpu {
    fn drop(&mut self) {
        self.teardown_device_owned_resources(true);
    }
}

#[allow(clippy::type_complexity)]
fn create_per_device_objects(
    core: &VulkanDeviceCore,
) -> Result<
    (
        [vk::CommandPool; FRAME_SLOT_COUNT],
        [vk::CommandBuffer; FRAME_SLOT_COUNT],
        [vk::Fence; FRAME_SLOT_COUNT],
        vk::QueryPool,
        vk::Sampler,
        vk::Sampler,
        vk::Sampler,
        vk::Sampler,
    ),
    GpuError,
> {
    let mut pools = [vk::CommandPool::null(); FRAME_SLOT_COUNT];
    let mut cmd_bufs = [vk::CommandBuffer::null(); FRAME_SLOT_COUNT];
    let mut fences = [vk::Fence::null(); FRAME_SLOT_COUNT];

    for slot in 0..FRAME_SLOT_COUNT {
        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(core.graphics_queue_family)
            .flags(vk::CommandPoolCreateFlags::TRANSIENT);
        pools[slot] = unsafe { core.device.create_command_pool(&pool_info, None) }
            .map_err(|e| GpuError::Backend(format!("vkCreateCommandPool failed: {e}")))?;

        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(pools[slot])
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        cmd_bufs[slot] = unsafe { core.device.allocate_command_buffers(&alloc_info) }
            .map_err(|e| GpuError::Backend(format!("vkAllocateCommandBuffers failed: {e}")))?[0];

        let fence_info = vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED);
        fences[slot] = unsafe { core.device.create_fence(&fence_info, None) }
            .map_err(|e| GpuError::Backend(format!("vkCreateFence failed: {e}")))?;
    }

    let ts_pool = if core.timestamp_valid_bits > 0 && core.timestamp_period_ns > 0.0 {
        let q_info = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::TIMESTAMP)
            .query_count((FRAME_SLOT_COUNT * 2) as u32);
        unsafe { core.device.create_query_pool(&q_info, None) }.unwrap_or(vk::QueryPool::null())
    } else {
        vk::QueryPool::null()
    };

    let linear_clamp_info = vk::SamplerCreateInfo::default()
        .mag_filter(vk::Filter::LINEAR)
        .min_filter(vk::Filter::LINEAR)
        .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
        .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .min_lod(0.0)
        .max_lod(vk::LOD_CLAMP_NONE);
    let linear_clamp = unsafe { core.device.create_sampler(&linear_clamp_info, None) }
        .map_err(|e| GpuError::Backend(format!("vkCreateSampler(linear_clamp) failed: {e}")))?;

    let mut linear_repeat_info = vk::SamplerCreateInfo::default()
        .mag_filter(vk::Filter::LINEAR)
        .min_filter(vk::Filter::LINEAR)
        .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
        .address_mode_u(vk::SamplerAddressMode::REPEAT)
        .address_mode_v(vk::SamplerAddressMode::REPEAT)
        .address_mode_w(vk::SamplerAddressMode::REPEAT)
        .min_lod(0.0)
        .max_lod(vk::LOD_CLAMP_NONE);
    if core.supports_anisotropy && core.max_sampler_anisotropy > 1.0 {
        linear_repeat_info = linear_repeat_info
            .anisotropy_enable(true)
            .max_anisotropy(core.max_sampler_anisotropy.min(8.0));
    }
    let linear_repeat = unsafe { core.device.create_sampler(&linear_repeat_info, None) }
        .map_err(|e| GpuError::Backend(format!("vkCreateSampler(linear_repeat) failed: {e}")))?;

    let nearest_info = vk::SamplerCreateInfo::default()
        .mag_filter(vk::Filter::NEAREST)
        .min_filter(vk::Filter::NEAREST)
        .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
        .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .min_lod(0.0)
        .max_lod(vk::LOD_CLAMP_NONE);
    let nearest = unsafe { core.device.create_sampler(&nearest_info, None) }
        .map_err(|e| GpuError::Backend(format!("vkCreateSampler(nearest) failed: {e}")))?;

    let shadow_cmp_info = vk::SamplerCreateInfo::default()
        .mag_filter(vk::Filter::LINEAR)
        .min_filter(vk::Filter::LINEAR)
        .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
        .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_BORDER)
        .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_BORDER)
        .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_BORDER)
        .border_color(vk::BorderColor::FLOAT_OPAQUE_WHITE)
        .compare_enable(true)
        .compare_op(vk::CompareOp::LESS_OR_EQUAL)
        .min_lod(0.0)
        .max_lod(0.0);
    let shadow_cmp = unsafe { core.device.create_sampler(&shadow_cmp_info, None) }
        .map_err(|e| GpuError::Backend(format!("vkCreateSampler(shadow_cmp) failed: {e}")))?;

    Ok((
        pools,
        cmd_bufs,
        fences,
        ts_pool,
        linear_clamp,
        linear_repeat,
        nearest,
        shadow_cmp,
    ))
}

pub fn to_vk_format(format: TextureFormat) -> vk::Format {
    match format {
        TextureFormat::R8Unorm => vk::Format::R8_UNORM,
        TextureFormat::Rgba8Unorm => vk::Format::R8G8B8A8_UNORM,
        TextureFormat::Rgba8UnormSrgb => vk::Format::R8G8B8A8_SRGB,
        TextureFormat::Bgra8Unorm => vk::Format::B8G8R8A8_UNORM,
        TextureFormat::Bgra8UnormSrgb => vk::Format::B8G8R8A8_SRGB,
        TextureFormat::Depth32Float => vk::Format::D32_SFLOAT,
        TextureFormat::Rgba16Float => vk::Format::R16G16B16A16_SFLOAT,
        TextureFormat::Rg16Float => vk::Format::R16G16_SFLOAT,
        TextureFormat::R32Float => vk::Format::R32_SFLOAT,
        TextureFormat::R16Uint => vk::Format::R16_UINT,
    }
}

impl GpuDevice for VulkanGpu {
    #[inline]
    fn backend_kind(&self) -> GpuBackendKind {
        GpuBackendKind::Vulkan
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
        VulkanGpu::set_profiling_level(self, level);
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
        VulkanGpu::write_buffer(self, id, offset, bytes)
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
