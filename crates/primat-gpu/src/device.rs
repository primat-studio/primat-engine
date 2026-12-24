use std::any::Any;

pub use crate::registry::{BufferMeta, ExternalLeaseRecord, ResourceRegistry, TextureMeta};
use crate::resource::{
    BufferId, BufferUsage, CacheBudgetTracker, DeviceId, Extent2D, GpuError, GpuMemoryStats,
    ProfilingLevel, QueueId, SampleLeaseId, SubmissionSerial, SurfaceId, SurfaceInfo, TextureDesc,
    TextureDescEx, TextureFormat, TextureId, TextureViewId, TransactionId, ViewportSource,
};

/// Active GPU backend kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GpuBackendKind {
    Metal,
    Vulkan,
    Recording,
}

/// Hardware capabilities reported by the active backend.
#[derive(Debug, Clone)]
pub struct DeviceCapabilities {
    pub backend: GpuBackendKind,
    pub device_id: DeviceId,
    pub device_name: String,
    pub unified_memory: bool,
    pub max_texture_dim: u32,
    pub supports_msaa_4x: bool,
    pub preferred_surface_format: TextureFormat,
}

/// Backend-independent active frame coordination handle passed to joint 3D+2D frame callbacks.
///
/// Concrete rendering backends (`FrameTransaction` on Metal/Vulkan or `RecordingFrameContext`
/// on the deterministic CPU recording backend) implement this contract while keeping native
/// command buffers encapsulated inside their respective backend modules.
pub trait GpuFrameContext: Any {
    fn backend_kind(&self) -> GpuBackendKind;
    fn device_id(&self) -> DeviceId;
    fn queue_id(&self) -> QueueId;
    fn transaction_id(&self) -> TransactionId;
    fn frame_slot(&self) -> usize;
    fn submission_serial(&self) -> SubmissionSerial;
    fn as_any(&self) -> &dyn Any;
}

/// Backend-independent GPU device contract for resource lifecycle, surface management,
/// cache-budget accounting, external lease management, and viewport composition validation.
pub trait GpuDevice: Any {
    fn backend_kind(&self) -> GpuBackendKind;
    fn device_id(&self) -> DeviceId;
    fn queue_id(&self) -> QueueId;
    fn is_device_lost(&self) -> bool;
    fn capabilities(&self) -> DeviceCapabilities;
    fn memory_stats(&self) -> GpuMemoryStats;
    fn profiling_level(&self) -> ProfilingLevel;
    fn set_profiling_level(&mut self, level: ProfilingLevel);
    fn registry(&self) -> &ResourceRegistry;
    fn cache_budget(&self) -> &CacheBudgetTracker;
    fn cache_budget_mut(&mut self) -> &mut CacheBudgetTracker;
    fn completed_serial(&self) -> SubmissionSerial;
    fn last_submitted_serial(&self) -> SubmissionSerial;
    fn collect_completed_retirements(&mut self) -> usize;

    fn create_texture(
        &mut self,
        desc: TextureDesc,
        cpu_readable: bool,
    ) -> Result<(TextureId, TextureViewId), GpuError>;

    fn create_texture_ex(
        &mut self,
        desc: TextureDescEx,
        cpu_readable: bool,
    ) -> Result<(TextureId, TextureViewId), GpuError>;

    fn destroy_texture_deferred(&mut self, id: TextureId) -> Result<(), GpuError>;

    fn release_external_lease(&mut self, lease: SampleLeaseId) -> Result<(), GpuError>;

    fn create_buffer(&mut self, size_bytes: usize, usage: BufferUsage) -> Result<BufferId, GpuError>;

    fn write_buffer(&mut self, id: BufferId, offset: usize, bytes: &[u8]) -> Result<(), GpuError>;

    fn destroy_buffer_deferred(&mut self, id: BufferId) -> Result<(), GpuError>;

    fn resize_surface(
        &mut self,
        id: SurfaceId,
        extent_px: Extent2D,
        scale_factor: f64,
    ) -> Result<Option<u32>, GpuError>;

    fn set_surface_visible(&mut self, id: SurfaceId, visible: bool) -> Result<(), GpuError>;

    fn surface_info(&self, id: SurfaceId) -> Option<SurfaceInfo>;

    fn destroy_surface(&mut self, id: SurfaceId);

    fn validate_viewport_source(
        &mut self,
        src: &ViewportSource,
        consumer_serial: SubmissionSerial,
    ) -> Result<(), GpuError>;

    fn as_any(&self) -> &dyn Any;
    fn as_any_mut(&mut self) -> &mut dyn Any;
    fn into_any(self: Box<Self>) -> Box<dyn Any>;
}
