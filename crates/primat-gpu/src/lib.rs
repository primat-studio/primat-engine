pub mod backend;
pub mod device;
pub mod frame;
pub mod recording;
pub mod registry;
pub mod resource;
pub mod surface;

pub use backend::{CompletionWakeup, PassTimingSupport};
pub use device::{DeviceCapabilities, GpuBackendKind, GpuDevice, GpuFrameContext};
pub use frame::{
    ActiveReservationInfo, FRAME_SLOT_COUNT, FrameDiagnostics, FramePlan, FrameSlotReservation,
    FrameSlotRing, LinearClearColor, RetirementTicket, SharedCompletionLedger, SubmissionStatus,
    TextureRegion, TextureUploadOp, WorkLifecycle,
};
pub use recording::{RecordedFrameSummary, RecordingDevice, RecordingFrameContext};
pub use registry::{BufferMeta, ExternalLeaseRecord, ResourceRegistry, TextureMeta};
pub use resource::{
    AlphaMode, BufferId, BufferUsage, CacheBudgetEntry, CacheBudgetTracker, ColorEncoding,
    DEFAULT_RENDER2D_CACHE_BUDGET_BYTES, DeviceId, Extent2D, FrameBusy, GpuDependency, GpuError,
    GpuMemoryStats, MAX_SCALE_FACTOR, MIN_SCALE_FACTOR, ProfilingLevel, QueueId, Rect,
    SampleLeaseId, SubmissionSerial, SurfaceId, SurfaceInfo, TextureDesc, TextureDescEx,
    TextureFormat, TextureId, TextureOrigin, TextureUsage, TextureViewId, TransactionId,
    ViewportId, ViewportSource, clamp_scale_factor_f32, clamp_scale_factor_f64,
};
pub use surface::SurfaceState;

#[cfg(all(target_os = "macos", not(feature = "test-vulkan")))]
pub use backend::metal::{
    FrameTransaction, MetalGpu, SurfaceFrame, UploadEncoder, downcast_metal_frame,
    downcast_metal_gpu, downcast_metal_gpu_mut, downcast_native_frame, downcast_native_gpu,
    downcast_native_gpu_mut, make_clear_render_pass, to_mtl_pixel_format,
};

#[cfg(all(target_os = "macos", not(feature = "test-vulkan")))]
pub type NativeGpu = MetalGpu;

#[cfg(all(target_os = "macos", not(feature = "test-vulkan")))]
pub mod metal_sys {
    pub use objc2;
    pub use objc2_app_kit;
    pub use objc2_core_foundation;
    pub use objc2_foundation;
    pub use objc2_metal;
    pub use objc2_quartz_core;
}

#[cfg(any(not(target_os = "macos"), feature = "test-vulkan"))]
pub use backend::vulkan::{
    FrameTransaction, SurfaceFrame, UploadEncoder, VkBufferInfo, VkImageInfo, VkViewInfo,
    VulkanGpu, VulkanTimestampPool, downcast_native_frame, downcast_native_gpu,
    downcast_native_gpu_mut, downcast_vulkan_frame, downcast_vulkan_gpu, downcast_vulkan_gpu_mut,
    to_vk_format,
};

#[cfg(any(not(target_os = "macos"), feature = "test-vulkan"))]
pub type NativeGpu = VulkanGpu;

#[cfg(any(not(target_os = "macos"), feature = "test-vulkan"))]
pub mod vulkan_sys {
    pub use ash;
    pub use ash::vk;
}
