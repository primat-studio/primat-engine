//! Typed 3D renderer boundary contract (§1, §2, §4.3).
//!
//! Defines `Renderer3dContract` for `primat-render3d` without any Metal/Vulkan API dependency.

use primat_gpu::{
    DeviceId, GpuDevice, GpuError, GpuFrameContext, ProfilingLevel, SampleLeaseId, SubmissionSerial,
};

use crate::scene::{EnvironmentCreate, EnvironmentId, SceneDelta3D, SceneId};
use crate::view::{PresentedView, RequestViewResult, ViewId, ViewRequest3D};

/// GPU submission completion notification delivered to `Renderer3dContract::on_completion` (§2, §4.3).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CompletionEvent {
    /// Monotonic host submission serial that finished on the GPU.
    pub serial: SubmissionSerial,
    /// `true` if GPU execution succeeded; `false` on command-buffer failure or device loss.
    pub succeeded: bool,
    /// Measured GPU execution duration of the submission in milliseconds (`0.0` if unavailable).
    pub gpu_exec_ms: f64,
}

/// Clean typed 3D renderer contract implemented by `primat-render3d` (§1, §2).
///
/// Decouples Studio and host scheduling from backend graphics APIs and opaque uniform byte blobs.
pub trait Renderer3dContract {
    /// GPU device identity owning all resources created by this renderer.
    fn device_id(&self) -> DeviceId;

    /// Validates and applies an incremental typed scene delta (meshes, materials, parts, lights, environment).
    fn apply_scene_delta(&mut self, delta: &SceneDelta3D) -> Result<(), GpuError>;

    /// Requests rendering (or cache reuse) of a single logical viewport.
    ///
    /// Returns `Unchanged` when the cached frame already matches, `Queued` when work was scheduled,
    /// or `WouldBlock` when in-flight slots are saturated (without spinning).
    fn request_view(&mut self, req: &ViewRequest3D) -> Result<RequestViewResult, GpuError>;

    /// Returns the most recent valid `PresentedView` published for `view_id`.
    fn presented_view(&self, view_id: ViewId) -> Option<PresentedView>;

    /// Removes a logical viewport and schedules deferred retirement of its per-view targets and history.
    fn remove_view(&mut self, view_id: ViewId);

    /// Removes an entire scene, releasing unshared assets after all in-flight GPU readers complete.
    fn remove_scene(&mut self, scene_id: SceneId);

    /// Records that a 2D consumer acquired `lease` to sample `view_id`'s published texture.
    fn notify_consumer_reading(&mut self, view_id: ViewId, lease: SampleLeaseId);

    /// Records that a 2D consumer completed GPU sampling for `lease` on `view_id`.
    fn notify_consumer_completed(&mut self, view_id: ViewId, lease: SampleLeaseId);

    /// Promotes pending frames and reclaims retired resources upon GPU submission completion (or failure).
    fn on_completion(&mut self, event: CompletionEvent);

    /// Cumulative count of completed 3D viewport renders over the lifetime of this renderer.
    fn total_renders_completed(&self) -> u64;
}

/// Backend-independent joint-frame and offscreen 3D viewport renderer contract.
///
/// Enables applications and desktop hosts to drive 3D scene deltas and joint-frame viewport
/// encoding through `&mut dyn GpuDevice` and `&dyn GpuFrameContext` without depending on
/// backend-specific GPU types in application callbacks.
pub trait ViewportRenderer3d {
    /// GPU device identity owning all resources created by this renderer.
    fn device_id(&self) -> DeviceId;

    /// Validates and applies an incremental typed scene delta on `gpu`.
    fn apply_scene_delta_on_device(
        &mut self,
        gpu: &mut dyn GpuDevice,
        delta: &SceneDelta3D,
    ) -> Result<(), GpuError>;

    /// Encodes all required 3D passes for `req` into the active `frame` on `gpu`.
    fn encode_view_into_frame(
        &mut self,
        gpu: &mut dyn GpuDevice,
        frame: &dyn GpuFrameContext,
        req: &ViewRequest3D,
    ) -> Result<RequestViewResult, GpuError>;

    /// Renders `req` offscreen in a standalone GPU submission on `gpu`.
    fn render_view_offscreen_on_device(
        &mut self,
        gpu: &mut dyn GpuDevice,
        req: &ViewRequest3D,
        wait: bool,
    ) -> Result<RequestViewResult, GpuError>;

    /// Returns the most recently published `PresentedView` for `view_id`.
    fn presented_view_on_device(
        &self,
        gpu: &dyn GpuDevice,
        view_id: ViewId,
    ) -> Option<PresentedView>;

    /// Removes a logical viewport and schedules deferred retirement of its per-view targets.
    fn remove_view_on_device(&mut self, gpu: &mut dyn GpuDevice, view_id: ViewId);

    /// Removes an entire scene and schedules deferred retirement of its buffers and unshared meshes.
    fn remove_scene_on_device(&mut self, gpu: &mut dyn GpuDevice, scene_id: SceneId);

    /// Records that a 2D consumer acquired `lease` to sample `view_id`'s published texture.
    fn notify_consumer_reading(&mut self, view_id: ViewId, lease: SampleLeaseId);

    /// Records that a 2D consumer completed GPU sampling for `lease` on `view_id`.
    fn notify_consumer_completed(&mut self, view_id: ViewId, lease: SampleLeaseId);

    /// Promotes pending frames and invalidates failed histories upon GPU submission completion.
    fn on_completion(&mut self, event: CompletionEvent);

    /// Cumulative count of completed 3D viewport renders over the lifetime of this renderer.
    fn total_renders_completed(&self) -> u64;

    /// Uploads and bakes a custom HDR environment (`EnvironmentCreate`) on `gpu`.
    fn upsert_environment_on_device(
        &mut self,
        gpu: &mut dyn GpuDevice,
        env: &EnvironmentCreate,
    ) -> Result<(), GpuError> {
        let mut delta = SceneDelta3D::new(SceneId::PRIMARY, 0);
        delta.upsert_environments.push(env.clone());
        self.apply_scene_delta_on_device(gpu, &delta)
    }

    /// Removes a custom HDR environment (`env_id`) on `gpu`.
    fn remove_environment_on_device(&mut self, gpu: &mut dyn GpuDevice, env_id: EnvironmentId) {
        let mut delta = SceneDelta3D::new(SceneId::PRIMARY, 0);
        delta.remove_environments.push(env_id);
        let _ = self.apply_scene_delta_on_device(gpu, &delta);
    }

    /// Queries the active runtime profiling level.
    fn profiling_level_on_device(&self, gpu: &dyn GpuDevice) -> ProfilingLevel {
        gpu.profiling_level()
    }

    /// Configures the runtime CPU/GPU profiling level (`Off`, `Basic`, `Detailed`).
    fn set_profiling_level_on_device(&mut self, gpu: &mut dyn GpuDevice, level: ProfilingLevel) {
        gpu.set_profiling_level(level);
    }

    /// Deterministically releases all views, scenes, meshes, and shared GPU assets owned by this
    /// renderer instance without affecting other renderer instances on `gpu`.
    fn shutdown_on_device(&mut self, gpu: &mut dyn GpuDevice);
}
