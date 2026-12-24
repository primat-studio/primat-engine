//! Shared backend-neutral `Renderer3dSession` (`Renderer3dContract`) and `ViewportRenderer3d`
//! trait implementations over `NativeGpu` (`downcast_native_gpu` / `downcast_native_frame`).

use primat_gpu::{
    DeviceId, GpuDevice, GpuError, GpuFrameContext, NativeGpu, ProfilingLevel, SampleLeaseId,
    downcast_native_frame, downcast_native_gpu, downcast_native_gpu_mut,
};
use primat_view3d::{
    CompletionEvent, PresentedView, Renderer3dContract, RequestViewResult, SceneDelta3D, SceneId,
    ViewId, ViewRequest3D, ViewportRenderer3d,
};

use crate::Renderer3d;

impl Renderer3d {
    /// Backend-neutral wrapper deterministically shutting down this `Renderer3d` instance on `gpu`.
    pub fn shutdown_on_device(&mut self, gpu: &mut dyn GpuDevice) {
        if let Ok(native) = downcast_native_gpu_mut(gpu) {
            self.shutdown_in_place(native);
        }
    }

    /// Backend-neutral wrapper applying a typed `SceneDelta3D` via `&mut dyn GpuDevice`.
    pub fn apply_scene_delta_on_device(
        &mut self,
        gpu: &mut dyn GpuDevice,
        delta: &SceneDelta3D,
    ) -> Result<(), GpuError> {
        let native = downcast_native_gpu_mut(gpu)?;
        self.apply_scene_delta(native, delta)
    }

    /// Backend-neutral wrapper encoding `req` into an active `&dyn GpuFrameContext` on `&mut dyn GpuDevice`.
    pub fn encode_view_into_frame(
        &mut self,
        gpu: &mut dyn GpuDevice,
        frame: &dyn GpuFrameContext,
        req: &ViewRequest3D,
    ) -> Result<RequestViewResult, GpuError> {
        let native = downcast_native_gpu_mut(gpu)?;
        let tx = downcast_native_frame(frame)?;
        self.encode_view_into_transaction(native, tx, req)
    }

    /// Backend-neutral wrapper rendering `req` offscreen via `&mut dyn GpuDevice`.
    pub fn render_view_offscreen_on_device(
        &mut self,
        gpu: &mut dyn GpuDevice,
        req: &ViewRequest3D,
        wait: bool,
    ) -> Result<RequestViewResult, GpuError> {
        let native = downcast_native_gpu_mut(gpu)?;
        self.render_view_offscreen(native, req, wait)
    }

    /// Backend-neutral wrapper querying the latest `PresentedView` for `view_id` via `&dyn GpuDevice`.
    pub fn presented_view_on_device(
        &self,
        gpu: &dyn GpuDevice,
        view_id: ViewId,
    ) -> Option<PresentedView> {
        let native = downcast_native_gpu(gpu).ok()?;
        self.presented_view(native, view_id)
    }

    /// Backend-neutral wrapper removing `view_id` and retiring its targets via `&mut dyn GpuDevice`.
    pub fn remove_view_on_device(&mut self, gpu: &mut dyn GpuDevice, view_id: ViewId) {
        if let Ok(native) = downcast_native_gpu_mut(gpu) {
            self.remove_view(native, view_id);
        }
    }

    /// Backend-neutral wrapper removing `scene_id` and retiring unshared resources via `&mut dyn GpuDevice`.
    pub fn remove_scene_on_device(&mut self, gpu: &mut dyn GpuDevice, scene_id: SceneId) {
        if let Ok(native) = downcast_native_gpu_mut(gpu) {
            self.remove_scene(native, scene_id);
        }
    }
}

impl ViewportRenderer3d for Renderer3d {
    #[inline]
    fn device_id(&self) -> DeviceId {
        self.device_id()
    }

    fn apply_scene_delta_on_device(
        &mut self,
        gpu: &mut dyn GpuDevice,
        delta: &SceneDelta3D,
    ) -> Result<(), GpuError> {
        Renderer3d::apply_scene_delta_on_device(self, gpu, delta)
    }

    fn encode_view_into_frame(
        &mut self,
        gpu: &mut dyn GpuDevice,
        frame: &dyn GpuFrameContext,
        req: &ViewRequest3D,
    ) -> Result<RequestViewResult, GpuError> {
        Renderer3d::encode_view_into_frame(self, gpu, frame, req)
    }

    fn render_view_offscreen_on_device(
        &mut self,
        gpu: &mut dyn GpuDevice,
        req: &ViewRequest3D,
        wait: bool,
    ) -> Result<RequestViewResult, GpuError> {
        Renderer3d::render_view_offscreen_on_device(self, gpu, req, wait)
    }

    fn presented_view_on_device(
        &self,
        gpu: &dyn GpuDevice,
        view_id: ViewId,
    ) -> Option<PresentedView> {
        Renderer3d::presented_view_on_device(self, gpu, view_id)
    }

    fn remove_view_on_device(&mut self, gpu: &mut dyn GpuDevice, view_id: ViewId) {
        Renderer3d::remove_view_on_device(self, gpu, view_id);
    }

    fn remove_scene_on_device(&mut self, gpu: &mut dyn GpuDevice, scene_id: SceneId) {
        Renderer3d::remove_scene_on_device(self, gpu, scene_id);
    }

    fn notify_consumer_reading(&mut self, view_id: ViewId, lease: SampleLeaseId) {
        Renderer3d::notify_consumer_reading(self, view_id, lease);
    }

    fn notify_consumer_completed(&mut self, view_id: ViewId, lease: SampleLeaseId) {
        Renderer3d::notify_consumer_completed(self, view_id, lease);
    }

    fn on_completion(&mut self, event: CompletionEvent) {
        Renderer3d::on_completion(self, event);
    }

    fn total_renders_completed(&self) -> u64 {
        Renderer3d::total_renders_completed(self)
    }

    fn set_profiling_level_on_device(&mut self, gpu: &mut dyn GpuDevice, level: ProfilingLevel) {
        if let Ok(native) = downcast_native_gpu_mut(gpu) {
            self.set_profiling_level(native, level);
        } else {
            gpu.set_profiling_level(level);
        }
    }

    fn shutdown_on_device(&mut self, gpu: &mut dyn GpuDevice) {
        Renderer3d::shutdown_on_device(self, gpu);
    }
}

/// Borrowed session pairing `&mut Renderer3d` and `&mut NativeGpu` to implement `primat_view3d::Renderer3dContract`.
pub struct Renderer3dSession<'a> {
    pub renderer: &'a mut Renderer3d,
    pub gpu: &'a mut NativeGpu,
    pub wait_on_offscreen: bool,
}

impl<'a> Renderer3dContract for Renderer3dSession<'a> {
    fn device_id(&self) -> DeviceId {
        self.renderer.device_id()
    }

    fn apply_scene_delta(&mut self, delta: &SceneDelta3D) -> Result<(), GpuError> {
        self.renderer.apply_scene_delta(self.gpu, delta)
    }

    fn request_view(&mut self, req: &ViewRequest3D) -> Result<RequestViewResult, GpuError> {
        self.renderer
            .render_view_offscreen(self.gpu, req, self.wait_on_offscreen)
    }

    fn presented_view(&self, view_id: ViewId) -> Option<PresentedView> {
        self.renderer.presented_view(self.gpu, view_id)
    }

    fn remove_view(&mut self, view_id: ViewId) {
        self.renderer.remove_view(self.gpu, view_id);
    }

    fn remove_scene(&mut self, scene_id: SceneId) {
        self.renderer.remove_scene(self.gpu, scene_id);
    }

    fn notify_consumer_reading(&mut self, view_id: ViewId, lease: SampleLeaseId) {
        self.renderer.notify_consumer_reading(view_id, lease);
    }

    fn notify_consumer_completed(&mut self, view_id: ViewId, lease: SampleLeaseId) {
        self.renderer.notify_consumer_completed(view_id, lease);
    }

    fn on_completion(&mut self, event: CompletionEvent) {
        self.renderer.on_completion(event);
        self.gpu.ring_mut().collect_completed_retirements();
    }

    fn total_renders_completed(&self) -> u64 {
        self.renderer.total_renders_completed()
    }
}
