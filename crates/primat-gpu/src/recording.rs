use std::any::Any;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

use crate::device::{
    DeviceCapabilities, GpuBackendKind, GpuDevice, GpuFrameContext, ResourceRegistry,
};
use crate::frame::{
    FRAME_SLOT_COUNT, FrameDiagnostics, FramePlan, FrameSlotReservation, FrameSlotRing,
};
use crate::resource::{
    BufferId, BufferUsage, CacheBudgetTracker, DeviceId, Extent2D, GpuError, GpuMemoryStats,
    ProfilingLevel, QueueId, SampleLeaseId, SubmissionSerial, SurfaceId, SurfaceInfo, TextureDesc,
    TextureDescEx, TextureFormat, TextureId, TextureUsage, TextureViewId, TransactionId,
    ViewportSource,
};
use crate::surface::SurfaceState;

/// In-flight frame context for `RecordingDevice` implementing `GpuFrameContext`.
/// Must be finalized **exactly once** via `RecordingDevice::commit_recording_frame` or `cancel_recording_frame`.
pub struct RecordingFrameContext {
    device_id: DeviceId,
    queue_id: QueueId,
    prev_staging_offset: usize,
    reservation: FrameSlotReservation,
}

impl RecordingFrameContext {
    #[inline]
    pub fn tx_id(&self) -> TransactionId {
        self.reservation.tx_id
    }

    #[inline]
    pub fn slot(&self) -> usize {
        self.reservation.slot
    }

    #[inline]
    pub fn serial(&self) -> SubmissionSerial {
        self.reservation.serial
    }
}

impl GpuFrameContext for RecordingFrameContext {
    #[inline]
    fn backend_kind(&self) -> GpuBackendKind {
        GpuBackendKind::Recording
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
    fn transaction_id(&self) -> TransactionId {
        self.reservation.tx_id
    }

    #[inline]
    fn frame_slot(&self) -> usize {
        self.reservation.slot
    }

    #[inline]
    fn submission_serial(&self) -> SubmissionSerial {
        self.reservation.serial
    }

    #[inline]
    fn as_any(&self) -> &dyn Any {
        self
    }
}

type SharedBufferMap = Arc<Mutex<HashMap<(u32, u32), Vec<u8>>>>;
type SharedTextureSet = Arc<Mutex<HashSet<(u32, u32)>>>;

/// Pure-Rust CPU-only recording GPU backend for deterministic headless tests without GPU/SDK (§4.3, §8).
pub struct RecordingDevice {
    queue_id: QueueId,
    registry: ResourceRegistry,
    ring: FrameSlotRing,
    surfaces: HashMap<SurfaceId, SurfaceState>,
    buffers: SharedBufferMap,
    resident_textures: SharedTextureSet,
    staging_caps: [usize; FRAME_SLOT_COUNT],
    staging_offsets: [usize; FRAME_SLOT_COUNT],
    next_surface_id: u32,
    profiling_level: ProfilingLevel,
    pub cache_budget: CacheBudgetTracker,
    pub recorded_plans: Vec<RecordedFrameSummary>,
    pub device_lost: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecordedFrameSummary {
    pub serial: SubmissionSerial,
    pub surface: Option<SurfaceId>,
    pub upload_count: usize,
    pub upload_bytes: usize,
    pub offscreen_pass_count: usize,
    pub viewport_count: usize,
    pub presented: bool,
}

impl RecordingDevice {
    pub fn new(device_id: DeviceId) -> Self {
        Self {
            queue_id: QueueId::allocate(),
            registry: ResourceRegistry::new(device_id),
            ring: FrameSlotRing::new(),
            surfaces: HashMap::new(),
            buffers: Arc::new(Mutex::new(HashMap::new())),
            resident_textures: Arc::new(Mutex::new(HashSet::new())),
            staging_caps: [256 * 1024; FRAME_SLOT_COUNT],
            staging_offsets: [0; FRAME_SLOT_COUNT],
            next_surface_id: 1,
            profiling_level: ProfilingLevel::Off,
            cache_budget: CacheBudgetTracker::default(),
            recorded_plans: Vec::new(),
            device_lost: false,
        }
    }

    pub fn capabilities(&self) -> DeviceCapabilities {
        DeviceCapabilities {
            backend: GpuBackendKind::Recording,
            device_id: self.registry.device_id(),
            device_name: "PRI'MAT Recording CPU Backend".to_string(),
            unified_memory: true,
            max_texture_dim: 16384,
            supports_msaa_4x: true,
            preferred_surface_format: TextureFormat::Bgra8UnormSrgb,
        }
    }

    #[inline]
    pub fn device_id(&self) -> DeviceId {
        self.registry.device_id()
    }

    #[inline]
    pub fn queue_id(&self) -> QueueId {
        self.queue_id
    }

    #[inline]
    pub fn is_device_lost(&self) -> bool {
        self.device_lost || self.ring.async_device_lost_reason().is_some()
    }

    #[inline]
    pub fn profiling_level(&self) -> ProfilingLevel {
        self.profiling_level
    }

    pub fn set_profiling_level(&mut self, level: ProfilingLevel) {
        self.profiling_level = level;
        if !level.is_enabled() {
            self.ring.clear_timings();
        }
    }

    pub fn registry(&self) -> &ResourceRegistry {
        &self.registry
    }

    pub fn registry_mut(&mut self) -> &mut ResourceRegistry {
        &mut self.registry
    }

    pub fn ring(&self) -> &FrameSlotRing {
        &self.ring
    }

    pub fn ring_mut(&mut self) -> &mut FrameSlotRing {
        &mut self.ring
    }

    pub fn memory_stats(&self) -> GpuMemoryStats {
        GpuMemoryStats {
            theoretical_texture_bytes: self.registry.total_texture_bytes(),
            theoretical_buffer_bytes: self.registry.total_buffer_bytes(),
            metal_allocated_bytes: (self.registry.total_texture_bytes()
                + self.registry.total_buffer_bytes()) as u64,
            recommended_working_set_bytes: 0,
            budget_3d_bytes: 512 * 1024 * 1024,
        }
    }

    pub fn is_texture_allocation_resident(&self, id: TextureId) -> bool {
        self.resident_textures
            .lock()
            .map(|g| g.contains(&(id.slot, id.generation)))
            .unwrap_or(false)
    }

    pub fn is_buffer_allocation_resident(&self, id: BufferId) -> bool {
        self.buffers
            .lock()
            .map(|g| g.contains_key(&(id.slot, id.generation)))
            .unwrap_or(false)
    }

    pub fn resident_texture_allocation_count(&self) -> usize {
        self.resident_textures.lock().map(|g| g.len()).unwrap_or(0)
    }

    pub fn resident_buffer_allocation_count(&self) -> usize {
        self.buffers.lock().map(|g| g.len()).unwrap_or(0)
    }

    pub fn simulate_device_loss(&mut self) {
        self.device_lost = true;
    }

    /// Recovers from simulated device loss, draining/invalidating all pre-loss GPU resources,
    /// resetting queue/ring/staging state, and clearing `device_lost`.
    pub fn recover_device(&mut self) -> Result<(), GpuError> {
        let dev_id = self.device_id();
        self.ring.reset_after_device_recovery();
        self.registry.reset_for_device_recovery(dev_id);
        if let Ok(mut bufs) = self.buffers.lock() {
            bufs.clear();
        }
        if let Ok(mut texs) = self.resident_textures.lock() {
            texs.clear();
        }
        self.cache_budget.clear();
        self.staging_caps = [256 * 1024; FRAME_SLOT_COUNT];
        self.staging_offsets = [0; FRAME_SLOT_COUNT];
        self.queue_id = QueueId::allocate();
        self.device_lost = false;
        Ok(())
    }

    pub fn try_reserve_frame(&mut self) -> Result<FrameSlotReservation, GpuError> {
        if self.is_device_lost() {
            return Err(GpuError::DeviceLost(
                self.ring
                    .async_device_lost_reason()
                    .unwrap_or_else(|| "simulated device loss".into()),
            ));
        }
        self.ring.collect_completed_retirements();
        self.ring.try_reserve_submission()
    }

    pub fn cancel_frame(&mut self, res: FrameSlotReservation) {
        self.ring.cancel_reservation(res);
    }

    pub fn commit_reserved_frame(
        &mut self,
        res: FrameSlotReservation,
        auto_complete: bool,
    ) -> SubmissionSerial {
        let serial = self.ring.commit_reservation(res);
        if auto_complete {
            let gpu_ms = self.profiling_level.is_enabled().then_some(0.05);
            self.ring.mark_completed(serial, gpu_ms);
        }
        self.ring.collect_completed_retirements();
        serial
    }

    pub fn try_begin_recording_frame(&mut self) -> Result<RecordingFrameContext, GpuError> {
        let reservation = self.try_reserve_frame()?;
        let slot = reservation.slot;
        let prev_staging_offset = self.staging_offsets[slot];
        self.staging_offsets[slot] = 0;
        Ok(RecordingFrameContext {
            device_id: self.device_id(),
            queue_id: self.queue_id,
            prev_staging_offset,
            reservation,
        })
    }

    pub fn cancel_recording_frame(&mut self, ctx: RecordingFrameContext) {
        let slot = ctx.reservation.slot;
        self.staging_offsets[slot] = ctx.prev_staging_offset.min(self.staging_caps[slot]);
        self.cancel_frame(ctx.reservation);
    }

    pub fn commit_recording_frame(
        &mut self,
        ctx: RecordingFrameContext,
        auto_complete: bool,
    ) -> SubmissionSerial {
        self.commit_reserved_frame(ctx.reservation, auto_complete)
    }

    /// Validates and sub-allocates `len` staging bytes in `frame_slot`, enforcing slot bounds,
    /// active reservation ownership, power-of-two alignment, and checked capacity growth.
    pub fn stage_recording_bytes(
        &mut self,
        frame_slot: usize,
        len: usize,
        align: usize,
    ) -> Result<usize, GpuError> {
        if self.is_device_lost() {
            return Err(GpuError::DeviceLost("simulated device loss".into()));
        }
        if frame_slot >= FRAME_SLOT_COUNT {
            return Err(GpuError::Backend(format!(
                "invalid staging frame_slot {frame_slot} >= {FRAME_SLOT_COUNT}"
            )));
        }
        let Some(active) = self.ring.active_reservation() else {
            return Err(GpuError::Backend(
                "stage_recording_bytes requires an active frame reservation".into(),
            ));
        };
        if active.slot != frame_slot {
            return Err(GpuError::Backend(format!(
                "staging slot {frame_slot} is not owned by active reservation slot {}",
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
        if needed > self.staging_caps[frame_slot] {
            let new_cap = needed
                .checked_next_power_of_two()
                .ok_or_else(|| GpuError::Backend("staging capacity overflow".into()))?
                .max(256 * 1024);
            self.staging_caps[frame_slot] = new_cap;
            self.staging_offsets[frame_slot] = 0;
        }
        let offset = (self.staging_offsets[frame_slot] + mask) & !mask;
        self.staging_offsets[frame_slot] = offset
            .checked_add(len)
            .ok_or_else(|| GpuError::Backend("staging offset advance overflow".into()))?;
        Ok(offset)
    }

    /// Associates a buffer access with `ctx`, validating device/ownership and handle liveness.
    pub fn record_buffer_use(
        &mut self,
        ctx: &RecordingFrameContext,
        id: BufferId,
        required_usage: BufferUsage,
    ) -> Result<(), GpuError> {
        self.validate_active_context(ctx)?;
        self.registry.validate_buffer(id, required_usage)?;
        self.registry
            .mark_buffer_used_in_tx(id, ctx.tx_id(), ctx.serial(), &self.ring);
        Ok(())
    }

    /// Associates a texture access with `ctx`, validating device/ownership and handle liveness.
    pub fn record_texture_use(
        &mut self,
        ctx: &RecordingFrameContext,
        id: TextureId,
        required_usage: TextureUsage,
    ) -> Result<(), GpuError> {
        self.validate_active_context(ctx)?;
        self.registry.validate_texture(id, required_usage, None)?;
        self.registry
            .mark_texture_used_in_tx(id, ctx.tx_id(), ctx.serial(), &self.ring);
        Ok(())
    }

    /// Associates a texture view access (owned or external) with `ctx`.
    pub fn record_view_use(
        &mut self,
        ctx: &RecordingFrameContext,
        view: TextureViewId,
        required_usage: TextureUsage,
    ) -> Result<(), GpuError> {
        self.validate_active_context(ctx)?;
        self.registry.validate_view(view, required_usage, None)?;
        self.registry.mark_texture_used_in_tx(
            TextureId {
                slot: view.slot,
                generation: view.generation,
            },
            ctx.tx_id(),
            ctx.serial(),
            &self.ring,
        );
        Ok(())
    }

    fn validate_active_context(&self, ctx: &RecordingFrameContext) -> Result<(), GpuError> {
        if ctx.device_id != self.device_id() {
            return Err(GpuError::DeviceMismatch {
                expected: self.device_id(),
                got: ctx.device_id,
            });
        }
        if ctx.queue_id != self.queue_id {
            return Err(GpuError::QueueMismatch {
                expected: self.queue_id,
                got: ctx.queue_id,
            });
        }
        let Some(active) = self.ring.active_reservation() else {
            return Err(GpuError::Backend(
                "RecordingFrameContext is not active on this device".into(),
            ));
        };
        if active.tx_id != ctx.tx_id() || active.serial != ctx.serial() {
            return Err(GpuError::Backend(
                "RecordingFrameContext does not match active reservation".into(),
            ));
        }
        Ok(())
    }

    pub fn create_surface(&mut self, extent_px: Extent2D, scale_factor: f64) -> SurfaceId {
        let id = SurfaceId(self.next_surface_id);
        self.next_surface_id += 1;
        self.surfaces.insert(
            id,
            SurfaceState::new(id, extent_px, scale_factor, TextureFormat::Bgra8UnormSrgb),
        );
        id
    }

    pub fn resize_surface(
        &mut self,
        id: SurfaceId,
        extent_px: Extent2D,
        scale_factor: f64,
    ) -> Result<Option<u32>, GpuError> {
        let surf = self.surfaces.get_mut(&id).ok_or(GpuError::InvalidHandle {
            kind: "SurfaceId",
            slot: id.0,
        })?;
        Ok(surf.resize(extent_px, scale_factor))
    }

    pub fn set_surface_visible(&mut self, id: SurfaceId, visible: bool) -> Result<(), GpuError> {
        let surf = self.surfaces.get_mut(&id).ok_or(GpuError::InvalidHandle {
            kind: "SurfaceId",
            slot: id.0,
        })?;
        surf.set_visible(visible);
        Ok(())
    }

    pub fn surface_info(&self, id: SurfaceId) -> Option<SurfaceInfo> {
        self.surfaces.get(&id).map(|s| s.info)
    }

    pub fn destroy_surface(&mut self, id: SurfaceId) {
        self.surfaces.remove(&id);
    }

    pub fn create_texture(
        &mut self,
        desc: TextureDesc,
    ) -> Result<(TextureId, TextureViewId), GpuError> {
        self.create_texture_ex(TextureDescEx::from(desc))
    }

    pub fn create_texture_ex(
        &mut self,
        desc: TextureDescEx,
    ) -> Result<(TextureId, TextureViewId), GpuError> {
        if self.is_device_lost() {
            return Err(GpuError::DeviceLost("simulated device loss".into()));
        }
        let (tex_id, view_id) = self.registry.allocate_texture_ex(desc)?;
        if let Ok(mut texs) = self.resident_textures.lock() {
            texs.insert((tex_id.slot, tex_id.generation));
        }
        Ok((tex_id, view_id))
    }

    pub fn import_external_texture(
        &mut self,
        source_device: DeviceId,
        desc: TextureDesc,
    ) -> Result<(TextureViewId, SampleLeaseId), GpuError> {
        if self.is_device_lost() {
            return Err(GpuError::DeviceLost("simulated device loss".into()));
        }
        let (view, lease) = self.registry.import_external_texture(source_device, desc)?;
        if let Ok(mut texs) = self.resident_textures.lock() {
            texs.insert((view.slot, view.generation));
        }
        Ok((view, lease))
    }

    pub fn destroy_texture_deferred(&mut self, id: TextureId) -> Result<(), GpuError> {
        let meta = self.registry.release_texture(id)?;
        let ticket = meta.retirement_ticket(&self.ring);
        let key = (id.slot, id.generation);
        let resident = Arc::clone(&self.resident_textures);
        self.ring.defer_retire_ticket(ticket, move || {
            if let Ok(mut g) = resident.lock() {
                g.remove(&key);
            }
        });
        Ok(())
    }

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
        let key = (rec.view.slot, rec.view.generation);
        let resident = Arc::clone(&self.resident_textures);
        self.ring.defer_retire_ticket(ticket, move || {
            if let Ok(mut g) = resident.lock() {
                g.remove(&key);
            }
        });
        Ok(())
    }

    pub fn create_buffer(
        &mut self,
        size_bytes: usize,
        usage: BufferUsage,
    ) -> Result<BufferId, GpuError> {
        if self.is_device_lost() {
            return Err(GpuError::DeviceLost("simulated device loss".into()));
        }
        let id = self.registry.allocate_buffer(size_bytes, usage)?;
        if let Ok(mut bufs) = self.buffers.lock() {
            bufs.insert((id.slot, id.generation), vec![0u8; size_bytes]);
        }
        Ok(id)
    }

    pub fn write_buffer(
        &mut self,
        id: BufferId,
        offset: usize,
        bytes: &[u8],
    ) -> Result<(), GpuError> {
        if self.is_device_lost() {
            return Err(GpuError::DeviceLost("simulated device loss".into()));
        }
        self.registry.validate_buffer(id, BufferUsage::default())?;
        if !self.registry.is_buffer_idle(id, &self.ring) {
            return Err(GpuError::ResourceInUse {
                kind: "BufferId",
                slot: id.slot,
            });
        }
        let mut guard = self.buffers.lock().map_err(|_| {
            GpuError::Backend("RecordingDevice buffer storage mutex poisoned".into())
        })?;
        let storage = guard
            .get_mut(&(id.slot, id.generation))
            .ok_or(GpuError::InvalidHandle {
                kind: "BufferId",
                slot: id.slot,
            })?;
        let end = offset.checked_add(bytes.len()).ok_or_else(|| {
            GpuError::Backend("write_buffer offset + len overflow".into())
        })?;
        if end > storage.len() {
            return Err(GpuError::Backend(format!(
                "write_buffer overflow: {} + {} > {}",
                offset,
                bytes.len(),
                storage.len()
            )));
        }
        if !bytes.is_empty() {
            storage[offset..end].copy_from_slice(bytes);
        }
        Ok(())
    }

    pub fn read_buffer_copy(&self, id: BufferId) -> Result<Vec<u8>, GpuError> {
        self.registry.validate_buffer(id, BufferUsage::default())?;
        let guard = self.buffers.lock().map_err(|_| {
            GpuError::Backend("RecordingDevice buffer storage mutex poisoned".into())
        })?;
        guard
            .get(&(id.slot, id.generation))
            .cloned()
            .ok_or(GpuError::InvalidHandle {
                kind: "BufferId",
                slot: id.slot,
            })
    }

    pub fn destroy_buffer_deferred(&mut self, id: BufferId) -> Result<(), GpuError> {
        let meta = self.registry.release_buffer(id)?;
        let ticket = meta.retirement_ticket(&self.ring);
        let key = (id.slot, id.generation);
        let bufs = Arc::clone(&self.buffers);
        self.ring.defer_retire_ticket(ticket, move || {
            if let Ok(mut g) = bufs.lock() {
                g.remove(&key);
            }
        });
        Ok(())
    }

    /// Validates all uploads, offscreen targets, viewport sources, and surface state, then records a frame submission.
    pub fn submit_frame(
        &mut self,
        surface: Option<SurfaceId>,
        plan: &FramePlan,
        viewports: &[ViewportSource],
        auto_complete: bool,
    ) -> Result<FrameDiagnostics, GpuError> {
        if self.is_device_lost() {
            return Err(GpuError::DeviceLost("simulated device loss".into()));
        }
        if let Some(sid) = surface {
            let surf = self.surfaces.get(&sid).ok_or(GpuError::InvalidHandle {
                kind: "SurfaceId",
                slot: sid.0,
            })?;
            if plan.present_surface {
                surf.can_acquire()?;
            }
        }
        for up in &plan.uploads {
            self.registry
                .validate_texture(up.texture, TextureUsage::TRANSFER_DST, None)?;
        }
        for target in &plan.offscreen_targets {
            self.registry
                .validate_view(*target, TextureUsage::RENDER_TARGET, None)?;
        }

        self.ring.collect_completed_retirements();
        let reservation = self.ring.try_reserve_submission()?;
        let tx_id = reservation.tx_id;
        let serial = reservation.serial;
        let queue_id = self.queue_id;

        for up in &plan.uploads {
            self.registry
                .mark_texture_used_in_tx(up.texture, tx_id, serial, &self.ring);
        }
        for target in &plan.offscreen_targets {
            self.registry.mark_texture_used_in_tx(
                TextureId {
                    slot: target.slot,
                    generation: target.generation,
                },
                tx_id,
                serial,
                &self.ring,
            );
        }
        for vp in viewports {
            if let Err(err) = self
                .registry
                .validate_viewport_source_in_ring(vp, queue_id, serial, &self.ring)
            {
                self.ring.cancel_reservation(reservation);
                return Err(err);
            }
        }
        self.ring.commit_reservation(reservation);

        self.recorded_plans.push(RecordedFrameSummary {
            serial,
            surface,
            upload_count: plan.uploads.len(),
            upload_bytes: plan.upload_bytes(),
            offscreen_pass_count: plan.offscreen_targets.len(),
            viewport_count: viewports.len(),
            presented: plan.present_surface,
        });

        if auto_complete {
            let gpu_ms = self.profiling_level.is_enabled().then_some(0.05);
            self.ring.mark_completed(serial, gpu_ms);
        }
        let retired = self.ring.collect_completed_retirements();
        let cpu_encode_ms = if self.profiling_level.is_enabled() {
            0.05
        } else {
            0.0
        };
        let gpu_exec_ms = if self.profiling_level.is_enabled() {
            self.ring.last_gpu_exec_ms()
        } else {
            0.0
        };
        Ok(FrameDiagnostics {
            serial,
            cpu_encode_ms,
            gpu_exec_ms,
            upload_bytes: plan.upload_bytes(),
            draw_calls: plan.draw_call_estimate,
            cache_used_bytes: self.cache_budget.used_bytes(),
            retired_count: retired,
        })
    }
}

impl GpuDevice for RecordingDevice {
    #[inline]
    fn backend_kind(&self) -> GpuBackendKind {
        GpuBackendKind::Recording
    }

    #[inline]
    fn device_id(&self) -> DeviceId {
        self.device_id()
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
        RecordingDevice::set_profiling_level(self, level);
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
        _cpu_readable: bool,
    ) -> Result<(TextureId, TextureViewId), GpuError> {
        self.create_texture(desc)
    }

    fn create_texture_ex(
        &mut self,
        desc: TextureDescEx,
        _cpu_readable: bool,
    ) -> Result<(TextureId, TextureViewId), GpuError> {
        self.create_texture_ex(desc)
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
        self.write_buffer(id, offset, bytes)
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
