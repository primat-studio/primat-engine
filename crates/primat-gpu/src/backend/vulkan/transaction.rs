use std::any::Any;
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::Instant;

use ash::vk;

use super::VulkanGpu;
use super::loader::VulkanDeviceCore;
use super::surface::SurfaceFrame;
use super::timing::{read_frame_slot_gpu_ms, timestamp_mask_for_bits};
use crate::backend::CompletionWakeup;
use crate::device::{GpuBackendKind, GpuFrameContext};
use crate::frame::{
    FRAME_SLOT_COUNT, FrameDiagnostics, FrameSlotReservation, SharedCompletionLedger,
};
use crate::resource::{DeviceId, GpuError, QueueId, SubmissionSerial, TransactionId};

/// Active non-blocking host frame transaction owning a reserved ring slot and primary `VkCommandBuffer` (§4.3).
/// Must be finalized **exactly once** via `VulkanGpu::commit_frame` / `commit_frame_present`
/// or rolled back via `VulkanGpu::cancel_frame`.
pub struct FrameTransaction {
    pub(super) device_id: DeviceId,
    pub(super) queue_id: QueueId,
    pub(super) reservation: FrameSlotReservation,
    pub(super) prev_staging_offset: usize,
    pub(super) started_at: Option<Instant>,
    pub(super) cmd_buf: vk::CommandBuffer,
    pub(super) has_frame_timestamps: bool,
}

impl FrameTransaction {
    #[inline]
    pub fn started_at(&self) -> Option<Instant> {
        self.started_at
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

    #[inline]
    pub fn command_buffer(&self) -> vk::CommandBuffer {
        self.cmd_buf
    }
}

impl GpuFrameContext for FrameTransaction {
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

pub(super) enum WorkerMsg {
    WaitFence {
        slot: usize,
        fence: vk::Fence,
        serial: SubmissionSerial,
        timestamp_pool: vk::QueryPool,
        timestamp_mask: u64,
        gpu_ticks_to_ms: f64,
        collect_gpu_time: bool,
        wakeup: Option<CompletionWakeup>,
    },
    Shutdown,
}

pub(super) struct CompletionWorker {
    tx: Option<Sender<WorkerMsg>>,
    notify_pair: Arc<(Mutex<u64>, Condvar)>,
    handle: Option<JoinHandle<()>>,
}

impl CompletionWorker {
    pub(super) fn spawn(
        core: Arc<VulkanDeviceCore>,
        ledger: Arc<SharedCompletionLedger>,
    ) -> Self {
        let (tx, rx) = mpsc::channel::<WorkerMsg>();
        let notify_pair = Arc::new((Mutex::new(0u64), Condvar::new()));
        let notify_clone = Arc::clone(&notify_pair);

        let handle = std::thread::Builder::new()
            .name("primat-vk-fence-worker".into())
            .spawn(move || {
                while let Ok(msg) = rx.recv() {
                    match msg {
                        WorkerMsg::Shutdown => break,
                        WorkerMsg::WaitFence {
                            slot,
                            fence,
                            serial,
                            timestamp_pool,
                            timestamp_mask,
                            gpu_ticks_to_ms,
                            collect_gpu_time,
                            wakeup,
                        } => {
                            let wait_res =
                                unsafe { core.device.wait_for_fences(&[fence], true, u64::MAX) };
                            let (ok, err_desc, fatal) = match wait_res {
                                Ok(()) => (true, None, false),
                                Err(vk::Result::ERROR_DEVICE_LOST) => (
                                    false,
                                    Some("vkWaitForFences reported VK_ERROR_DEVICE_LOST".into()),
                                    true,
                                ),
                                Err(e) => {
                                    (false, Some(format!("vkWaitForFences failed: {e}")), false)
                                }
                            };
                            let gpu_ms = if ok && collect_gpu_time {
                                read_frame_slot_gpu_ms(
                                    &core,
                                    timestamp_pool,
                                    slot,
                                    timestamp_mask,
                                    gpu_ticks_to_ms,
                                )
                            } else {
                                None
                            };
                            ledger.record_completion(serial, ok, gpu_ms, err_desc, fatal);
                            if let Ok(mut done_ser) = notify_clone.0.lock() {
                                *done_ser = (*done_ser).max(serial.0);
                                notify_clone.1.notify_all();
                            }
                            if let Some(cb) = wakeup {
                                cb(serial);
                            }
                        }
                    }
                }
            })
            .expect("failed spawning Vulkan fence completion worker thread");

        Self {
            tx: Some(tx),
            notify_pair,
            handle: Some(handle),
        }
    }

    pub(super) fn enqueue(&self, msg: WorkerMsg) {
        if let Some(ref tx) = self.tx {
            let _ = tx.send(msg);
        }
    }

    pub(super) fn wait_until_serial(&self, target: SubmissionSerial) {
        let (lock, cv) = &*self.notify_pair;
        let Ok(mut guard) = lock.lock() else {
            return;
        };
        while *guard < target.0 {
            match cv.wait(guard) {
                Ok(g) => guard = g,
                Err(_) => break,
            }
        }
    }

    pub(super) fn shutdown(&mut self) {
        if let Some(tx) = self.tx.take() {
            let _ = tx.send(WorkerMsg::Shutdown);
        }
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for CompletionWorker {
    fn drop(&mut self) {
        self.shutdown();
    }
}

impl VulkanGpu {
    /// Strictly non-blocking transactional frame start (§4.3).
    /// Returns `Err(GpuError::WouldBlock)` WITHOUT mutating `active_slot`, `next_serial`,
    /// `slot_serials`, or `staging_offsets` if both in-flight frame slots are busy or another
    /// transaction is already active.
    pub fn try_begin_frame(&mut self) -> Result<FrameTransaction, GpuError> {
        self.check_operational()?;
        self.ring.collect_completed_retirements();
        let reservation = self.ring.try_reserve_submission()?;
        let slot = reservation.slot;

        if let Err(e) = unsafe {
            self.core
                .device
                .reset_command_pool(self.slot_cmd_pools[slot], vk::CommandPoolResetFlags::empty())
        } {
            self.ring.cancel_reservation(reservation);
            return Err(GpuError::Backend(format!("vkResetCommandPool failed: {e}")));
        }

        let cmd_buf = self.slot_cmd_buffers[slot];
        let begin_info = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        if let Err(e) = unsafe { self.core.device.begin_command_buffer(cmd_buf, &begin_info) } {
            self.ring.cancel_reservation(reservation);
            return Err(GpuError::Backend(format!(
                "vkBeginCommandBuffer failed: {e}"
            )));
        }

        let prev_staging_offset = self.staging_offsets[slot];
        self.staging_offsets[slot] = 0;
        self.staging_replaced_in_tx[slot] = false;

        let started_at = self.profiling_level.is_enabled().then(Instant::now);
        let mut has_frame_timestamps = false;
        if self.profiling_level.is_enabled()
            && self.frame_timestamp_pool != vk::QueryPool::null()
        {
            let first_q = (slot * 2) as u32;
            unsafe {
                self.core.device.cmd_reset_query_pool(
                    cmd_buf,
                    self.frame_timestamp_pool,
                    first_q,
                    2,
                );
                self.core.device.cmd_write_timestamp2(
                    cmd_buf,
                    vk::PipelineStageFlags2::TOP_OF_PIPE,
                    self.frame_timestamp_pool,
                    first_q,
                );
            }
            has_frame_timestamps = true;
        }

        Ok(FrameTransaction {
            device_id: self.device_id,
            queue_id: self.queue_id,
            reservation,
            prev_staging_offset,
            started_at,
            cmd_buf,
            has_frame_timestamps,
        })
    }

    /// Commits a reserved `FrameTransaction` with an optional `SurfaceFrame` (symmetric with `MetalGpu`).
    pub fn commit_frame(
        &mut self,
        tx: FrameTransaction,
        surface_frame: Option<SurfaceFrame>,
        wait_for_completion: bool,
    ) -> FrameDiagnostics {
        self.commit_frame_present(tx, surface_frame, wait_for_completion)
    }

    /// Commits a reserved `FrameTransaction`, submitting via `vkQueueSubmit2` and optionally presenting
    /// `surface_frame`, signaling async fence completion on the background worker unless `wait_for_completion` is true.
    pub fn commit_frame_present(
        &mut self,
        tx: FrameTransaction,
        surface_frame: Option<SurfaceFrame>,
        wait_for_completion: bool,
    ) -> FrameDiagnostics {
        let slot = tx.reservation.slot;
        let started_at = tx.started_at;
        let cmd_buf = tx.cmd_buf;
        let has_ts = tx.has_frame_timestamps;
        self.staging_replaced_in_tx[slot] = false;
        let serial = self.ring.commit_reservation(tx.reservation);

        if has_ts && self.frame_timestamp_pool != vk::QueryPool::null() {
            unsafe {
                self.core.device.cmd_write_timestamp2(
                    cmd_buf,
                    vk::PipelineStageFlags2::BOTTOM_OF_PIPE,
                    self.frame_timestamp_pool,
                    (slot * 2 + 1) as u32,
                );
            }
        }

        let end_res = unsafe { self.core.device.end_command_buffer(cmd_buf) };
        let ledger = self.ring.shared_ledger();
        if let Err(e) = end_res {
            ledger.record_completion(
                serial,
                false,
                None,
                Some(format!("vkEndCommandBuffer failed: {e}")),
                e == vk::Result::ERROR_DEVICE_LOST,
            );
            return FrameDiagnostics {
                serial,
                cpu_encode_ms: 0.0,
                gpu_exec_ms: 0.0,
                upload_bytes: 0,
                draw_calls: 0,
                cache_used_bytes: self.cache_budget.used_bytes(),
                retired_count: self.ring.collect_completed_retirements(),
            };
        }

        let fence = self.slot_fences[slot];
        let _ = unsafe { self.core.device.reset_fences(&[fence]) };

        let mut wait_sem_infos: Vec<vk::SemaphoreSubmitInfo<'_>> = Vec::new();
        let mut signal_sem_infos: Vec<vk::SemaphoreSubmitInfo<'_>> = Vec::new();
        if let Some(ref sf) = surface_frame {
            wait_sem_infos.push(
                vk::SemaphoreSubmitInfo::default()
                    .semaphore(sf.acquire_semaphore)
                    .stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT),
            );
            signal_sem_infos.push(
                vk::SemaphoreSubmitInfo::default()
                    .semaphore(sf.render_finished_semaphore)
                    .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS),
            );
        }

        let cmd_buf_infos = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd_buf)];
        let submit_infos = [vk::SubmitInfo2::default()
            .wait_semaphore_infos(&wait_sem_infos)
            .command_buffer_infos(&cmd_buf_infos)
            .signal_semaphore_infos(&signal_sem_infos)];

        let submit_res = unsafe {
            self.core
                .device
                .queue_submit2(self.core.graphics_queue, &submit_infos, fence)
        };

        if let Err(e) = submit_res {
            let fatal = e == vk::Result::ERROR_DEVICE_LOST;
            if fatal {
                self.device_lost = true;
            }
            ledger.record_completion(
                serial,
                false,
                None,
                Some(format!("vkQueueSubmit2 failed: {e}")),
                fatal,
            );
            return FrameDiagnostics {
                serial,
                cpu_encode_ms: 0.0,
                gpu_exec_ms: 0.0,
                upload_bytes: 0,
                draw_calls: 0,
                cache_used_bytes: self.cache_budget.used_bytes(),
                retired_count: self.ring.collect_completed_retirements(),
            };
        }

        if let Some(sf) = surface_frame
            && let Some(ref sw_loader) = self.core.swapchain_loader
        {
            let wait_sems = [sf.render_finished_semaphore];
            let swapchains = [sf.swapchain];
            let image_indices = [sf.image_index];
            let present_info = vk::PresentInfoKHR::default()
                .wait_semaphores(&wait_sems)
                .swapchains(&swapchains)
                .image_indices(&image_indices);
            match unsafe { sw_loader.queue_present(self.core.graphics_queue, &present_info) } {
                Ok(suboptimal) => {
                    ledger.record_presented(serial);
                    if suboptimal
                        && let Some(surf) = self.surfaces.get_mut(&sf.surface_id)
                    {
                        surf.state.needs_reconfigure = true;
                    }
                }
                Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                    if let Some(surf) = self.surfaces.get_mut(&sf.surface_id) {
                        surf.state.needs_reconfigure = true;
                    }
                }
                Err(vk::Result::ERROR_DEVICE_LOST) => {
                    self.device_lost = true;
                }
                Err(_) => {}
            }
        }

        let cpu_encode_ms = started_at
            .map(|t0| t0.elapsed().as_secs_f64() * 1000.0)
            .unwrap_or(0.0);
        let collect_gpu_time = self.profiling_level.is_enabled();
        let ts_mask = timestamp_mask_for_bits(self.core.timestamp_valid_bits);

        if wait_for_completion {
            let wait_res = unsafe { self.core.device.wait_for_fences(&[fence], true, u64::MAX) };
            let (ok, err_desc, fatal) = match wait_res {
                Ok(()) => (true, None, false),
                Err(vk::Result::ERROR_DEVICE_LOST) => {
                    self.device_lost = true;
                    (
                        false,
                        Some("vkWaitForFences reported VK_ERROR_DEVICE_LOST".into()),
                        true,
                    )
                }
                Err(e) => (false, Some(format!("vkWaitForFences failed: {e}")), false),
            };
            let gpu_ms = if ok && collect_gpu_time && has_ts {
                read_frame_slot_gpu_ms(
                    &self.core,
                    self.frame_timestamp_pool,
                    slot,
                    ts_mask,
                    self.gpu_ticks_to_ms_scale,
                )
            } else {
                None
            };
            ledger.record_completion(serial, ok, gpu_ms, err_desc, fatal);
            if let Some(ref cb) = self.wakeup {
                cb(serial);
            }
        } else {
            self.slot_async_serials[slot] = serial;
            self.completion_worker.enqueue(WorkerMsg::WaitFence {
                slot,
                fence,
                serial,
                timestamp_pool: if has_ts {
                    self.frame_timestamp_pool
                } else {
                    vk::QueryPool::null()
                },
                timestamp_mask: ts_mask,
                gpu_ticks_to_ms: self.gpu_ticks_to_ms_scale,
                collect_gpu_time,
                wakeup: self.wakeup.clone(),
            });
        }

        let retired = self.ring.collect_completed_retirements();
        let gpu_exec_ms = if collect_gpu_time {
            self.ring
                .gpu_exec_ms_for_serial(serial)
                .unwrap_or_else(|| self.ring.last_gpu_exec_ms())
        } else {
            0.0
        };
        FrameDiagnostics {
            serial,
            cpu_encode_ms,
            gpu_exec_ms,
            upload_bytes: 0,
            draw_calls: 0,
            cache_used_bytes: self.cache_budget.used_bytes(),
            retired_count: retired,
        }
    }

    /// Rolls back an uncommitted `FrameTransaction`, restoring the slot reservation, staging offset,
    /// and any deferred retirements queued solely for this cancelled transaction (§4.3).
    pub fn cancel_frame(&mut self, tx: FrameTransaction) {
        let slot = tx.reservation.slot;
        let _ = unsafe { self.core.device.end_command_buffer(tx.cmd_buf) };
        if self.staging_replaced_in_tx[slot] {
            self.staging_offsets[slot] = 0;
            self.staging_replaced_in_tx[slot] = false;
        } else {
            self.staging_offsets[slot] = tx.prev_staging_offset.min(self.staging_caps[slot]);
        }
        self.ring.cancel_reservation(tx.reservation);
    }

    /// Test-only helper that commits the ring slot reservation without submitting the command buffer
    /// to the Vulkan queue, deterministically simulating an in-flight uncompleted GPU slot (§8.1).
    pub fn commit_reservation_without_submit_for_test(
        &mut self,
        tx: FrameTransaction,
    ) -> SubmissionSerial {
        let slot = tx.reservation.slot;
        let _ = unsafe { self.core.device.end_command_buffer(tx.cmd_buf) };
        self.staging_replaced_in_tx[slot] = false;
        self.ring.commit_reservation(tx.reservation)
    }

    /// Explicitly waits for the next ring slot's prior async submission to complete; used ONLY by
    /// blocking offscreen test/capture paths — NEVER in interactive redraws.
    pub fn wait_for_next_slot_if_blocking(&mut self) {
        if self.ring.is_next_slot_ready() {
            return;
        }
        let next_slot = self.ring.next_slot_index();
        let slot_serial = self.ring.slot_serial(next_slot);
        if self.slot_async_serials[next_slot] == slot_serial
            && self.ring.completed_serial() < slot_serial
        {
            self.completion_worker.wait_until_serial(slot_serial);
        }
        self.ring.collect_completed_retirements();
    }

    /// Waits for all in-flight GPU work across every ring slot to complete and flushes
    /// all pending deferred retirements (used on deterministic renderer/host shutdown).
    pub fn wait_for_idle(&mut self) {
        for slot in 0..FRAME_SLOT_COUNT {
            let async_ser = self.slot_async_serials[slot];
            if async_ser.0 > 0 && self.ring.completed_serial() < async_ser {
                self.completion_worker.wait_until_serial(async_ser);
            }
        }
        unsafe {
            let _ = self.core.device.device_wait_idle();
        }
        self.ring.collect_completed_retirements();
    }
}
