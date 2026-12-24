use std::any::Any;
use std::ptr::NonNull;
use std::sync::Arc;
use std::time::Instant;

use block2::RcBlock;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandQueue, MTLDevice, MTLDrawable,
};
use objc2_quartz_core::CAMetalDrawable;

use super::MetalGpu;
use super::surface::SurfaceFrame;
use crate::device::{GpuBackendKind, GpuFrameContext};
use crate::frame::{FRAME_SLOT_COUNT, FrameDiagnostics, FrameSlotReservation};
use crate::resource::{DeviceId, GpuError, QueueId, SubmissionSerial, TransactionId};

/// Active non-blocking host frame transaction owning a reserved ring slot and Metal command buffer (§4.3).
/// Must be finalized **exactly once** via `MetalGpu::commit_frame` / `commit_frame_present`
/// or rolled back via `MetalGpu::cancel_frame`.
pub struct FrameTransaction {
    pub(super) device_id: DeviceId,
    pub(super) queue_id: QueueId,
    pub(super) reservation: FrameSlotReservation,
    pub(super) prev_staging_offset: usize,
    pub(super) started_at: Option<Instant>,
    pub(super) cmd_buf: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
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
    pub fn command_buffer(&self) -> &ProtocolObject<dyn MTLCommandBuffer> {
        &self.cmd_buf
    }
}

impl GpuFrameContext for FrameTransaction {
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

impl MetalGpu {
    /// Strictly non-blocking transactional frame start (§4.3).
    /// Returns `Err(GpuError::WouldBlock)` WITHOUT mutating `active_slot`, `next_serial`,
    /// `slot_serials`, or `staging_offsets` if both in-flight frame slots are busy or another
    /// transaction is already active.
    pub fn try_begin_frame(&mut self) -> Result<FrameTransaction, GpuError> {
        self.check_operational()?;
        self.ring.collect_completed_retirements();
        let reservation = self.ring.try_reserve_submission()?;
        let slot = reservation.slot;
        let prev_staging_offset = self.staging_offsets[slot];
        self.staging_offsets[slot] = 0;
        self.staging_replaced_in_tx[slot] = false;

        let cmd_buf = match self.queue.commandBuffer() {
            Some(cb) => cb,
            None => {
                self.staging_offsets[slot] = prev_staging_offset;
                self.ring.cancel_reservation(reservation);
                return Err(GpuError::Backend(
                    "MTLCommandQueue::commandBuffer returned nil".into(),
                ));
            }
        };

        let started_at = self.profiling_level.is_enabled().then(Instant::now);
        if self.profiling_level.is_detailed() {
            self.update_gpu_ticks_to_ms();
        }

        Ok(FrameTransaction {
            device_id: self.device_id,
            queue_id: self.queue_id,
            reservation,
            prev_staging_offset,
            started_at,
            cmd_buf,
        })
    }

    /// Commits a reserved `FrameTransaction` with an optional acquired `SurfaceFrame`.
    pub fn commit_frame_present(
        &mut self,
        tx: FrameTransaction,
        surface_frame: Option<SurfaceFrame>,
        wait_for_completion: bool,
    ) -> FrameDiagnostics {
        self.commit_frame(
            tx,
            surface_frame.as_ref().map(|sf| sf.drawable()),
            wait_for_completion,
        )
    }

    /// Commits a reserved `FrameTransaction`, attaching completion & optional presentation handlers
    /// without blocking the main thread unless `wait_for_completion` is explicitly true (§4.3).
    pub fn commit_frame(
        &mut self,
        tx: FrameTransaction,
        drawable: Option<&ProtocolObject<dyn CAMetalDrawable>>,
        wait_for_completion: bool,
    ) -> FrameDiagnostics {
        let slot = tx.reservation.slot;
        let started_at = tx.started_at;
        self.staging_replaced_in_tx[slot] = false;
        let serial = self.ring.commit_reservation(tx.reservation);
        self.finalize_and_commit_cb(
            slot,
            serial,
            started_at,
            &tx.cmd_buf,
            drawable,
            wait_for_completion,
        )
    }

    /// Rolls back an uncommitted `FrameTransaction`, restoring the slot reservation, staging offset,
    /// and any deferred retirements queued solely for this cancelled transaction (§4.3).
    pub fn cancel_frame(&mut self, tx: FrameTransaction) {
        let slot = tx.reservation.slot;
        if self.staging_replaced_in_tx[slot] {
            self.staging_offsets[slot] = 0;
            self.staging_replaced_in_tx[slot] = false;
        } else {
            self.staging_offsets[slot] = tx.prev_staging_offset.min(self.staging_caps[slot]);
        }
        drop(tx.cmd_buf);
        self.ring.cancel_reservation(tx.reservation);
    }

    /// Test-only helper that commits the ring slot reservation without submitting the command buffer
    /// to the Metal queue, deterministically simulating an in-flight uncompleted GPU slot (§8.1).
    pub fn commit_reservation_without_submit_for_test(
        &mut self,
        tx: FrameTransaction,
    ) -> SubmissionSerial {
        let slot = tx.reservation.slot;
        self.staging_replaced_in_tx[slot] = false;
        let serial = self.ring.commit_reservation(tx.reservation);
        drop(tx.cmd_buf);
        serial
    }

    /// Explicitly waits for the next ring slot's prior command buffer to complete; used ONLY by
    /// blocking offscreen test/capture paths — NEVER in interactive redraws.
    pub fn wait_for_next_slot_if_blocking(&mut self) {
        if self.ring.is_next_slot_ready() {
            return;
        }
        let next_slot = self.ring.next_slot_index();
        let slot_serial = self.ring.slot_serial(next_slot);
        let collect_gpu_time = self.profiling_level.is_enabled();
        if let Some(cb) = self.last_slot_cmd_buffers[next_slot].as_ref() {
            cb.waitUntilCompleted();
            let gpu_ms = if collect_gpu_time {
                let start = cb.GPUStartTime();
                let end = cb.GPUEndTime();
                if end > start && start > 0.0 {
                    Some((end - start) * 1000.0)
                } else {
                    None
                }
            } else {
                None
            };
            let ok = cb.status() != MTLCommandBufferStatus::Error;
            let (err_desc, fatal) = if !ok {
                inspect_cb_error(cb)
            } else {
                (None, false)
            };
            self.ring
                .shared_ledger()
                .record_completion(slot_serial, ok, gpu_ms, err_desc, fatal);
        }
        self.ring.collect_completed_retirements();
    }

    /// Waits for all in-flight command buffers across every ring slot to complete and flushes
    /// all pending deferred retirements (used on deterministic renderer/host shutdown).
    pub fn wait_for_idle(&mut self) {
        for slot in 0..FRAME_SLOT_COUNT {
            let slot_serial = self.ring.slot_serial(slot);
            if let Some(cb) = self.last_slot_cmd_buffers[slot].take() {
                let st = cb.status();
                if st == MTLCommandBufferStatus::Committed
                    || st == MTLCommandBufferStatus::Scheduled
                {
                    cb.waitUntilCompleted();
                }
                if slot_serial > self.ring.completed_serial() {
                    let ok = cb.status() != MTLCommandBufferStatus::Error;
                    let (err_desc, fatal) = if !ok {
                        inspect_cb_error(&cb)
                    } else {
                        (None, false)
                    };
                    self.ring
                        .shared_ledger()
                        .record_completion(slot_serial, ok, None, err_desc, fatal);
                }
            }
        }
        self.ring.collect_completed_retirements();
    }

    fn finalize_and_commit_cb(
        &mut self,
        slot: usize,
        serial: SubmissionSerial,
        started_at: Option<Instant>,
        cmd_buf: &ProtocolObject<dyn MTLCommandBuffer>,
        drawable: Option<&ProtocolObject<dyn CAMetalDrawable>>,
        wait_for_completion: bool,
    ) -> FrameDiagnostics {
        let ledger = self.ring.shared_ledger();
        let ledger_for_cb = Arc::clone(&ledger);
        let ledger_for_pres = Arc::clone(&ledger);
        let wakeup = self.wakeup.clone();
        let collect_gpu_time = self.profiling_level.is_enabled();

        let block = RcBlock::new(move |cb: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
            let cb_ref = unsafe { cb.as_ref() };
            let ok = cb_ref.status() != MTLCommandBufferStatus::Error;
            let (err_desc, fatal) = if !ok {
                inspect_cb_error(cb_ref)
            } else {
                (None, false)
            };
            let gpu_ms = if collect_gpu_time {
                let start = cb_ref.GPUStartTime();
                let end = cb_ref.GPUEndTime();
                if end > start && start > 0.0 {
                    Some((end - start) * 1000.0)
                } else {
                    None
                }
            } else {
                None
            };
            ledger_for_cb.record_completion(serial, ok, gpu_ms, err_desc, fatal);
            if let Some(ref cb_wake) = wakeup {
                cb_wake(serial);
            }
        });
        unsafe {
            cmd_buf.addCompletedHandler(RcBlock::as_ptr(&block));
        }

        if let Some(drw) = drawable {
            let mtl_drw: &ProtocolObject<dyn MTLDrawable> = ProtocolObject::from_ref(drw);
            let pres_block = RcBlock::new(move |_d: NonNull<ProtocolObject<dyn MTLDrawable>>| {
                ledger_for_pres.record_presented(serial);
            });
            unsafe {
                mtl_drw.addPresentedHandler(RcBlock::as_ptr(&pres_block));
            }
            cmd_buf.presentDrawable(mtl_drw);
        }
        cmd_buf.commit();
        self.last_slot_cmd_buffers[slot % FRAME_SLOT_COUNT] = Some(objc2::Message::retain(cmd_buf));
        let cpu_encode_ms = started_at
            .map(|t0| t0.elapsed().as_secs_f64() * 1000.0)
            .unwrap_or(0.0);
        if wait_for_completion {
            cmd_buf.waitUntilCompleted();
            let gpu_ms = if collect_gpu_time {
                let start = cmd_buf.GPUStartTime();
                let end = cmd_buf.GPUEndTime();
                if end > start && start > 0.0 {
                    Some((end - start) * 1000.0)
                } else {
                    None
                }
            } else {
                None
            };
            let ok = cmd_buf.status() != MTLCommandBufferStatus::Error;
            let (err_desc, fatal) = if !ok {
                inspect_cb_error(cmd_buf)
            } else {
                (None, false)
            };
            ledger.record_completion(serial, ok, gpu_ms, err_desc, fatal);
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
}

pub(super) fn inspect_cb_error(cb: &ProtocolObject<dyn MTLCommandBuffer>) -> (Option<String>, bool) {
    if let Some(err) = cb.error() {
        let code = err.code();
        let desc = format!("MTLCommandBufferError(code={code}): {err}");
        let fatal = code == 7 || cb.device().newCommandQueue().is_none();
        (Some(desc), fatal)
    } else {
        (
            Some("MTLCommandBufferStatus::Error (unspecified error)".into()),
            cb.device().newCommandQueue().is_none(),
        )
    }
}
