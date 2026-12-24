use std::collections::{HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use crate::resource::{
    Extent2D, GpuError, SubmissionSerial, TextureId, TextureViewId, TransactionId,
};

/// Two in-flight frame slots per device (§4.1).
pub const FRAME_SLOT_COUNT: usize = 2;

/// Region for a partial texture upload (atlas dirty rects, icon uploads).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextureRegion {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl TextureRegion {
    #[inline]
    pub const fn full(extent: Extent2D) -> Self {
        Self {
            x: 0,
            y: 0,
            width: extent.width,
            height: extent.height,
        }
    }
}

/// CPU-to-GPU upload queued at the beginning of a `FramePlan`.
#[derive(Debug, Clone)]
pub struct TextureUploadOp {
    pub texture: TextureId,
    pub region: TextureRegion,
    pub bytes_per_row: u32,
    pub data: Vec<u8>,
}

/// Clear color in linear premultiplied RGBA.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LinearClearColor {
    pub r: f32,
    pub g: f32,
    pub b: f32,
    pub a: f32,
}

impl LinearClearColor {
    pub const DARK_DEFAULT: Self = Self {
        r: 0.00185,
        g: 0.00202,
        b: 0.00252,
        a: 1.0,
    };

    pub const TRANSPARENT: Self = Self {
        r: 0.0,
        g: 0.0,
        b: 0.0,
        a: 0.0,
    };
}

/// Explicit ordered execution plan for a single host frame (§4.1).
/// Always executes in order: uploads -> offscreen passes -> main composition -> present.
#[derive(Debug, Default)]
pub struct FramePlan {
    pub uploads: Vec<TextureUploadOp>,
    pub offscreen_targets: Vec<TextureViewId>,
    pub clear_color: Option<LinearClearColor>,
    pub present_surface: bool,
    pub draw_call_estimate: u32,
}

impl FramePlan {
    pub fn clear(&mut self) {
        self.uploads.clear();
        self.offscreen_targets.clear();
        self.clear_color = None;
        self.present_surface = false;
        self.draw_call_estimate = 0;
    }

    pub fn upload_bytes(&self) -> usize {
        self.uploads.iter().map(|u| u.data.len()).sum()
    }
}

/// Per-frame diagnostic timings measured on CPU and GPU independently (§8).
#[derive(Debug, Clone, Copy, Default)]
pub struct FrameDiagnostics {
    pub serial: SubmissionSerial,
    pub cpu_encode_ms: f64,
    pub gpu_exec_ms: f64,
    pub upload_bytes: usize,
    pub draw_calls: u32,
    pub cache_used_bytes: usize,
    pub retired_count: usize,
}

/// Lifecycle stage of a single GPU submission (§4.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SubmissionStatus {
    Encoded,
    Submitted,
    Completed { ok: bool },
    Presented,
}

/// Fine-grained transactional lifecycle state of GPU work associated with `(TransactionId, SubmissionSerial)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WorkLifecycle {
    /// Currently being encoded into an active uncommitted `FrameTransaction` / reservation.
    Encoded,
    /// Committed to the GPU queue; execution has not yet completed.
    Submitted,
    /// Execution completed on the GPU without command-buffer error.
    Completed,
    /// Execution failed on the GPU (or was aborted due to device loss).
    Failed,
    /// Transaction was cancelled before submission (or never existed).
    Cancelled,
}

/// Resource retirement requirement accounting for both committed GPU submissions and any
/// currently-encoding transaction, without deadlocking if that transaction is later cancelled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RetirementTicket {
    pub committed_serial: SubmissionSerial,
    pub pending_tx: Option<(TransactionId, SubmissionSerial)>,
}

impl RetirementTicket {
    #[inline]
    pub const fn from_serial(serial: SubmissionSerial) -> Self {
        Self {
            committed_serial: serial,
            pending_tx: None,
        }
    }

    /// Returns `true` when all GPU work required by this ticket has completed (or been cancelled).
    pub fn is_ready(&self, ring: &FrameSlotRing) -> bool {
        if self.committed_serial > ring.completed_serial() {
            return false;
        }
        if let Some((tx_id, tx_serial)) = self.pending_tx {
            return match ring.work_state(tx_id, tx_serial) {
                WorkLifecycle::Cancelled
                | WorkLifecycle::Completed
                | WorkLifecycle::Failed => true,
                WorkLifecycle::Encoded | WorkLifecycle::Submitted => false,
            };
        }
        true
    }
}

/// Snapshot of the currently active reservation inside `FrameSlotRing`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ActiveReservationInfo {
    pub tx_id: TransactionId,
    pub slot: usize,
    pub serial: SubmissionSerial,
    prev_active_slot: usize,
    prev_slot_serial: SubmissionSerial,
}

/// Linear non-copyable reservation token for a host frame slot (§4.3).
/// Must be finalized **exactly once** via `FrameSlotRing::commit_reservation` or `FrameSlotRing::cancel_reservation`.
#[derive(Debug)]
pub struct FrameSlotReservation {
    pub tx_id: TransactionId,
    pub slot: usize,
    pub serial: SubmissionSerial,
    prev_active_slot: usize,
    prev_slot_serial: SubmissionSerial,
    finalized: bool,
}

impl FrameSlotReservation {
    #[inline]
    pub(crate) fn mark_finalized(&mut self) {
        self.finalized = true;
    }
}

impl Drop for FrameSlotReservation {
    fn drop(&mut self) {
        if !self.finalized && !std::thread::panicking() {
            panic!(
                "FrameSlotReservation {:?} (slot {}, serial {:?}) dropped without being finalized via commit_reservation or cancel_reservation",
                self.tx_id, self.slot, self.serial
            );
        }
    }
}

#[derive(Default)]
struct FailureDetails {
    failed_serials: HashSet<SubmissionSerial>,
    last_error: Option<(SubmissionSerial, String)>,
    device_lost_reason: Option<String>,
}

const TIMING_HISTORY_SLOTS: usize = 16;

struct TimingHistoryRing {
    entries: [(SubmissionSerial, f64); TIMING_HISTORY_SLOTS],
    next_idx: usize,
}

impl Default for TimingHistoryRing {
    fn default() -> Self {
        Self {
            entries: [(SubmissionSerial(0), 0.0); TIMING_HISTORY_SLOTS],
            next_idx: 0,
        }
    }
}

/// Thread-safe completion & error ledger shared between `FrameSlotRing` and backend GPU completion handlers.
#[derive(Default)]
pub struct SharedCompletionLedger {
    completed_serial: AtomicU64,
    failed_submissions: AtomicU64,
    presented_serial: AtomicU64,
    last_gpu_exec_ms_bits: AtomicU64,
    async_device_lost: AtomicBool,
    failures: Mutex<FailureDetails>,
    timings: Mutex<TimingHistoryRing>,
}

impl SharedCompletionLedger {
    pub fn record_completion(
        &self,
        serial: SubmissionSerial,
        ok: bool,
        gpu_exec_ms: Option<f64>,
        error_desc: Option<String>,
        fatal_device_lost: bool,
    ) {
        if !ok {
            if let Ok(mut guard) = self.failures.lock() {
                guard.failed_serials.insert(serial);
                let msg = error_desc.unwrap_or_else(|| format!("GPU submission {:?} failed", serial));
                if fatal_device_lost && guard.device_lost_reason.is_none() {
                    guard.device_lost_reason = Some(msg.clone());
                }
                guard.last_error = Some((serial, msg));
            }
            if fatal_device_lost {
                self.async_device_lost.store(true, Ordering::Release);
            }
            // Increment atomic failure count AFTER populating `failed_serials` under Release ordering
            // so Acquire readers are guaranteed to observe `serial` inside `failed_serials`.
            self.failed_submissions.fetch_add(1, Ordering::Release);
        }
        if let Some(ms) = gpu_exec_ms {
            self.last_gpu_exec_ms_bits
                .store(ms.to_bits(), Ordering::Relaxed);
            if let Ok(mut ring) = self.timings.lock() {
                if let Some(slot) = ring.entries.iter_mut().find(|(s, _)| *s == serial) {
                    slot.1 = ms;
                } else {
                    let idx = ring.next_idx % TIMING_HISTORY_SLOTS;
                    ring.entries[idx] = (serial, ms);
                    ring.next_idx = ring.next_idx.wrapping_add(1);
                }
            }
        }
        // Always advance completed_serial monotonically even on GPU error so retirements never deadlock (§4.3).
        advance_atomic_max(&self.completed_serial, serial.0);
    }

    pub fn gpu_exec_ms_for_serial(&self, serial: SubmissionSerial) -> Option<f64> {
        if serial.0 == 0 {
            return None;
        }
        let ring = self.timings.lock().ok()?;
        ring.entries
            .iter()
            .find_map(|&(s, ms)| (s == serial).then_some(ms))
    }

    pub fn clear_timings(&self) {
        self.last_gpu_exec_ms_bits
            .store(0.0f64.to_bits(), Ordering::Relaxed);
        if let Ok(mut ring) = self.timings.lock() {
            *ring = TimingHistoryRing::default();
        }
    }

    #[inline]
    pub fn record_presented(&self, serial: SubmissionSerial) {
        advance_atomic_max(&self.presented_serial, serial.0);
    }
}

struct DeferredRetirement {
    ticket: RetirementTicket,
    release: Box<dyn FnOnce() + Send>,
}

/// Manages 2-frame-slot submission serials, non-blocking transactional slot reservation,
/// submission/cancellation/failure tracking, and deferred retirement after GPU completion (§4.3).
pub struct FrameSlotRing {
    next_serial: u64,
    next_tx_id: u64,
    ledger: Arc<SharedCompletionLedger>,
    cancelled_tx_ids: HashSet<TransactionId>,
    slot_serials: [SubmissionSerial; FRAME_SLOT_COUNT],
    active_slot: usize,
    active_reservation: Option<ActiveReservationInfo>,
    active_cancel_hooks: Vec<Box<dyn FnOnce() + Send>>,
    retirements: VecDeque<DeferredRetirement>,
}

impl Default for FrameSlotRing {
    fn default() -> Self {
        Self::new()
    }
}

impl FrameSlotRing {
    pub fn new() -> Self {
        Self {
            next_serial: 1,
            next_tx_id: 1,
            ledger: Arc::new(SharedCompletionLedger {
                completed_serial: AtomicU64::new(0),
                failed_submissions: AtomicU64::new(0),
                presented_serial: AtomicU64::new(0),
                last_gpu_exec_ms_bits: AtomicU64::new(0.0f64.to_bits()),
                async_device_lost: AtomicBool::new(false),
                failures: Mutex::new(FailureDetails::default()),
                timings: Mutex::new(TimingHistoryRing::default()),
            }),
            cancelled_tx_ids: HashSet::new(),
            slot_serials: [SubmissionSerial(0); FRAME_SLOT_COUNT],
            active_slot: 0,
            active_reservation: None,
            active_cancel_hooks: Vec::new(),
            retirements: VecDeque::new(),
        }
    }

    #[inline]
    pub fn shared_ledger(&self) -> Arc<SharedCompletionLedger> {
        Arc::clone(&self.ledger)
    }

    #[inline]
    pub fn completed_serial(&self) -> SubmissionSerial {
        SubmissionSerial(self.ledger.completed_serial.load(Ordering::Acquire))
    }

    #[inline]
    pub fn failed_submissions(&self) -> u64 {
        self.ledger.failed_submissions.load(Ordering::Acquire)
    }

    #[inline]
    pub fn is_serial_failed(&self, serial: SubmissionSerial) -> bool {
        if serial.0 == 0 || self.ledger.failed_submissions.load(Ordering::Acquire) == 0 {
            return false;
        }
        self.ledger
            .failures
            .lock()
            .map(|g| g.failed_serials.contains(&serial))
            .unwrap_or(false)
    }

    pub fn last_submission_error(&self) -> Option<(SubmissionSerial, String)> {
        if self.ledger.failed_submissions.load(Ordering::Acquire) == 0 {
            return None;
        }
        self.ledger
            .failures
            .lock()
            .ok()
            .and_then(|g| g.last_error.clone())
    }

    #[inline]
    pub fn async_device_lost_reason(&self) -> Option<String> {
        if !self.ledger.async_device_lost.load(Ordering::Acquire) {
            return None;
        }
        self.ledger
            .failures
            .lock()
            .ok()
            .and_then(|g| g.device_lost_reason.clone())
            .or_else(|| Some("GPU command buffer reported fatal device error".into()))
    }

    #[inline]
    pub fn presented_serial(&self) -> SubmissionSerial {
        SubmissionSerial(self.ledger.presented_serial.load(Ordering::Acquire))
    }

    #[inline]
    pub fn last_submitted_serial(&self) -> SubmissionSerial {
        SubmissionSerial(self.next_serial.saturating_sub(1))
    }

    /// Returns the `RetirementTicket` to attach to mid-frame deferred retirements (such as staging growth):
    /// waits for any prior committed work on the active slot AND any currently-encoding transaction,
    /// while releasing cleanly if the active transaction is subsequently cancelled.
    #[inline]
    pub fn current_retire_ticket(&self) -> RetirementTicket {
        match self.active_reservation {
            Some(res) => RetirementTicket {
                committed_serial: self.last_submitted_serial(),
                pending_tx: Some((res.tx_id, res.serial)),
            },
            None => RetirementTicket::from_serial(self.last_submitted_serial()),
        }
    }

    /// Returns the serial to attach to mid-frame work when a single serial is queried.
    #[inline]
    pub fn current_retire_serial(&self) -> SubmissionSerial {
        match self.active_reservation {
            Some(res) => res.serial,
            None => self.last_submitted_serial(),
        }
    }

    #[inline]
    pub fn last_gpu_exec_ms(&self) -> f64 {
        f64::from_bits(self.ledger.last_gpu_exec_ms_bits.load(Ordering::Relaxed))
    }

    #[inline]
    pub fn gpu_exec_ms_for_serial(&self, serial: SubmissionSerial) -> Option<f64> {
        self.ledger.gpu_exec_ms_for_serial(serial)
    }

    #[inline]
    pub fn clear_timings(&self) {
        self.ledger.clear_timings();
    }

    #[inline]
    pub fn has_active_reservation(&self) -> bool {
        self.active_reservation.is_some()
    }

    #[inline]
    pub fn active_reservation(&self) -> Option<ActiveReservationInfo> {
        self.active_reservation
    }

    #[inline]
    pub fn active_reservation_serial(&self) -> Option<SubmissionSerial> {
        self.active_reservation.map(|r| r.serial)
    }

    #[inline]
    pub fn is_tx_cancelled(&self, tx_id: TransactionId) -> bool {
        tx_id.0 == 0 || self.cancelled_tx_ids.contains(&tx_id)
    }

    /// Evaluates the authoritative `WorkLifecycle` of work tagged with `(tx_id, serial)`.
    pub fn work_state(&self, tx_id: TransactionId, serial: SubmissionSerial) -> WorkLifecycle {
        if tx_id.0 == 0 || serial.0 == 0 || tx_id.0 >= self.next_tx_id {
            return WorkLifecycle::Cancelled;
        }
        if let Some(active) = self.active_reservation
            && active.tx_id == tx_id
        {
            return WorkLifecycle::Encoded;
        }
        if self.cancelled_tx_ids.contains(&tx_id) {
            return WorkLifecycle::Cancelled;
        }
        if serial > self.last_submitted_serial() {
            return WorkLifecycle::Cancelled;
        }
        if serial > self.completed_serial() {
            return WorkLifecycle::Submitted;
        }
        if self.is_serial_failed(serial) {
            WorkLifecycle::Failed
        } else {
            WorkLifecycle::Completed
        }
    }

    /// Registers a rollback callback to execute automatically if the currently active reservation is cancelled.
    /// Dropped without running when the active reservation is committed.
    pub fn on_active_cancel(&mut self, hook: impl FnOnce() + Send + 'static) {
        if self.active_reservation.is_some() {
            self.active_cancel_hooks.push(Box::new(hook));
        }
    }

    #[inline]
    pub fn next_slot_index(&self) -> usize {
        self.active_slot
    }

    #[inline]
    pub fn slot_serial(&self, slot: usize) -> SubmissionSerial {
        self.slot_serials[slot % FRAME_SLOT_COUNT]
    }

    pub fn slot_for_serial(&self, serial: SubmissionSerial) -> Option<usize> {
        self.slot_serials.iter().position(|&s| s == serial)
    }

    /// Marks `serial` as completed on GPU (monotonic max), recording error status separately
    /// while ALWAYS advancing `completed_serial` so deferred retirements never deadlock (§4.3).
    pub fn mark_completed_with_status(
        &self,
        serial: SubmissionSerial,
        ok: bool,
        gpu_exec_ms: Option<f64>,
    ) {
        self.ledger
            .record_completion(serial, ok, gpu_exec_ms, None, false);
    }

    /// Marks `serial` as successfully completed on GPU (monotonic max) and records optional GPU duration.
    pub fn mark_completed(&self, serial: SubmissionSerial, gpu_exec_ms: Option<f64>) {
        self.mark_completed_with_status(serial, true, gpu_exec_ms);
    }

    /// Marks `serial` as presented on screen (monotonic max, distinct from GPU completion §4.3).
    pub fn mark_presented(&self, serial: SubmissionSerial) {
        self.ledger.record_presented(serial);
    }

    /// Returns whether the next frame slot is free without blocking.
    #[inline]
    pub fn is_next_slot_ready(&self) -> bool {
        self.slot_serials[self.active_slot] <= self.completed_serial()
    }

    /// Attempts a non-blocking reservation of the next frame slot (§4.3).
    /// Returns `Err(GpuError::WouldBlock)` WITHOUT mutating `active_slot`, `next_serial`, or
    /// `slot_serials` if both in-flight slots are still busy or another reservation is active.
    pub fn try_reserve_submission(&mut self) -> Result<FrameSlotReservation, GpuError> {
        if self.active_reservation.is_some() || !self.is_next_slot_ready() {
            return Err(GpuError::WouldBlock);
        }
        let slot = self.active_slot;
        let serial = SubmissionSerial(self.next_serial);
        let tx_id = TransactionId(self.next_tx_id);
        self.next_tx_id = self.next_tx_id.saturating_add(1);

        let info = ActiveReservationInfo {
            tx_id,
            slot,
            serial,
            prev_active_slot: self.active_slot,
            prev_slot_serial: self.slot_serials[slot],
        };
        self.active_reservation = Some(info);
        self.active_cancel_hooks.clear();

        Ok(FrameSlotReservation {
            tx_id,
            slot,
            serial,
            prev_active_slot: info.prev_active_slot,
            prev_slot_serial: info.prev_slot_serial,
            finalized: false,
        })
    }

    /// Commits an active reservation, advancing `next_serial`, recording `slot_serials[slot]`,
    /// and rotating `active_slot` to the next ring slot. Panics if `res` is not the active reservation.
    pub fn commit_reservation(&mut self, mut res: FrameSlotReservation) -> SubmissionSerial {
        assert!(!res.finalized, "FrameSlotReservation already finalized");
        let Some(active) = self.active_reservation.take() else {
            panic!("commit_reservation called with no active reservation");
        };
        assert_eq!(
            (active.tx_id, active.slot, active.serial),
            (res.tx_id, res.slot, res.serial),
            "commit_reservation called with mismatched reservation"
        );
        res.mark_finalized();
        self.active_cancel_hooks.clear();
        self.next_serial = self.next_serial.max(res.serial.0.saturating_add(1));
        self.slot_serials[res.slot] = res.serial;
        self.active_slot = (res.slot + 1) % FRAME_SLOT_COUNT;
        res.serial
    }

    /// Rolls back an uncommitted reservation cleanly without touching completed fences (§4.3),
    /// recording `tx_id` as cancelled, running registered cancel hooks, and reclaiming any
    /// deferred retirements that were only waiting on the cancelled transaction.
    pub fn cancel_reservation(&mut self, mut res: FrameSlotReservation) {
        assert!(!res.finalized, "FrameSlotReservation already finalized");
        let Some(active) = self.active_reservation.take() else {
            panic!("cancel_reservation called with no active reservation");
        };
        assert_eq!(
            (active.tx_id, active.slot, active.serial),
            (res.tx_id, res.slot, res.serial),
            "cancel_reservation called with mismatched reservation"
        );
        res.mark_finalized();
        self.cancelled_tx_ids.insert(res.tx_id);
        self.active_slot = res.prev_active_slot;
        self.slot_serials[res.slot] = res.prev_slot_serial;
        if self.next_serial == res.serial.0.saturating_add(1) {
            self.next_serial = res.serial.0;
        }
        let hooks = std::mem::take(&mut self.active_cancel_hooks);
        for hook in hooks {
            hook();
        }
        self.collect_completed_retirements();
    }

    /// Resets slot occupancy, marks any in-flight uncompleted submissions as failed,
    /// and flushes all pending retirements after a device-loss recovery (§4.3).
    pub fn reset_after_device_recovery(&mut self) {
        if let Some(active) = self.active_reservation.take() {
            self.cancelled_tx_ids.insert(active.tx_id);
        }
        let hooks = std::mem::take(&mut self.active_cancel_hooks);
        for hook in hooks {
            hook();
        }
        let prev_done = self.completed_serial().0;
        let last_sub = self.last_submitted_serial().0;
        if last_sub > prev_done {
            if let Ok(mut guard) = self.ledger.failures.lock() {
                for s in (prev_done + 1)..=last_sub {
                    guard.failed_serials.insert(SubmissionSerial(s));
                }
            }
            self.ledger
                .failed_submissions
                .fetch_add(last_sub - prev_done, Ordering::Release);
        }
        self.ledger.async_device_lost.store(false, Ordering::Release);
        if let Ok(mut guard) = self.ledger.failures.lock() {
            guard.device_lost_reason = None;
        }
        advance_atomic_max(&self.ledger.completed_serial, last_sub);
        let done = SubmissionSerial(last_sub);
        self.slot_serials = [done; FRAME_SLOT_COUNT];
        self.active_slot = 0;
        self.collect_completed_retirements();
    }

    /// Defers dropping a GPU resource / lease until `ticket` is satisfied (`committed_serial` completed
    /// and any `pending_tx` either completed or cancelled).
    pub fn defer_retire_ticket(
        &mut self,
        ticket: RetirementTicket,
        release: impl FnOnce() + Send + 'static,
    ) {
        if ticket.is_ready(self) {
            release();
        } else {
            self.retirements.push_back(DeferredRetirement {
                ticket,
                release: Box::new(release),
            });
        }
    }

    /// Defers dropping a GPU resource / lease until `retire_after` has completed on the GPU.
    pub fn defer_retire(
        &mut self,
        retire_after: SubmissionSerial,
        release: impl FnOnce() + Send + 'static,
    ) {
        self.defer_retire_ticket(RetirementTicket::from_serial(retire_after), release);
    }

    /// Releases all deferred retirements whose required GPU work has completed or been cancelled.
    pub fn collect_completed_retirements(&mut self) -> usize {
        if self.retirements.is_empty() {
            return 0;
        }
        let count = self.retirements.len();
        let mut released = 0usize;
        for _ in 0..count {
            let Some(item) = self.retirements.pop_front() else {
                break;
            };
            if item.ticket.is_ready(self) {
                (item.release)();
                released += 1;
            } else {
                self.retirements.push_back(item);
            }
        }
        released
    }

    #[inline]
    pub fn pending_retirement_count(&self) -> usize {
        self.retirements.len()
    }
}

#[inline]
pub(crate) fn advance_atomic_max(target: &AtomicU64, value: u64) {
    let mut cur = target.load(Ordering::Acquire);
    while value > cur {
        match target.compare_exchange_weak(cur, value, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => break,
            Err(actual) => cur = actual,
        }
    }
}
