use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::frame::{FrameSlotRing, RetirementTicket, WorkLifecycle, advance_atomic_max};
use crate::resource::{
    BufferId, BufferUsage, DeviceId, GpuDependency, GpuError, QueueId, SampleLeaseId,
    SubmissionSerial, TextureDesc, TextureDescEx, TextureFormat, TextureId, TextureUsage,
    TextureViewId, TransactionId, ViewportSource,
};

#[derive(Debug)]
pub struct TextureMeta {
    pub device_id: DeviceId,
    pub generation: u32,
    pub desc: TextureDesc,
    pub desc_ex: TextureDescEx,
    pub alive: bool,
    pub is_external: bool,
    pub lease_id: Option<SampleLeaseId>,
    last_submitted_serial: AtomicU64,
    encoded_tx_id: AtomicU64,
    encoded_serial: AtomicU64,
}

impl Clone for TextureMeta {
    fn clone(&self) -> Self {
        Self {
            device_id: self.device_id,
            generation: self.generation,
            desc: self.desc,
            desc_ex: self.desc_ex,
            alive: self.alive,
            is_external: self.is_external,
            lease_id: self.lease_id,
            last_submitted_serial: AtomicU64::new(
                self.last_submitted_serial.load(Ordering::Relaxed),
            ),
            encoded_tx_id: AtomicU64::new(self.encoded_tx_id.load(Ordering::Relaxed)),
            encoded_serial: AtomicU64::new(self.encoded_serial.load(Ordering::Relaxed)),
        }
    }
}

impl TextureMeta {
    fn reset_usage(&mut self) {
        self.last_submitted_serial.store(0, Ordering::Relaxed);
        self.encoded_tx_id.store(0, Ordering::Relaxed);
        self.encoded_serial.store(0, Ordering::Relaxed);
    }

    #[inline]
    pub fn last_committed_serial(&self) -> SubmissionSerial {
        SubmissionSerial(self.last_submitted_serial.load(Ordering::Relaxed))
    }

    pub fn record_committed_serial(&self, serial: SubmissionSerial) {
        advance_atomic_max(&self.last_submitted_serial, serial.0);
    }

    pub fn record_tx_access(
        &self,
        tx_id: TransactionId,
        serial: SubmissionSerial,
        ring: &FrameSlotRing,
    ) {
        let prev_tx = self.encoded_tx_id.load(Ordering::Relaxed);
        if prev_tx == tx_id.0 {
            return;
        }
        if prev_tx != 0 {
            let prev_ser = self.encoded_serial.load(Ordering::Relaxed);
            if matches!(
                ring.work_state(TransactionId(prev_tx), SubmissionSerial(prev_ser)),
                WorkLifecycle::Submitted | WorkLifecycle::Completed | WorkLifecycle::Failed
            ) {
                advance_atomic_max(&self.last_submitted_serial, prev_ser);
            }
        }
        self.encoded_serial.store(serial.0, Ordering::Relaxed);
        self.encoded_tx_id.store(tx_id.0, Ordering::Relaxed);
    }

    pub fn retirement_ticket(&self, ring: &FrameSlotRing) -> RetirementTicket {
        let committed = self.last_submitted_serial.load(Ordering::Relaxed);
        let enc_tx = self.encoded_tx_id.load(Ordering::Relaxed);
        if enc_tx != 0 {
            let enc_ser = self.encoded_serial.load(Ordering::Relaxed);
            match ring.work_state(TransactionId(enc_tx), SubmissionSerial(enc_ser)) {
                WorkLifecycle::Cancelled => RetirementTicket {
                    committed_serial: SubmissionSerial(committed),
                    pending_tx: None,
                },
                WorkLifecycle::Encoded => RetirementTicket {
                    committed_serial: SubmissionSerial(committed),
                    pending_tx: Some((TransactionId(enc_tx), SubmissionSerial(enc_ser))),
                },
                WorkLifecycle::Submitted | WorkLifecycle::Completed | WorkLifecycle::Failed => {
                    RetirementTicket {
                        committed_serial: SubmissionSerial(committed.max(enc_ser)),
                        pending_tx: None,
                    }
                }
            }
        } else {
            RetirementTicket::from_serial(SubmissionSerial(committed))
        }
    }

    #[inline]
    pub fn is_idle(&self, ring: &FrameSlotRing) -> bool {
        self.retirement_ticket(ring).is_ready(ring)
    }
}

#[derive(Debug)]
pub struct BufferMeta {
    pub device_id: DeviceId,
    pub generation: u32,
    pub size_bytes: usize,
    pub usage: BufferUsage,
    pub alive: bool,
    last_submitted_serial: AtomicU64,
    encoded_tx_id: AtomicU64,
    encoded_serial: AtomicU64,
}

impl Clone for BufferMeta {
    fn clone(&self) -> Self {
        Self {
            device_id: self.device_id,
            generation: self.generation,
            size_bytes: self.size_bytes,
            usage: self.usage,
            alive: self.alive,
            last_submitted_serial: AtomicU64::new(
                self.last_submitted_serial.load(Ordering::Relaxed),
            ),
            encoded_tx_id: AtomicU64::new(self.encoded_tx_id.load(Ordering::Relaxed)),
            encoded_serial: AtomicU64::new(self.encoded_serial.load(Ordering::Relaxed)),
        }
    }
}

impl BufferMeta {
    fn reset_usage(&mut self) {
        self.last_submitted_serial.store(0, Ordering::Relaxed);
        self.encoded_tx_id.store(0, Ordering::Relaxed);
        self.encoded_serial.store(0, Ordering::Relaxed);
    }

    #[inline]
    pub fn last_committed_serial(&self) -> SubmissionSerial {
        SubmissionSerial(self.last_submitted_serial.load(Ordering::Relaxed))
    }

    pub fn record_committed_serial(&self, serial: SubmissionSerial) {
        advance_atomic_max(&self.last_submitted_serial, serial.0);
    }

    pub fn record_tx_access(
        &self,
        tx_id: TransactionId,
        serial: SubmissionSerial,
        ring: &FrameSlotRing,
    ) {
        let prev_tx = self.encoded_tx_id.load(Ordering::Relaxed);
        if prev_tx == tx_id.0 {
            return;
        }
        if prev_tx != 0 {
            let prev_ser = self.encoded_serial.load(Ordering::Relaxed);
            if matches!(
                ring.work_state(TransactionId(prev_tx), SubmissionSerial(prev_ser)),
                WorkLifecycle::Submitted | WorkLifecycle::Completed | WorkLifecycle::Failed
            ) {
                advance_atomic_max(&self.last_submitted_serial, prev_ser);
            }
        }
        self.encoded_serial.store(serial.0, Ordering::Relaxed);
        self.encoded_tx_id.store(tx_id.0, Ordering::Relaxed);
    }

    pub fn retirement_ticket(&self, ring: &FrameSlotRing) -> RetirementTicket {
        let committed = self.last_submitted_serial.load(Ordering::Relaxed);
        let enc_tx = self.encoded_tx_id.load(Ordering::Relaxed);
        if enc_tx != 0 {
            let enc_ser = self.encoded_serial.load(Ordering::Relaxed);
            match ring.work_state(TransactionId(enc_tx), SubmissionSerial(enc_ser)) {
                WorkLifecycle::Cancelled => RetirementTicket {
                    committed_serial: SubmissionSerial(committed),
                    pending_tx: None,
                },
                WorkLifecycle::Encoded => RetirementTicket {
                    committed_serial: SubmissionSerial(committed),
                    pending_tx: Some((TransactionId(enc_tx), SubmissionSerial(enc_ser))),
                },
                WorkLifecycle::Submitted | WorkLifecycle::Completed | WorkLifecycle::Failed => {
                    RetirementTicket {
                        committed_serial: SubmissionSerial(committed.max(enc_ser)),
                        pending_tx: None,
                    }
                }
            }
        } else {
            RetirementTicket::from_serial(SubmissionSerial(committed))
        }
    }

    #[inline]
    pub fn is_idle(&self, ring: &FrameSlotRing) -> bool {
        self.retirement_ticket(ring).is_ready(ring)
    }
}

#[derive(Debug, Clone)]
pub struct ExternalLeaseRecord {
    pub lease_id: SampleLeaseId,
    pub device_id: DeviceId,
    pub view: TextureViewId,
    pub desc: TextureDesc,
    pub last_read_serial: SubmissionSerial,
    pub reader_txs: Vec<(TransactionId, SubmissionSerial)>,
    pub retired: bool,
}

impl ExternalLeaseRecord {
    fn prune_settled(&mut self, ring: &FrameSlotRing) {
        let mut max_committed = self.last_read_serial;
        self.reader_txs
            .retain(|&(tx_id, ser)| match ring.work_state(tx_id, ser) {
                WorkLifecycle::Cancelled => false,
                WorkLifecycle::Completed | WorkLifecycle::Failed => {
                    max_committed = max_committed.max(ser);
                    false
                }
                WorkLifecycle::Encoded | WorkLifecycle::Submitted => true,
            });
        self.last_read_serial = max_committed;
    }

    /// Returns the number of currently active (encoded or in-flight submitted) GPU readers for this lease.
    pub fn active_reader_count(&self, ring: &FrameSlotRing) -> u32 {
        let mut count = 0u32;
        for &(tx_id, ser) in &self.reader_txs {
            if matches!(
                ring.work_state(tx_id, ser),
                WorkLifecycle::Encoded | WorkLifecycle::Submitted
            ) {
                count = count.saturating_add(1);
            }
        }
        if count == 0 && self.last_read_serial > ring.completed_serial() {
            count = 1;
        }
        count
    }

    pub fn retirement_ticket(&self, ring: &FrameSlotRing) -> RetirementTicket {
        let mut committed = self.last_read_serial;
        let mut pending_tx = None;
        for &(tx_id, ser) in &self.reader_txs {
            match ring.work_state(tx_id, ser) {
                WorkLifecycle::Cancelled => {}
                WorkLifecycle::Encoded => {
                    pending_tx = Some((tx_id, ser));
                }
                WorkLifecycle::Submitted | WorkLifecycle::Completed | WorkLifecycle::Failed => {
                    committed = committed.max(ser);
                }
            }
        }
        RetirementTicket {
            committed_serial: committed,
            pending_tx,
        }
    }
}

/// Backend-agnostic generational resource registry enforcing device identity, generation,
/// format, usage, transaction-bound resource lifetimes, and external sample lease tracking (§4.1).
#[derive(Debug)]
pub struct ResourceRegistry {
    device_id: DeviceId,
    textures: Vec<TextureMeta>,
    free_texture_slots: Vec<u32>,
    buffers: Vec<BufferMeta>,
    free_buffer_slots: Vec<u32>,
    next_lease_id: u64,
    leases: HashMap<SampleLeaseId, ExternalLeaseRecord>,
    total_texture_bytes: usize,
    external_texture_bytes: usize,
    total_buffer_bytes: usize,
}

impl ResourceRegistry {
    pub fn new(device_id: DeviceId) -> Self {
        Self {
            device_id,
            textures: Vec::new(),
            free_texture_slots: Vec::new(),
            buffers: Vec::new(),
            free_buffer_slots: Vec::new(),
            next_lease_id: 1,
            leases: HashMap::new(),
            total_texture_bytes: 0,
            external_texture_bytes: 0,
            total_buffer_bytes: 0,
        }
    }

    #[inline]
    pub fn device_id(&self) -> DeviceId {
        self.device_id
    }

    /// Total theoretical resident bytes of **engine-owned** textures (excludes external imports).
    #[inline]
    pub fn total_texture_bytes(&self) -> usize {
        self.total_texture_bytes
    }

    /// Theoretical resident bytes of imported external textures (tracked separately from engine-owned).
    #[inline]
    pub fn external_texture_bytes(&self) -> usize {
        self.external_texture_bytes
    }

    #[inline]
    pub fn total_buffer_bytes(&self) -> usize {
        self.total_buffer_bytes
    }

    /// Invalidates all pre-loss resource handles and leases during device recovery, bumping slot
    /// generations on future allocations so stale pre-loss handles deterministically fail validation.
    pub fn reset_for_device_recovery(&mut self, new_device_id: DeviceId) {
        self.device_id = new_device_id;
        for (idx, tex) in self.textures.iter_mut().enumerate() {
            if tex.alive {
                tex.alive = false;
                tex.lease_id = None;
                tex.reset_usage();
                self.free_texture_slots.push(idx as u32);
            }
        }
        for (idx, buf) in self.buffers.iter_mut().enumerate() {
            if buf.alive {
                buf.alive = false;
                buf.reset_usage();
                self.free_buffer_slots.push(idx as u32);
            }
        }
        self.leases.clear();
        self.total_texture_bytes = 0;
        self.external_texture_bytes = 0;
        self.total_buffer_bytes = 0;
    }

    pub fn validate_texture_desc(desc: TextureDesc) -> Result<(), GpuError> {
        if desc.extent_px.is_empty() {
            return Err(GpuError::ZeroExtent);
        }
        if !matches!(desc.samples, 1 | 2 | 4 | 8) {
            return Err(GpuError::InvalidSampleCount(desc.samples));
        }
        Ok(())
    }

    pub fn validate_texture_desc_ex(desc: TextureDescEx) -> Result<(), GpuError> {
        Self::validate_texture_desc(desc.to_basic())?;
        if desc.mip_levels == 0 {
            return Err(GpuError::Backend("mip_levels must be >= 1".into()));
        }
        if desc.array_layers == 0 {
            return Err(GpuError::Backend("array_layers must be >= 1".into()));
        }
        if desc.samples > 1 && (desc.mip_levels > 1 || desc.is_cube || desc.array_layers > 1) {
            return Err(GpuError::InvalidSampleCount(desc.samples));
        }
        if desc.is_cube && desc.extent_px.width != desc.extent_px.height {
            return Err(GpuError::Backend(
                "cubemap texture extent must be square".into(),
            ));
        }
        if desc.is_cube && desc.array_layers > 1 {
            return Err(GpuError::Backend(
                "cubemap array textures (is_cube with array_layers > 1) are unsupported".into(),
            ));
        }
        let max_mips = TextureDescEx::max_mip_levels_for(desc.extent_px);
        if desc.mip_levels > max_mips {
            return Err(GpuError::Backend(format!(
                "mip_levels {} exceeds max {} for {}x{}",
                desc.mip_levels, max_mips, desc.extent_px.width, desc.extent_px.height
            )));
        }
        Ok(())
    }

    pub fn allocate_texture(
        &mut self,
        desc: TextureDesc,
    ) -> Result<(TextureId, TextureViewId), GpuError> {
        self.allocate_texture_ex(TextureDescEx::from(desc))
    }

    pub fn allocate_texture_ex(
        &mut self,
        desc_ex: TextureDescEx,
    ) -> Result<(TextureId, TextureViewId), GpuError> {
        Self::validate_texture_desc_ex(desc_ex)?;
        let desc = desc_ex.to_basic();
        let bytes = desc_ex.estimated_bytes();
        let (slot, generation) = if let Some(slot) = self.free_texture_slots.pop() {
            let entry = &mut self.textures[slot as usize];
            entry.generation = entry.generation.wrapping_add(1).max(1);
            entry.device_id = self.device_id;
            entry.desc = desc;
            entry.desc_ex = desc_ex;
            entry.alive = true;
            entry.is_external = false;
            entry.lease_id = None;
            entry.reset_usage();
            (slot, entry.generation)
        } else {
            let slot = self.textures.len() as u32;
            let generation = 1;
            self.textures.push(TextureMeta {
                device_id: self.device_id,
                generation,
                desc,
                desc_ex,
                alive: true,
                is_external: false,
                lease_id: None,
                last_submitted_serial: AtomicU64::new(0),
                encoded_tx_id: AtomicU64::new(0),
                encoded_serial: AtomicU64::new(0),
            });
            (slot, generation)
        };
        self.total_texture_bytes = self.total_texture_bytes.saturating_add(bytes);
        Ok((
            TextureId { slot, generation },
            TextureViewId { slot, generation },
        ))
    }

    /// Registers an imported external GPU texture after validating device identity.
    /// External bytes are NOT counted as engine-owned `total_texture_bytes`.
    pub fn import_external_texture(
        &mut self,
        source_device: DeviceId,
        desc: TextureDesc,
    ) -> Result<(TextureViewId, SampleLeaseId), GpuError> {
        if source_device != self.device_id {
            return Err(GpuError::DeviceMismatch {
                expected: self.device_id,
                got: source_device,
            });
        }
        Self::validate_texture_desc(desc)?;
        if !desc.usage.contains(TextureUsage::SAMPLED) {
            return Err(GpuError::MissingUsage {
                required: TextureUsage::SAMPLED.0,
                actual: desc.usage.0,
            });
        }
        let desc_ex = TextureDescEx::from(desc);
        let bytes = desc_ex.estimated_bytes();
        let lease_id = SampleLeaseId(self.next_lease_id);
        self.next_lease_id = self.next_lease_id.saturating_add(1);

        let (slot, generation) = if let Some(slot) = self.free_texture_slots.pop() {
            let entry = &mut self.textures[slot as usize];
            entry.generation = entry.generation.wrapping_add(1).max(1);
            entry.device_id = self.device_id;
            entry.desc = desc;
            entry.desc_ex = desc_ex;
            entry.alive = true;
            entry.is_external = true;
            entry.lease_id = Some(lease_id);
            entry.reset_usage();
            (slot, entry.generation)
        } else {
            let slot = self.textures.len() as u32;
            let generation = 1;
            self.textures.push(TextureMeta {
                device_id: self.device_id,
                generation,
                desc,
                desc_ex,
                alive: true,
                is_external: true,
                lease_id: Some(lease_id),
                last_submitted_serial: AtomicU64::new(0),
                encoded_tx_id: AtomicU64::new(0),
                encoded_serial: AtomicU64::new(0),
            });
            (slot, generation)
        };
        self.external_texture_bytes = self.external_texture_bytes.saturating_add(bytes);

        let view = TextureViewId { slot, generation };
        self.leases.insert(
            lease_id,
            ExternalLeaseRecord {
                lease_id,
                device_id: self.device_id,
                view,
                desc,
                last_read_serial: SubmissionSerial(0),
                reader_txs: Vec::new(),
                retired: false,
            },
        );
        Ok((view, lease_id))
    }

    pub fn validate_texture(
        &self,
        id: TextureId,
        required_usage: TextureUsage,
        expected_format: Option<TextureFormat>,
    ) -> Result<&TextureMeta, GpuError> {
        let entry = self
            .textures
            .get(id.slot as usize)
            .ok_or(GpuError::InvalidHandle {
                kind: "TextureId",
                slot: id.slot,
            })?;
        if !entry.alive || entry.generation != id.generation {
            return Err(GpuError::StaleGeneration {
                kind: "TextureId",
                slot: id.slot,
                expected: entry.generation,
                got: id.generation,
            });
        }
        if entry.device_id != self.device_id {
            return Err(GpuError::DeviceMismatch {
                expected: self.device_id,
                got: entry.device_id,
            });
        }
        if !entry.desc.usage.contains(required_usage) {
            return Err(GpuError::MissingUsage {
                required: required_usage.0,
                actual: entry.desc.usage.0,
            });
        }
        if let Some(fmt) = expected_format
            && entry.desc.format != fmt
        {
            return Err(GpuError::FormatMismatch {
                expected: fmt,
                got: entry.desc.format,
            });
        }
        Ok(entry)
    }

    pub fn validate_view(
        &self,
        id: TextureViewId,
        required_usage: TextureUsage,
        expected_format: Option<TextureFormat>,
    ) -> Result<&TextureMeta, GpuError> {
        self.validate_texture(
            TextureId {
                slot: id.slot,
                generation: id.generation,
            },
            required_usage,
            expected_format,
        )
    }

    /// Validates a `ViewportSource` against an active `FrameSlotRing` and `consumer_queue_id`,
    /// enforcing submission lifecycle, queue ownership, failure status, and external sample leases.
    pub fn validate_viewport_source_in_ring(
        &mut self,
        src: &ViewportSource,
        consumer_queue_id: QueueId,
        consumer_serial: SubmissionSerial,
        ring: &FrameSlotRing,
    ) -> Result<&TextureMeta, GpuError> {
        match src.ready {
            GpuDependency::None => {}
            GpuDependency::SameSubmissionSerial(s) => {
                if s.0 == 0 || s != consumer_serial {
                    return Err(GpuError::Backend(format!(
                        "ViewportSource SameSubmissionSerial {:?} != consumer serial {:?}",
                        s, consumer_serial
                    )));
                }
                if let Some(active) = ring.active_reservation()
                    && active.serial != consumer_serial
                {
                    return Err(GpuError::Backend(format!(
                        "ViewportSource SameSubmissionSerial {:?} does not match active reservation {:?}",
                        s, active.serial
                    )));
                }
            }
            GpuDependency::OrderedQueueSubmission { queue_id, serial } => {
                if queue_id != consumer_queue_id {
                    return Err(GpuError::QueueMismatch {
                        expected: consumer_queue_id,
                        got: queue_id,
                    });
                }
                if serial.0 == 0 {
                    return Err(GpuError::Backend(
                        "ViewportSource OrderedQueueSubmission serial 0 is invalid".into(),
                    ));
                }
                if serial >= consumer_serial {
                    return Err(GpuError::Backend(format!(
                        "ViewportSource OrderedQueueSubmission {:?} must precede consumer serial {:?}",
                        serial, consumer_serial
                    )));
                }
                if serial > ring.last_submitted_serial() {
                    return Err(GpuError::Backend(format!(
                        "ViewportSource OrderedQueueSubmission {:?} was not submitted (last_submitted={:?})",
                        serial,
                        ring.last_submitted_serial()
                    )));
                }
                if ring.is_serial_failed(serial) {
                    return Err(GpuError::Backend(format!(
                        "ViewportSource OrderedQueueSubmission {:?} failed on GPU",
                        serial
                    )));
                }
            }
            GpuDependency::CompletedSubmission(s) => {
                if s.0 == 0 {
                    return Err(GpuError::Backend(
                        "ViewportSource CompletedSubmission serial 0 is invalid".into(),
                    ));
                }
                let done = ring.completed_serial();
                if s > done || s > ring.last_submitted_serial() {
                    return Err(GpuError::Backend(format!(
                        "ViewportSource CompletedSubmission {:?} > completed serial {:?}",
                        s, done
                    )));
                }
                if ring.is_serial_failed(s) {
                    return Err(GpuError::Backend(format!(
                        "ViewportSource CompletedSubmission {:?} failed on GPU",
                        s
                    )));
                }
            }
            GpuDependency::ExternalProducerReady {
                device_id,
                producer_serial,
            } => {
                if device_id != self.device_id {
                    return Err(GpuError::DeviceMismatch {
                        expected: self.device_id,
                        got: device_id,
                    });
                }
                if producer_serial == 0 {
                    return Err(GpuError::Backend(
                        "ViewportSource ExternalProducerReady producer_serial 0 is invalid".into(),
                    ));
                }
            }
        }

        let (meta_desc_extent, is_external, expected_lease) = {
            let meta = self.validate_view(src.output, TextureUsage::SAMPLED, None)?;
            if meta.desc.samples != 1 {
                return Err(GpuError::InvalidSampleCount(meta.desc.samples));
            }
            (meta.desc.extent_px, meta.is_external, meta.lease_id)
        };
        if meta_desc_extent != src.extent_px {
            return Err(GpuError::Backend(format!(
                "ViewportSource extent {:?} != backing texture extent {:?}",
                src.extent_px, meta_desc_extent
            )));
        }
        if is_external && src.lease.0 == 0 {
            return Err(GpuError::InvalidHandle {
                kind: "SampleLeaseId",
                slot: src.output.slot,
            });
        }
        if let Some(exp_lease) = expected_lease
            && src.lease.0 != 0
            && src.lease != exp_lease
        {
            return Err(GpuError::InvalidHandle {
                kind: "SampleLeaseId",
                slot: src.output.slot,
            });
        }

        let active_tx = ring.active_reservation().map(|r| (r.tx_id, r.serial));
        if src.lease.0 != 0 {
            if let Some(lease) = self.leases.get_mut(&src.lease) {
                if lease.retired || lease.view != src.output {
                    return Err(GpuError::StaleGeneration {
                        kind: "SampleLeaseId",
                        slot: src.output.slot,
                        expected: lease.view.generation,
                        got: src.output.generation,
                    });
                }
                lease.prune_settled(ring);
                if let Some((tx_id, ser)) = active_tx {
                    if !lease.reader_txs.iter().any(|&(t, _)| t == tx_id) {
                        lease.reader_txs.push((tx_id, ser));
                    }
                } else {
                    lease.last_read_serial = lease.last_read_serial.max(consumer_serial);
                }
            } else {
                return Err(GpuError::InvalidHandle {
                    kind: "SampleLeaseId",
                    slot: src.output.slot,
                });
            }
        }

        let entry = &self.textures[src.output.slot as usize];
        if let Some((tx_id, ser)) = active_tx {
            entry.record_tx_access(tx_id, ser, ring);
        } else {
            entry.record_committed_serial(consumer_serial);
        }
        Ok(entry)
    }

    /// Records texture usage against the active transaction in `ring` (if one is currently open).
    pub fn record_texture_access_in_ring(&self, id: TextureId, ring: &FrameSlotRing) {
        if let Some(active) = ring.active_reservation()
            && let Some(entry) = self.textures.get(id.slot as usize)
            && entry.alive
            && entry.generation == id.generation
        {
            entry.record_tx_access(active.tx_id, active.serial, ring);
        }
    }

    /// Records texture view usage (and any associated external lease read) against the active transaction in `ring`.
    pub fn record_view_access_in_ring(&self, view: TextureViewId, ring: &FrameSlotRing) {
        self.record_texture_access_in_ring(
            TextureId {
                slot: view.slot,
                generation: view.generation,
            },
            ring,
        );
    }

    /// Records buffer usage against the active transaction in `ring` (if one is currently open).
    pub fn record_buffer_access_in_ring(&self, id: BufferId, ring: &FrameSlotRing) {
        if let Some(active) = ring.active_reservation()
            && let Some(entry) = self.buffers.get(id.slot as usize)
            && entry.alive
            && entry.generation == id.generation
        {
            entry.record_tx_access(active.tx_id, active.serial, ring);
        }
    }

    pub fn mark_texture_used_in_tx(
        &mut self,
        id: TextureId,
        tx_id: TransactionId,
        serial: SubmissionSerial,
        ring: &FrameSlotRing,
    ) {
        let mut lease_to_mark = None;
        if let Some(entry) = self.textures.get(id.slot as usize)
            && entry.alive
            && entry.generation == id.generation
        {
            entry.record_tx_access(tx_id, serial, ring);
            lease_to_mark = entry.lease_id;
        }
        if let Some(lid) = lease_to_mark
            && let Some(lease) = self.leases.get_mut(&lid)
            && !lease.retired
        {
            lease.prune_settled(ring);
            if !lease.reader_txs.iter().any(|&(t, _)| t == tx_id) {
                lease.reader_txs.push((tx_id, serial));
            }
        }
    }

    pub fn mark_buffer_used_in_tx(
        &mut self,
        id: BufferId,
        tx_id: TransactionId,
        serial: SubmissionSerial,
        ring: &FrameSlotRing,
    ) {
        if let Some(entry) = self.buffers.get(id.slot as usize)
            && entry.alive
            && entry.generation == id.generation
        {
            entry.record_tx_access(tx_id, serial, ring);
        }
    }

    pub fn mark_texture_used(&mut self, id: TextureId, serial: SubmissionSerial) {
        if let Some(entry) = self.textures.get(id.slot as usize)
            && entry.alive
            && entry.generation == id.generation
        {
            entry.record_committed_serial(serial);
        }
    }

    pub fn mark_buffer_used(&mut self, id: BufferId, serial: SubmissionSerial) {
        if let Some(entry) = self.buffers.get(id.slot as usize)
            && entry.alive
            && entry.generation == id.generation
        {
            entry.record_committed_serial(serial);
        }
    }

    pub fn is_texture_idle(&self, id: TextureId, ring: &FrameSlotRing) -> bool {
        self.textures
            .get(id.slot as usize)
            .filter(|e| e.alive && e.generation == id.generation)
            .is_none_or(|e| e.is_idle(ring))
    }

    pub fn is_buffer_idle(&self, id: BufferId, ring: &FrameSlotRing) -> bool {
        self.buffers
            .get(id.slot as usize)
            .filter(|e| e.alive && e.generation == id.generation)
            .is_none_or(|e| e.is_idle(ring))
    }

    pub fn lease_active_readers(&self, lease_id: SampleLeaseId, ring: &FrameSlotRing) -> u32 {
        self.leases
            .get(&lease_id)
            .filter(|l| !l.retired)
            .map(|l| l.active_reader_count(ring))
            .unwrap_or(0)
    }

    pub fn release_texture(&mut self, id: TextureId) -> Result<TextureMeta, GpuError> {
        let entry = self
            .textures
            .get_mut(id.slot as usize)
            .ok_or(GpuError::InvalidHandle {
                kind: "TextureId",
                slot: id.slot,
            })?;
        if !entry.alive || entry.generation != id.generation {
            return Err(GpuError::StaleGeneration {
                kind: "TextureId",
                slot: id.slot,
                expected: entry.generation,
                got: id.generation,
            });
        }
        if entry.is_external {
            return Err(GpuError::Backend(
                "cannot destroy imported external texture as engine-owned; use release_external_lease"
                    .into(),
            ));
        }
        entry.alive = false;
        let bytes = entry.desc_ex.estimated_bytes();
        let snapshot = entry.clone();
        self.total_texture_bytes = self.total_texture_bytes.saturating_sub(bytes);
        self.free_texture_slots.push(id.slot);
        Ok(snapshot)
    }

    pub fn release_external_lease(
        &mut self,
        lease_id: SampleLeaseId,
    ) -> Result<(ExternalLeaseRecord, Option<TextureMeta>), GpuError> {
        let mut rec = self
            .leases
            .remove(&lease_id)
            .ok_or(GpuError::InvalidHandle {
                kind: "SampleLeaseId",
                slot: lease_id.0 as u32,
            })?;
        rec.retired = true;
        let mut tex_snapshot = None;
        if let Some(entry) = self.textures.get_mut(rec.view.slot as usize)
            && entry.alive
            && entry.generation == rec.view.generation
        {
            entry.alive = false;
            entry.lease_id = None;
            let bytes = entry.desc_ex.estimated_bytes();
            if entry.is_external {
                self.external_texture_bytes = self.external_texture_bytes.saturating_sub(bytes);
            } else {
                self.total_texture_bytes = self.total_texture_bytes.saturating_sub(bytes);
            }
            tex_snapshot = Some(entry.clone());
            self.free_texture_slots.push(rec.view.slot);
        }
        Ok((rec, tex_snapshot))
    }

    pub fn allocate_buffer(
        &mut self,
        size_bytes: usize,
        usage: BufferUsage,
    ) -> Result<BufferId, GpuError> {
        if size_bytes == 0 {
            return Err(GpuError::ZeroExtent);
        }
        let (slot, generation) = if let Some(slot) = self.free_buffer_slots.pop() {
            let entry = &mut self.buffers[slot as usize];
            entry.generation = entry.generation.wrapping_add(1).max(1);
            entry.device_id = self.device_id;
            entry.size_bytes = size_bytes;
            entry.usage = usage;
            entry.alive = true;
            entry.reset_usage();
            (slot, entry.generation)
        } else {
            let slot = self.buffers.len() as u32;
            let generation = 1;
            self.buffers.push(BufferMeta {
                device_id: self.device_id,
                generation,
                size_bytes,
                usage,
                alive: true,
                last_submitted_serial: AtomicU64::new(0),
                encoded_tx_id: AtomicU64::new(0),
                encoded_serial: AtomicU64::new(0),
            });
            (slot, generation)
        };
        self.total_buffer_bytes = self.total_buffer_bytes.saturating_add(size_bytes);
        Ok(BufferId { slot, generation })
    }

    pub fn validate_buffer(
        &self,
        id: BufferId,
        required_usage: BufferUsage,
    ) -> Result<&BufferMeta, GpuError> {
        let entry = self
            .buffers
            .get(id.slot as usize)
            .ok_or(GpuError::InvalidHandle {
                kind: "BufferId",
                slot: id.slot,
            })?;
        if !entry.alive || entry.generation != id.generation {
            return Err(GpuError::StaleGeneration {
                kind: "BufferId",
                slot: id.slot,
                expected: entry.generation,
                got: id.generation,
            });
        }
        if entry.device_id != self.device_id {
            return Err(GpuError::DeviceMismatch {
                expected: self.device_id,
                got: entry.device_id,
            });
        }
        if !entry.usage.contains(required_usage) {
            return Err(GpuError::MissingUsage {
                required: required_usage.0,
                actual: entry.usage.0,
            });
        }
        Ok(entry)
    }

    pub fn release_buffer(&mut self, id: BufferId) -> Result<BufferMeta, GpuError> {
        let entry = self
            .buffers
            .get_mut(id.slot as usize)
            .ok_or(GpuError::InvalidHandle {
                kind: "BufferId",
                slot: id.slot,
            })?;
        if !entry.alive || entry.generation != id.generation {
            return Err(GpuError::StaleGeneration {
                kind: "BufferId",
                slot: id.slot,
                expected: entry.generation,
                got: id.generation,
            });
        }
        entry.alive = false;
        let bytes = entry.size_bytes;
        let snapshot = entry.clone();
        self.total_buffer_bytes = self.total_buffer_bytes.saturating_sub(bytes);
        self.free_buffer_slots.push(id.slot);
        Ok(snapshot)
    }

    pub fn active_texture_count(&self) -> usize {
        self.textures
            .iter()
            .filter(|t| t.alive && !t.is_external)
            .count()
    }

    pub fn active_external_texture_count(&self) -> usize {
        self.textures
            .iter()
            .filter(|t| t.alive && t.is_external)
            .count()
    }

    pub fn active_buffer_count(&self) -> usize {
        self.buffers.iter().filter(|b| b.alive).count()
    }

    pub fn active_lease_count(&self) -> usize {
        self.leases.len()
    }
}
