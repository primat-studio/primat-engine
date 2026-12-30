//! Shared backend-neutral GPU mesh cache (`NativeGpu` + `UploadEncoder`) with clean geometric +
//! semantic auxiliary vertex streams and in-place copy-on-busy dynamic updates (§2, §3, §4.1).

pub mod packing;

pub use packing::{
    MeshIndexType, PackedMeshStreams, apply_mesh_update_in_place, pack_vertex_streams,
};

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use primat_gpu::{
    BufferId, BufferUsage, FrameSlotRing, FrameTransaction, GpuError, NativeGpu, SubmissionSerial,
    TransactionId, UploadEncoder, WorkLifecycle,
};
use primat_view3d::{Aabb3, IndexData, MeshCreate, MeshId, MeshUpdate};

use crate::abi::{GpuAuxVertex, GpuBaseVertex};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MeshStreamUploadState {
    Dirty,
    Encoded {
        tx_id: TransactionId,
        serial: SubmissionSerial,
    },
    Clean,
}

#[derive(Debug, Clone, Copy)]
struct BaseSwapRollback {
    tx_id: TransactionId,
    serial: SubmissionSerial,
    prior_base_vb: BufferId,
    staged_vb: BufferId,
    prior_updated_in_tx: TransactionId,
    prior_updated_in_serial: SubmissionSerial,
}

/// Resident GPU mesh record owned by `MeshCache`.
pub struct GpuMeshRecord {
    pub mesh_id: MeshId,
    pub base_vb: BufferId,
    pub prev_base_vb: Option<BufferId>,
    pub updated_in_tx: TransactionId,
    pub updated_in_serial: SubmissionSerial,
    pub aux_vb: Option<BufferId>,
    pub ib: BufferId,
    pub index_type: MeshIndexType,
    pub vertex_count: u32,
    pub index_count: u32,
    pub topology_revision: u64,
    pub vertex_revision: u64,
    pub bounds: Aabb3,
    pub has_aux: bool,

    cpu_base: Vec<GpuBaseVertex>,
    cpu_aux: Option<Vec<GpuAuxVertex>>,
    pending_indices: Option<Vec<u8>>,
    base_state: MeshStreamUploadState,
    base_swap_rollback: Option<BaseSwapRollback>,
    capture_prev_before_upload: bool,
    aux_state: MeshStreamUploadState,
    ib_state: MeshStreamUploadState,
}

impl GpuMeshRecord {
    #[inline]
    pub fn triangle_count(&self) -> u64 {
        (self.index_count / 3) as u64
    }

    fn reconcile_with_ring(&mut self, ring: &FrameSlotRing) {
        if let Some(rb) = self.base_swap_rollback {
            match ring.work_state(rb.tx_id, rb.serial) {
                WorkLifecycle::Completed => {
                    self.base_swap_rollback = None;
                }
                WorkLifecycle::Cancelled | WorkLifecycle::Failed => {
                    self.base_vb = rb.prior_base_vb;
                    self.prev_base_vb = Some(rb.staged_vb);
                    self.updated_in_tx = rb.prior_updated_in_tx;
                    self.updated_in_serial = rb.prior_updated_in_serial;
                    self.capture_prev_before_upload = true;
                    self.base_state = MeshStreamUploadState::Dirty;
                    self.base_swap_rollback = None;
                }
                WorkLifecycle::Encoded | WorkLifecycle::Submitted => {}
            }
        }
        if let MeshStreamUploadState::Encoded { tx_id, serial } = self.base_state {
            match ring.work_state(tx_id, serial) {
                WorkLifecycle::Completed => {
                    self.base_state = MeshStreamUploadState::Clean;
                }
                WorkLifecycle::Cancelled | WorkLifecycle::Failed => {
                    self.base_state = MeshStreamUploadState::Dirty;
                }
                WorkLifecycle::Encoded | WorkLifecycle::Submitted => {}
            }
        }
        if let MeshStreamUploadState::Encoded { tx_id, serial } = self.aux_state {
            match ring.work_state(tx_id, serial) {
                WorkLifecycle::Completed => {
                    self.aux_state = MeshStreamUploadState::Clean;
                }
                WorkLifecycle::Cancelled | WorkLifecycle::Failed => {
                    self.aux_state = MeshStreamUploadState::Dirty;
                }
                WorkLifecycle::Encoded | WorkLifecycle::Submitted => {}
            }
        }
        if let MeshStreamUploadState::Encoded { tx_id, serial } = self.ib_state {
            match ring.work_state(tx_id, serial) {
                WorkLifecycle::Completed => {
                    self.ib_state = MeshStreamUploadState::Clean;
                    self.pending_indices = None;
                }
                WorkLifecycle::Cancelled | WorkLifecycle::Failed => {
                    self.ib_state = MeshStreamUploadState::Dirty;
                }
                WorkLifecycle::Encoded | WorkLifecycle::Submitted => {}
            }
        }
    }

    fn is_all_settled(&self) -> bool {
        self.base_state == MeshStreamUploadState::Clean
            && self.aux_state == MeshStreamUploadState::Clean
            && self.ib_state == MeshStreamUploadState::Clean
    }
}

/// Device-scoped shared GPU mesh cache supporting non-blocking transactional uploads into a `FrameTransaction`.
pub struct MeshCache {
    meshes: HashMap<MeshId, GpuMeshRecord>,
    dirty_queue: HashSet<MeshId>,
    dummy_aux_vb: Option<BufferId>,
    total_index_uploads: Arc<AtomicU64>,
    total_vertex_uploads: Arc<AtomicU64>,
}

impl Default for MeshCache {
    fn default() -> Self {
        Self::new()
    }
}

impl MeshCache {
    pub fn new() -> Self {
        Self {
            meshes: HashMap::new(),
            dirty_queue: HashSet::new(),
            dummy_aux_vb: None,
            total_index_uploads: Arc::new(AtomicU64::new(0)),
            total_vertex_uploads: Arc::new(AtomicU64::new(0)),
        }
    }

    #[inline]
    pub fn get(&self, id: MeshId) -> Option<&GpuMeshRecord> {
        self.meshes.get(&id)
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.meshes.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.meshes.is_empty()
    }

    #[inline]
    pub fn dummy_aux_buffer(&self) -> Option<BufferId> {
        self.dummy_aux_vb
    }

    #[inline]
    pub fn total_index_uploads(&self) -> u64 {
        self.total_index_uploads.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn total_vertex_uploads(&self) -> u64 {
        self.total_vertex_uploads.load(Ordering::Relaxed)
    }

    pub fn init_dummy_aux(&mut self, gpu: &mut NativeGpu) -> Result<(), GpuError> {
        if self.dummy_aux_vb.is_none() {
            let buf = gpu.create_buffer(
                std::mem::size_of::<GpuAuxVertex>(),
                BufferUsage::VERTEX | BufferUsage::STORAGE,
            )?;
            let zero = GpuAuxVertex::default();
            gpu.write_buffer(buf, 0, bytemuck::bytes_of(&zero))?;
            self.dummy_aux_vb = Some(buf);
        }
        Ok(())
    }

    /// Creates or replaces a mesh's GPU buffers (reusing existing buffers when topology & counts match).
    /// Returns `Ok(true)` when topology was created/replaced, or `Ok(false)` on an in-place vertex update.
    pub fn create_or_replace_mesh(
        &mut self,
        gpu: &mut NativeGpu,
        create: &MeshCreate,
    ) -> Result<bool, GpuError> {
        if !create.is_valid() {
            return Err(GpuError::Backend(format!(
                "invalid MeshCreate payload for {:?} (v={}, i={})",
                create.mesh_id,
                create.streams.vertex_count(),
                create.indices.len()
            )));
        }

        let packed = pack_vertex_streams(&create.streams);
        let vertex_count = packed.base.len() as u32;
        let index_count = create.indices.len() as u32;
        let index_type = match &create.indices {
            IndexData::U16(_) => MeshIndexType::U16,
            IndexData::U32(_) => MeshIndexType::U32,
        };
        let mut index_bytes: Vec<u8> = match &create.indices {
            IndexData::U16(v) => bytemuck::cast_slice(v).to_vec(),
            IndexData::U32(v) => bytemuck::cast_slice(v).to_vec(),
        };
        if index_bytes.len() % 4 != 0 {
            index_bytes.resize(index_bytes.len().next_multiple_of(4), 0);
        }
        let bounds = create.effective_bounds();

        let vb_usage = BufferUsage::VERTEX
            | BufferUsage::STORAGE
            | BufferUsage::TRANSFER_DST
            | BufferUsage::TRANSFER_SRC;
        let aux_usage = BufferUsage::VERTEX | BufferUsage::STORAGE | BufferUsage::TRANSFER_DST;

        // Fast path: exact same topology revision & counts -> update vertices in-place, never touch index buffer!
        if let Some(existing) = self.meshes.get_mut(&create.mesh_id)
            && existing.topology_revision == create.topology_revision
            && existing.vertex_count == vertex_count
            && existing.index_count == index_count
            && existing.index_type == index_type
        {
            existing.reconcile_with_ring(gpu.ring());
            if existing.ib_state != MeshStreamUploadState::Dirty
                && existing.base_state != MeshStreamUploadState::Dirty
            {
                existing.capture_prev_before_upload = true;
            }
            existing.cpu_base = packed.base;
            existing.base_state = MeshStreamUploadState::Dirty;
            existing.base_swap_rollback = None;
            existing.bounds = bounds;
            existing.vertex_revision = create.vertex_revision;

            match (packed.aux, existing.aux_vb) {
                (Some(new_aux), Some(_)) => {
                    existing.cpu_aux = Some(new_aux);
                    existing.has_aux = true;
                    existing.aux_state = MeshStreamUploadState::Dirty;
                }
                (Some(new_aux), None) => {
                    let aux_bytes = new_aux.len() * std::mem::size_of::<GpuAuxVertex>();
                    let aux_vb = gpu.create_buffer_private(aux_bytes, aux_usage)?;
                    existing.aux_vb = Some(aux_vb);
                    existing.cpu_aux = Some(new_aux);
                    existing.has_aux = true;
                    existing.aux_state = MeshStreamUploadState::Dirty;
                }
                (None, Some(old_aux)) => {
                    let _ = gpu.destroy_buffer_deferred(old_aux);
                    existing.aux_vb = None;
                    existing.cpu_aux = None;
                    existing.has_aux = false;
                    existing.aux_state = MeshStreamUploadState::Clean;
                }
                (None, None) => {
                    existing.has_aux = false;
                    existing.aux_state = MeshStreamUploadState::Clean;
                }
            }
            self.dirty_queue.insert(create.mesh_id);
            return Ok(false);
        }

        // Full topology creation / replacement: retire old GPU buffers safely after in-flight readers complete
        if let Some(old) = self.meshes.remove(&create.mesh_id) {
            let _ = gpu.destroy_buffer_deferred(old.base_vb);
            if let Some(prev) = old.prev_base_vb {
                let _ = gpu.destroy_buffer_deferred(prev);
            }
            if let Some(aux) = old.aux_vb {
                let _ = gpu.destroy_buffer_deferred(aux);
            }
            let _ = gpu.destroy_buffer_deferred(old.ib);
        }

        let base_bytes = packed.base.len() * std::mem::size_of::<GpuBaseVertex>();
        let base_vb = gpu.create_buffer_private(base_bytes, vb_usage)?;
        let aux_vb = if let Some(ref aux_vec) = packed.aux {
            let aux_bytes = aux_vec.len() * std::mem::size_of::<GpuAuxVertex>();
            match gpu.create_buffer_private(aux_bytes, aux_usage) {
                Ok(id) => Some(id),
                Err(err) => {
                    let _ = gpu.destroy_buffer_deferred(base_vb);
                    return Err(err);
                }
            }
        } else {
            None
        };
        let ib = match gpu.create_buffer_private(
            index_bytes.len(),
            BufferUsage::INDEX | BufferUsage::STORAGE | BufferUsage::TRANSFER_DST,
        ) {
            Ok(id) => id,
            Err(err) => {
                let _ = gpu.destroy_buffer_deferred(base_vb);
                if let Some(aux) = aux_vb {
                    let _ = gpu.destroy_buffer_deferred(aux);
                }
                return Err(err);
            }
        };

        let has_aux = aux_vb.is_some();
        self.meshes.insert(
            create.mesh_id,
            GpuMeshRecord {
                mesh_id: create.mesh_id,
                base_vb,
                prev_base_vb: None,
                updated_in_tx: TransactionId(0),
                updated_in_serial: SubmissionSerial(0),
                aux_vb,
                ib,
                index_type,
                vertex_count,
                index_count,
                topology_revision: create.topology_revision,
                vertex_revision: create.vertex_revision,
                bounds,
                has_aux,
                cpu_base: packed.base,
                cpu_aux: packed.aux,
                pending_indices: Some(index_bytes),
                base_state: MeshStreamUploadState::Dirty,
                base_swap_rollback: None,
                capture_prev_before_upload: false,
                aux_state: if has_aux {
                    MeshStreamUploadState::Dirty
                } else {
                    MeshStreamUploadState::Clean
                },
                ib_state: MeshStreamUploadState::Dirty,
            },
        );
        self.dirty_queue.insert(create.mesh_id);
        Ok(true)
    }

    /// Updates ONLY vertex buffer(s) in place when `topology_revision` & vertex count match;
    /// NEVER recreates or re-uploads the index buffer!
    pub fn update_mesh(
        &mut self,
        gpu: &mut NativeGpu,
        upd: &MeshUpdate,
    ) -> Result<(), GpuError> {
        let Some(rec) = self.meshes.get_mut(&upd.mesh_id) else {
            return Err(GpuError::Backend(format!(
                "MeshUpdate for unknown {:?}",
                upd.mesh_id
            )));
        };
        if rec.topology_revision != upd.topology_revision {
            return Err(GpuError::Backend(format!(
                "MeshUpdate topology mismatch for {:?}: expected {}, got {}",
                upd.mesh_id, rec.topology_revision, upd.topology_revision
            )));
        }
        if !upd.validate_against_vertex_count(rec.vertex_count as usize) {
            return Err(GpuError::Backend(format!(
                "MeshUpdate stream length mismatch for {:?} (vertex_count={})",
                upd.mesh_id, rec.vertex_count
            )));
        }

        rec.reconcile_with_ring(gpu.ring());

        let (base_changed, aux_changed) =
            apply_mesh_update_in_place(&mut rec.cpu_base, &mut rec.cpu_aux, upd);
        if base_changed {
            if rec.ib_state != MeshStreamUploadState::Dirty
                && rec.base_state != MeshStreamUploadState::Dirty
            {
                rec.capture_prev_before_upload = true;
            }
            rec.base_state = MeshStreamUploadState::Dirty;
            rec.base_swap_rollback = None;
        }
        if aux_changed {
            if rec.aux_vb.is_none()
                && let Some(ref aux_vec) = rec.cpu_aux
            {
                let aux_bytes = aux_vec.len() * std::mem::size_of::<GpuAuxVertex>();
                rec.aux_vb = Some(gpu.create_buffer_private(
                    aux_bytes,
                    BufferUsage::VERTEX | BufferUsage::STORAGE | BufferUsage::TRANSFER_DST,
                )?);
                rec.has_aux = true;
            }
            rec.aux_state = MeshStreamUploadState::Dirty;
        }
        if upd.bounds.is_valid() {
            rec.bounds = upd.bounds;
        } else if let Some(ref positions) = upd.positions {
            rec.bounds = Aabb3::from_positions(positions);
        }
        rec.vertex_revision = upd.vertex_revision;

        if rec.base_state == MeshStreamUploadState::Dirty
            || rec.aux_state == MeshStreamUploadState::Dirty
        {
            self.dirty_queue.insert(upd.mesh_id);
        }
        Ok(())
    }

    /// Removes a mesh and schedules deferred destruction of all its GPU buffers.
    pub fn remove_mesh(&mut self, gpu: &mut NativeGpu, mesh_id: MeshId) {
        self.dirty_queue.remove(&mesh_id);
        if let Some(rec) = self.meshes.remove(&mesh_id) {
            let _ = gpu.destroy_buffer_deferred(rec.base_vb);
            if let Some(prev) = rec.prev_base_vb {
                let _ = gpu.destroy_buffer_deferred(prev);
            }
            if let Some(aux) = rec.aux_vb {
                let _ = gpu.destroy_buffer_deferred(aux);
            }
            let _ = gpu.destroy_buffer_deferred(rec.ib);
        }
    }

    /// Reconciles prior upload states against `gpu.ring()` and encodes any `Dirty` mesh vertex/aux/index
    /// uploads into a shared `UploadEncoder` (lazily created on first dirty buffer!) so an entire
    /// frame's mesh & material uploads share a single GPU transfer batch.
    pub fn flush_uploads_with_encoder(
        &mut self,
        gpu: &mut NativeGpu,
        tx: &FrameTransaction,
        shared_upload: &mut Option<UploadEncoder>,
    ) -> Result<usize, GpuError> {
        if self.dirty_queue.is_empty() {
            return Ok(0);
        }
        let mut uploaded_bytes = 0usize;
        let tx_id = tx.tx_id();
        let tx_serial = tx.serial();

        let vb_usage = BufferUsage::VERTEX
            | BufferUsage::STORAGE
            | BufferUsage::TRANSFER_DST
            | BufferUsage::TRANSFER_SRC;
        let aux_usage = BufferUsage::VERTEX | BufferUsage::STORAGE | BufferUsage::TRANSFER_DST;

        let mut candidate_ids: Vec<MeshId> = self.dirty_queue.iter().copied().collect();
        candidate_ids.sort_by_key(|m| m.0);

        let mut settled_ids = Vec::new();
        let mut vertex_uploads_this_tx = 0u64;
        let mut index_uploads_this_tx = 0u64;

        for mesh_id in candidate_ids {
            let Some(rec) = self.meshes.get_mut(&mesh_id) else {
                settled_ids.push(mesh_id);
                continue;
            };
            rec.reconcile_with_ring(gpu.ring());
            if rec.is_all_settled() {
                settled_ids.push(mesh_id);
                continue;
            }

            if rec.base_state == MeshStreamUploadState::Dirty {
                let bytes: &[u8] = bytemuck::cast_slice(&rec.cpu_base);
                if rec.capture_prev_before_upload && !bytes.is_empty() {
                    let prior_base = rec.base_vb;
                    let staged_vb = match rec.prev_base_vb {
                        Some(old_prev) if gpu.is_buffer_idle(old_prev) => old_prev,
                        Some(busy_prev) => {
                            let fresh = gpu.create_buffer_private(bytes.len(), vb_usage)?;
                            let _ = gpu.destroy_buffer_deferred(busy_prev);
                            fresh
                        }
                        None => gpu.create_buffer_private(bytes.len(), vb_usage)?,
                    };
                    if shared_upload.is_none() {
                        *shared_upload = Some(gpu.begin_upload_encoder(tx)?);
                    }
                    gpu.encode_buffer_upload_in_batch(
                        shared_upload.as_mut().unwrap(),
                        staged_vb,
                        0,
                        bytes,
                    )?;
                    let prior_up_tx = rec.updated_in_tx;
                    let prior_up_ser = rec.updated_in_serial;
                    rec.prev_base_vb = Some(prior_base);
                    rec.base_vb = staged_vb;
                    rec.updated_in_tx = tx_id;
                    rec.updated_in_serial = tx_serial;
                    rec.capture_prev_before_upload = false;
                    rec.base_swap_rollback = Some(BaseSwapRollback {
                        tx_id,
                        serial: tx_serial,
                        prior_base_vb: prior_base,
                        staged_vb,
                        prior_updated_in_tx: prior_up_tx,
                        prior_updated_in_serial: prior_up_ser,
                    });
                } else {
                    if !gpu.is_buffer_idle(rec.base_vb) && !bytes.is_empty() {
                        let fresh = gpu.create_buffer_private(bytes.len(), vb_usage)?;
                        let old = std::mem::replace(&mut rec.base_vb, fresh);
                        let _ = gpu.destroy_buffer_deferred(old);
                    }
                    if !bytes.is_empty() {
                        if shared_upload.is_none() {
                            *shared_upload = Some(gpu.begin_upload_encoder(tx)?);
                        }
                        gpu.encode_buffer_upload_in_batch(
                            shared_upload.as_mut().unwrap(),
                            rec.base_vb,
                            0,
                            bytes,
                        )?;
                    }
                }
                uploaded_bytes += bytes.len();
                rec.base_state = MeshStreamUploadState::Encoded {
                    tx_id,
                    serial: tx_serial,
                };
                vertex_uploads_this_tx += 1;
            }

            if rec.aux_state == MeshStreamUploadState::Dirty {
                if let (Some(mut aux_vb), Some(aux_vec)) = (rec.aux_vb, rec.cpu_aux.as_ref()) {
                    let bytes: &[u8] = bytemuck::cast_slice(aux_vec);
                    if !gpu.is_buffer_idle(aux_vb) && !bytes.is_empty() {
                        let fresh = gpu.create_buffer_private(bytes.len(), aux_usage)?;
                        let _ = gpu.destroy_buffer_deferred(aux_vb);
                        rec.aux_vb = Some(fresh);
                        aux_vb = fresh;
                    }
                    if !bytes.is_empty() {
                        if shared_upload.is_none() {
                            *shared_upload = Some(gpu.begin_upload_encoder(tx)?);
                        }
                        gpu.encode_buffer_upload_in_batch(
                            shared_upload.as_mut().unwrap(),
                            aux_vb,
                            0,
                            bytes,
                        )?;
                    }
                    uploaded_bytes += bytes.len();
                    rec.aux_state = MeshStreamUploadState::Encoded {
                        tx_id,
                        serial: tx_serial,
                    };
                } else {
                    rec.aux_state = MeshStreamUploadState::Clean;
                }
            }

            if rec.ib_state == MeshStreamUploadState::Dirty {
                if let Some(ref idx_bytes) = rec.pending_indices {
                    if !idx_bytes.is_empty() {
                        if shared_upload.is_none() {
                            *shared_upload = Some(gpu.begin_upload_encoder(tx)?);
                        }
                        gpu.encode_buffer_upload_in_batch(
                            shared_upload.as_mut().unwrap(),
                            rec.ib,
                            0,
                            idx_bytes,
                        )?;
                    }
                    uploaded_bytes += idx_bytes.len();
                    rec.ib_state = MeshStreamUploadState::Encoded {
                        tx_id,
                        serial: tx_serial,
                    };
                    index_uploads_this_tx += 1;
                } else {
                    rec.ib_state = MeshStreamUploadState::Clean;
                }
            }
        }

        for id in settled_ids {
            self.dirty_queue.remove(&id);
        }

        if vertex_uploads_this_tx > 0 || index_uploads_this_tx > 0 {
            self.total_vertex_uploads
                .fetch_add(vertex_uploads_this_tx, Ordering::Relaxed);
            self.total_index_uploads
                .fetch_add(index_uploads_this_tx, Ordering::Relaxed);
            let v_cnt = Arc::clone(&self.total_vertex_uploads);
            let i_cnt = Arc::clone(&self.total_index_uploads);
            gpu.ring_mut().on_active_cancel(move || {
                v_cnt.fetch_sub(vertex_uploads_this_tx, Ordering::Relaxed);
                i_cnt.fetch_sub(index_uploads_this_tx, Ordering::Relaxed);
            });
        }

        Ok(uploaded_bytes)
    }

    pub fn flush_uploads_into_transaction(
        &mut self,
        gpu: &mut NativeGpu,
        tx: &FrameTransaction,
    ) -> Result<usize, GpuError> {
        let mut shared_upload = None;
        let res = self.flush_uploads_with_encoder(gpu, tx, &mut shared_upload);
        if let Some(enc) = shared_upload {
            let _ = gpu.finish_upload_encoder(enc);
        }
        res
    }

    /// Destroys all resident meshes and dummy auxiliary buffer (used on shutdown/device loss).
    pub fn clear_all(&mut self, gpu: &mut NativeGpu) {
        self.dirty_queue.clear();
        for (_, rec) in self.meshes.drain() {
            let _ = gpu.destroy_buffer_deferred(rec.base_vb);
            if let Some(prev) = rec.prev_base_vb {
                let _ = gpu.destroy_buffer_deferred(prev);
            }
            if let Some(aux) = rec.aux_vb {
                let _ = gpu.destroy_buffer_deferred(aux);
            }
            let _ = gpu.destroy_buffer_deferred(rec.ib);
        }
        if let Some(dummy) = self.dummy_aux_vb.take() {
            let _ = gpu.destroy_buffer_deferred(dummy);
        }
    }
}
