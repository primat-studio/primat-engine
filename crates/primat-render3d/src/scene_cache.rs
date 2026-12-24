//! Multi-scene state cache tracking typed materials, parts, previous transforms, lights,
//! environments, and multi-view transactional shadow map atlases over `NativeGpu` (§1, §2, §3).

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use glam::{Mat4, Vec3};
use primat_gpu::{
    BufferId, BufferUsage, Extent2D, FrameSlotRing, FrameTransaction, GpuError, NativeGpu,
    SubmissionSerial, TextureDescEx, TextureFormat, TextureId, TextureUsage, TransactionId,
    UploadEncoder, WorkLifecycle,
};
use primat_view3d::{
    Aabb3, EnvironmentDesc, LightDesc3D, LightId, MaterialDesc, MeshId, PartDesc, PartId,
    SceneDelta3D, SceneId,
};

use crate::abi::{
    GpuComposableTissueMaterial, GpuDielectricShellMaterial, GpuFiberMaterial,
    GpuLayeredSurfaceMaterial, GpuMineralizedWetMaterial, GpuRefractiveChamberMaterial,
    GpuStandardMaterial, GpuUnlitMaterial, GpuWetSurfaceMaterial, MAX_SHADOW_MAPS,
};
use crate::materials::MaterialTable;
use crate::mesh_cache::MeshCache;
use crate::quality::AUX_TARGET_IDLE_RETIRE_FRAMES;

/// Cached renderable part retaining previous world transform for TAA motion vectors (§2, §5.5).
#[derive(Debug, Clone, Copy)]
pub struct CachedPart {
    pub desc: PartDesc,
    pub prev_world_transform: Mat4,
    pub transform_revision: u64,
}

/// Persistent GPU buffers holding one scene's 9 typed material tables.
/// Transient per-view data (`lights`, `shadow_cascades`, `light_indices`) is staged per-view
/// in the active `FrameTransaction`'s staging ring so views and frame slots never clobber each other.
#[derive(Debug)]
pub struct SceneGpuBuffers {
    pub standard_mats: BufferId,
    pub standard_cap: usize,
    pub layered_mats: BufferId,
    pub layered_cap: usize,
    pub shell_mats: BufferId,
    pub shell_cap: usize,
    pub wet_mats: BufferId,
    pub wet_cap: usize,
    pub fiber_mats: BufferId,
    pub fiber_cap: usize,
    pub unlit_mats: BufferId,
    pub unlit_cap: usize,
    pub tissue_mats: BufferId,
    pub tissue_cap: usize,
    pub chamber_mats: BufferId,
    pub chamber_cap: usize,
    pub mineralized_mats: BufferId,
    pub mineralized_cap: usize,

    pub confirmed_material_rev: u64,
    pub pending_material_upload: Option<(u64, TransactionId, SubmissionSerial)>,
}

impl SceneGpuBuffers {
    #[inline]
    pub fn buffer_for_class(&self, material_class: u32) -> BufferId {
        match material_class {
            crate::abi::MAT_CLASS_STANDARD => self.standard_mats,
            crate::abi::MAT_CLASS_LAYERED_SURFACE => self.layered_mats,
            crate::abi::MAT_CLASS_DIELECTRIC_SHELL => self.shell_mats,
            crate::abi::MAT_CLASS_WET_SURFACE => self.wet_mats,
            crate::abi::MAT_CLASS_FIBER => self.fiber_mats,
            crate::abi::MAT_CLASS_UNLIT => self.unlit_mats,
            crate::abi::MAT_CLASS_COMPOSABLE_TISSUE => self.tissue_mats,
            crate::abi::MAT_CLASS_REFRACTIVE_CHAMBER => self.chamber_mats,
            crate::abi::MAT_CLASS_MINERALIZED_WET => self.mineralized_mats,
            _ => self.standard_mats,
        }
    }
}

/// Shadow map array texture (`depth2d_array<float>`, `2..=MAX_SHADOW_MAPS` slices) scoped to
/// `(map_size, visibility_mask)` so multiple views with different shadow configurations coexist safely.
#[derive(Debug, Clone, Copy)]
pub struct SceneShadowAtlas {
    pub texture: TextureId,
    pub map_size: u32,
    pub array_layers: u32,
    pub confirmed_key: u64,
    pub confirmed_serial: SubmissionSerial,
    pub pending_render: Option<(u64, TransactionId, SubmissionSerial)>,
    pub last_used_frame: u64,
}

impl SceneShadowAtlas {
    fn reconcile_with_ring(&mut self, ring: &FrameSlotRing) {
        if let Some((key, tx_id, ser)) = self.pending_render {
            match ring.work_state(tx_id, ser) {
                WorkLifecycle::Completed => {
                    self.confirmed_key = key;
                    self.confirmed_serial = ser;
                    self.pending_render = None;
                }
                WorkLifecycle::Cancelled | WorkLifecycle::Failed => {
                    self.pending_render = None;
                }
                WorkLifecycle::Encoded | WorkLifecycle::Submitted => {}
            }
        }
    }
}

/// Complete state of a single isolated 3D scene (`SceneId`).
pub struct SceneState {
    pub scene_id: SceneId,
    pub scene_revision: u64,
    /// Incremented whenever shading/material/light/environment/visibility/topology changes in a way
    /// that invalidates TAA history, while remaining unchanged on pure camera/part/vertex motion.
    pub temporal_invalidation_revision: u64,
    pub environment: EnvironmentDesc,
    pub materials: MaterialTable,
    pub parts: HashMap<PartId, CachedPart>,
    pub lights: HashMap<LightId, LightDesc3D>,
    /// Tracks meshes referenced by this scene so `remove_scene` can release unshared meshes safely.
    pub referenced_meshes: HashSet<MeshId>,
    pub gpu_buffers: Option<SceneGpuBuffers>,
    pub shadow_atlases: HashMap<(u32, u8), SceneShadowAtlas>,
    pub shadow_renders_completed: Arc<AtomicU64>,
}

impl SceneState {
    pub fn new(scene_id: SceneId) -> Self {
        Self {
            scene_id,
            scene_revision: 0,
            temporal_invalidation_revision: 1,
            environment: EnvironmentDesc::default(),
            materials: MaterialTable::new(),
            parts: HashMap::new(),
            lights: HashMap::new(),
            referenced_meshes: HashSet::new(),
            gpu_buffers: None,
            shadow_atlases: HashMap::new(),
            shadow_renders_completed: Arc::new(AtomicU64::new(0)),
        }
    }

    #[inline]
    pub fn shadow_renders(&self) -> u64 {
        self.shadow_renders_completed.load(Ordering::Relaxed)
    }

    /// Returns a deterministic sorted slice of `(LightId, LightDesc3D)` for reproducible GPU packing.
    pub fn sorted_lights(&self) -> Vec<(LightId, LightDesc3D)> {
        let mut out: Vec<(LightId, LightDesc3D)> =
            self.lights.iter().map(|(&id, &l)| (id, l)).collect();
        out.sort_by_key(|(id, _)| id.0);
        out
    }

    /// Returns `true` if any visible part in this scene matching `visibility_mask` participates in screen-space SSS.
    pub fn has_visible_sss_parts(&self, visibility_mask: u8) -> bool {
        self.parts.values().any(|p| {
            p.desc.visible
                && (p.desc.layer_mask & visibility_mask) != 0
                && self
                    .materials
                    .get(p.desc.material_id)
                    .is_some_and(MaterialDesc::uses_screen_space_sss)
        })
    }

    /// Computes combined world-space AABB of all visible shadow-casting parts matching `visibility_mask`
    /// plus a deterministic hash of their geometry revisions & transforms for shadow cache invalidation (§3).
    pub fn compute_caster_bounds_and_hash(
        &self,
        meshes: &MeshCache,
        visibility_mask: u8,
    ) -> (Aabb3, u64) {
        let mut combined = Aabb3::EMPTY;
        let mut ids: Vec<PartId> = self.parts.keys().copied().collect();
        ids.sort_by_key(|id| id.0);

        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let prime: u64 = 0x0000_0100_0000_01b3;
        let mut feed = |bytes: &[u8]| {
            for &b in bytes {
                h ^= b as u64;
                h = h.wrapping_mul(prime);
            }
        };
        feed(&[visibility_mask]);

        for part_id in ids {
            let p = &self.parts[&part_id];
            if !p.desc.visible
                || !p.desc.cast_shadows
                || (p.desc.layer_mask & visibility_mask) == 0
            {
                continue;
            }
            let Some(mesh) = meshes.get(p.desc.mesh_id) else {
                continue;
            };
            let mut world_aabb = mesh.bounds.transform(p.desc.world_transform);

            feed(&part_id.0.to_le_bytes());
            feed(&p.desc.mesh_id.0.to_le_bytes());
            feed(&mesh.topology_revision.to_le_bytes());
            feed(&mesh.vertex_revision.to_le_bytes());
            for col in p.desc.world_transform.to_cols_array() {
                let bits = if col == 0.0 { 0u32 } else { col.to_bits() };
                feed(&bits.to_le_bytes());
            }
            let mat_slot = self.materials.slot(p.desc.material_id);
            feed(&mat_slot.class_id.to_le_bytes());
            feed(&mat_slot.spec_bits.to_le_bytes());
            match self.materials.get(p.desc.material_id) {
                Some(MaterialDesc::Fiber(fm)) => {
                    feed(&fm.alpha_cutoff.to_bits().to_le_bytes());
                    feed(&fm.stylize.to_bits().to_le_bytes());
                }
                Some(MaterialDesc::Standard(sm)) => {
                    if let primat_view3d::MaterialAlphaMode::Mask { cutoff, .. } = sm.alpha_mode {
                        feed(&cutoff.to_bits().to_le_bytes());
                        feed(&sm.base_color[3].to_bits().to_le_bytes());
                        if let Some(tex) = sm.base_color_texture {
                            feed(&tex.slot.to_le_bytes());
                            feed(&tex.generation.to_le_bytes());
                        }
                    }
                }
                Some(MaterialDesc::Unlit(um)) => {
                    if let primat_view3d::MaterialAlphaMode::Mask { cutoff, .. } = um.alpha_mode {
                        feed(&cutoff.to_bits().to_le_bytes());
                        feed(&um.color_linear[3].to_bits().to_le_bytes());
                        if let Some(tex) = um.color_texture {
                            feed(&tex.slot.to_le_bytes());
                            feed(&tex.generation.to_le_bytes());
                        }
                    }
                }
                Some(MaterialDesc::ComposableTissue(tm))
                    if tm.tubular_network.has_vertex_displacement() =>
                {
                    let pad = tm.tubular_network.relief_extrusion_m.max(0.0)
                        + tm.tubular_network.tendon_definition.max(0.0) * 0.001;
                    world_aabb = world_aabb.expand(Vec3::splat(pad));
                    feed(&tm.tubular_network.trunk_visibility.to_bits().to_le_bytes());
                    feed(
                        &tm.tubular_network
                            .relief_extrusion_m
                            .to_bits()
                            .to_le_bytes(),
                    );
                    feed(
                        &tm.tubular_network
                            .tendon_definition
                            .to_bits()
                            .to_le_bytes(),
                    );
                    feed(&[tm.tubular_network.segment_count]);
                    feed(&tm.surface.master_stylize.to_bits().to_le_bytes());
                }
                _ => {}
            }
            combined = combined.union(world_aabb);
        }

        (combined, h)
    }

    pub fn ensure_gpu_buffers(&mut self, gpu: &mut NativeGpu) -> Result<(), GpuError> {
        if self.gpu_buffers.is_some() {
            return Ok(());
        }
        let mk = |gpu: &mut NativeGpu, bytes: usize| -> Result<(BufferId, usize), GpuError> {
            let cap = bytes.max(256);
            let id =
                gpu.create_buffer_private(cap, BufferUsage::STORAGE | BufferUsage::TRANSFER_DST)?;
            Ok((id, cap))
        };
        let (standard_mats, standard_cap) =
            mk(gpu, std::mem::size_of::<GpuStandardMaterial>() * 8)?;
        let (layered_mats, layered_cap) =
            mk(gpu, std::mem::size_of::<GpuLayeredSurfaceMaterial>() * 4)?;
        let (shell_mats, shell_cap) =
            mk(gpu, std::mem::size_of::<GpuDielectricShellMaterial>() * 4)?;
        let (wet_mats, wet_cap) = mk(gpu, std::mem::size_of::<GpuWetSurfaceMaterial>() * 4)?;
        let (fiber_mats, fiber_cap) = mk(gpu, std::mem::size_of::<GpuFiberMaterial>() * 4)?;
        let (unlit_mats, unlit_cap) = mk(gpu, std::mem::size_of::<GpuUnlitMaterial>() * 8)?;
        let (tissue_mats, tissue_cap) =
            mk(gpu, std::mem::size_of::<GpuComposableTissueMaterial>() * 2)?;
        let (chamber_mats, chamber_cap) =
            mk(gpu, std::mem::size_of::<GpuRefractiveChamberMaterial>() * 4)?;
        let (mineralized_mats, mineralized_cap) =
            mk(gpu, std::mem::size_of::<GpuMineralizedWetMaterial>() * 4)?;

        self.gpu_buffers = Some(SceneGpuBuffers {
            standard_mats,
            standard_cap,
            layered_mats,
            layered_cap,
            shell_mats,
            shell_cap,
            wet_mats,
            wet_cap,
            fiber_mats,
            fiber_cap,
            unlit_mats,
            unlit_cap,
            tissue_mats,
            tissue_cap,
            chamber_mats,
            chamber_cap,
            mineralized_mats,
            mineralized_cap,
            confirmed_material_rev: 0,
            pending_material_upload: None,
        });
        Ok(())
    }

    /// Prepares a shadow atlas for `(map_size, visibility_mask)` and `wanted_depth_key`, returning
    /// `(atlas_texture, needs_render)`. Uses Copy-On-Busy reallocation if an in-flight submission
    /// is still sampling the previous shadow map, and evicts idle configurations after 120 frames.
    pub fn prepare_shadow_atlas(
        &mut self,
        gpu: &mut NativeGpu,
        map_size: u32,
        visibility_mask: u8,
        required_slices: usize,
        wanted_depth_key: u64,
        frame_tick: u64,
    ) -> Result<(TextureId, bool), GpuError> {
        let clamped = map_size.clamp(512, 4096);
        let layers = (required_slices.clamp(2, MAX_SHADOW_MAPS)) as u32;
        let atlas_key = (clamped, visibility_mask);

        // Evict any other shadow configurations unused for >= 120 frames
        let mut stale_keys = Vec::new();
        for (&k, a) in &self.shadow_atlases {
            if k != atlas_key
                && frame_tick.saturating_sub(a.last_used_frame) >= AUX_TARGET_IDLE_RETIRE_FRAMES
            {
                stale_keys.push(k);
            }
        }
        for k in stale_keys {
            if let Some(old) = self.shadow_atlases.remove(&k) {
                let _ = gpu.destroy_texture_deferred(old.texture);
            }
        }

        if let Some(existing) = self.shadow_atlases.get_mut(&atlas_key) {
            existing.reconcile_with_ring(gpu.ring());
            existing.last_used_frame = frame_tick;

            let up_to_date = wanted_depth_key != 0
                && existing.array_layers >= layers
                && match existing.pending_render {
                    Some((k, _, _)) => k == wanted_depth_key,
                    None => existing.confirmed_key == wanted_depth_key,
                };
            if up_to_date {
                return Ok((existing.texture, false));
            }

            if existing.array_layers < layers || !gpu.is_texture_idle(existing.texture) {
                let new_layers = existing.array_layers.max(layers);
                let desc = TextureDescEx {
                    extent_px: Extent2D::new(clamped, clamped),
                    format: TextureFormat::Depth32Float,
                    usage: TextureUsage::RENDER_TARGET | TextureUsage::SAMPLED,
                    samples: 1,
                    mip_levels: 1,
                    array_layers: new_layers,
                    is_cube: false,
                    memoryless_allowed: false,
                };
                let (fresh_tex, _) = gpu.create_texture_ex(desc, false)?;
                let old_tex = std::mem::replace(&mut existing.texture, fresh_tex);
                let _ = gpu.destroy_texture_deferred(old_tex);
                existing.array_layers = new_layers;
            }
            existing.confirmed_key = 0;
            existing.pending_render = None;
            return Ok((existing.texture, true));
        }

        let desc = TextureDescEx {
            extent_px: Extent2D::new(clamped, clamped),
            format: TextureFormat::Depth32Float,
            usage: TextureUsage::RENDER_TARGET | TextureUsage::SAMPLED,
            samples: 1,
            mip_levels: 1,
            array_layers: layers,
            is_cube: false,
            memoryless_allowed: false,
        };
        let (tex, _) = gpu.create_texture_ex(desc, false)?;
        self.shadow_atlases.insert(
            atlas_key,
            SceneShadowAtlas {
                texture: tex,
                map_size: clamped,
                array_layers: layers,
                confirmed_key: 0,
                confirmed_serial: SubmissionSerial(0),
                pending_render: None,
                last_used_frame: frame_tick,
            },
        );
        Ok((tex, true))
    }

    pub fn mark_shadow_atlas_encoded(
        &mut self,
        gpu: &mut NativeGpu,
        tx: &FrameTransaction,
        map_size: u32,
        visibility_mask: u8,
        depth_key: u64,
    ) {
        let clamped = map_size.clamp(512, 4096);
        if let Some(atlas) = self.shadow_atlases.get_mut(&(clamped, visibility_mask)) {
            atlas.pending_render = Some((depth_key, tx.tx_id(), tx.serial()));
        }
        self.shadow_renders_completed.fetch_add(1, Ordering::Relaxed);
        let cnt = Arc::clone(&self.shadow_renders_completed);
        gpu.ring_mut().on_active_cancel(move || {
            cnt.fetch_sub(1, Ordering::Relaxed);
        });
    }

    pub fn upload_materials_with_encoder(
        &mut self,
        gpu: &mut NativeGpu,
        tx: &FrameTransaction,
        shared_upload: &mut Option<UploadEncoder>,
    ) -> Result<usize, GpuError> {
        self.materials.rebuild_if_dirty();
        self.ensure_gpu_buffers(gpu)?;
        let mat_rev = self.materials.revision();
        let bufs = self.gpu_buffers.as_mut().unwrap();

        if let Some((rev, tx_id, ser)) = bufs.pending_material_upload {
            match gpu.ring().work_state(tx_id, ser) {
                WorkLifecycle::Completed => {
                    bufs.confirmed_material_rev = rev;
                    bufs.pending_material_upload = None;
                }
                WorkLifecycle::Cancelled | WorkLifecycle::Failed => {
                    bufs.pending_material_upload = None;
                }
                WorkLifecycle::Encoded | WorkLifecycle::Submitted => {
                    if rev == mat_rev {
                        return Ok(0);
                    }
                }
            }
        }
        if bufs.pending_material_upload.is_none() && bufs.confirmed_material_rev == mat_rev {
            return Ok(0);
        }

        let mut uploaded = 0usize;

        uploaded += upload_typed_slice_cow(
            gpu,
            tx,
            shared_upload,
            &mut bufs.standard_mats,
            &mut bufs.standard_cap,
            &self.materials.standard,
        )?;
        uploaded += upload_typed_slice_cow(
            gpu,
            tx,
            shared_upload,
            &mut bufs.layered_mats,
            &mut bufs.layered_cap,
            &self.materials.layered,
        )?;
        uploaded += upload_typed_slice_cow(
            gpu,
            tx,
            shared_upload,
            &mut bufs.shell_mats,
            &mut bufs.shell_cap,
            &self.materials.shell,
        )?;
        uploaded += upload_typed_slice_cow(
            gpu,
            tx,
            shared_upload,
            &mut bufs.wet_mats,
            &mut bufs.wet_cap,
            &self.materials.wet,
        )?;
        uploaded += upload_typed_slice_cow(
            gpu,
            tx,
            shared_upload,
            &mut bufs.fiber_mats,
            &mut bufs.fiber_cap,
            &self.materials.fiber,
        )?;
        uploaded += upload_typed_slice_cow(
            gpu,
            tx,
            shared_upload,
            &mut bufs.unlit_mats,
            &mut bufs.unlit_cap,
            &self.materials.unlit,
        )?;
        uploaded += upload_typed_slice_cow(
            gpu,
            tx,
            shared_upload,
            &mut bufs.tissue_mats,
            &mut bufs.tissue_cap,
            &self.materials.tissue,
        )?;
        uploaded += upload_typed_slice_cow(
            gpu,
            tx,
            shared_upload,
            &mut bufs.chamber_mats,
            &mut bufs.chamber_cap,
            &self.materials.chamber,
        )?;
        uploaded += upload_typed_slice_cow(
            gpu,
            tx,
            shared_upload,
            &mut bufs.mineralized_mats,
            &mut bufs.mineralized_cap,
            &self.materials.mineralized_wet,
        )?;

        bufs.pending_material_upload = Some((mat_rev, tx.tx_id(), tx.serial()));
        Ok(uploaded)
    }

    pub fn upload_materials_if_dirty(
        &mut self,
        gpu: &mut NativeGpu,
        tx: &FrameTransaction,
    ) -> Result<usize, GpuError> {
        let mut shared_upload = None;
        let res = self.upload_materials_with_encoder(gpu, tx, &mut shared_upload);
        if let Some(enc) = shared_upload {
            let _ = gpu.finish_upload_encoder(enc);
        }
        res
    }

    pub fn destroy_gpu_resources(&mut self, gpu: &mut NativeGpu) {
        if let Some(bufs) = self.gpu_buffers.take() {
            for id in [
                bufs.standard_mats,
                bufs.layered_mats,
                bufs.shell_mats,
                bufs.wet_mats,
                bufs.fiber_mats,
                bufs.unlit_mats,
                bufs.tissue_mats,
                bufs.chamber_mats,
                bufs.mineralized_mats,
            ] {
                let _ = gpu.destroy_buffer_deferred(id);
            }
        }
        for (_, atlas) in self.shadow_atlases.drain() {
            let _ = gpu.destroy_texture_deferred(atlas.texture);
        }
    }
}

fn upload_typed_slice_cow<T: bytemuck::Pod>(
    gpu: &mut NativeGpu,
    tx: &FrameTransaction,
    shared_upload: &mut Option<UploadEncoder>,
    buf_id: &mut BufferId,
    cap: &mut usize,
    data: &[T],
) -> Result<usize, GpuError> {
    let bytes: &[u8] = bytemuck::cast_slice(data);
    if bytes.is_empty() {
        return Ok(0);
    }
    if bytes.len() > *cap || !gpu.is_buffer_idle(*buf_id) {
        let new_cap = bytes.len().next_power_of_two().max((*cap).max(256));
        let new_buf =
            gpu.create_buffer_private(new_cap, BufferUsage::STORAGE | BufferUsage::TRANSFER_DST)?;
        let old = std::mem::replace(buf_id, new_buf);
        let _ = gpu.destroy_buffer_deferred(old);
        *cap = new_cap;
    }
    if shared_upload.is_none() {
        *shared_upload = Some(gpu.begin_upload_encoder(tx)?);
    }
    gpu.encode_buffer_upload_in_batch(shared_upload.as_mut().unwrap(), *buf_id, 0, bytes)?;
    Ok(bytes.len())
}

/// Registry of all independent 3D scenes (Editor, Gallery, Quick Look Previews, standalone scenes).
#[derive(Default)]
pub struct SceneCache {
    scenes: HashMap<SceneId, SceneState>,
}

impl SceneCache {
    pub fn new() -> Self {
        Self {
            scenes: HashMap::new(),
        }
    }

    pub fn get(&self, id: SceneId) -> Option<&SceneState> {
        self.scenes.get(&id)
    }

    pub fn get_mut(&mut self, id: SceneId) -> Option<&mut SceneState> {
        self.scenes.get_mut(&id)
    }

    pub fn get_or_create(&mut self, id: SceneId) -> &mut SceneState {
        self.scenes
            .entry(id)
            .or_insert_with(|| SceneState::new(id))
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.scenes.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.scenes.is_empty()
    }

    /// Applies the CPU scene state portion of a `SceneDelta3D` (environment, materials, parts, lights).
    /// Returns the list of `MeshId`s to remove if `clear_scene` or `remove_meshes` requested removal
    /// and no other scene references them.
    pub fn apply_delta_cpu(&mut self, delta: &SceneDelta3D) -> Vec<MeshId> {
        let scene = self.get_or_create(delta.scene_id);
        let mut candidate_mesh_removals = Vec::new();

        let mut temporal_invalidated = false;

        if delta.clear_scene {
            candidate_mesh_removals.extend(scene.referenced_meshes.drain());
            scene.parts.clear();
            scene.lights.clear();
            scene.materials.clear();
            scene.environment = EnvironmentDesc::default();
            for atlas in scene.shadow_atlases.values_mut() {
                atlas.confirmed_key = 0;
                atlas.pending_render = None;
            }
            temporal_invalidated = true;
        }

        if let Some(env) = delta.environment {
            let env_changed = scene.environment.env_id != env.env_id
                || scene.environment.skybox != env.skybox
                || (scene.environment.intensity_multiplier - env.intensity_multiplier).abs() > 1e-5
                || (scene.environment.rotation_yaw_rad - env.rotation_yaw_rad).abs() > 1e-5
                || scene.environment.sh_irradiance_override != env.sh_irradiance_override;
            if env_changed {
                temporal_invalidated = true;
            }
            scene.environment = env;
        }

        for m in &delta.create_meshes {
            scene.referenced_meshes.insert(m.mesh_id);
        }
        for &mesh_id in &delta.remove_meshes {
            if scene.referenced_meshes.remove(&mesh_id) {
                temporal_invalidated = true;
            }
            candidate_mesh_removals.push(mesh_id);
        }

        for &(mat_id, mat_desc) in &delta.upsert_materials {
            if scene.materials.get(mat_id) != Some(&mat_desc) {
                temporal_invalidated = true;
            }
            scene.materials.upsert(mat_id, mat_desc);
        }
        for &mat_id in &delta.remove_materials {
            if scene.materials.get(mat_id).is_some() {
                temporal_invalidated = true;
            }
            scene.materials.remove(mat_id);
        }

        let rev = delta.scene_revision;
        for &part in &delta.upsert_parts {
            scene.referenced_meshes.insert(part.mesh_id);
            match scene.parts.get_mut(&part.part_id) {
                Some(existing) => {
                    if existing.desc.mesh_id != part.mesh_id
                        || existing.desc.material_id != part.material_id
                        || existing.desc.visible != part.visible
                        || existing.desc.layer_mask != part.layer_mask
                        || existing.desc.receive_shadows != part.receive_shadows
                    {
                        temporal_invalidated = true;
                    }
                    let prev_xf = part
                        .prev_world_transform
                        .unwrap_or(existing.desc.world_transform);
                    existing.prev_world_transform = prev_xf;
                    existing.desc = part;
                    existing.transform_revision = rev;
                }
                None => {
                    temporal_invalidated = true;
                    let prev_xf = part.prev_world_transform.unwrap_or(part.world_transform);
                    scene.parts.insert(
                        part.part_id,
                        CachedPart {
                            desc: part,
                            prev_world_transform: prev_xf,
                            transform_revision: rev,
                        },
                    );
                }
            }
        }
        for &part_id in &delta.remove_parts {
            if scene.parts.remove(&part_id).is_some() {
                temporal_invalidated = true;
            }
        }

        for &(light_id, light_desc) in &delta.upsert_lights {
            if scene.lights.get(&light_id) != Some(&light_desc) {
                temporal_invalidated = true;
            }
            scene.lights.insert(light_id, light_desc);
        }
        for &light_id in &delta.remove_lights {
            if scene.lights.remove(&light_id).is_some() {
                temporal_invalidated = true;
            }
        }

        if temporal_invalidated {
            scene.temporal_invalidation_revision =
                scene.temporal_invalidation_revision.wrapping_add(1).max(1);
        }

        scene.scene_revision = scene.scene_revision.max(delta.scene_revision);

        // Keep only meshes not referenced by any remaining scene
        candidate_mesh_removals.retain(|mid| {
            !self
                .scenes
                .values()
                .any(|s| s.referenced_meshes.contains(mid))
        });
        candidate_mesh_removals.sort_by_key(|m| m.0);
        candidate_mesh_removals.dedup();
        candidate_mesh_removals
    }

    /// Removes a scene and returns unshared `MeshId`s that are safe to release from `MeshCache`.
    pub fn remove_scene(&mut self, gpu: &mut NativeGpu, scene_id: SceneId) -> Vec<MeshId> {
        let Some(mut removed) = self.scenes.remove(&scene_id) else {
            return Vec::new();
        };
        removed.destroy_gpu_resources(gpu);
        let mut unshared: Vec<MeshId> = removed
            .referenced_meshes
            .into_iter()
            .filter(|mid| {
                !self
                    .scenes
                    .values()
                    .any(|s| s.referenced_meshes.contains(mid))
            })
            .collect();
        unshared.sort_by_key(|m| m.0);
        unshared
    }

    pub fn clear_all(&mut self, gpu: &mut NativeGpu) {
        for (_, mut scene) in self.scenes.drain() {
            scene.destroy_gpu_resources(gpu);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use primat_view3d::MaterialId;

    #[test]
    fn scene_cache_tracks_prev_world_transform_automatically_and_isolates_scenes() {
        let mut cache = SceneCache::new();
        let mut d1 = SceneDelta3D::new(SceneId::PRIMARY, 1);
        d1.upsert_parts.push(PartDesc {
            part_id: PartId(1),
            mesh_id: MeshId(10),
            material_id: MaterialId(1),
            world_transform: Mat4::from_translation(Vec3::new(1.0, 0.0, 0.0)),
            ..Default::default()
        });
        cache.apply_delta_cpu(&d1);

        let p1 = cache.get(SceneId::PRIMARY).unwrap().parts[&PartId(1)];
        assert_eq!(
            p1.prev_world_transform,
            Mat4::from_translation(Vec3::new(1.0, 0.0, 0.0))
        );

        let mut d2 = SceneDelta3D::new(SceneId::PRIMARY, 2);
        d2.upsert_parts.push(PartDesc {
            part_id: PartId(1),
            mesh_id: MeshId(10),
            material_id: MaterialId(1),
            world_transform: Mat4::from_translation(Vec3::new(2.0, 0.0, 0.0)),
            ..Default::default()
        });
        cache.apply_delta_cpu(&d2);

        let p2 = cache.get(SceneId::PRIMARY).unwrap().parts[&PartId(1)];
        assert_eq!(
            p2.prev_world_transform,
            Mat4::from_translation(Vec3::new(1.0, 0.0, 0.0))
        );
        assert_eq!(
            p2.desc.world_transform,
            Mat4::from_translation(Vec3::new(2.0, 0.0, 0.0))
        );

        let secondary_scene = SceneId(2);
        let mut g1 = SceneDelta3D::new(secondary_scene, 1);
        g1.upsert_parts.push(PartDesc {
            part_id: PartId(2),
            mesh_id: MeshId(10),
            material_id: MaterialId(1),
            ..Default::default()
        });
        cache.apply_delta_cpu(&g1);

        let mut clear_ed = SceneDelta3D::new(SceneId::PRIMARY, 3);
        clear_ed.clear_scene = true;
        let freed = cache.apply_delta_cpu(&clear_ed);
        assert!(
            freed.is_empty(),
            "MeshId(10) is still referenced by secondary_scene"
        );
    }
}
