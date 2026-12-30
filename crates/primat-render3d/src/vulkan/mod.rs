//! Production Vulkan 1.4 `Renderer3d` implementation (§1–§6).

pub mod descriptors;
pub mod passes;
pub mod pipeline;
pub mod timing;

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use primat_gpu::vulkan_sys::vk;
use primat_gpu::{
    AlphaMode, ColorEncoding, DeviceId, FrameTransaction, GpuDependency, GpuError, GpuMemoryStats,
    ProfilingLevel, Rect, SampleLeaseId, SubmissionSerial, TextureId, TextureOrigin, TextureUsage,
    TextureViewId, TransactionId, ViewportSource, VulkanGpu, WorkLifecycle,
};
use primat_view3d::{
    CompletionEvent, EnvironmentCreate, EnvironmentId, PresentedView, RequestViewResult,
    SceneDelta3D, SceneId, SkyboxMode, ViewId, ViewRequest3D, ViewTimings,
};

use crate::environment::EnvironmentAssets;
use crate::mesh_cache::MeshCache;
use crate::plan::FramePlan3d;
use crate::quality::{effective_internal_extent, effective_msaa_samples};
use crate::scene_cache::SceneCache;
use crate::targets::ViewGpuTargets;
use crate::view_cache::{ViewCacheEntry, ViewCacheKey, ViewRenderDecision};
use crate::view_state::{
    LiveViewRecord, ViewPendingEncode, create_white_furnace_cubemap, destroy_environment_assets,
    ensure_sh_override_cubemap_in_tx, resolve_producer_dependency,
};
use crate::vulkan::descriptors::VulkanDescriptors;
use crate::vulkan::passes::{
    bake_custom_environment, bake_studio_environment_assets, encode_bloom_passes,
    encode_depth_velocity_pass, encode_dof_passes, encode_forward_pass,
    encode_gtao_and_contact_shadows, encode_hiz_pyramid, encode_post_tonemap_pass,
    encode_shadow_passes, encode_skin_mask_pass, encode_ssr_pass, encode_sss_separable_passes,
    encode_taa_pass, encode_transparent_pass, stage_view_transient_buffers,
};
use crate::vulkan::pipeline::VulkanPipelines;
use crate::vulkan::timing::{PassTimingState, PendingSlotPassTimings};

pub use crate::session::Renderer3dSession;

struct PendingLayoutRollback {
    tx_id: TransactionId,
    serial: SubmissionSerial,
    snapshot: Vec<(TextureId, vk::ImageLayout)>,
}

/// Complete production Vulkan 1.4 3D renderer sharing one `VulkanGpu` device/queue with `primat-render2d`.
pub struct Renderer3d {
    device_id: DeviceId,
    supports_msaa_4x: bool,
    descriptors: VulkanDescriptors,
    pipelines: VulkanPipelines,
    timing: PassTimingState,
    env: EnvironmentAssets,
    meshes: MeshCache,
    scenes: SceneCache,
    views: HashMap<ViewId, LiveViewRecord>,
    pending_layout_rollbacks: Vec<PendingLayoutRollback>,
    frame_tick: u64,
    total_renders_completed: Arc<AtomicU64>,
    white_furnace_mode: bool,
    is_shut_down: bool,
}

impl Renderer3d {
    pub fn new(gpu: &mut VulkanGpu) -> Result<Self, GpuError> {
        let caps = gpu.capabilities();
        let mut descriptors = VulkanDescriptors::new(gpu)?;
        let mut pipelines = VulkanPipelines::new(gpu, &descriptors)?;
        let timing = PassTimingState::new(gpu)?;
        let env = match bake_studio_environment_assets(gpu, &pipelines, &mut descriptors) {
            Ok(env) => env,
            Err(err) => {
                pipelines.destroy();
                descriptors.destroy();
                return Err(err);
            }
        };
        let mut meshes = MeshCache::new();
        if let Err(err) = meshes.init_dummy_aux(gpu) {
            destroy_environment_assets(gpu, &mut EnvironmentAssets { ..env });
            pipelines.destroy();
            descriptors.destroy();
            return Err(err);
        }

        Ok(Self {
            device_id: caps.device_id,
            supports_msaa_4x: caps.supports_msaa_4x,
            descriptors,
            pipelines,
            timing,
            env,
            meshes,
            scenes: SceneCache::new(),
            views: HashMap::new(),
            pending_layout_rollbacks: Vec::new(),
            frame_tick: 0,
            total_renders_completed: Arc::new(AtomicU64::new(0)),
            white_furnace_mode: false,
            is_shut_down: false,
        })
    }

    #[inline]
    pub fn device_id(&self) -> DeviceId {
        self.device_id
    }

    #[inline]
    pub fn ibl_checksum(&self) -> u64 {
        self.env.ibl_checksum()
    }

    #[inline]
    pub fn has_pass_timestamp_counters(&self) -> bool {
        self.timing.has_pass_counters()
    }

    #[inline]
    pub fn profiling_level(&self, gpu: &VulkanGpu) -> ProfilingLevel {
        gpu.profiling_level()
    }

    pub fn set_profiling_level(&mut self, gpu: &mut VulkanGpu, level: ProfilingLevel) {
        gpu.set_profiling_level(level);
        if level != ProfilingLevel::Detailed {
            self.timing.clear();
        }
    }

    pub fn upsert_environment(
        &mut self,
        gpu: &mut VulkanGpu,
        create: &EnvironmentCreate,
    ) -> Result<u64, GpuError> {
        if self.is_shut_down {
            return Err(GpuError::Backend("Renderer3d has been shut down".into()));
        }
        if gpu.device_id() != self.device_id {
            return Err(GpuError::DeviceMismatch {
                expected: self.device_id,
                got: gpu.device_id(),
            });
        }
        let rec = bake_custom_environment(gpu, &self.pipelines, &mut self.descriptors, create)?;
        let checksum = rec.checksum;
        if let Some(old) = self.env.custom_environments.insert(create.env_id, rec) {
            let _ = gpu.destroy_texture_deferred(old.cube_tex);
        }
        Ok(checksum)
    }

    pub fn remove_environment(&mut self, gpu: &mut VulkanGpu, env_id: EnvironmentId) -> bool {
        if let Some(old) = self.env.custom_environments.remove(&env_id) {
            let _ = gpu.destroy_texture_deferred(old.cube_tex);
            true
        } else {
            false
        }
    }

    #[inline]
    pub fn custom_environment_checksum(&self, env_id: EnvironmentId) -> Option<u64> {
        self.env.custom_environments.get(&env_id).map(|r| r.checksum)
    }

    #[inline]
    pub fn total_renders_completed(&self) -> u64 {
        self.total_renders_completed.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn memory_stats(&self, gpu: &VulkanGpu) -> GpuMemoryStats {
        gpu.memory_stats()
    }

    #[inline]
    pub fn mesh_upload_counts(&self) -> (u64, u64) {
        (
            self.meshes.total_vertex_uploads(),
            self.meshes.total_index_uploads(),
        )
    }

    #[inline]
    pub fn scene_shadow_renders(&self, scene_id: SceneId) -> u64 {
        self.scenes
            .get(scene_id)
            .map(|s| s.shadow_renders())
            .unwrap_or(0)
    }

    pub fn view_hdr_texture(&self, view_id: ViewId) -> Option<TextureId> {
        self.views
            .get(&view_id)
            .and_then(|v| v.targets.as_ref())
            .map(|t| t.last_final_hdr)
    }

    pub fn view_sdr_texture(&self, view_id: ViewId) -> Option<TextureId> {
        self.views
            .get(&view_id)
            .and_then(|v| v.targets.as_ref())
            .and_then(|t| t.sdr_slots.get(t.last_written_sdr_slot).map(|&(tex, _)| tex))
    }

    pub fn set_white_furnace_mode(
        &mut self,
        gpu: &mut VulkanGpu,
        enabled: bool,
    ) -> Result<(), GpuError> {
        if self.is_shut_down {
            return Err(GpuError::Backend("Renderer3d has been shut down".into()));
        }
        if enabled && self.env.white_furnace_cube.is_none() {
            let cube = create_white_furnace_cubemap(gpu)?;
            self.env.white_furnace_cube = Some(cube);
        }
        self.white_furnace_mode = enabled;
        Ok(())
    }

    pub fn apply_scene_delta(
        &mut self,
        gpu: &mut VulkanGpu,
        delta: &SceneDelta3D,
    ) -> Result<(), GpuError> {
        if self.is_shut_down {
            return Err(GpuError::Backend("Renderer3d has been shut down".into()));
        }
        if gpu.device_id() != self.device_id {
            return Err(GpuError::DeviceMismatch {
                expected: self.device_id,
                got: gpu.device_id(),
            });
        }
        let mut env_baked = false;
        for env_create in &delta.upsert_environments {
            self.upsert_environment(gpu, env_create)?;
            env_baked = true;
        }
        for &env_id in &delta.remove_environments {
            if self.remove_environment(gpu, env_id) {
                env_baked = true;
            }
        }

        let unshared_removals = self.scenes.apply_delta_cpu(delta);
        for mesh_id in unshared_removals {
            self.meshes.remove_mesh(gpu, mesh_id);
        }
        if env_baked
            && let Some(sc) = self.scenes.get_mut(delta.scene_id)
        {
            sc.temporal_invalidation_revision =
                sc.temporal_invalidation_revision.wrapping_add(1).max(1);
        }

        let mut topo_changed = false;
        for create in &delta.create_meshes {
            if self.meshes.create_or_replace_mesh(gpu, create)? {
                topo_changed = true;
            }
        }
        if topo_changed
            && let Some(sc) = self.scenes.get_mut(delta.scene_id)
        {
            sc.temporal_invalidation_revision =
                sc.temporal_invalidation_revision.wrapping_add(1).max(1);
        }
        for upd in &delta.update_meshes {
            self.meshes.update_mesh(gpu, upd)?;
        }
        Ok(())
    }

    fn compute_view_cache_key(&mut self, req: &ViewRequest3D) -> ViewCacheKey {
        let scene = self.scenes.get_or_create(req.scene_id);
        scene.materials.rebuild_if_dirty();
        let custom_env_hash = self
            .env
            .custom_environments
            .get(&scene.environment.env_id)
            .map(|r| r.checksum)
            .unwrap_or(0);
        let env_rev = scene.environment.revision ^ custom_env_hash.rotate_left(13);
        let temporal_rev = scene.temporal_invalidation_revision;
        let (caster_bounds, caster_hash) =
            scene.compute_caster_bounds_and_hash(&self.meshes, req.visibility_mask);
        let sorted_lights = scene.sorted_lights();
        let shadow_map_size = crate::quality::effective_shadow_map_size(&req.quality);
        let preview_lights = crate::lights::pack_scene_lights(
            &sorted_lights,
            caster_bounds,
            req.quality.shadow_mode,
            shadow_map_size,
            req.quality.shadow_penumbra_scale,
            caster_hash,
        );
        ViewCacheKey::from_request(
            req,
            env_rev,
            preview_lights.shadow_invalidation_key,
            self.white_furnace_mode,
        )
        .with_temporal_invalidation(temporal_rev)
    }

    fn try_evaluate_cache_hit(
        &mut self,
        gpu: &VulkanGpu,
        active_tx_id: Option<TransactionId>,
        req: &ViewRequest3D,
    ) -> Option<PresentedView> {
        let cache_key = self.compute_view_cache_key(req);
        let uses_taa = req.quality.uses_taa();
        let view_rec = self.views.get_mut(&req.view_id)?;
        view_rec.reconcile_with_ring(gpu.ring());
        let decision = view_rec
            .cache
            .evaluate_request(cache_key, uses_taa, req.reset_history);
        if decision != ViewRenderDecision::CacheHit {
            return None;
        }
        let mut cached = view_rec.cache.last_presented?;
        let dep = resolve_producer_dependency(
            gpu,
            active_tx_id,
            view_rec.cache.last_rendered_tx_id,
            view_rec.cache.last_rendered_serial,
        )?;
        cached.source.ready = dep;
        Some(cached)
    }

    pub fn encode_view_into_transaction(
        &mut self,
        gpu: &mut VulkanGpu,
        tx: &FrameTransaction,
        req: &ViewRequest3D,
    ) -> Result<RequestViewResult, GpuError> {
        if self.is_shut_down {
            return Err(GpuError::Backend("Renderer3d has been shut down".into()));
        }
        if gpu.device_id() != self.device_id {
            return Err(GpuError::DeviceMismatch {
                expected: self.device_id,
                got: gpu.device_id(),
            });
        }
        if tx.device_id() != self.device_id {
            return Err(GpuError::DeviceMismatch {
                expected: self.device_id,
                got: tx.device_id(),
            });
        }
        if tx.queue_id() != gpu.queue_id() {
            return Err(GpuError::QueueMismatch {
                expected: gpu.queue_id(),
                got: tx.queue_id(),
            });
        }
        let Some(active) = gpu.ring().active_reservation() else {
            return Err(GpuError::Backend(
                "encode_view_into_transaction requires an active FrameTransaction".into(),
            ));
        };
        if active.tx_id != tx.tx_id() || active.serial != tx.serial() {
            return Err(GpuError::Backend(
                "FrameTransaction does not match active device reservation".into(),
            ));
        }

        if req.extent_px.is_empty() {
            if let Some(presented) = self.presented_view_for_tx(gpu, tx, req.view_id) {
                return Ok(RequestViewResult::Unchanged(presented));
            }
            return Err(GpuError::ZeroExtent);
        }

        self.reconcile_cancelled_layouts(gpu);
        self.timing.reconcile_completed(gpu);

        if let Some(cached) = self.try_evaluate_cache_hit(gpu, Some(tx.tx_id()), req) {
            return Ok(RequestViewResult::Unchanged(cached));
        }

        let profiling_level = gpu.profiling_level();
        let t0 = profiling_level.is_enabled().then(Instant::now);
        let cache_key = self.compute_view_cache_key(req);
        let uses_taa = req.quality.uses_taa();

        {
            let scene = self.scenes.get_or_create(req.scene_id);
            scene.materials.rebuild_if_dirty();
            for view_id in scene.materials.referenced_texture_views() {
                gpu.registry()
                    .validate_view(view_id, TextureUsage::SAMPLED, None)?;
            }
        }

        {
            let view_rec = self.views.entry(req.view_id).or_insert_with(|| LiveViewRecord {
                cache: ViewCacheEntry::new(req.view_id),
                targets: None,
                pending_encode: None,
            });
            view_rec.reconcile_with_ring(gpu.ring());
        }

        // Coalesce pending mesh, material, and optional SH-override cubemap uploads into ONE UploadEncoder!
        let prev_sh_cube = self.env.sh_override_cube.map(|(_, t)| t);
        let mut shared_upload = None;
        let mut sh_override_cube_tex: Option<TextureId> = None;
        let upload_res: Result<(), GpuError> = (|| {
            let _ = self
                .meshes
                .flush_uploads_with_encoder(gpu, tx, &mut shared_upload)?;
            let scene = self.scenes.get_or_create(req.scene_id);
            let _ = scene.upload_materials_with_encoder(gpu, tx, &mut shared_upload)?;
            if !self.white_furnace_mode
                && scene.environment.env_id == EnvironmentId::DEFAULT
                && let Some(ref sh_ov) = scene.environment.sh_irradiance_override
            {
                let cube = ensure_sh_override_cubemap_in_tx(
                    gpu,
                    tx,
                    &mut shared_upload,
                    sh_ov,
                    &mut self.env.sh_override_cube,
                )?;
                sh_override_cube_tex = Some(cube);
            }
            Ok(())
        })();
        let finish_res = if let Some(enc) = shared_upload {
            gpu.finish_upload_encoder(enc)
        } else {
            Ok(())
        };
        upload_res.and(finish_res)?;

        self.descriptors.begin_transaction(tx.slot(), tx.tx_id())?;

        let view_rec = self.views.get_mut(&req.view_id).unwrap();
        let mut decision = view_rec
            .cache
            .evaluate_request(cache_key, uses_taa, req.reset_history);
        if decision == ViewRenderDecision::CacheHit {
            decision = ViewRenderDecision::RenderFresh {
                reset_taa_history: true,
            };
        }

        self.frame_tick = self.frame_tick.wrapping_add(1);
        let tick = self.frame_tick;

        let static_taa_step = matches!(decision, ViewRenderDecision::RenderTaaAccumulate { .. });
        let reset_taa_history = matches!(
            decision,
            ViewRenderDecision::RenderFresh {
                reset_taa_history: true
            }
        );
        let taa_sample_idx = match decision {
            ViewRenderDecision::RenderTaaAccumulate { sample_index } => sample_index,
            ViewRenderDecision::RenderFresh {
                reset_taa_history: true,
            } => 0,
            ViewRenderDecision::RenderFresh {
                reset_taa_history: false,
            } => (view_rec.cache.frame_counter as u32) % 8,
            ViewRenderDecision::CacheHit => 0,
        };

        let scene_ref = self.scenes.get(req.scene_id).unwrap();
        let (env_sh_ref, env_mip_levels, selected_custom_cube) =
            if let Some(custom) = self.env.custom_environments.get(&scene_ref.environment.env_id) {
                (&custom.sh_irradiance, custom.mip_levels, Some(custom.cube_tex))
            } else {
                (&self.env.studio_sh, self.env.ibl_mip_levels, None)
            };
        let plan = FramePlan3d::build(
            scene_ref,
            &self.meshes,
            req,
            self.supports_msaa_4x,
            env_sh_ref,
            env_mip_levels,
            self.white_furnace_mode,
            view_rec.cache.prev_unjittered_view_proj,
            view_rec.cache.prev_jitter_ndc,
            view_rec.cache.frame_counter,
            taa_sample_idx,
            static_taa_step,
        );

        let transient = stage_view_transient_buffers(gpu, tx, &plan)?;
        let prev_cache = view_rec.cache.snapshot();

        let extent_changed = match view_rec.targets.as_ref() {
            Some(t) => t.sdr_extent != plan.output_extent,
            None => true,
        };
        if extent_changed {
            view_rec.cache.target_generation = view_rec
                .cache
                .target_generation
                .wrapping_add(1)
                .max(req.target_generation)
                .max(1);
        } else {
            view_rec.cache.target_generation = view_rec
                .cache
                .target_generation
                .max(req.target_generation)
                .max(1);
        }

        if view_rec.targets.is_none() {
            let internal_ext = effective_internal_extent(req.extent_px, &req.quality);
            let msaa = effective_msaa_samples(&req.quality, self.supports_msaa_4x);
            view_rec.targets = Some(ViewGpuTargets::create(gpu, req.extent_px, internal_ext, msaa)?);
        }
        let targets = view_rec.targets.as_mut().unwrap();
        targets.sync_for_plan(gpu, &plan, tick)?;

        let use_msaa =
            plan.msaa_samples > 1 && targets.msaa_color.is_some() && targets.msaa_depth.is_some();
        self.pipelines.ensure_plan_psos(&plan, use_msaa)?;

        let prev_last_written_sdr_slot = Some(targets.last_written_sdr_slot);
        let prev_last_final_hdr = Some(targets.last_final_hdr);
        let prev_taa_state = targets
            .taa
            .as_ref()
            .map(|taa| (taa.write_idx, taa.has_valid_history));

        view_rec.pending_encode = Some(ViewPendingEncode {
            tx_id: tx.tx_id(),
            serial: tx.serial(),
            prev_cache,
            prev_last_written_sdr_slot,
            prev_last_final_hdr,
            prev_taa_state,
        });

        let leased_views: Vec<TextureViewId> =
            view_rec.cache.active_leases.values().copied().collect();
        let (write_slot, dst_sdr, dst_sdr_view) =
            targets.acquire_writable_sdr_slot(gpu, &leased_views)?;

        let mut layout_snapshot = snapshot_target_layouts(gpu, targets);
        if let Some(sh_cube) = sh_override_cube_tex
            && Some(sh_cube) != prev_sh_cube
        {
            layout_snapshot.push((sh_cube, vk::ImageLayout::UNDEFINED));
        }

        let scene_mut = self.scenes.get_mut(req.scene_id).unwrap();
        for view_id in scene_mut.materials.referenced_texture_views() {
            if let Ok(vinfo) = gpu.vk_view_info(view_id, TextureUsage::SAMPLED)
                && let Some(l) = gpu.tracked_image_layout(vinfo.texture_id, 0, 0)
            {
                layout_snapshot.push((vinfo.texture_id, l));
            }
        }

        let mut total_draws = 0u32;
        let mut total_tris = 0u64;
        let mut shadow_rendered = false;

        let ts_active =
            self.timing
                .begin_view_recording(gpu, tx.slot(), tx.tx_id(), tx.command_buffer());
        let ts_base_query = ts_active.as_ref().map(|(bq, _)| *bq);
        let ts_ref = ts_active.as_ref().map(|(_, rec)| rec);

        // Pass 1: Dirty shadow map atlas
        let shadow_map_tex = if plan.run_shadows {
            let (atlas_tex, needs_render) = scene_mut.prepare_shadow_atlas(
                gpu,
                plan.shadow_map_size,
                req.visibility_mask,
                plan.packed_lights.shadow_jobs.len(),
                plan.packed_lights.shadow_depth_key,
                tick,
            )?;
            if needs_render {
                if let Some(l) = gpu.tracked_image_layout(atlas_tex, 0, 0) {
                    layout_snapshot.push((atlas_tex, l));
                }
                let (sd, st) = encode_shadow_passes(
                    gpu,
                    tx,
                    &self.pipelines,
                    &mut self.descriptors,
                    &self.env,
                    &self.meshes,
                    scene_mut,
                    &transient,
                    &plan,
                    atlas_tex,
                    ts_ref,
                )?;
                total_draws += sd;
                total_tris += st;
                shadow_rendered = true;
                scene_mut.mark_shadow_atlas_encoded(
                    gpu,
                    tx,
                    plan.shadow_map_size,
                    req.visibility_mask,
                    plan.packed_lights.shadow_depth_key,
                );
            }
            atlas_tex
        } else {
            self.env.dummy_shadow_array
        };

        let ibl_cube_tex = if self.white_furnace_mode {
            self.env
                .white_furnace_cube
                .unwrap_or(self.env.studio_ibl_cube)
        } else if let Some(custom_cube) = selected_custom_cube {
            custom_cube
        } else if let Some(sh_cube) = sh_override_cube_tex {
            sh_cube
        } else {
            self.env.studio_ibl_cube
        };

        // Pass 2: Optional 1x Aux Depth / Normal-Roughness / Velocity prepass + Skin Mask
        if plan.run_aux_prepass {
            let (ad, at) = encode_depth_velocity_pass(
                gpu,
                tx,
                &self.pipelines,
                &mut self.descriptors,
                &self.env,
                &self.meshes,
                scene_mut,
                &transient,
                targets,
                &plan,
            )?;
            total_draws += ad;
            total_tris += at;

            if plan.run_skin_mask {
                total_draws += encode_skin_mask_pass(
                    gpu,
                    tx,
                    &self.pipelines,
                    &mut self.descriptors,
                    &self.env,
                    &self.meshes,
                    scene_mut,
                    &transient,
                    targets,
                    &plan,
                )?;
            }
        }

        // Pass 3a: Optional Hi-Z Depth Pyramid
        if plan.run_hiz {
            encode_hiz_pyramid(gpu, tx, &self.pipelines, &mut self.descriptors, targets, &plan)?;
        }

        // Pass 3b: Optional GTAO + Bilateral Upsample + Key-Light Contact Shadows
        if plan.has_screen_ao_pass() {
            encode_gtao_and_contact_shadows(
                gpu,
                tx,
                &self.pipelines,
                &mut self.descriptors,
                &self.env,
                &transient,
                targets,
                &plan,
                ts_ref,
            )?;
        }

        // Pass 4: Forward Opaque + Masked Fiber + Skybox (+ optional in-pass Transparent)
        let draw_skybox = scene_mut.environment.skybox != SkyboxMode::Disabled
            && !plan.run_overdraw
            && !plan.run_xray
            && !plan.run_wireframe
            && !plan.run_point_cloud;
        let (fd, ft) = encode_forward_pass(
            gpu,
            tx,
            &self.pipelines,
            &mut self.descriptors,
            &self.env,
            &self.meshes,
            scene_mut,
            &transient,
            targets,
            &plan,
            ibl_cube_tex,
            shadow_map_tex,
            req.clear_color,
            draw_skybox,
            ts_ref,
        )?;
        total_draws += fd;
        total_tris += ft;

        let mut active_hdr = targets.hdr_color;

        // Pass 5: Optional SSR
        if plan.run_ssr {
            active_hdr = encode_ssr_pass(
                gpu,
                tx,
                &self.pipelines,
                &mut self.descriptors,
                &self.env,
                &transient,
                targets,
                &plan,
                active_hdr,
                ibl_cube_tex,
                ts_ref,
            )?;
        }

        // Pass 6: Optional 2-pass Separable Screen-Space SSS
        if plan.run_screen_sss {
            active_hdr = encode_sss_separable_passes(
                gpu,
                tx,
                &self.pipelines,
                &mut self.descriptors,
                &self.env,
                &transient,
                targets,
                &plan,
                active_hdr,
            )?;
        }

        // Pass 7: Optional Split Transparent Pass
        if plan.split_transparent_pass {
            let (td, tt) = encode_transparent_pass(
                gpu,
                tx,
                &self.pipelines,
                &mut self.descriptors,
                &self.env,
                &self.meshes,
                scene_mut,
                &transient,
                targets,
                &plan,
                active_hdr,
                ibl_cube_tex,
                shadow_map_tex,
            )?;
            total_draws += td;
            total_tris += tt;
        }

        // Pass 8: Optional TAA Resolve
        if plan.run_taa {
            active_hdr = encode_taa_pass(
                gpu,
                tx,
                &self.pipelines,
                &mut self.descriptors,
                &transient,
                targets,
                &plan,
                active_hdr,
                reset_taa_history,
            )?;
        }
        targets.last_final_hdr = active_hdr;

        let mut post_ts_started = false;

        // Pass 9: Optional 5-Mip Bloom Pyramid
        let bloom_tex = if plan.run_bloom {
            encode_bloom_passes(
                gpu,
                tx,
                &self.pipelines,
                &mut self.descriptors,
                targets,
                &plan,
                active_hdr,
                &mut post_ts_started,
                ts_ref,
            )?
        } else {
            None
        };

        // Pass 10: Optional Half-Res Thin-Lens DoF
        let dof_tex = if plan.run_dof {
            encode_dof_passes(
                gpu,
                tx,
                &self.pipelines,
                &mut self.descriptors,
                &transient,
                targets,
                &plan,
                active_hdr,
                &mut post_ts_started,
                ts_ref,
            )?
        } else {
            None
        };

        // Pass 11: Final Post-Processing & 6 Analytical Tone Mappers -> B8G8R8A8_SRGB
        encode_post_tonemap_pass(
            gpu,
            tx,
            &self.pipelines,
            &mut self.descriptors,
            &self.env,
            &transient,
            targets,
            &plan,
            active_hdr,
            bloom_tex,
            dof_tex,
            dst_sdr,
            &mut post_ts_started,
            ts_ref,
        )?;
        total_draws += 1;

        targets.last_written_sdr_slot = write_slot;
        let _ = ts_active;

        if let Some(bq) = ts_base_query {
            self.timing.record_pending_view(
                tx.slot(),
                bq,
                PendingSlotPassTimings {
                    view_id: req.view_id,
                    tx_id: tx.tx_id(),
                    serial: tx.serial(),
                    has_shadow: shadow_rendered,
                    has_gtao: plan.has_screen_ao_pass(),
                    has_forward: true,
                    has_ssr: plan.run_ssr,
                    has_post: true,
                },
            );
        }

        let taa_converged = view_rec.cache.is_taa_converged(uses_taa, decision);
        let cpu_encode_ms = t0
            .map(|start| start.elapsed().as_secs_f64() * 1000.0)
            .unwrap_or(0.0);
        let gpu_total_ms = if profiling_level.is_enabled() {
            gpu.ring().last_gpu_exec_ms()
        } else {
            0.0
        };
        let resolved_passes = if profiling_level.is_detailed() {
            self.timing
                .latest_for_view(req.view_id)
                .map(|(_, r)| r)
                .unwrap_or_default()
        } else {
            Default::default()
        };
        let target_generation = view_rec.cache.target_generation;

        let presented = PresentedView {
            source: ViewportSource {
                slot: req.view_id.viewport_id(),
                output: dst_sdr_view,
                extent_px: req.extent_px,
                content_revision: req.scene_revision ^ req.camera.camera_revision.rotate_left(17),
                target_generation,
                color: ColorEncoding::Srgb,
                alpha: AlphaMode::Opaque,
                origin: TextureOrigin::TopLeft,
                source_uv: Rect::UNIT_UV,
                ready: GpuDependency::SameSubmissionSerial(tx.serial()),
                lease: SampleLeaseId(0),
            },
            extent_px: req.extent_px,
            target_generation,
            scene_revision: req.scene_revision,
            camera_revision: req.camera.camera_revision,
            quality_revision: cache_key.quality_hash,
            taa_converged,
            timings: ViewTimings {
                cpu_encode_ms,
                gpu_total_ms,
                shadow_ms: resolved_passes.shadow_ms,
                forward_ms: resolved_passes.forward_ms,
                gtao_ms: resolved_passes.gtao_ms,
                ssr_ms: resolved_passes.ssr_ms,
                post_ms: resolved_passes.post_ms,
                draw_calls: total_draws,
                triangle_count: total_tris,
                shadow_rendered,
                taa_sample_index: taa_sample_idx,
            },
        };

        view_rec.cache.record_encoded_frame(
            cache_key,
            uses_taa,
            decision,
            req.camera,
            plan.unjittered_view_proj,
            plan.jitter_ndc,
            tx.tx_id(),
            tx.serial(),
            presented,
        );

        self.pending_layout_rollbacks.push(PendingLayoutRollback {
            tx_id: tx.tx_id(),
            serial: tx.serial(),
            snapshot: layout_snapshot,
        });

        self.total_renders_completed.fetch_add(1, Ordering::Relaxed);
        let renders_cnt = Arc::clone(&self.total_renders_completed);
        gpu.ring_mut().on_active_cancel(move || {
            renders_cnt.fetch_sub(1, Ordering::Relaxed);
        });

        Ok(RequestViewResult::Queued(presented))
    }

    pub fn render_view_offscreen(
        &mut self,
        gpu: &mut VulkanGpu,
        req: &ViewRequest3D,
        wait: bool,
    ) -> Result<RequestViewResult, GpuError> {
        if self.is_shut_down {
            return Err(GpuError::Backend("Renderer3d has been shut down".into()));
        }
        if gpu.device_id() != self.device_id {
            return Err(GpuError::DeviceMismatch {
                expected: self.device_id,
                got: gpu.device_id(),
            });
        }
        if req.extent_px.is_empty() {
            if let Some(presented) = self.presented_view(gpu, req.view_id) {
                return Ok(RequestViewResult::Unchanged(presented));
            }
            return Err(GpuError::ZeroExtent);
        }

        if let Some(cached) = self.try_evaluate_cache_hit(gpu, None, req) {
            return Ok(RequestViewResult::Unchanged(cached));
        }

        let tx = match gpu.try_begin_frame() {
            Ok(tx) => tx,
            Err(GpuError::WouldBlock) if wait => {
                gpu.wait_for_next_slot_if_blocking();
                gpu.try_begin_frame()?
            }
            Err(GpuError::WouldBlock) => return Ok(RequestViewResult::WouldBlock),
            Err(err) => return Err(err),
        };
        let tx_id = tx.tx_id();

        match self.encode_view_into_transaction(gpu, &tx, req) {
            Ok(RequestViewResult::Unchanged(mut v)) => {
                gpu.cancel_frame(tx);
                self.reconcile_cancelled_layouts(gpu);
                if let Some(live) = self.presented_view(gpu, req.view_id) {
                    v = live;
                }
                Ok(RequestViewResult::Unchanged(v))
            }
            Ok(RequestViewResult::Queued(mut v)) => {
                let diag = gpu.commit_frame(tx, None, wait);
                self.reconcile_cancelled_layouts(gpu);
                if gpu.ring().is_serial_failed(diag.serial) {
                    if let Some(rec) = self.views.get_mut(&req.view_id) {
                        rec.reconcile_with_ring(gpu.ring());
                    }
                    let err_msg = gpu
                        .ring()
                        .last_submission_error()
                        .map(|(_, m)| m)
                        .unwrap_or_else(|| format!("GPU submission {:?} failed", diag.serial));
                    return Err(GpuError::Backend(err_msg));
                }
                if let Some(dep) = resolve_producer_dependency(gpu, None, tx_id, diag.serial) {
                    v.source.ready = dep;
                }
                if wait {
                    self.timing.reconcile_completed(gpu);
                    if gpu.profiling_level().is_enabled() {
                        v.timings.gpu_total_ms = diag.gpu_exec_ms;
                    } else {
                        v.timings.gpu_total_ms = 0.0;
                    }
                    if gpu.profiling_level().is_detailed()
                        && let Some((ser, resolved)) = self.timing.latest_for_view(req.view_id)
                        && ser == diag.serial
                    {
                        v.timings.shadow_ms = resolved.shadow_ms;
                        v.timings.forward_ms = resolved.forward_ms;
                        v.timings.gtao_ms = resolved.gtao_ms;
                        v.timings.ssr_ms = resolved.ssr_ms;
                        v.timings.post_ms = resolved.post_ms;
                    }
                }
                if let Some(rec) = self.views.get_mut(&req.view_id) {
                    rec.reconcile_with_ring(gpu.ring());
                    rec.cache.last_presented = Some(v);
                }
                Ok(RequestViewResult::Queued(v))
            }
            Ok(RequestViewResult::WouldBlock) => {
                gpu.cancel_frame(tx);
                self.reconcile_cancelled_layouts(gpu);
                Ok(RequestViewResult::WouldBlock)
            }
            Err(err) => {
                gpu.cancel_frame(tx);
                self.reconcile_cancelled_layouts(gpu);
                Err(err)
            }
        }
    }

    fn reconcile_cancelled_layouts(&mut self, gpu: &mut VulkanGpu) {
        let mut i = 0;
        while i < self.pending_layout_rollbacks.len() {
            let entry_tx = self.pending_layout_rollbacks[i].tx_id;
            let entry_serial = self.pending_layout_rollbacks[i].serial;
            match gpu.ring().work_state(entry_tx, entry_serial) {
                WorkLifecycle::Encoded => {
                    i += 1;
                }
                WorkLifecycle::Submitted | WorkLifecycle::Completed => {
                    self.pending_layout_rollbacks.swap_remove(i);
                }
                WorkLifecycle::Cancelled | WorkLifecycle::Failed => {
                    let entry = self.pending_layout_rollbacks.swap_remove(i);
                    for (tex_id, prev_layout) in entry.snapshot.into_iter().rev() {
                        gpu.set_tracked_image_layout(tex_id, prev_layout);
                    }
                    // Also clear cached SH override if its upload was cancelled!
                    if let Some((_, sh_tex)) = self.env.sh_override_cube
                        && gpu.tracked_image_layout(sh_tex, 0, 0)
                            == Some(vk::ImageLayout::UNDEFINED)
                    {
                        let _ = gpu.destroy_texture_deferred(sh_tex);
                        self.env.sh_override_cube = None;
                    }
                }
            }
        }
    }

    pub fn presented_view(&self, gpu: &VulkanGpu, view_id: ViewId) -> Option<PresentedView> {
        if self.is_shut_down || gpu.device_id() != self.device_id {
            return None;
        }
        let rec = self.views.get(&view_id)?;
        let (mut presented, tx_id, serial) = rec.effective_published(gpu.ring())?;
        let active_tx_id = gpu.ring().active_reservation().map(|r| r.tx_id);
        presented.source.ready = resolve_producer_dependency(gpu, active_tx_id, tx_id, serial)?;
        if gpu.profiling_level().is_enabled() {
            if let Some(ms) = gpu.ring().gpu_exec_ms_for_serial(serial) {
                presented.timings.gpu_total_ms = ms;
            }
            if gpu.profiling_level().is_detailed()
                && let Some((_, resolved)) = self.timing.latest_for_view(view_id)
            {
                presented.timings.shadow_ms = resolved.shadow_ms;
                presented.timings.forward_ms = resolved.forward_ms;
                presented.timings.gtao_ms = resolved.gtao_ms;
                presented.timings.ssr_ms = resolved.ssr_ms;
                presented.timings.post_ms = resolved.post_ms;
            }
        } else {
            presented.timings.cpu_encode_ms = 0.0;
            presented.timings.gpu_total_ms = 0.0;
            presented.timings.shadow_ms = 0.0;
            presented.timings.forward_ms = 0.0;
            presented.timings.gtao_ms = 0.0;
            presented.timings.ssr_ms = 0.0;
            presented.timings.post_ms = 0.0;
        }
        Some(presented)
    }

    fn presented_view_for_tx(
        &self,
        gpu: &VulkanGpu,
        tx: &FrameTransaction,
        view_id: ViewId,
    ) -> Option<PresentedView> {
        let rec = self.views.get(&view_id)?;
        let (mut presented, prod_tx_id, prod_serial) = rec.effective_published(gpu.ring())?;
        presented.source.ready =
            resolve_producer_dependency(gpu, Some(tx.tx_id()), prod_tx_id, prod_serial)?;
        Some(presented)
    }

    pub fn remove_view(&mut self, gpu: &mut VulkanGpu, view_id: ViewId) {
        self.timing.remove_view(view_id);
        if let Some(rec) = self.views.remove(&view_id)
            && let Some(targets) = rec.targets
        {
            targets.destroy_all(gpu);
        }
    }

    pub fn remove_scene(&mut self, gpu: &mut VulkanGpu, scene_id: SceneId) {
        let unshared_meshes = self.scenes.remove_scene(gpu, scene_id);
        for mid in unshared_meshes {
            self.meshes.remove_mesh(gpu, mid);
        }
    }

    pub fn shutdown_in_place(&mut self, gpu: &mut VulkanGpu) {
        if self.is_shut_down {
            return;
        }
        self.is_shut_down = true;
        gpu.wait_for_idle();
        self.pending_layout_rollbacks.clear();
        self.timing.clear();
        for (_, rec) in self.views.drain() {
            if let Some(targets) = rec.targets {
                targets.destroy_all(gpu);
            }
        }
        self.scenes.clear_all(gpu);
        self.meshes.clear_all(gpu);
        destroy_environment_assets(gpu, &mut self.env);
        self.pipelines.destroy();
        self.descriptors.destroy();
        gpu.ring_mut().collect_completed_retirements();
    }

    pub fn shutdown(mut self, gpu: &mut VulkanGpu) {
        self.shutdown_in_place(gpu);
    }

    pub fn notify_consumer_reading(&mut self, view_id: ViewId, lease: SampleLeaseId) {
        if lease.0 == 0 {
            return;
        }
        if let Some(rec) = self.views.get_mut(&view_id)
            && let Some(presented) = rec.cache.last_presented
        {
            rec.cache.active_leases.insert(lease, presented.source.output);
        }
    }

    pub fn notify_consumer_completed(&mut self, view_id: ViewId, lease: SampleLeaseId) {
        if let Some(rec) = self.views.get_mut(&view_id) {
            rec.cache.active_leases.remove(&lease);
        }
    }

    pub fn on_completion(&mut self, event: CompletionEvent) {
        if !event.succeeded {
            for rec in self.views.values_mut() {
                let pending_matches = rec
                    .pending_encode
                    .is_some_and(|p| p.serial == event.serial);
                if pending_matches {
                    if let Some(pending) = rec.pending_encode.take() {
                        rec.cache.restore_snapshot(pending.prev_cache);
                    }
                    rec.cache.last_key = None;
                    rec.cache.taa_frame_count = 0;
                    if let Some(ref mut t) = rec.targets
                        && let Some(ref mut taa) = t.taa
                    {
                        taa.has_valid_history = false;
                    }
                } else if rec.cache.last_rendered_serial == event.serial {
                    rec.cache.last_key = None;
                    rec.cache.last_presented = None;
                    rec.cache.taa_frame_count = 0;
                    if let Some(ref mut t) = rec.targets
                        && let Some(ref mut taa) = t.taa
                    {
                        taa.has_valid_history = false;
                    }
                }
            }
        }
    }
}

fn snapshot_target_layouts(
    gpu: &VulkanGpu,
    targets: &ViewGpuTargets,
) -> Vec<(TextureId, vk::ImageLayout)> {
    let mut out = Vec::with_capacity(28);
    let mut push = |id: TextureId| {
        if let Some(l) = gpu.tracked_image_layout(id, 0, 0) {
            out.push((id, l));
        }
    };
    for &(sdr, _) in &targets.sdr_slots {
        push(sdr);
    }
    push(targets.hdr_color);
    push(targets.main_depth);
    if let Some(mc) = targets.msaa_color {
        push(mc);
    }
    if let Some(md) = targets.msaa_depth {
        push(md);
    }
    if let Some(ref g) = targets.aux_gbuf {
        push(g.aux_depth);
        push(g.normal_rough);
        push(g.velocity);
    }
    if let Some(ref sm) = targets.skin_mask {
        push(sm.mask);
    }
    if let Some(ref hiz) = targets.hiz {
        push(hiz.tex);
    }
    if let Some(ref ao) = targets.ao {
        push(ao.ao_raw);
        push(ao.ao_contact_full);
    }
    if let Some(ref ssr) = targets.ssr {
        push(ssr.ssr_hdr);
    }
    if let Some(ref sss) = targets.sss {
        push(sss.ping);
        push(sss.pong);
    }
    if let Some(ref taa) = targets.taa {
        push(taa.history[0]);
        push(taa.history[1]);
        push(taa.prev_depth);
        push(taa.prev_normal_rough);
    }
    if let Some(ref b) = targets.bloom {
        for &d in &b.down {
            push(d);
        }
        for &u in &b.up {
            push(u);
        }
    }
    if let Some(ref d) = targets.dof {
        push(d.coc);
        push(d.out);
    }
    out
}
