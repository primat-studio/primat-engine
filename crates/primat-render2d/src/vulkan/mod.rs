mod encode;
mod pipeline;

use std::any::Any;
use std::collections::HashMap;
use std::time::Instant;

use primat_gpu::vulkan_sys::vk;
use primat_gpu::{
    Extent2D, FrameDiagnostics, FrameTransaction, GpuBackendKind, GpuDevice, GpuError,
    LinearClearColor, SubmissionSerial, SurfaceFrame, SurfaceId, TextureDesc, TextureFormat,
    TextureId, TextureRegion, TextureUsage, TextureViewId, VulkanGpu, downcast_native_gpu_mut,
};

use crate::assets::SpriteSheetId;
use crate::batch::{CompiledRender2dFrame, Render2dCompiler};
use crate::host::{
    Render2dHost, allocate_render2d_instance_id, render2d_core_budget_key,
    render2d_sprite_budget_key,
};
use crate::paint::PaintChunk;

use self::pipeline::VulkanOwnedObjects;

struct RegisteredSpriteSheet {
    owned_texture: Option<(TextureId, u64)>,
    view: TextureViewId,
}

/// Production Vulkan 1.3/1.4 2D renderer executing `CompiledRender2dFrame` via Dynamic Rendering
/// (`vkCmdBeginRendering` / `vkCmdEndRendering`) with 1:1 visual parity against `MetalRender2d`.
pub struct VulkanRender2d {
    instance_id: u32,
    vk_objs: Option<VulkanOwnedObjects>,
    ubo_align: usize,
    ssbo_align: usize,

    glyph_mask_tex: TextureId,
    glyph_color_tex: TextureId,
    gradient_lut_tex: TextureId,
    gradient_lut_generation: u32,
    dummy_white_tex: TextureId,
    sprite_sheets: HashMap<SpriteSheetId, RegisteredSpriteSheet>,

    layer_pool: Vec<(TextureId, Extent2D)>,
    blur_scratch: Option<(TextureId, Extent2D)>,
    msaa_pool: Vec<(TextureId, Extent2D, TextureFormat)>,

    pub compiler: Render2dCompiler,
    frame_scratch: CompiledRender2dFrame,
    is_shut_down: bool,
}

impl VulkanRender2d {
    pub fn new(gpu: &mut VulkanGpu) -> Result<Self, GpuError> {
        let instance_id = allocate_render2d_instance_id();
        let compiler = Render2dCompiler::new();

        let props = unsafe {
            gpu.vk_instance()
                .get_physical_device_properties(gpu.vk_physical_device())
        };
        let ubo_align = (props.limits.min_uniform_buffer_offset_alignment as usize)
            .max(gpu.min_ubo_alignment())
            .max(16)
            .next_power_of_two();
        let ssbo_align = (props.limits.min_storage_buffer_offset_alignment as usize)
            .max(16)
            .next_power_of_two();

        let mut vk_objs = VulkanOwnedObjects::new(gpu)?;
        vk_objs.ensure_pipelines_for_format(gpu, vk::Format::B8G8R8A8_SRGB)?;

        let (glyph_mask_tex, _) = match gpu.create_texture(
            TextureDesc {
                extent_px: compiler.text.mask_atlas_extent,
                format: TextureFormat::R8Unorm,
                usage: TextureUsage::SAMPLED | TextureUsage::TRANSFER_DST,
                samples: 1,
            },
            false,
        ) {
            Ok(res) => res,
            Err(err) => {
                vk_objs.destroy_immediate();
                return Err(err);
            }
        };
        let (glyph_color_tex, _) = match gpu.create_texture(
            TextureDesc {
                extent_px: compiler.text.color_atlas_extent,
                format: TextureFormat::Rgba8UnormSrgb,
                usage: TextureUsage::SAMPLED | TextureUsage::TRANSFER_DST,
                samples: 1,
            },
            false,
        ) {
            Ok(res) => res,
            Err(err) => {
                let _ = gpu.destroy_texture_deferred(glyph_mask_tex);
                vk_objs.destroy_immediate();
                return Err(err);
            }
        };
        let (gradient_lut_tex, _) = match gpu.create_texture(
            TextureDesc {
                extent_px: compiler.gradients.extent(),
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::SAMPLED | TextureUsage::TRANSFER_DST,
                samples: 1,
            },
            false,
        ) {
            Ok(res) => res,
            Err(err) => {
                let _ = gpu.destroy_texture_deferred(glyph_mask_tex);
                let _ = gpu.destroy_texture_deferred(glyph_color_tex);
                vk_objs.destroy_immediate();
                return Err(err);
            }
        };
        let gradient_lut_generation = compiler.gradients.generation();
        let (dummy_white_tex, _) = match gpu.create_texture(
            TextureDesc {
                extent_px: Extent2D::new(1, 1),
                format: TextureFormat::Rgba8UnormSrgb,
                usage: TextureUsage::SAMPLED | TextureUsage::TRANSFER_DST,
                samples: 1,
            },
            false,
        ) {
            Ok(res) => res,
            Err(err) => {
                let _ = gpu.destroy_texture_deferred(glyph_mask_tex);
                let _ = gpu.destroy_texture_deferred(glyph_color_tex);
                let _ = gpu.destroy_texture_deferred(gradient_lut_tex);
                vk_objs.destroy_immediate();
                return Err(err);
            }
        };

        let atlas_bytes =
            compiler.text.atlas_memory_bytes() + (compiler.gradients.extent().pixel_count() * 4);
        let core_budget_key = render2d_core_budget_key(instance_id);
        gpu.cache_budget.record_allocation(
            core_budget_key,
            atlas_bytes,
            true,
            gpu.ring().last_submitted_serial(),
        );

        let tx = match gpu.try_begin_frame() {
            Ok(tx) => tx,
            Err(GpuError::WouldBlock) => {
                gpu.wait_for_next_slot_if_blocking();
                match gpu.try_begin_frame() {
                    Ok(tx) => tx,
                    Err(err) => {
                        gpu.cache_budget.remove(core_budget_key);
                        let _ = gpu.destroy_texture_deferred(glyph_mask_tex);
                        let _ = gpu.destroy_texture_deferred(glyph_color_tex);
                        let _ = gpu.destroy_texture_deferred(gradient_lut_tex);
                        let _ = gpu.destroy_texture_deferred(dummy_white_tex);
                        vk_objs.destroy_immediate();
                        return Err(err);
                    }
                }
            }
            Err(err) => {
                gpu.cache_budget.remove(core_budget_key);
                let _ = gpu.destroy_texture_deferred(glyph_mask_tex);
                let _ = gpu.destroy_texture_deferred(glyph_color_tex);
                let _ = gpu.destroy_texture_deferred(gradient_lut_tex);
                let _ = gpu.destroy_texture_deferred(dummy_white_tex);
                vk_objs.destroy_immediate();
                return Err(err);
            }
        };

        let cmd = tx.command_buffer();
        let slot = tx.slot();
        let init_res = (|| -> Result<(), GpuError> {
            gpu.encode_texture_upload(
                cmd,
                slot,
                dummy_white_tex,
                TextureRegion::full(Extent2D::new(1, 1)),
                4,
                &[255, 255, 255, 255],
            )?;
            gpu.transition_image(cmd, glyph_mask_tex, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)?;
            gpu.transition_image(cmd, glyph_color_tex, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)?;
            gpu.transition_image(cmd, gradient_lut_tex, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)?;
            Ok(())
        })();
        if let Err(err) = init_res {
            gpu.cancel_frame(tx);
            gpu.cache_budget.remove(core_budget_key);
            let _ = gpu.destroy_texture_deferred(glyph_mask_tex);
            let _ = gpu.destroy_texture_deferred(glyph_color_tex);
            let _ = gpu.destroy_texture_deferred(gradient_lut_tex);
            let _ = gpu.destroy_texture_deferred(dummy_white_tex);
            vk_objs.destroy_immediate();
            return Err(err);
        }
        gpu.commit_frame(tx, None, false);

        Ok(Self {
            instance_id,
            vk_objs: Some(vk_objs),
            ubo_align,
            ssbo_align,
            glyph_mask_tex,
            glyph_color_tex,
            gradient_lut_tex,
            gradient_lut_generation,
            dummy_white_tex,
            sprite_sheets: HashMap::new(),
            layer_pool: Vec::new(),
            blur_scratch: None,
            msaa_pool: Vec::new(),
            compiler,
            frame_scratch: CompiledRender2dFrame::default(),
            is_shut_down: false,
        })
    }

    #[inline]
    pub fn instance_id(&self) -> u32 {
        self.instance_id
    }

    #[inline]
    pub(super) fn core_budget_key(&self) -> u64 {
        render2d_core_budget_key(self.instance_id)
    }

    /// Deterministically releases all GPU textures, owned sprite sheets, pooled layer/MSAA targets,
    /// Vulkan pipelines/descriptor pools, and cache-budget entries belonging to this `VulkanRender2d`
    /// instance without affecting other renderer instances on `gpu`.
    pub fn shutdown(&mut self, gpu: &mut VulkanGpu) {
        if self.is_shut_down {
            return;
        }
        self.is_shut_down = true;
        gpu.cache_budget.remove(self.core_budget_key());
        let _ = gpu.destroy_texture_deferred(self.glyph_mask_tex);
        let _ = gpu.destroy_texture_deferred(self.glyph_color_tex);
        let _ = gpu.destroy_texture_deferred(self.gradient_lut_tex);
        let _ = gpu.destroy_texture_deferred(self.dummy_white_tex);
        for (tex_id, _) in self.layer_pool.drain(..) {
            let _ = gpu.destroy_texture_deferred(tex_id);
        }
        if let Some((blur_tex, _)) = self.blur_scratch.take() {
            let _ = gpu.destroy_texture_deferred(blur_tex);
        }
        for (msaa_tex, _, _) in self.msaa_pool.drain(..) {
            let _ = gpu.destroy_texture_deferred(msaa_tex);
        }
        for (_, prev) in self.sprite_sheets.drain() {
            if let Some((tex_id, budget_key)) = prev.owned_texture {
                gpu.cache_budget.remove(budget_key);
                let _ = gpu.destroy_texture_deferred(tex_id);
            }
        }
        if let Some(objs) = self.vk_objs.take() {
            if !gpu.is_device_lost() {
                gpu.wait_for_idle();
            }
            objs.destroy_immediate();
        }
        self.frame_scratch.clear();
        self.compiler.reset_caches();
        gpu.ring_mut().collect_completed_retirements();
    }

    /// Creates, uploads, and registers an application-supplied `Rgba8UnormSrgb` sprite sheet under `id`.
    pub fn register_sprite_sheet_rgba8(
        &mut self,
        gpu: &mut VulkanGpu,
        id: SpriteSheetId,
        extent_px: Extent2D,
        rgba8: &[u8],
    ) -> Result<TextureViewId, GpuError> {
        if self.is_shut_down {
            return Err(GpuError::Backend("VulkanRender2d has been shut down".into()));
        }
        if extent_px.is_empty() {
            return Err(GpuError::ZeroExtent);
        }
        let expected_bytes = extent_px.pixel_count() * 4;
        if rgba8.len() != expected_bytes {
            return Err(GpuError::Backend(format!(
                "sprite sheet {:?} expected {} RGBA8 bytes for {}x{}, got {}",
                id,
                expected_bytes,
                extent_px.width,
                extent_px.height,
                rgba8.len()
            )));
        }

        let _ = self.unregister_sprite_sheet(gpu, id);

        let (tex_id, view_id) = gpu.create_texture(
            TextureDesc {
                extent_px,
                format: TextureFormat::Rgba8UnormSrgb,
                usage: TextureUsage::SAMPLED | TextureUsage::TRANSFER_DST,
                samples: 1,
            },
            false,
        )?;

        let tx = match gpu.try_begin_frame() {
            Ok(tx) => tx,
            Err(GpuError::WouldBlock) => {
                gpu.wait_for_next_slot_if_blocking();
                match gpu.try_begin_frame() {
                    Ok(tx) => tx,
                    Err(err) => {
                        let _ = gpu.destroy_texture_deferred(tex_id);
                        return Err(err);
                    }
                }
            }
            Err(err) => {
                let _ = gpu.destroy_texture_deferred(tex_id);
                return Err(err);
            }
        };
        let slot = tx.slot();
        if let Err(err) = gpu.encode_texture_upload(
            tx.command_buffer(),
            slot,
            tex_id,
            TextureRegion::full(extent_px),
            extent_px.width * 4,
            rgba8,
        ) {
            gpu.cancel_frame(tx);
            let _ = gpu.destroy_texture_deferred(tex_id);
            return Err(err);
        }
        gpu.commit_frame(tx, None, false);

        let budget_key = render2d_sprite_budget_key(self.instance_id, id);
        gpu.cache_budget.record_allocation(
            budget_key,
            expected_bytes,
            true,
            gpu.ring().last_submitted_serial(),
        );
        self.sprite_sheets.insert(
            id,
            RegisteredSpriteSheet {
                owned_texture: Some((tex_id, budget_key)),
                view: view_id,
            },
        );
        Ok(view_id)
    }

    /// Binds an externally owned `TextureViewId` to `id` for `SpriteSource::Sheet(id)` draws.
    pub fn bind_sprite_sheet_texture(
        &mut self,
        gpu: &mut VulkanGpu,
        id: SpriteSheetId,
        view: TextureViewId,
    ) -> Result<(), GpuError> {
        if self.is_shut_down {
            return Err(GpuError::Backend("VulkanRender2d has been shut down".into()));
        }
        gpu.registry()
            .validate_view(view, TextureUsage::SAMPLED, None)?;
        let _ = self.unregister_sprite_sheet(gpu, id)?;
        self.sprite_sheets.insert(
            id,
            RegisteredSpriteSheet {
                owned_texture: None,
                view,
            },
        );
        Ok(())
    }

    /// Unregisters `id`, releasing any renderer-owned GPU sprite sheet texture.
    pub fn unregister_sprite_sheet(
        &mut self,
        gpu: &mut VulkanGpu,
        id: SpriteSheetId,
    ) -> Result<bool, GpuError> {
        let Some(prev) = self.sprite_sheets.remove(&id) else {
            return Ok(false);
        };
        if let Some((tex_id, budget_key)) = prev.owned_texture {
            gpu.cache_budget.remove(budget_key);
            gpu.destroy_texture_deferred(tex_id)?;
        }
        Ok(true)
    }

    #[inline]
    pub fn has_sprite_sheet(&self, id: SpriteSheetId) -> bool {
        self.sprite_sheets.contains_key(&id)
    }

    #[inline]
    pub fn sprite_sheet_view(&self, id: SpriteSheetId) -> Option<TextureViewId> {
        self.sprite_sheets.get(&id).map(|s| s.view)
    }

    /// Compiles ordered `PaintChunk`s into the internal scratch frame for a specific target & serial,
    /// reconciling any prior uncommitted/cancelled/failed uploads against `gpu.ring()`.
    pub fn compile_for_target(
        &mut self,
        gpu: &VulkanGpu,
        chunks: &[PaintChunk],
        extent_px: Extent2D,
        scale_factor: f32,
        submission_serial: SubmissionSerial,
    ) {
        self.compiler.compile_chunks_with_device_ring(
            chunks,
            extent_px,
            scale_factor,
            submission_serial,
            gpu.ring(),
            Some(gpu.registry()),
            &mut self.frame_scratch,
        );
    }

    /// Encodes the compiled 2D frame onto an acquired `SurfaceFrame` swapchain image inside `tx`,
    /// transitioning the swapchain image to `COLOR_ATTACHMENT_OPTIMAL` before rendering and
    /// `PRESENT_SRC_KHR` afterwards.
    pub fn encode_compiled_into_surface(
        &mut self,
        gpu: &mut VulkanGpu,
        tx: &FrameTransaction,
        surface_frame: &SurfaceFrame,
        extent_px: Extent2D,
        scale_factor: f32,
        clear_color: LinearClearColor,
    ) -> Result<(usize, u32), GpuError> {
        self.encode_compiled_surface_impl(
            gpu,
            tx,
            surface_frame,
            extent_px,
            scale_factor,
            clear_color,
        )
    }

    /// Encodes the compiled 2D frame into an offscreen `target_tex` inside `tx`.
    pub fn encode_compiled_into_offscreen_texture(
        &mut self,
        gpu: &mut VulkanGpu,
        tx: &FrameTransaction,
        target_tex: TextureId,
        extent_px: Extent2D,
        scale_factor: f32,
        clear_color: LinearClearColor,
    ) -> Result<(usize, u32), GpuError> {
        self.encode_compiled_offscreen_impl(
            gpu,
            tx,
            target_tex,
            extent_px,
            scale_factor,
            clear_color,
        )
    }

    /// Renders ordered `PaintChunk`s onto an active Vulkan swapchain surface in one GPU submit.
    pub fn render_to_surface(
        &mut self,
        gpu: &mut VulkanGpu,
        surface_id: SurfaceId,
        clear_color: LinearClearColor,
        chunks: &[PaintChunk],
    ) -> Result<FrameDiagnostics, GpuError> {
        if self.is_shut_down {
            return Err(GpuError::Backend("VulkanRender2d has been shut down".into()));
        }
        let info = gpu
            .surface_info(surface_id)
            .ok_or(GpuError::InvalidHandle {
                kind: "SurfaceId",
                slot: surface_id.0,
            })?;
        if info.extent_px.is_empty() {
            return Err(GpuError::ZeroExtent);
        }

        let t0 = gpu.profiling_level().is_enabled().then(Instant::now);
        let tx = gpu.try_begin_frame()?;
        self.compile_for_target(
            gpu,
            chunks,
            info.extent_px,
            info.scale_factor as f32,
            tx.serial(),
        );

        let surface_frame = match gpu.acquire_surface_frame(surface_id) {
            Ok(sf) => sf,
            Err(err) => {
                gpu.cancel_frame(tx);
                return Err(err);
            }
        };

        let (upload_bytes, draw_calls) = match self.encode_compiled_into_surface(
            gpu,
            &tx,
            &surface_frame,
            info.extent_px,
            info.scale_factor as f32,
            clear_color,
        ) {
            Ok(res) => res,
            Err(err) => {
                gpu.cancel_frame(tx);
                return Err(err);
            }
        };

        let mut diag = gpu.commit_frame(tx, Some(surface_frame), false);
        diag.cpu_encode_ms = t0
            .map(|start| start.elapsed().as_secs_f64() * 1000.0)
            .unwrap_or(0.0);
        diag.upload_bytes = upload_bytes;
        diag.draw_calls = draw_calls;
        Ok(diag)
    }

    /// Renders ordered `PaintChunk`s into an offscreen texture (used by M1 golden tests & capture).
    #[allow(clippy::too_many_arguments)]
    pub fn render_to_offscreen_texture(
        &mut self,
        gpu: &mut VulkanGpu,
        target_tex: TextureId,
        extent_px: Extent2D,
        scale_factor: f32,
        clear_color: LinearClearColor,
        chunks: &[PaintChunk],
        wait_for_completion: bool,
    ) -> Result<FrameDiagnostics, GpuError> {
        if self.is_shut_down {
            return Err(GpuError::Backend("VulkanRender2d has been shut down".into()));
        }
        if extent_px.is_empty() {
            return Err(GpuError::ZeroExtent);
        }
        gpu.registry()
            .validate_texture(target_tex, TextureUsage::RENDER_TARGET, None)?;

        let t0 = gpu.profiling_level().is_enabled().then(Instant::now);
        let tx = match gpu.try_begin_frame() {
            Ok(tx) => tx,
            Err(GpuError::WouldBlock) if wait_for_completion => {
                gpu.wait_for_next_slot_if_blocking();
                gpu.try_begin_frame()?
            }
            Err(err) => return Err(err),
        };
        self.compile_for_target(gpu, chunks, extent_px, scale_factor, tx.serial());

        let (upload_bytes, draw_calls) = match self.encode_compiled_into_offscreen_texture(
            gpu,
            &tx,
            target_tex,
            extent_px,
            scale_factor,
            clear_color,
        ) {
            Ok(res) => res,
            Err(err) => {
                gpu.cancel_frame(tx);
                return Err(err);
            }
        };
        let mut diag = gpu.commit_frame(tx, None, wait_for_completion);
        diag.cpu_encode_ms = t0
            .map(|start| start.elapsed().as_secs_f64() * 1000.0)
            .unwrap_or(0.0);
        diag.upload_bytes = upload_bytes;
        diag.draw_calls = draw_calls;
        Ok(diag)
    }

    pub fn last_frame(&self) -> &CompiledRender2dFrame {
        &self.frame_scratch
    }
}

impl Drop for VulkanRender2d {
    fn drop(&mut self) {
        if let Some(objs) = self.vk_objs.take() {
            unsafe {
                let _ = objs.device.device_wait_idle();
            }
            objs.destroy_immediate();
        }
    }
}

impl Render2dHost for VulkanRender2d {
    #[inline]
    fn backend_kind(&self) -> GpuBackendKind {
        GpuBackendKind::Vulkan
    }

    #[inline]
    fn compiler(&self) -> &Render2dCompiler {
        &self.compiler
    }

    #[inline]
    fn compiler_mut(&mut self) -> &mut Render2dCompiler {
        &mut self.compiler
    }

    fn register_sprite_sheet_rgba8(
        &mut self,
        gpu: &mut dyn GpuDevice,
        id: SpriteSheetId,
        extent_px: Extent2D,
        rgba8: &[u8],
    ) -> Result<TextureViewId, GpuError> {
        let vk_gpu = downcast_native_gpu_mut(gpu)?;
        VulkanRender2d::register_sprite_sheet_rgba8(self, vk_gpu, id, extent_px, rgba8)
    }

    fn bind_sprite_sheet_texture(
        &mut self,
        gpu: &mut dyn GpuDevice,
        id: SpriteSheetId,
        view: TextureViewId,
    ) -> Result<(), GpuError> {
        let vk_gpu = downcast_native_gpu_mut(gpu)?;
        VulkanRender2d::bind_sprite_sheet_texture(self, vk_gpu, id, view)
    }

    fn unregister_sprite_sheet(
        &mut self,
        gpu: &mut dyn GpuDevice,
        id: SpriteSheetId,
    ) -> Result<bool, GpuError> {
        let vk_gpu = downcast_native_gpu_mut(gpu)?;
        VulkanRender2d::unregister_sprite_sheet(self, vk_gpu, id)
    }

    #[inline]
    fn has_sprite_sheet(&self, id: SpriteSheetId) -> bool {
        VulkanRender2d::has_sprite_sheet(self, id)
    }

    #[inline]
    fn sprite_sheet_view(&self, id: SpriteSheetId) -> Option<TextureViewId> {
        VulkanRender2d::sprite_sheet_view(self, id)
    }

    fn render_to_offscreen(
        &mut self,
        gpu: &mut dyn GpuDevice,
        target_tex: TextureId,
        extent_px: Extent2D,
        scale_factor: f32,
        clear_color: LinearClearColor,
        chunks: &[PaintChunk],
        wait_for_completion: bool,
    ) -> Result<FrameDiagnostics, GpuError> {
        let vk_gpu = downcast_native_gpu_mut(gpu)?;
        self.render_to_offscreen_texture(
            vk_gpu,
            target_tex,
            extent_px,
            scale_factor,
            clear_color,
            chunks,
            wait_for_completion,
        )
    }

    fn shutdown(&mut self, gpu: &mut dyn GpuDevice) {
        if let Ok(vk_gpu) = downcast_native_gpu_mut(gpu) {
            VulkanRender2d::shutdown(self, vk_gpu);
        }
    }

    #[inline]
    fn as_any(&self) -> &dyn Any {
        self
    }

    #[inline]
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}
