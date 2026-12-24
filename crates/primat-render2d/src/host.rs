use std::any::Any;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, Ordering};

use primat_gpu::{
    Extent2D, FrameDiagnostics, GpuBackendKind, GpuDevice, GpuError, LinearClearColor,
    RecordingDevice, SubmissionSerial, TextureDesc, TextureFormat, TextureId, TextureUsage,
    TextureViewId,
};

use crate::assets::SpriteSheetId;
use crate::batch::{CompiledRender2dFrame, Render2dBatch, Render2dCompiler, TextureSourceBinding};
use crate::paint::PaintChunk;

/// Allocates a unique 31-bit renderer instance identifier so multiple 2D renderers sharing one
/// `GpuDevice` never collide in `CacheBudgetTracker`.
pub(crate) fn allocate_render2d_instance_id() -> u32 {
    static NEXT_INSTANCE_ID: AtomicU32 = AtomicU32::new(1);
    let raw = NEXT_INSTANCE_ID.fetch_add(1, Ordering::Relaxed);
    (raw & 0x7FFF_FFFF).max(1)
}

#[inline]
pub(crate) const fn render2d_core_budget_key(instance_id: u32) -> u64 {
    (((instance_id & 0x7FFF_FFFF) as u64) << 32) | 0xA71A_5001u64
}

#[inline]
pub(crate) const fn render2d_sprite_budget_key(instance_id: u32, id: SpriteSheetId) -> u64 {
    (1u64 << 63) | (((instance_id & 0x7FFF_FFFF) as u64) << 32) | (id.0 as u64)
}

/// Backend-independent 2D renderer host contract used by `primat-engine` and applications.
pub trait Render2dHost: Any {
    fn backend_kind(&self) -> GpuBackendKind;
    fn compiler(&self) -> &Render2dCompiler;
    fn compiler_mut(&mut self) -> &mut Render2dCompiler;

    fn register_sprite_sheet_rgba8(
        &mut self,
        gpu: &mut dyn GpuDevice,
        id: SpriteSheetId,
        extent_px: Extent2D,
        rgba8: &[u8],
    ) -> Result<TextureViewId, GpuError>;

    fn bind_sprite_sheet_texture(
        &mut self,
        gpu: &mut dyn GpuDevice,
        id: SpriteSheetId,
        view: TextureViewId,
    ) -> Result<(), GpuError>;

    fn unregister_sprite_sheet(
        &mut self,
        gpu: &mut dyn GpuDevice,
        id: SpriteSheetId,
    ) -> Result<bool, GpuError>;

    fn has_sprite_sheet(&self, id: SpriteSheetId) -> bool;
    fn sprite_sheet_view(&self, id: SpriteSheetId) -> Option<TextureViewId>;

    #[allow(clippy::too_many_arguments)]
    fn render_to_offscreen(
        &mut self,
        gpu: &mut dyn GpuDevice,
        target_tex: TextureId,
        extent_px: Extent2D,
        scale_factor: f32,
        clear_color: LinearClearColor,
        chunks: &[PaintChunk],
        wait_for_completion: bool,
    ) -> Result<FrameDiagnostics, GpuError>;

    /// Deterministically releases all GPU textures, sprite sheets, and cache-budget entries owned
    /// by this renderer instance without affecting other renderer instances on `gpu`.
    fn shutdown(&mut self, gpu: &mut dyn GpuDevice);

    fn as_any(&self) -> &dyn Any;
    fn as_any_mut(&mut self) -> &mut dyn Any;
}

struct RecordingSpriteSheet {
    owned_texture: Option<(TextureId, u64)>,
    view: TextureViewId,
}

/// Pure-Rust backend-independent 2D host implementation for headless verification and non-Metal builds.
pub struct RecordingRender2d {
    instance_id: u32,
    core_atlases: Option<(TextureId, TextureId, TextureId, u32, u64)>,
    pub compiler: Render2dCompiler,
    frame_scratch: CompiledRender2dFrame,
    sprite_sheets: HashMap<SpriteSheetId, RecordingSpriteSheet>,
    next_serial: u64,
    is_shut_down: bool,
}

impl Default for RecordingRender2d {
    fn default() -> Self {
        Self::new()
    }
}

impl RecordingRender2d {
    pub fn new() -> Self {
        Self {
            instance_id: allocate_render2d_instance_id(),
            core_atlases: None,
            compiler: Render2dCompiler::new(),
            frame_scratch: CompiledRender2dFrame::default(),
            sprite_sheets: HashMap::new(),
            next_serial: 1,
            is_shut_down: false,
        }
    }

    #[inline]
    pub fn instance_id(&self) -> u32 {
        self.instance_id
    }

    fn ensure_core_atlases(&mut self, gpu: &mut dyn GpuDevice) -> Result<(), GpuError> {
        if self.is_shut_down {
            return Err(GpuError::Backend("RecordingRender2d has been shut down".into()));
        }
        if let Some((mask_tex, color_tex, old_grad_tex, old_gen, budget_key)) = self.core_atlases {
            if old_gen == self.compiler.gradients.generation() {
                return Ok(());
            }
            let (new_grad_tex, _) = gpu.create_texture(
                TextureDesc {
                    extent_px: self.compiler.gradients.extent(),
                    format: TextureFormat::Rgba8Unorm,
                    usage: TextureUsage::SAMPLED | TextureUsage::TRANSFER_DST,
                    samples: 1,
                },
                false,
            )?;
            let _ = gpu.destroy_texture_deferred(old_grad_tex);
            let atlas_bytes = self.compiler.text.atlas_memory_bytes()
                + (self.compiler.gradients.extent().pixel_count() * 4);
            let serial = gpu.last_submitted_serial();
            gpu.cache_budget_mut()
                .record_allocation(budget_key, atlas_bytes, true, serial);
            self.core_atlases = Some((
                mask_tex,
                color_tex,
                new_grad_tex,
                self.compiler.gradients.generation(),
                budget_key,
            ));
            return Ok(());
        }
        let (mask_tex, _) = gpu.create_texture(
            TextureDesc {
                extent_px: self.compiler.text.mask_atlas_extent,
                format: TextureFormat::R8Unorm,
                usage: TextureUsage::SAMPLED | TextureUsage::TRANSFER_DST,
                samples: 1,
            },
            false,
        )?;
        let (color_tex, _) = match gpu.create_texture(
            TextureDesc {
                extent_px: self.compiler.text.color_atlas_extent,
                format: TextureFormat::Rgba8UnormSrgb,
                usage: TextureUsage::SAMPLED | TextureUsage::TRANSFER_DST,
                samples: 1,
            },
            false,
        ) {
            Ok(res) => res,
            Err(err) => {
                let _ = gpu.destroy_texture_deferred(mask_tex);
                return Err(err);
            }
        };
        let (grad_tex, _) = match gpu.create_texture(
            TextureDesc {
                extent_px: self.compiler.gradients.extent(),
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::SAMPLED | TextureUsage::TRANSFER_DST,
                samples: 1,
            },
            false,
        ) {
            Ok(res) => res,
            Err(err) => {
                let _ = gpu.destroy_texture_deferred(mask_tex);
                let _ = gpu.destroy_texture_deferred(color_tex);
                return Err(err);
            }
        };
        let budget_key = render2d_core_budget_key(self.instance_id);
        let atlas_bytes = self.compiler.text.atlas_memory_bytes()
            + (self.compiler.gradients.extent().pixel_count() * 4);
        let serial = gpu.last_submitted_serial();
        gpu.cache_budget_mut()
            .record_allocation(budget_key, atlas_bytes, true, serial);
        self.core_atlases = Some((
            mask_tex,
            color_tex,
            grad_tex,
            self.compiler.gradients.generation(),
            budget_key,
        ));
        Ok(())
    }

    pub fn shutdown(&mut self, gpu: &mut dyn GpuDevice) {
        if self.is_shut_down {
            return;
        }
        self.is_shut_down = true;
        if let Some((mask_tex, color_tex, grad_tex, _, budget_key)) = self.core_atlases.take() {
            gpu.cache_budget_mut().remove(budget_key);
            let _ = gpu.destroy_texture_deferred(mask_tex);
            let _ = gpu.destroy_texture_deferred(color_tex);
            let _ = gpu.destroy_texture_deferred(grad_tex);
        }
        for (_, prev) in self.sprite_sheets.drain() {
            if let Some((tex_id, budget_key)) = prev.owned_texture {
                gpu.cache_budget_mut().remove(budget_key);
                let _ = gpu.destroy_texture_deferred(tex_id);
            }
        }
        self.frame_scratch.clear();
        self.compiler.reset_caches();
        gpu.collect_completed_retirements();
    }
}

impl Render2dHost for RecordingRender2d {
    #[inline]
    fn backend_kind(&self) -> GpuBackendKind {
        GpuBackendKind::Recording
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
        if self.is_shut_down {
            return Err(GpuError::Backend("RecordingRender2d has been shut down".into()));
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

        let _ = self.unregister_sprite_sheet(gpu, id)?;
        let (tex_id, view_id) = gpu.create_texture(
            TextureDesc {
                extent_px,
                format: TextureFormat::Rgba8UnormSrgb,
                usage: TextureUsage::SAMPLED | TextureUsage::TRANSFER_DST,
                samples: 1,
            },
            false,
        )?;
        let budget_key = render2d_sprite_budget_key(self.instance_id, id);
        let serial = gpu.last_submitted_serial();
        gpu.cache_budget_mut()
            .record_allocation(budget_key, expected_bytes, true, serial);
        self.sprite_sheets.insert(
            id,
            RecordingSpriteSheet {
                owned_texture: Some((tex_id, budget_key)),
                view: view_id,
            },
        );
        Ok(view_id)
    }

    fn bind_sprite_sheet_texture(
        &mut self,
        gpu: &mut dyn GpuDevice,
        id: SpriteSheetId,
        view: TextureViewId,
    ) -> Result<(), GpuError> {
        if self.is_shut_down {
            return Err(GpuError::Backend("RecordingRender2d has been shut down".into()));
        }
        gpu.registry().validate_view(view, TextureUsage::SAMPLED, None)?;
        let _ = self.unregister_sprite_sheet(gpu, id)?;
        self.sprite_sheets.insert(
            id,
            RecordingSpriteSheet {
                owned_texture: None,
                view,
            },
        );
        Ok(())
    }

    fn unregister_sprite_sheet(
        &mut self,
        gpu: &mut dyn GpuDevice,
        id: SpriteSheetId,
    ) -> Result<bool, GpuError> {
        let Some(prev) = self.sprite_sheets.remove(&id) else {
            return Ok(false);
        };
        if let Some((tex_id, budget_key)) = prev.owned_texture {
            gpu.cache_budget_mut().remove(budget_key);
            gpu.destroy_texture_deferred(tex_id)?;
        }
        Ok(true)
    }

    #[inline]
    fn has_sprite_sheet(&self, id: SpriteSheetId) -> bool {
        self.sprite_sheets.contains_key(&id)
    }

    #[inline]
    fn sprite_sheet_view(&self, id: SpriteSheetId) -> Option<TextureViewId> {
        self.sprite_sheets.get(&id).map(|s| s.view)
    }

    fn render_to_offscreen(
        &mut self,
        gpu: &mut dyn GpuDevice,
        target_tex: TextureId,
        extent_px: Extent2D,
        scale_factor: f32,
        _clear_color: LinearClearColor,
        chunks: &[PaintChunk],
        wait_for_completion: bool,
    ) -> Result<FrameDiagnostics, GpuError> {
        if self.is_shut_down {
            return Err(GpuError::Backend("RecordingRender2d has been shut down".into()));
        }
        if extent_px.is_empty() {
            return Err(GpuError::ZeroExtent);
        }
        self.ensure_core_atlases(gpu)?;

        if let Some(rec_dev) = gpu.as_any_mut().downcast_mut::<RecordingDevice>() {
            let profiling_on = rec_dev.profiling_level().is_enabled();
            let ctx = rec_dev.try_begin_recording_frame()?;
            let serial = ctx.serial();
            let tx_id = ctx.tx_id();
            self.compiler.compile_chunks_with_device_ring(
                chunks,
                extent_px,
                scale_factor,
                serial,
                rec_dev.ring(),
                Some(rec_dev.registry()),
                &mut self.frame_scratch,
            );
            let (mask_tex, color_tex, mut grad_tex, old_gen, core_budget_key) =
                self.core_atlases.unwrap();
            if old_gen != self.compiler.gradients.generation() {
                match rec_dev.create_texture(TextureDesc {
                    extent_px: self.compiler.gradients.extent(),
                    format: TextureFormat::Rgba8Unorm,
                    usage: TextureUsage::SAMPLED | TextureUsage::TRANSFER_DST,
                    samples: 1,
                }) {
                    Ok((new_grad, _)) => {
                        let _ = rec_dev.destroy_texture_deferred(grad_tex);
                        grad_tex = new_grad;
                        let atlas_bytes = self.compiler.text.atlas_memory_bytes()
                            + (self.compiler.gradients.extent().pixel_count() * 4);
                        rec_dev.cache_budget.record_allocation(
                            core_budget_key,
                            atlas_bytes,
                            true,
                            serial,
                        );
                        self.core_atlases = Some((
                            mask_tex,
                            color_tex,
                            grad_tex,
                            self.compiler.gradients.generation(),
                            core_budget_key,
                        ));
                    }
                    Err(err) => {
                        rec_dev.cancel_recording_frame(ctx);
                        return Err(err);
                    }
                }
            }

            let validate_and_encode = (|| -> Result<usize, GpuError> {
                rec_dev.record_texture_use(&ctx, target_tex, TextureUsage::RENDER_TARGET)?;
                rec_dev.record_texture_use(&ctx, mask_tex, TextureUsage::SAMPLED)?;
                rec_dev.record_texture_use(&ctx, color_tex, TextureUsage::SAMPLED)?;
                rec_dev.record_texture_use(&ctx, grad_tex, TextureUsage::SAMPLED)?;

                for vp in &self.frame_scratch.sampled_viewports {
                    rec_dev.validate_viewport_source(vp, serial)?;
                }
                let mut touched_sheets = Vec::new();
                for batch in self
                    .frame_scratch
                    .offscreen_layers
                    .iter()
                    .flat_map(|l| l.batches.iter())
                    .chain(self.frame_scratch.batches.iter())
                {
                    if let Render2dBatch::Analytic { source, .. } = batch {
                        match source {
                            TextureSourceBinding::SpriteSheet(sheet_id) => {
                                let Some(sheet) = self.sprite_sheets.get(sheet_id) else {
                                    return Err(GpuError::Backend(format!(
                                        "render2d sampled unregistered SpriteSheetId({})",
                                        sheet_id.0
                                    )));
                                };
                                rec_dev.record_view_use(
                                    &ctx,
                                    sheet.view,
                                    TextureUsage::SAMPLED,
                                )?;
                                if let Some((_, bk)) = sheet.owned_texture {
                                    touched_sheets.push(bk);
                                }
                            }
                            TextureSourceBinding::ExternalOrImage(view_id) => {
                                rec_dev.record_view_use(&ctx, *view_id, TextureUsage::SAMPLED)?;
                            }
                            _ => {}
                        }
                    }
                }
                let ring_ptr: *const _ = rec_dev.ring();
                unsafe {
                    rec_dev
                        .cache_budget
                        .touch_in_transaction(core_budget_key, tx_id, serial, &*ring_ptr);
                    for bk in touched_sheets {
                        rec_dev
                            .cache_budget
                            .touch_in_transaction(bk, tx_id, serial, &*ring_ptr);
                    }
                }

                let upload_bytes: usize = self
                    .frame_scratch
                    .atlas_uploads
                    .iter()
                    .map(|u| u.data.len())
                    .sum::<usize>()
                    + self
                        .frame_scratch
                        .gradient_lut_uploads
                        .iter()
                        .map(|(_, b)| b.len())
                        .sum::<usize>();
                Ok(upload_bytes)
            })();

            let upload_bytes = match validate_and_encode {
                Ok(b) => b,
                Err(err) => {
                    rec_dev.cancel_recording_frame(ctx);
                    return Err(err);
                }
            };
            self.compiler.mark_uploads_encoded(tx_id, serial);
            let committed = rec_dev.commit_recording_frame(ctx, wait_for_completion);
            return Ok(FrameDiagnostics {
                serial: committed,
                cpu_encode_ms: if profiling_on { 0.05 } else { 0.0 },
                gpu_exec_ms: if profiling_on {
                    rec_dev.ring().last_gpu_exec_ms()
                } else {
                    0.0
                },
                upload_bytes,
                draw_calls: self.frame_scratch.draw_call_count(),
                cache_used_bytes: rec_dev.cache_budget.used_bytes(),
                retired_count: rec_dev.collect_completed_retirements(),
            });
        }

        gpu.registry()
            .validate_texture(target_tex, TextureUsage::RENDER_TARGET, None)?;
        let serial = SubmissionSerial(self.next_serial);
        self.next_serial = self.next_serial.saturating_add(1);
        let completed = gpu.completed_serial();
        self.compiler.compile_chunks(
            chunks,
            extent_px,
            scale_factor,
            serial,
            completed,
            &mut self.frame_scratch,
        );
        self.ensure_core_atlases(gpu)?;

        for vp in &self.frame_scratch.sampled_viewports {
            gpu.validate_viewport_source(vp, serial)?;
        }
        for batch in self
            .frame_scratch
            .offscreen_layers
            .iter()
            .flat_map(|l| l.batches.iter())
            .chain(self.frame_scratch.batches.iter())
        {
            if let Render2dBatch::Analytic { source, .. } = batch {
                match source {
                    TextureSourceBinding::SpriteSheet(sheet_id) => {
                        let Some(sheet) = self.sprite_sheets.get(sheet_id) else {
                            return Err(GpuError::Backend(format!(
                                "render2d sampled unregistered SpriteSheetId({})",
                                sheet_id.0
                            )));
                        };
                        gpu.registry()
                            .validate_view(sheet.view, TextureUsage::SAMPLED, None)?;
                    }
                    TextureSourceBinding::ExternalOrImage(view_id) => {
                        gpu.registry()
                            .validate_view(*view_id, TextureUsage::SAMPLED, None)?;
                    }
                    _ => {}
                }
            }
        }

        let upload_bytes: usize = self
            .frame_scratch
            .atlas_uploads
            .iter()
            .map(|u| u.data.len())
            .sum::<usize>()
            + self
                .frame_scratch
                .gradient_lut_uploads
                .iter()
                .map(|(_, b)| b.len())
                .sum::<usize>();
        let profiling_on = gpu.profiling_level().is_enabled();

        Ok(FrameDiagnostics {
            serial,
            cpu_encode_ms: if profiling_on { 0.05 } else { 0.0 },
            gpu_exec_ms: 0.0,
            upload_bytes,
            draw_calls: self.frame_scratch.draw_call_count(),
            cache_used_bytes: gpu.cache_budget().used_bytes(),
            retired_count: gpu.collect_completed_retirements(),
        })
    }

    fn shutdown(&mut self, gpu: &mut dyn GpuDevice) {
        RecordingRender2d::shutdown(self, gpu);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assets::SpriteRegion;
    use crate::paint::{Color, PaintChunkId};
    use primat_gpu::{DeviceId, Rect};

    #[test]
    fn render2d_host_recording_validates_sprites_and_compiles_without_metal() {
        let mut gpu = RecordingDevice::new(DeviceId(12));
        let mut r2d = RecordingRender2d::new();
        let host: &mut dyn Render2dHost = &mut r2d;
        assert_eq!(host.backend_kind(), GpuBackendKind::Recording);

        let sheet_id = SpriteSheetId(7);
        let view = host
            .register_sprite_sheet_rgba8(&mut gpu, sheet_id, Extent2D::new(2, 2), &[255; 16])
            .unwrap();
        assert!(host.has_sprite_sheet(sheet_id));
        assert_eq!(host.sprite_sheet_view(sheet_id), Some(view));

        let (target_tex, _) = gpu
            .create_texture(TextureDesc {
                extent_px: Extent2D::new(64, 64),
                format: TextureFormat::Bgra8UnormSrgb,
                usage: TextureUsage::RENDER_TARGET,
                samples: 1,
            })
            .unwrap();

        let mut chunk = PaintChunk::new(PaintChunkId(1), 1, 0);
        chunk.sprite_fitted(
            SpriteRegion::from_sheet(sheet_id, [0.0, 0.0, 1.0, 1.0], [16.0, 16.0]),
            Rect::new(4.0, 4.0, 16.0, 16.0),
            Color::WHITE,
        );
        let diag = host
            .render_to_offscreen(
                &mut gpu,
                target_tex,
                Extent2D::new(64, 64),
                1.0,
                LinearClearColor::DARK_DEFAULT,
                &[chunk.clone()],
                true,
            )
            .unwrap();
        assert!(diag.draw_calls >= 1);

        // Unregistered sheet draw is rejected cleanly
        assert!(host.unregister_sprite_sheet(&mut gpu, sheet_id).unwrap());
        assert!(
            host.render_to_offscreen(
                &mut gpu,
                target_tex,
                Extent2D::new(64, 64),
                1.0,
                LinearClearColor::DARK_DEFAULT,
                &[chunk],
                true,
            )
            .is_err()
        );

        host.shutdown(&mut gpu);
        gpu.destroy_texture_deferred(target_tex).unwrap();
        gpu.collect_completed_retirements();
        assert_eq!(gpu.registry().active_texture_count(), 0);
        assert_eq!(gpu.cache_budget.used_bytes(), 0);
    }
}
