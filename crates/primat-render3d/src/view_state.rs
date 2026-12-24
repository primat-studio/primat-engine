//! Shared backend-neutral `LiveViewRecord` transactional state machine, producer dependency
//! resolution, and environment asset helpers over `NativeGpu` + `UploadEncoder`.

use primat_gpu::{
    Extent2D, FrameSlotRing, FrameTransaction, GpuDependency, GpuError, NativeGpu,
    SubmissionSerial, TextureDescEx, TextureFormat, TextureId, TextureRegion, TextureUsage,
    TransactionId, UploadEncoder, WorkLifecycle,
};
use primat_view3d::PresentedView;

use crate::environment::{
    EnvironmentAssets, STUDIO_IBL_MIP_LEVELS, compute_ibl_checksum, cubemap_face_dir,
    eval_sh_irradiance_cpu,
};
use crate::targets::ViewGpuTargets;
use crate::view_cache::{ViewCacheEntry, ViewCacheSnapshot};

/// Shared pass-timing sample indices used across both Metal and Vulkan.
pub const TS_SHADOW_START: usize = 0;
pub const TS_SHADOW_END: usize = 1;
pub const TS_GTAO_START: usize = 2;
pub const TS_GTAO_END: usize = 3;
pub const TS_FORWARD_START: usize = 4;
pub const TS_FORWARD_END: usize = 5;
pub const TS_SSR_START: usize = 6;
pub const TS_SSR_END: usize = 7;
pub const TS_POST_START: usize = 8;
pub const TS_POST_END: usize = 9;
pub const TIMESTAMP_SAMPLES_PER_SLOT: usize = 16;

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ResolvedPassTimings {
    pub shadow_ms: f64,
    pub forward_ms: f64,
    pub gtao_ms: f64,
    pub ssr_ms: f64,
    pub post_ms: f64,
}

#[derive(Debug, Clone, Copy)]
pub struct PendingSlotPassTimings {
    pub view_id: primat_view3d::ViewId,
    pub tx_id: TransactionId,
    pub serial: SubmissionSerial,
    pub has_shadow: bool,
    pub has_gtao: bool,
    pub has_forward: bool,
    pub has_ssr: bool,
    pub has_post: bool,
}

#[derive(Clone, Copy)]
pub(crate) struct ViewPendingEncode {
    pub tx_id: TransactionId,
    pub serial: SubmissionSerial,
    pub prev_cache: ViewCacheSnapshot,
    pub prev_last_written_sdr_slot: Option<usize>,
    pub prev_last_final_hdr: Option<TextureId>,
    pub prev_taa_state: Option<(usize, bool)>,
}

pub(crate) struct LiveViewRecord {
    pub cache: ViewCacheEntry,
    pub targets: Option<ViewGpuTargets>,
    pub pending_encode: Option<ViewPendingEncode>,
}

impl LiveViewRecord {
    pub fn reconcile_with_ring(&mut self, ring: &FrameSlotRing) {
        if let Some(pending) = self.pending_encode {
            match ring.work_state(pending.tx_id, pending.serial) {
                WorkLifecycle::Completed => {
                    self.pending_encode = None;
                }
                WorkLifecycle::Cancelled => {
                    self.cache.restore_snapshot(pending.prev_cache);
                    if let Some(ref mut t) = self.targets {
                        if let Some(prev_slot) = pending.prev_last_written_sdr_slot
                            && !t.sdr_slots.is_empty()
                        {
                            t.last_written_sdr_slot = prev_slot.min(t.sdr_slots.len() - 1);
                        }
                        if let Some(prev_hdr) = pending.prev_last_final_hdr {
                            t.last_final_hdr = prev_hdr;
                        }
                        if let (Some(taa), Some((w_idx, has_hist))) =
                            (t.taa.as_mut(), pending.prev_taa_state)
                        {
                            taa.write_idx = w_idx;
                            taa.has_valid_history = has_hist;
                        }
                    }
                    self.pending_encode = None;
                }
                WorkLifecycle::Failed => {
                    self.cache.restore_snapshot(pending.prev_cache);
                    self.cache.last_key = None;
                    self.cache.taa_frame_count = 0;
                    if self.cache.last_rendered_serial.0 == 0
                        || ring.is_serial_failed(self.cache.last_rendered_serial)
                    {
                        self.cache.last_presented = None;
                    }
                    if let Some(ref mut t) = self.targets {
                        if let Some(prev_slot) = pending.prev_last_written_sdr_slot
                            && !t.sdr_slots.is_empty()
                        {
                            t.last_written_sdr_slot = prev_slot.min(t.sdr_slots.len() - 1);
                        }
                        if let Some(prev_hdr) = pending.prev_last_final_hdr {
                            t.last_final_hdr = prev_hdr;
                        }
                        if let Some(ref mut taa) = t.taa {
                            taa.has_valid_history = false;
                        }
                    }
                    self.pending_encode = None;
                }
                WorkLifecycle::Encoded | WorkLifecycle::Submitted => {}
            }
        }

        if self.pending_encode.is_none()
            && self.cache.last_rendered_serial.0 > 0
            && ring.is_serial_failed(self.cache.last_rendered_serial)
        {
            self.cache.last_key = None;
            self.cache.last_presented = None;
            self.cache.taa_frame_count = 0;
            if let Some(ref mut t) = self.targets
                && let Some(ref mut taa) = t.taa
            {
                taa.has_valid_history = false;
            }
        }
    }

    pub fn effective_published(
        &self,
        ring: &FrameSlotRing,
    ) -> Option<(PresentedView, TransactionId, SubmissionSerial)> {
        if let Some(pending) = self.pending_encode {
            match ring.work_state(pending.tx_id, pending.serial) {
                WorkLifecycle::Cancelled | WorkLifecycle::Failed => {
                    let p = pending.prev_cache.last_presented?;
                    let tx_id = pending.prev_cache.last_rendered_tx_id;
                    let ser = pending.prev_cache.last_rendered_serial;
                    if ser.0 == 0 || ring.is_serial_failed(ser) {
                        return None;
                    }
                    return Some((p, tx_id, ser));
                }
                WorkLifecycle::Encoded | WorkLifecycle::Submitted | WorkLifecycle::Completed => {}
            }
        }
        let p = self.cache.last_presented?;
        let tx_id = self.cache.last_rendered_tx_id;
        let ser = self.cache.last_rendered_serial;
        if ser.0 == 0 || ring.is_serial_failed(ser) {
            return None;
        }
        Some((p, tx_id, ser))
    }
}

#[inline]
pub(crate) fn resolve_producer_dependency(
    gpu: &NativeGpu,
    active_tx_id: Option<TransactionId>,
    prod_tx_id: TransactionId,
    prod_serial: SubmissionSerial,
) -> Option<GpuDependency> {
    match gpu.ring().work_state(prod_tx_id, prod_serial) {
        WorkLifecycle::Encoded => {
            if active_tx_id == Some(prod_tx_id) {
                Some(GpuDependency::SameSubmissionSerial(prod_serial))
            } else {
                None
            }
        }
        WorkLifecycle::Submitted => Some(GpuDependency::OrderedQueueSubmission {
            queue_id: gpu.queue_id(),
            serial: prod_serial,
        }),
        WorkLifecycle::Completed => Some(GpuDependency::CompletedSubmission(prod_serial)),
        WorkLifecycle::Cancelled | WorkLifecycle::Failed => None,
    }
}

pub(crate) fn destroy_environment_assets(gpu: &mut NativeGpu, env: &mut EnvironmentAssets) {
    let _ = gpu.destroy_texture_deferred(env.studio_ibl_cube);
    if let Some(wf) = env.white_furnace_cube.take() {
        let _ = gpu.destroy_texture_deferred(wf);
    }
    if let Some((_, sh_cube)) = env.sh_override_cube.take() {
        let _ = gpu.destroy_texture_deferred(sh_cube);
    }
    for (_, custom) in env.custom_environments.drain() {
        let _ = gpu.destroy_texture_deferred(custom.cube_tex);
    }
    let _ = gpu.destroy_texture_deferred(env.dfg_lut);
    let _ = gpu.destroy_texture_deferred(env.skin_sss_lut);
    let _ = gpu.destroy_texture_deferred(env.dummy_white_rgba8);
    let _ = gpu.destroy_texture_deferred(env.dummy_flat_normal_rgba8);
    let _ = gpu.destroy_texture_deferred(env.dummy_black_hdr);
    let _ = gpu.destroy_texture_deferred(env.dummy_screen_ao);
    let _ = gpu.destroy_texture_deferred(env.dummy_skin_mask_r8);
    let _ = gpu.destroy_texture_deferred(env.dummy_shadow_array);
}

/// Converts `f32` to IEEE 754 binary16 bits (used for 1×1 dummy & synthetic cubemap initialization).
#[inline]
pub(crate) fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127;
    let mant = bits & 0x007F_FFFF;
    if exp > 15 {
        return sign | 0x7C00;
    }
    if exp < -14 {
        return sign;
    }
    let h_exp = ((exp + 15) as u16) << 10;
    let h_mant = (mant >> 13) as u16;
    sign | h_exp | h_mant
}

#[inline]
pub(crate) fn rgba16f_pixel_bytes(rgba: [f32; 4]) -> [u8; 8] {
    let mut out = [0u8; 8];
    for i in 0..4 {
        let b = f32_to_f16(rgba[i]).to_le_bytes();
        out[i * 2] = b[0];
        out[i * 2 + 1] = b[1];
    }
    out
}

pub(crate) fn pack_rgb_to_rgba16f_bytes(pixels: &[[f32; 3]]) -> Vec<u8> {
    let mut out = Vec::with_capacity(pixels.len() * 8);
    for &[r, g, b] in pixels {
        let sr = if r.is_finite() { r.max(0.0) } else { 0.0 };
        let sg = if g.is_finite() { g.max(0.0) } else { 0.0 };
        let sb = if b.is_finite() { b.max(0.0) } else { 0.0 };
        out.extend_from_slice(&rgba16f_pixel_bytes([sr, sg, sb, 1.0]));
    }
    out
}

/// Creates a uniform white `(1.0, 1.0, 1.0, 1.0)` RGBA16Float cubemap with full mip chain for white-furnace tests.
pub(crate) fn create_white_furnace_cubemap(gpu: &mut NativeGpu) -> Result<TextureId, GpuError> {
    const SZ: u32 = 32;
    const MIPS: u32 = STUDIO_IBL_MIP_LEVELS;
    let (cube, _) = gpu.create_texture_ex(
        TextureDescEx {
            extent_px: Extent2D::new(SZ, SZ),
            format: TextureFormat::Rgba16Float,
            usage: TextureUsage::SAMPLED | TextureUsage::TRANSFER_DST,
            samples: 1,
            mip_levels: MIPS,
            array_layers: 1,
            is_cube: true,
            memoryless_allowed: false,
        },
        false,
    )?;

    if !gpu.ring().is_next_slot_ready() {
        gpu.wait_for_next_slot_if_blocking();
    }
    let tx = gpu.try_begin_frame()?;
    let mut enc = match gpu.begin_upload_encoder(&tx) {
        Ok(e) => e,
        Err(err) => {
            gpu.cancel_frame(tx);
            let _ = gpu.destroy_texture_deferred(cube);
            return Err(err);
        }
    };
    let white_px = rgba16f_pixel_bytes([1.0, 1.0, 1.0, 1.0]);
    let up_res: Result<(), GpuError> = (|| {
        for mip in 0..MIPS {
            let dim = (SZ >> mip).max(1);
            let px_count = (dim * dim) as usize;
            let mut face_bytes = Vec::with_capacity(px_count * 8);
            for _ in 0..px_count {
                face_bytes.extend_from_slice(&white_px);
            }
            let bpr = dim * 8;
            let bpi = bpr * dim;
            for face in 0..6u32 {
                gpu.encode_texture_upload_ex_in_batch(
                    &mut enc,
                    cube,
                    mip,
                    face,
                    TextureRegion::full(Extent2D::new(dim, dim)),
                    bpr,
                    bpi,
                    &face_bytes,
                )?;
            }
        }
        Ok(())
    })();
    let finish_res = gpu.finish_upload_encoder(enc);
    if let Err(err) = up_res.and(finish_res) {
        gpu.cancel_frame(tx);
        let _ = gpu.destroy_texture_deferred(cube);
        return Err(err);
    }
    gpu.commit_frame(tx, None, true);
    Ok(cube)
}

/// Ensures a consistent `Rgba16Float` cubemap matching `sh_override` exists inside an active `FrameTransaction`,
/// encoding any needed upload onto `shared_upload` without opening a nested transaction.
pub(crate) fn ensure_sh_override_cubemap_in_tx(
    gpu: &mut NativeGpu,
    tx: &FrameTransaction,
    shared_upload: &mut Option<UploadEncoder>,
    sh_override: &[[f32; 3]; 9],
    cached: &mut Option<(u64, TextureId)>,
) -> Result<TextureId, GpuError> {
    let mut sh4 = [[0.0_f32; 4]; 9];
    for i in 0..9 {
        sh4[i] = [sh_override[i][0], sh_override[i][1], sh_override[i][2], 0.0];
    }
    let key = compute_ibl_checksum(&sh4, 32, STUDIO_IBL_MIP_LEVELS);
    if let Some((prev_key, tex)) = *cached
        && prev_key == key
    {
        return Ok(tex);
    }

    const SZ: u32 = 32;
    const MIPS: u32 = STUDIO_IBL_MIP_LEVELS;
    let (cube, _) = gpu.create_texture_ex(
        TextureDescEx {
            extent_px: Extent2D::new(SZ, SZ),
            format: TextureFormat::Rgba16Float,
            usage: TextureUsage::SAMPLED | TextureUsage::TRANSFER_DST,
            samples: 1,
            mip_levels: MIPS,
            array_layers: 1,
            is_cube: true,
            memoryless_allowed: false,
        },
        false,
    )?;

    if shared_upload.is_none() {
        *shared_upload = Some(gpu.begin_upload_encoder(tx)?);
    }
    let enc = shared_upload.as_mut().unwrap();
    for mip in 0..MIPS {
        let dim = (SZ >> mip).max(1);
        let bpr = dim * 8;
        let bpi = bpr * dim;
        for face in 0..6u32 {
            let mut face_bytes = Vec::with_capacity((dim * dim * 8) as usize);
            for y in 0..dim {
                let v = ((y as f32 + 0.5) / dim as f32) * 2.0 - 1.0;
                for x in 0..dim {
                    let u = ((x as f32 + 0.5) / dim as f32) * 2.0 - 1.0;
                    let dir = cubemap_face_dir(face, u, v);
                    let rad = eval_sh_irradiance_cpu(sh_override, dir);
                    face_bytes.extend_from_slice(&rgba16f_pixel_bytes([rad.x, rad.y, rad.z, 1.0]));
                }
            }
            if let Err(err) = gpu.encode_texture_upload_ex_in_batch(
                enc,
                cube,
                mip,
                face,
                TextureRegion::full(Extent2D::new(dim, dim)),
                bpr,
                bpi,
                &face_bytes,
            ) {
                let _ = gpu.destroy_texture_deferred(cube);
                return Err(err);
            }
        }
    }

    if let Some((_, old_tex)) = cached.replace((key, cube)) {
        let _ = gpu.destroy_texture_deferred(old_tex);
    }
    Ok(cube)
}
