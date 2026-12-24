//! Shared backend-neutral per-`ViewId` GPU render targets (`NativeGpu`): multi-buffered SDR outputs,
//! HDR/Depth, memoryless/transient MSAA, and lazy auxiliary effect buffers with 120-frame idle
//! deferred retirement (§4.1, §4.3).

use primat_gpu::{
    Extent2D, GpuError, NativeGpu, TextureDescEx, TextureFormat, TextureId, TextureUsage,
    TextureViewId,
};

use crate::plan::FramePlan3d;
use crate::quality::AUX_TARGET_IDLE_RETIRE_FRAMES;

pub struct AuxGBufTargets {
    pub aux_depth: TextureId,
    pub normal_rough: TextureId,
    pub velocity: TextureId,
    pub last_used_frame: u64,
}

pub struct SkinMaskTarget {
    pub mask: TextureId,
    pub last_used_frame: u64,
}

pub struct HiZTargets {
    pub tex: TextureId,
    pub mip_levels: u32,
    pub last_used_frame: u64,
}

pub struct AoTargets {
    pub ao_raw: TextureId,
    pub ao_contact_full: TextureId,
    pub half_res: bool,
    pub last_used_frame: u64,
}

pub struct SsrTargets {
    pub ssr_hdr: TextureId,
    pub last_used_frame: u64,
}

pub struct SssTargets {
    pub ping: TextureId,
    pub pong: TextureId,
    pub last_used_frame: u64,
}

pub struct TaaTargets {
    pub history: [TextureId; 2],
    pub prev_depth: TextureId,
    pub prev_normal_rough: TextureId,
    pub write_idx: usize,
    pub has_valid_history: bool,
    pub last_used_frame: u64,
}

pub struct BloomTargets {
    pub down: Vec<TextureId>,
    pub up: Vec<TextureId>,
    pub last_used_frame: u64,
}

pub struct DofTargets {
    pub coc: TextureId,
    pub out: TextureId,
    pub last_used_frame: u64,
}

/// Persistent GPU target bundle owned by one logical `ViewId`.
pub struct ViewGpuTargets {
    pub sdr_slots: Vec<(TextureId, TextureViewId)>,
    pub sdr_extent: Extent2D,
    pub last_written_sdr_slot: usize,

    pub internal_extent: Extent2D,
    pub hdr_color: TextureId,
    pub main_depth: TextureId,
    pub last_final_hdr: TextureId,

    pub msaa_samples: u32,
    pub msaa_color: Option<TextureId>,
    pub msaa_depth: Option<TextureId>,

    pub aux_gbuf: Option<AuxGBufTargets>,
    pub skin_mask: Option<SkinMaskTarget>,
    pub hiz: Option<HiZTargets>,
    pub ao: Option<AoTargets>,
    pub ssr: Option<SsrTargets>,
    pub sss: Option<SssTargets>,
    pub taa: Option<TaaTargets>,
    pub bloom: Option<BloomTargets>,
    pub dof: Option<DofTargets>,
}

impl ViewGpuTargets {
    /// Creates initial double-buffered SDR + HDR + Depth targets for a non-empty view.
    pub fn create(
        gpu: &mut NativeGpu,
        output_extent: Extent2D,
        internal_extent: Extent2D,
        msaa_samples: u32,
    ) -> Result<Self, GpuError> {
        let (sdr0, view0) = create_sdr_target(gpu, output_extent)?;
        let (sdr1, view1) = match create_sdr_target(gpu, output_extent) {
            Ok(pair) => pair,
            Err(err) => {
                let _ = gpu.destroy_texture_deferred(sdr0);
                return Err(err);
            }
        };
        let (hdr_color, main_depth) = match create_internal_core_targets(gpu, internal_extent) {
            Ok(pair) => pair,
            Err(err) => {
                let _ = gpu.destroy_texture_deferred(sdr0);
                let _ = gpu.destroy_texture_deferred(sdr1);
                return Err(err);
            }
        };
        let (msaa_color, msaa_depth) = if msaa_samples > 1 {
            match create_msaa_targets(gpu, internal_extent, msaa_samples) {
                Ok((c, d)) => (Some(c), Some(d)),
                Err(err) => {
                    let _ = gpu.destroy_texture_deferred(sdr0);
                    let _ = gpu.destroy_texture_deferred(sdr1);
                    let _ = gpu.destroy_texture_deferred(hdr_color);
                    let _ = gpu.destroy_texture_deferred(main_depth);
                    return Err(err);
                }
            }
        } else {
            (None, None)
        };

        Ok(Self {
            sdr_slots: vec![(sdr0, view0), (sdr1, view1)],
            sdr_extent: output_extent,
            last_written_sdr_slot: 0,
            internal_extent,
            hdr_color,
            main_depth,
            last_final_hdr: hdr_color,
            msaa_samples,
            msaa_color,
            msaa_depth,
            aux_gbuf: None,
            skin_mask: None,
            hiz: None,
            ao: None,
            ssr: None,
            sss: None,
            taa: None,
            bloom: None,
            dof: None,
        })
    }

    /// Selects a writable SDR target slot guaranteed NOT to be referenced by any active consumer
    /// lease or in-flight/active GPU submission, allocating an additional slot on demand if needed.
    pub fn acquire_writable_sdr_slot(
        &mut self,
        gpu: &mut NativeGpu,
        leased_views: &[TextureViewId],
    ) -> Result<(usize, TextureId, TextureViewId), GpuError> {
        let len = self.sdr_slots.len();
        if len > 0 {
            let start = (self.last_written_sdr_slot + 1) % len;
            for step in 0..len {
                let idx = (start + step) % len;
                let (tex, view) = self.sdr_slots[idx];
                if !leased_views.contains(&view) && gpu.is_texture_idle(tex) {
                    return Ok((idx, tex, view));
                }
            }
        }
        let (new_tex, new_view) = create_sdr_target(gpu, self.sdr_extent)?;
        let idx = self.sdr_slots.len();
        self.sdr_slots.push((new_tex, new_view));
        Ok((idx, new_tex, new_view))
    }

    /// Ensures output SDR, internal HDR/Depth, MSAA, and all required lazy auxiliary targets
    /// match `plan`, retiring replaced or 120-frame-idle targets via `destroy_texture_deferred`.
    pub fn sync_for_plan(
        &mut self,
        gpu: &mut NativeGpu,
        plan: &FramePlan3d,
        frame_tick: u64,
    ) -> Result<(), GpuError> {
        if self.sdr_extent != plan.output_extent {
            let (sdr0, view0) = create_sdr_target(gpu, plan.output_extent)?;
            let (sdr1, view1) = match create_sdr_target(gpu, plan.output_extent) {
                Ok(pair) => pair,
                Err(err) => {
                    let _ = gpu.destroy_texture_deferred(sdr0);
                    return Err(err);
                }
            };
            let old = std::mem::replace(&mut self.sdr_slots, vec![(sdr0, view0), (sdr1, view1)]);
            self.sdr_extent = plan.output_extent;
            self.last_written_sdr_slot = 0;
            for (tex, _) in old {
                let _ = gpu.destroy_texture_deferred(tex);
            }
        }

        if self.internal_extent != plan.internal_extent {
            let (hdr_color, main_depth) = create_internal_core_targets(gpu, plan.internal_extent)?;
            let old_hdr = self.hdr_color;
            let old_depth = self.main_depth;
            self.hdr_color = hdr_color;
            self.main_depth = main_depth;
            self.last_final_hdr = hdr_color;
            self.internal_extent = plan.internal_extent;
            let _ = gpu.destroy_texture_deferred(old_hdr);
            let _ = gpu.destroy_texture_deferred(old_depth);

            self.destroy_msaa(gpu);
            self.destroy_all_lazy_aux(gpu);
        }

        if self.msaa_samples != plan.msaa_samples
            || (plan.msaa_samples > 1 && self.msaa_color.is_none())
        {
            self.destroy_msaa(gpu);
            if plan.msaa_samples > 1 {
                let (c, d) = create_msaa_targets(gpu, plan.internal_extent, plan.msaa_samples)?;
                self.msaa_color = Some(c);
                self.msaa_depth = Some(d);
            }
            self.msaa_samples = plan.msaa_samples;
        }

        let ext = plan.internal_extent;

        if plan.run_aux_prepass {
            if let Some(ref mut g) = self.aux_gbuf {
                g.last_used_frame = frame_tick;
            } else {
                let (aux_depth, _) = gpu.create_texture_ex(
                    TextureDescEx {
                        extent_px: ext,
                        format: TextureFormat::Depth32Float,
                        usage: TextureUsage::RENDER_TARGET
                            | TextureUsage::SAMPLED
                            | TextureUsage::TRANSFER_SRC,
                        samples: 1,
                        mip_levels: 1,
                        array_layers: 1,
                        is_cube: false,
                        memoryless_allowed: false,
                    },
                    false,
                )?;
                let (normal_rough, _) = gpu.create_texture_ex(
                    TextureDescEx {
                        extent_px: ext,
                        format: TextureFormat::Rgba16Float,
                        usage: TextureUsage::RENDER_TARGET
                            | TextureUsage::SAMPLED
                            | TextureUsage::TRANSFER_SRC,
                        samples: 1,
                        mip_levels: 1,
                        array_layers: 1,
                        is_cube: false,
                        memoryless_allowed: false,
                    },
                    false,
                )?;
                let (velocity, _) = gpu.create_texture_ex(
                    TextureDescEx {
                        extent_px: ext,
                        format: TextureFormat::Rg16Float,
                        usage: TextureUsage::RENDER_TARGET | TextureUsage::SAMPLED,
                        samples: 1,
                        mip_levels: 1,
                        array_layers: 1,
                        is_cube: false,
                        memoryless_allowed: false,
                    },
                    false,
                )?;
                self.aux_gbuf = Some(AuxGBufTargets {
                    aux_depth,
                    normal_rough,
                    velocity,
                    last_used_frame: frame_tick,
                });
            }
        }

        if plan.run_skin_mask {
            if let Some(ref mut sm) = self.skin_mask {
                sm.last_used_frame = frame_tick;
            } else {
                let (mask, _) = gpu.create_texture_ex(
                    TextureDescEx {
                        extent_px: ext,
                        format: TextureFormat::R8Unorm,
                        usage: TextureUsage::RENDER_TARGET | TextureUsage::SAMPLED,
                        samples: 1,
                        mip_levels: 1,
                        array_layers: 1,
                        is_cube: false,
                        memoryless_allowed: false,
                    },
                    false,
                )?;
                self.skin_mask = Some(SkinMaskTarget {
                    mask,
                    last_used_frame: frame_tick,
                });
            }
        }

        if plan.run_hiz {
            if let Some(ref mut hiz) = self.hiz {
                hiz.last_used_frame = frame_tick;
            } else {
                let mip_levels = TextureDescEx::max_mip_levels_for(ext).clamp(1, 6);
                let (tex, _) = gpu.create_texture_ex(
                    TextureDescEx {
                        extent_px: ext,
                        format: TextureFormat::Rg16Float,
                        usage: TextureUsage::SAMPLED | TextureUsage::STORAGE_WRITE,
                        samples: 1,
                        mip_levels,
                        array_layers: 1,
                        is_cube: false,
                        memoryless_allowed: false,
                    },
                    false,
                )?;
                self.hiz = Some(HiZTargets {
                    tex,
                    mip_levels,
                    last_used_frame: frame_tick,
                });
            }
        }

        if plan.has_screen_ao_pass() {
            let need_realloc = match self.ao {
                Some(ref a) => a.half_res != plan.gtao_half_res,
                None => true,
            };
            if need_realloc {
                if let Some(old) = self.ao.take() {
                    let _ = gpu.destroy_texture_deferred(old.ao_raw);
                    let _ = gpu.destroy_texture_deferred(old.ao_contact_full);
                }
                let raw_ext = if plan.gtao_half_res {
                    Extent2D::new((ext.width / 2).max(1), (ext.height / 2).max(1))
                } else {
                    ext
                };
                let (ao_raw, _) = gpu.create_texture_ex(
                    TextureDescEx {
                        extent_px: raw_ext,
                        format: TextureFormat::Rgba16Float,
                        usage: TextureUsage::SAMPLED | TextureUsage::STORAGE_WRITE,
                        samples: 1,
                        mip_levels: 1,
                        array_layers: 1,
                        is_cube: false,
                        memoryless_allowed: false,
                    },
                    false,
                )?;
                let (ao_contact_full, _) = gpu.create_texture_ex(
                    TextureDescEx {
                        extent_px: ext,
                        format: TextureFormat::Rgba16Float,
                        usage: TextureUsage::SAMPLED | TextureUsage::STORAGE_WRITE,
                        samples: 1,
                        mip_levels: 1,
                        array_layers: 1,
                        is_cube: false,
                        memoryless_allowed: false,
                    },
                    false,
                )?;
                self.ao = Some(AoTargets {
                    ao_raw,
                    ao_contact_full,
                    half_res: plan.gtao_half_res,
                    last_used_frame: frame_tick,
                });
            } else if let Some(ref mut a) = self.ao {
                a.last_used_frame = frame_tick;
            }
        }

        if plan.run_ssr {
            if let Some(ref mut s) = self.ssr {
                s.last_used_frame = frame_tick;
            } else {
                let (ssr_hdr, _) = gpu.create_texture_ex(
                    TextureDescEx {
                        extent_px: ext,
                        format: TextureFormat::Rgba16Float,
                        usage: TextureUsage::RENDER_TARGET
                            | TextureUsage::SAMPLED
                            | TextureUsage::STORAGE_WRITE
                            | TextureUsage::TRANSFER_SRC,
                        samples: 1,
                        mip_levels: 1,
                        array_layers: 1,
                        is_cube: false,
                        memoryless_allowed: false,
                    },
                    false,
                )?;
                self.ssr = Some(SsrTargets {
                    ssr_hdr,
                    last_used_frame: frame_tick,
                });
            }
        }

        if plan.run_screen_sss {
            if let Some(ref mut s) = self.sss {
                s.last_used_frame = frame_tick;
            } else {
                let desc = TextureDescEx {
                    extent_px: ext,
                    format: TextureFormat::Rgba16Float,
                    usage: TextureUsage::RENDER_TARGET
                        | TextureUsage::SAMPLED
                        | TextureUsage::STORAGE_WRITE
                        | TextureUsage::TRANSFER_SRC,
                    samples: 1,
                    mip_levels: 1,
                    array_layers: 1,
                    is_cube: false,
                    memoryless_allowed: false,
                };
                let (ping, _) = gpu.create_texture_ex(desc, false)?;
                let (pong, _) = gpu.create_texture_ex(desc, false)?;
                self.sss = Some(SssTargets {
                    ping,
                    pong,
                    last_used_frame: frame_tick,
                });
            }
        }

        if plan.run_taa {
            if let Some(ref mut t) = self.taa {
                t.last_used_frame = frame_tick;
            } else {
                let hist_desc = TextureDescEx {
                    extent_px: ext,
                    format: TextureFormat::Rgba16Float,
                    usage: TextureUsage::SAMPLED
                        | TextureUsage::STORAGE_WRITE
                        | TextureUsage::TRANSFER_SRC,
                    samples: 1,
                    mip_levels: 1,
                    array_layers: 1,
                    is_cube: false,
                    memoryless_allowed: false,
                };
                let (h0, _) = gpu.create_texture_ex(hist_desc, false)?;
                let (h1, _) = gpu.create_texture_ex(hist_desc, false)?;
                let (prev_depth, _) = gpu.create_texture_ex(
                    TextureDescEx {
                        extent_px: ext,
                        format: TextureFormat::Depth32Float,
                        usage: TextureUsage::SAMPLED | TextureUsage::TRANSFER_DST,
                        samples: 1,
                        mip_levels: 1,
                        array_layers: 1,
                        is_cube: false,
                        memoryless_allowed: false,
                    },
                    false,
                )?;
                let (prev_normal_rough, _) = gpu.create_texture_ex(
                    TextureDescEx {
                        extent_px: ext,
                        format: TextureFormat::Rgba16Float,
                        usage: TextureUsage::SAMPLED | TextureUsage::TRANSFER_DST,
                        samples: 1,
                        mip_levels: 1,
                        array_layers: 1,
                        is_cube: false,
                        memoryless_allowed: false,
                    },
                    false,
                )?;
                self.taa = Some(TaaTargets {
                    history: [h0, h1],
                    prev_depth,
                    prev_normal_rough,
                    write_idx: 0,
                    has_valid_history: false,
                    last_used_frame: frame_tick,
                });
            }
        }

        if plan.run_bloom {
            if let Some(ref mut b) = self.bloom {
                b.last_used_frame = frame_tick;
            } else {
                let mut down = Vec::with_capacity(5);
                let mut up = Vec::with_capacity(4);
                let mut w = (ext.width / 2).max(1);
                let mut h = (ext.height / 2).max(1);
                for lvl in 0..5 {
                    let desc = TextureDescEx {
                        extent_px: Extent2D::new(w, h),
                        format: TextureFormat::Rgba16Float,
                        usage: TextureUsage::SAMPLED | TextureUsage::STORAGE_WRITE,
                        samples: 1,
                        mip_levels: 1,
                        array_layers: 1,
                        is_cube: false,
                        memoryless_allowed: false,
                    };
                    let (d_tex, _) = gpu.create_texture_ex(desc, false)?;
                    down.push(d_tex);
                    if lvl < 4 {
                        let (u_tex, _) = gpu.create_texture_ex(desc, false)?;
                        up.push(u_tex);
                    }
                    w = (w / 2).max(1);
                    h = (h / 2).max(1);
                }
                self.bloom = Some(BloomTargets {
                    down,
                    up,
                    last_used_frame: frame_tick,
                });
            }
        }

        if plan.run_dof {
            if let Some(ref mut d) = self.dof {
                d.last_used_frame = frame_tick;
            } else {
                let half = Extent2D::new((ext.width / 2).max(1), (ext.height / 2).max(1));
                let desc = TextureDescEx {
                    extent_px: half,
                    format: TextureFormat::Rgba16Float,
                    usage: TextureUsage::SAMPLED | TextureUsage::STORAGE_WRITE,
                    samples: 1,
                    mip_levels: 1,
                    array_layers: 1,
                    is_cube: false,
                    memoryless_allowed: false,
                };
                let (coc, _) = gpu.create_texture_ex(desc, false)?;
                let (out, _) = gpu.create_texture_ex(desc, false)?;
                self.dof = Some(DofTargets {
                    coc,
                    out,
                    last_used_frame: frame_tick,
                });
            }
        }

        self.evict_idle_aux(gpu, frame_tick);
        Ok(())
    }

    fn evict_idle_aux(&mut self, gpu: &mut NativeGpu, frame_tick: u64) {
        if self.aux_gbuf.as_ref().is_some_and(|g| {
            frame_tick.saturating_sub(g.last_used_frame) >= AUX_TARGET_IDLE_RETIRE_FRAMES
        }) && let Some(g) = self.aux_gbuf.take()
        {
            let _ = gpu.destroy_texture_deferred(g.aux_depth);
            let _ = gpu.destroy_texture_deferred(g.normal_rough);
            let _ = gpu.destroy_texture_deferred(g.velocity);
        }
        if self.skin_mask.as_ref().is_some_and(|s| {
            frame_tick.saturating_sub(s.last_used_frame) >= AUX_TARGET_IDLE_RETIRE_FRAMES
        }) && let Some(s) = self.skin_mask.take()
        {
            let _ = gpu.destroy_texture_deferred(s.mask);
        }
        if self.hiz.as_ref().is_some_and(|h| {
            frame_tick.saturating_sub(h.last_used_frame) >= AUX_TARGET_IDLE_RETIRE_FRAMES
        }) && let Some(h) = self.hiz.take()
        {
            let _ = gpu.destroy_texture_deferred(h.tex);
        }
        if self.ao.as_ref().is_some_and(|a| {
            frame_tick.saturating_sub(a.last_used_frame) >= AUX_TARGET_IDLE_RETIRE_FRAMES
        }) && let Some(a) = self.ao.take()
        {
            let _ = gpu.destroy_texture_deferred(a.ao_raw);
            let _ = gpu.destroy_texture_deferred(a.ao_contact_full);
        }
        if self.ssr.as_ref().is_some_and(|s| {
            frame_tick.saturating_sub(s.last_used_frame) >= AUX_TARGET_IDLE_RETIRE_FRAMES
        }) && let Some(s) = self.ssr.take()
        {
            let _ = gpu.destroy_texture_deferred(s.ssr_hdr);
        }
        if self.sss.as_ref().is_some_and(|s| {
            frame_tick.saturating_sub(s.last_used_frame) >= AUX_TARGET_IDLE_RETIRE_FRAMES
        }) && let Some(s) = self.sss.take()
        {
            let _ = gpu.destroy_texture_deferred(s.ping);
            let _ = gpu.destroy_texture_deferred(s.pong);
        }
        if self.taa.as_ref().is_some_and(|t| {
            frame_tick.saturating_sub(t.last_used_frame) >= AUX_TARGET_IDLE_RETIRE_FRAMES
        }) && let Some(t) = self.taa.take()
        {
            let _ = gpu.destroy_texture_deferred(t.history[0]);
            let _ = gpu.destroy_texture_deferred(t.history[1]);
            let _ = gpu.destroy_texture_deferred(t.prev_depth);
            let _ = gpu.destroy_texture_deferred(t.prev_normal_rough);
        }
        if self.bloom.as_ref().is_some_and(|b| {
            frame_tick.saturating_sub(b.last_used_frame) >= AUX_TARGET_IDLE_RETIRE_FRAMES
        }) && let Some(b) = self.bloom.take()
        {
            for id in b.down.into_iter().chain(b.up) {
                let _ = gpu.destroy_texture_deferred(id);
            }
        }
        if self.dof.as_ref().is_some_and(|d| {
            frame_tick.saturating_sub(d.last_used_frame) >= AUX_TARGET_IDLE_RETIRE_FRAMES
        }) && let Some(d) = self.dof.take()
        {
            let _ = gpu.destroy_texture_deferred(d.coc);
            let _ = gpu.destroy_texture_deferred(d.out);
        }
    }

    fn destroy_msaa(&mut self, gpu: &mut NativeGpu) {
        if let Some(c) = self.msaa_color.take() {
            let _ = gpu.destroy_texture_deferred(c);
        }
        if let Some(d) = self.msaa_depth.take() {
            let _ = gpu.destroy_texture_deferred(d);
        }
    }

    fn destroy_all_lazy_aux(&mut self, gpu: &mut NativeGpu) {
        if let Some(g) = self.aux_gbuf.take() {
            let _ = gpu.destroy_texture_deferred(g.aux_depth);
            let _ = gpu.destroy_texture_deferred(g.normal_rough);
            let _ = gpu.destroy_texture_deferred(g.velocity);
        }
        if let Some(s) = self.skin_mask.take() {
            let _ = gpu.destroy_texture_deferred(s.mask);
        }
        if let Some(h) = self.hiz.take() {
            let _ = gpu.destroy_texture_deferred(h.tex);
        }
        if let Some(a) = self.ao.take() {
            let _ = gpu.destroy_texture_deferred(a.ao_raw);
            let _ = gpu.destroy_texture_deferred(a.ao_contact_full);
        }
        if let Some(s) = self.ssr.take() {
            let _ = gpu.destroy_texture_deferred(s.ssr_hdr);
        }
        if let Some(s) = self.sss.take() {
            let _ = gpu.destroy_texture_deferred(s.ping);
            let _ = gpu.destroy_texture_deferred(s.pong);
        }
        if let Some(t) = self.taa.take() {
            let _ = gpu.destroy_texture_deferred(t.history[0]);
            let _ = gpu.destroy_texture_deferred(t.history[1]);
            let _ = gpu.destroy_texture_deferred(t.prev_depth);
            let _ = gpu.destroy_texture_deferred(t.prev_normal_rough);
        }
        if let Some(b) = self.bloom.take() {
            for id in b.down.into_iter().chain(b.up) {
                let _ = gpu.destroy_texture_deferred(id);
            }
        }
        if let Some(d) = self.dof.take() {
            let _ = gpu.destroy_texture_deferred(d.coc);
            let _ = gpu.destroy_texture_deferred(d.out);
        }
    }

    /// Destroys EVERY GPU texture owned by this view via deferred retirement (safe even mid-flight!).
    pub fn destroy_all(mut self, gpu: &mut NativeGpu) {
        for (tex, _) in self.sdr_slots.drain(..) {
            let _ = gpu.destroy_texture_deferred(tex);
        }
        let _ = gpu.destroy_texture_deferred(self.hdr_color);
        let _ = gpu.destroy_texture_deferred(self.main_depth);
        self.destroy_msaa(gpu);
        self.destroy_all_lazy_aux(gpu);
    }
}

fn create_sdr_target(
    gpu: &mut NativeGpu,
    extent: Extent2D,
) -> Result<(TextureId, TextureViewId), GpuError> {
    gpu.create_texture_ex(
        TextureDescEx {
            extent_px: extent,
            format: TextureFormat::Bgra8UnormSrgb,
            usage: TextureUsage::RENDER_TARGET
                | TextureUsage::SAMPLED
                | TextureUsage::TRANSFER_SRC,
            samples: 1,
            mip_levels: 1,
            array_layers: 1,
            is_cube: false,
            memoryless_allowed: false,
        },
        false,
    )
}

fn create_internal_core_targets(
    gpu: &mut NativeGpu,
    extent: Extent2D,
) -> Result<(TextureId, TextureId), GpuError> {
    let (hdr, _) = gpu.create_texture_ex(
        TextureDescEx {
            extent_px: extent,
            format: TextureFormat::Rgba16Float,
            usage: TextureUsage::RENDER_TARGET
                | TextureUsage::SAMPLED
                | TextureUsage::STORAGE_WRITE
                | TextureUsage::TRANSFER_SRC,
            samples: 1,
            mip_levels: 1,
            array_layers: 1,
            is_cube: false,
            memoryless_allowed: false,
        },
        false,
    )?;
    let (depth, _) = gpu.create_texture_ex(
        TextureDescEx {
            extent_px: extent,
            format: TextureFormat::Depth32Float,
            usage: TextureUsage::RENDER_TARGET
                | TextureUsage::SAMPLED
                | TextureUsage::TRANSFER_SRC,
            samples: 1,
            mip_levels: 1,
            array_layers: 1,
            is_cube: false,
            memoryless_allowed: false,
        },
        false,
    )?;
    Ok((hdr, depth))
}

fn create_msaa_targets(
    gpu: &mut NativeGpu,
    extent: Extent2D,
    samples: u32,
) -> Result<(TextureId, TextureId), GpuError> {
    let (color, _) = gpu.create_texture_ex(
        TextureDescEx {
            extent_px: extent,
            format: TextureFormat::Rgba16Float,
            usage: TextureUsage::RENDER_TARGET,
            samples: samples as u8,
            mip_levels: 1,
            array_layers: 1,
            is_cube: false,
            memoryless_allowed: true,
        },
        false,
    )?;
    let (depth, _) = gpu.create_texture_ex(
        TextureDescEx {
            extent_px: extent,
            format: TextureFormat::Depth32Float,
            usage: TextureUsage::RENDER_TARGET,
            samples: samples as u8,
            mip_levels: 1,
            array_layers: 1,
            is_cube: false,
            memoryless_allowed: true,
        },
        false,
    )?;
    Ok((color, depth))
}
