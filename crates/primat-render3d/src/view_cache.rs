//! Per-view cache keys, TAA accumulation state, transactional snapshots, and published frame metadata (§2, §3, §5.5).

use std::collections::HashMap;

use glam::Mat4;
use primat_gpu::{Extent2D, SampleLeaseId, SubmissionSerial, TextureViewId, TransactionId};
use primat_view3d::{CameraDesc, PresentedView, SceneId, ViewId, ViewRequest3D};

use crate::quality::TAA_CONVERGENCE_SAMPLES;

/// Complete visually sensitive cache key for a single `ViewId` (§3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ViewCacheKey {
    pub scene_id: SceneId,
    pub scene_revision: u64,
    pub temporal_invalidation_revision: u64,
    pub camera_revision: u64,
    pub extent_px: Extent2D,
    pub quality_hash: u64,
    pub visibility_mask: u8,
    pub debug_mode_code: u8,
    pub clear_color_bits: [u32; 4],
    pub env_revision: u64,
    pub shadow_key: u64,
    pub white_furnace_mode: bool,
}

impl ViewCacheKey {
    pub fn from_request(
        req: &ViewRequest3D,
        env_revision: u64,
        shadow_key: u64,
        white_furnace_mode: bool,
    ) -> Self {
        let cc = [
            canonical_f32_bits(req.clear_color[0]),
            canonical_f32_bits(req.clear_color[1]),
            canonical_f32_bits(req.clear_color[2]),
            canonical_f32_bits(req.clear_color[3]),
        ];
        Self {
            scene_id: req.scene_id,
            scene_revision: req.scene_revision,
            temporal_invalidation_revision: 0,
            camera_revision: req.camera.camera_revision,
            extent_px: req.extent_px,
            quality_hash: req.quality.quality_revision_hash(),
            visibility_mask: req.visibility_mask,
            debug_mode_code: req.debug_mode.to_code(),
            clear_color_bits: cc,
            env_revision,
            shadow_key,
            white_furnace_mode,
        }
    }

    #[inline]
    pub const fn with_temporal_invalidation(mut self, rev: u64) -> Self {
        self.temporal_invalidation_revision = rev;
        self
    }
}

#[inline]
fn canonical_f32_bits(v: f32) -> u32 {
    if v == 0.0 {
        0
    } else if v.is_nan() {
        f32::NAN.to_bits()
    } else {
        v.to_bits()
    }
}

/// Decision made by `ViewCacheEntry::evaluate_request` before encoding any GPU passes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ViewRenderDecision {
    /// Cached output is already fully up-to-date (and TAA converged if enabled) -> 0 GPU work!
    CacheHit,
    /// Render a fresh frame, resetting TAA history (scene/camera/extent/quality changed or reset requested).
    RenderFresh { reset_taa_history: bool },
    /// Scene/camera/quality unchanged while TAA is enabled and `taa_frame_count < 8`:
    /// render next Halton(2,3) convergence sample without re-triggering object motion!
    RenderTaaAccumulate { sample_index: u32 },
}

/// Copyable rollback snapshot of `ViewCacheEntry` captured prior to encoding a `FrameTransaction`.
#[derive(Debug, Clone, Copy)]
pub struct ViewCacheSnapshot {
    pub last_key: Option<ViewCacheKey>,
    pub taa_frame_count: u32,
    pub frame_counter: u64,
    pub prev_camera: Option<CameraDesc>,
    pub prev_unjittered_view_proj: Option<Mat4>,
    pub prev_jitter_ndc: [f32; 2],
    pub last_scene_revision: u64,
    pub last_rendered_tx_id: TransactionId,
    pub last_rendered_serial: SubmissionSerial,
    pub last_presented: Option<PresentedView>,
    pub target_generation: u32,
    pub renders_completed: u64,
}

/// CPU-side lifecycle and temporal cache state for one `ViewId`.
#[derive(Debug, Clone)]
pub struct ViewCacheEntry {
    pub view_id: ViewId,
    pub last_key: Option<ViewCacheKey>,
    pub taa_frame_count: u32,
    pub frame_counter: u64,
    pub prev_camera: Option<CameraDesc>,
    pub prev_unjittered_view_proj: Option<Mat4>,
    pub prev_jitter_ndc: [f32; 2],
    pub last_scene_revision: u64,
    pub last_rendered_tx_id: TransactionId,
    pub last_rendered_serial: SubmissionSerial,
    pub last_presented: Option<PresentedView>,
    pub target_generation: u32,
    pub renders_completed: u64,
    pub active_leases: HashMap<SampleLeaseId, TextureViewId>,
}

impl ViewCacheEntry {
    pub fn new(view_id: ViewId) -> Self {
        Self {
            view_id,
            last_key: None,
            taa_frame_count: 0,
            frame_counter: 0,
            prev_camera: None,
            prev_unjittered_view_proj: None,
            prev_jitter_ndc: [0.0, 0.0],
            last_scene_revision: 0,
            last_rendered_tx_id: TransactionId(0),
            last_rendered_serial: SubmissionSerial(0),
            last_presented: None,
            target_generation: 0,
            renders_completed: 0,
            active_leases: HashMap::new(),
        }
    }

    #[inline]
    pub fn snapshot(&self) -> ViewCacheSnapshot {
        ViewCacheSnapshot {
            last_key: self.last_key,
            taa_frame_count: self.taa_frame_count,
            frame_counter: self.frame_counter,
            prev_camera: self.prev_camera,
            prev_unjittered_view_proj: self.prev_unjittered_view_proj,
            prev_jitter_ndc: self.prev_jitter_ndc,
            last_scene_revision: self.last_scene_revision,
            last_rendered_tx_id: self.last_rendered_tx_id,
            last_rendered_serial: self.last_rendered_serial,
            last_presented: self.last_presented,
            target_generation: self.target_generation,
            renders_completed: self.renders_completed,
        }
    }

    #[inline]
    pub fn restore_snapshot(&mut self, snap: ViewCacheSnapshot) {
        self.last_key = snap.last_key;
        self.taa_frame_count = snap.taa_frame_count;
        self.frame_counter = snap.frame_counter;
        self.prev_camera = snap.prev_camera;
        self.prev_unjittered_view_proj = snap.prev_unjittered_view_proj;
        self.prev_jitter_ndc = snap.prev_jitter_ndc;
        self.last_scene_revision = snap.last_scene_revision;
        self.last_rendered_tx_id = snap.last_rendered_tx_id;
        self.last_rendered_serial = snap.last_rendered_serial;
        self.last_presented = snap.last_presented;
        self.target_generation = snap.target_generation;
        self.renders_completed = snap.renders_completed;
    }

    /// Determines whether this request is a zero-work cache hit, a fresh render, or a TAA convergence step.
    pub fn evaluate_request(
        &self,
        key: ViewCacheKey,
        uses_taa: bool,
        reset_history: bool,
    ) -> ViewRenderDecision {
        if reset_history {
            return ViewRenderDecision::RenderFresh {
                reset_taa_history: true,
            };
        }
        if self.last_presented.is_some() && self.last_key == Some(key) {
            if !uses_taa || self.taa_frame_count >= TAA_CONVERGENCE_SAMPLES {
                return ViewRenderDecision::CacheHit;
            }
            return ViewRenderDecision::RenderTaaAccumulate {
                sample_index: self.taa_frame_count,
            };
        }

        let must_reset = match self.last_key {
            None => true,
            Some(prev) => {
                prev.scene_id != key.scene_id
                    || prev.temporal_invalidation_revision != key.temporal_invalidation_revision
                    || prev.extent_px != key.extent_px
                    || prev.quality_hash != key.quality_hash
                    || prev.visibility_mask != key.visibility_mask
                    || prev.clear_color_bits != key.clear_color_bits
                    || prev.debug_mode_code != key.debug_mode_code
                    || prev.white_furnace_mode != key.white_furnace_mode
                    || self.prev_unjittered_view_proj.is_none()
            }
        };
        ViewRenderDecision::RenderFresh {
            reset_taa_history: must_reset,
        }
    }

    /// Updates temporal state right after encoding a view frame into `(tx_id, serial)`.
    #[allow(clippy::too_many_arguments)]
    pub fn record_encoded_frame(
        &mut self,
        key: ViewCacheKey,
        uses_taa: bool,
        decision: ViewRenderDecision,
        camera: CameraDesc,
        unjittered_vp: Mat4,
        jitter_ndc: [f32; 2],
        tx_id: TransactionId,
        serial: SubmissionSerial,
        presented: PresentedView,
    ) {
        self.last_key = Some(key);
        self.prev_camera = Some(camera);
        self.prev_unjittered_view_proj = Some(unjittered_vp);
        self.prev_jitter_ndc = jitter_ndc;
        self.last_scene_revision = key.scene_revision;
        self.last_rendered_tx_id = tx_id;
        self.last_rendered_serial = serial;
        self.last_presented = Some(presented);
        self.frame_counter = self.frame_counter.wrapping_add(1);
        self.renders_completed = self.renders_completed.wrapping_add(1);

        if uses_taa {
            self.taa_frame_count = match decision {
                ViewRenderDecision::RenderFresh { .. } => 1,
                ViewRenderDecision::RenderTaaAccumulate { sample_index } => {
                    (sample_index + 1).min(TAA_CONVERGENCE_SAMPLES)
                }
                ViewRenderDecision::CacheHit => self.taa_frame_count,
            };
        } else {
            self.taa_frame_count = 0;
        }
    }

    #[inline]
    pub fn is_taa_converged(&self, uses_taa: bool, decision: ViewRenderDecision) -> bool {
        if !uses_taa {
            return true;
        }
        let next_count = match decision {
            ViewRenderDecision::RenderFresh { .. } => 1,
            ViewRenderDecision::RenderTaaAccumulate { sample_index } => sample_index + 1,
            ViewRenderDecision::CacheHit => self.taa_frame_count,
        };
        next_count >= TAA_CONVERGENCE_SAMPLES
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use primat_gpu::{
        AlphaMode, ColorEncoding, GpuDependency, Rect, TextureOrigin, ViewportId, ViewportSource,
    };
    use primat_view3d::{AaMode, ViewQuality, ViewTimings};

    fn dummy_presented(taa_converged: bool) -> PresentedView {
        PresentedView {
            source: ViewportSource {
                slot: ViewportId(0),
                output: TextureViewId {
                    slot: 0,
                    generation: 1,
                },
                extent_px: Extent2D::new(256, 256),
                content_revision: 1,
                target_generation: 1,
                color: ColorEncoding::Srgb,
                alpha: AlphaMode::Opaque,
                origin: TextureOrigin::TopLeft,
                source_uv: Rect::UNIT_UV,
                ready: GpuDependency::CompletedSubmission(SubmissionSerial(1)),
                lease: SampleLeaseId(0),
            },
            extent_px: Extent2D::new(256, 256),
            target_generation: 1,
            scene_revision: 1,
            camera_revision: 1,
            quality_revision: 1,
            taa_converged,
            timings: ViewTimings::default(),
        }
    }

    #[test]
    fn taa_converges_after_8_static_samples_then_returns_cache_hit() {
        let mut entry = ViewCacheEntry::new(ViewId(0));
        let mut req = ViewRequest3D {
            extent_px: Extent2D::new(256, 256),
            scene_revision: 1,
            ..Default::default()
        };
        req.quality = ViewQuality::ultra_default();
        assert_eq!(req.quality.aa_mode, AaMode::TaaUltra);

        let key = ViewCacheKey::from_request(&req, 1, 1, false);
        for frame in 1..=8u32 {
            let dec = entry.evaluate_request(key, true, false);
            if frame == 1 {
                assert_eq!(
                    dec,
                    ViewRenderDecision::RenderFresh {
                        reset_taa_history: true
                    }
                );
            } else {
                assert_eq!(
                    dec,
                    ViewRenderDecision::RenderTaaAccumulate {
                        sample_index: frame - 1
                    }
                );
            }
            let converged = entry.is_taa_converged(true, dec);
            assert_eq!(converged, frame == 8);
            entry.record_encoded_frame(
                key,
                true,
                dec,
                req.camera,
                Mat4::IDENTITY,
                [0.0, 0.0],
                TransactionId(frame as u64),
                SubmissionSerial(frame as u64),
                dummy_presented(converged),
            );
        }

        // Frame 9 on identical static scene MUST be CacheHit (0 GPU work!)
        assert_eq!(
            entry.evaluate_request(key, true, false),
            ViewRenderDecision::CacheHit
        );
    }
}
