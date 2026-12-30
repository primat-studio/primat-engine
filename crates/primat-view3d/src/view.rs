//! Logical 3D viewport camera, projection, typed view request, presentation state, and slot ring (§2, §5.1, §5.5).

use glam::{Mat4, Vec3, Vec4};
use primat_gpu::{Extent2D, SampleLeaseId, ViewportId, ViewportSource};

use crate::quality::ViewQuality;
use crate::scene::SceneId;

/// Logical 3D viewport / view handle across Editor slots (0..4), Gallery, and Preview windows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct ViewId(pub u32);

impl ViewId {
    #[inline]
    pub const fn viewport_id(self) -> ViewportId {
        ViewportId(self.0)
    }
}

/// Camera projection model using right-handed Y-up meters and clip depth `[0..1]` (`near -> 0, far -> 1`, §5.1).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ProjectionDesc {
    Perspective {
        fov_y_rad: f32,
        near: f32,
        far: f32,
    },
    Orthographic {
        half_height: f32,
        near: f32,
        far: f32,
    },
}

impl Default for ProjectionDesc {
    fn default() -> Self {
        Self::Perspective {
            fov_y_rad: 36.0_f32.to_radians(),
            near: 0.02,
            far: 40.0,
        }
    }
}

impl ProjectionDesc {
    /// Builds the right-handed `[0..1]` depth projection matrix for `aspect = width / height` (§5.1).
    /// Deterministically guards non-finite or degenerate FOV, aspect, and near/far clip bounds.
    pub fn projection_matrix(&self, aspect: f32) -> Mat4 {
        let safe_aspect = if aspect.is_finite() {
            aspect.clamp(0.01, 100.0)
        } else {
            1.0
        };
        match *self {
            Self::Perspective {
                fov_y_rad,
                near,
                far,
            } => {
                let fov = if fov_y_rad.is_finite() {
                    fov_y_rad.clamp(0.05, std::f32::consts::PI - 0.05)
                } else {
                    36.0_f32.to_radians()
                };
                let n = if near.is_finite() {
                    near.max(0.001)
                } else {
                    0.02
                };
                let f = if far.is_finite() {
                    far.max(n + 0.001)
                } else {
                    (n + 40.0).max(n + 0.001)
                };
                glam::camera::rh::proj::directx::perspective(fov, safe_aspect, n, f)
            }
            Self::Orthographic {
                half_height,
                near,
                far,
            } => {
                let hh = if half_height.is_finite() {
                    half_height.max(1e-4)
                } else {
                    1.0
                };
                let hw = hh * safe_aspect;
                let n = if near.is_finite() { near } else { 0.0 };
                let f = if far.is_finite() && far > n + 1e-4 {
                    far
                } else {
                    n + 1.0
                };
                glam::camera::rh::proj::directx::orthographic(-hw, hw, -hh, hh, n, f)
            }
        }
    }

    #[inline]
    pub const fn near(&self) -> f32 {
        match *self {
            Self::Perspective { near, .. } | Self::Orthographic { near, .. } => near,
        }
    }

    #[inline]
    pub const fn far(&self) -> f32 {
        match *self {
            Self::Perspective { far, .. } | Self::Orthographic { far, .. } => far,
        }
    }

    #[inline]
    pub const fn is_orthographic(&self) -> bool {
        matches!(self, Self::Orthographic { .. })
    }
}

/// Camera configuration shared by `ViewRequest3D`, ray-picking, and legacy `ViewRequest` (§2, §5.1).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CameraDesc {
    pub eye: Vec3,
    pub target: Vec3,
    pub up: Vec3,
    pub fov_y_rad: f32,
    /// When `Some(half_height)`, uses orthographic projection with vertical half-extent in meters.
    /// When `None`, uses perspective projection with `fov_y_rad`.
    pub ortho_half_height: Option<f32>,
    pub near: f32,
    pub far: f32,
    pub camera_revision: u64,
}

impl Default for CameraDesc {
    fn default() -> Self {
        Self {
            eye: Vec3::new(0.0, 1.5, 2.4),
            target: Vec3::new(0.0, 1.35, 0.0),
            up: Vec3::Y,
            fov_y_rad: 36.0_f32.to_radians(),
            ortho_half_height: None,
            near: 0.02,
            far: 40.0,
            camera_revision: 1,
        }
    }
}

impl CameraDesc {
    /// Builds a deterministic, finite, orthonormal right-handed view matrix (`SO(3)` rotation + translation).
    ///
    /// Safely resolves degenerate configurations including `eye == target`, `up == Vec3::ZERO`,
    /// `forward` collinear with `up` (zenith/nadir top/bottom views), and non-finite inputs.
    pub fn view_matrix(&self) -> Mat4 {
        let safe_eye = if self.eye.is_finite() {
            self.eye
        } else {
            Vec3::new(0.0, 0.0, 1.0)
        };
        let safe_target = if self.target.is_finite() {
            self.target
        } else {
            Vec3::ZERO
        };
        let safe_up = if self.up.is_finite() && self.up.length_squared() > 1e-10 {
            self.up.normalize()
        } else {
            Vec3::Y
        };

        let delta = safe_target - safe_eye;
        let f = if delta.length_squared() > 1e-10 {
            delta.normalize()
        } else if safe_up.dot(Vec3::NEG_Z).abs() < 0.99 {
            Vec3::NEG_Z
        } else {
            Vec3::Y
        };

        let raw_s = f.cross(safe_up);
        let s = if raw_s.length_squared() > 1e-6 {
            raw_s.normalize()
        } else {
            let fallback_up = if f.y.abs() > 0.99 {
                if f.y < 0.0 { Vec3::NEG_Z } else { Vec3::Z }
            } else {
                Vec3::Y
            };
            f.cross(fallback_up).normalize()
        };
        let u = s.cross(f).normalize();

        Mat4::from_cols(
            Vec4::new(s.x, u.x, -f.x, 0.0),
            Vec4::new(s.y, u.y, -f.y, 0.0),
            Vec4::new(s.z, u.z, -f.z, 0.0),
            Vec4::new(-s.dot(safe_eye), -u.dot(safe_eye), f.dot(safe_eye), 1.0),
        )
    }

    pub fn projection_desc(&self) -> ProjectionDesc {
        if let Some(half_height) = self.ortho_half_height {
            let hh = if half_height.is_finite() {
                half_height.max(1e-4)
            } else {
                1.0
            };
            ProjectionDesc::Orthographic {
                half_height: hh,
                near: self.near,
                far: self.far,
            }
        } else {
            ProjectionDesc::Perspective {
                fov_y_rad: self.fov_y_rad,
                near: self.near,
                far: self.far,
            }
        }
    }

    pub fn projection_matrix(&self, aspect: f32) -> Mat4 {
        self.projection_desc().projection_matrix(aspect)
    }

    /// Unjittered view-projection matrix (`projection * view`) shared with picking and gizmos (§5.1).
    pub fn view_projection_matrix(&self, aspect: f32) -> Mat4 {
        self.projection_matrix(aspect) * self.view_matrix()
    }

    /// Computes a world-space picking ray `(origin, unit_dir)` from normalized `[0..1]` viewport UV (top-left origin).
    pub fn ray_from_uv(&self, u: f32, v: f32, aspect: f32) -> (Vec3, Vec3) {
        let su = if u.is_finite() { u } else { 0.5 };
        let sv = if v.is_finite() { v } else { 0.5 };
        let ndc_x = su * 2.0 - 1.0;
        let ndc_y = 1.0 - sv * 2.0;
        let view = self.view_matrix();
        let vp = self.projection_matrix(aspect) * view;
        let inv_vp = vp.inverse();
        let near_p = inv_vp.project_point3(Vec3::new(ndc_x, ndc_y, 0.0));
        let far_p = inv_vp.project_point3(Vec3::new(ndc_x, ndc_y, 1.0));
        let fwd_fallback =
            Vec3::new(-view.x_axis.z, -view.y_axis.z, -view.z_axis.z).normalize_or(Vec3::NEG_Z);
        let dir = if near_p.is_finite() && far_p.is_finite() {
            (far_p - near_p).normalize_or(fwd_fallback)
        } else {
            fwd_fallback
        };
        let safe_eye = if self.eye.is_finite() {
            self.eye
        } else {
            Vec3::new(0.0, 0.0, 1.0)
        };
        let origin = if self.ortho_half_height.is_some() && near_p.is_finite() {
            near_p
        } else {
            safe_eye
        };
        (origin, dir)
    }
}

/// Diagnostic visualization mode for debugging intermediate 3D render buffers (§5.5, §8).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum DebugViewMode {
    #[default]
    Final = 0,
    BaseColor = 1,
    WorldNormal = 2,
    RoughnessMetallic = 3,
    CombinedAo = 4,
    ShadowFactor = 5,
    SubsurfaceMask = 6,
    ScreenVelocity = 7,
    SsrConfidence = 8,
    Overdraw = 9,
    /// Raw expanded strand ribbon geometry (opaque full quad without alpha fade).
    FiberRawGeometry = 10,
    /// Constant unlit cortical fiber pigment with analytical coverage.
    FiberFlatUnlit = 11,
    /// Analytical subpixel pixel-box coverage heatmap (`coverage` in `[0..1]`).
    FiberAnalyticalCoverage = 12,
    /// Per-strand & per-segment deterministic color IDs.
    FiberStrandSegmentId = 13,
    /// Isolated hair multiple-scattering diffuse (`S_ms` + diffuse IBL).
    FiberDiffuseOnly = 14,
    /// Isolated hair specular reflection (`S_R` + `S_TRT` + specular IBL).
    FiberSpecularOnly = 15,
    /// Isolated hair forward refractive transmission (`S_TT`).
    FiberTransmissionOnly = 16,
    /// Perceptual linear camera-space depth buffer diagnostic visualization.
    LinearDepth = 17,
    /// Portable anti-aliased polygon wireframe overlay over depth-occluding matte interior.
    Wireframe = 18,
    /// Diagnostic vertex / point-cloud visualization of actual mesh vertices.
    PointCloud = 19,
    /// Neutral matte sculptor clay shading with full scene lighting, shadows, and AO.
    Clay = 20,
    /// Diagnostic order-independent X-Ray Fresnel transparency for inspecting internal geometry.
    XRay = 21,
}

impl DebugViewMode {
    #[inline]
    pub const fn to_code(self) -> u8 {
        self as u8
    }
}

/// Strongly typed 3D render request targeting a single logical `ViewId` (§2, §5.5).
#[derive(Debug, Clone, PartialEq)]
pub struct ViewRequest3D {
    pub view_id: ViewId,
    pub scene_id: SceneId,
    pub scene_revision: u64,
    pub camera: CameraDesc,
    /// Previous frame's unjittered camera for TAA velocity reprojection (`None` resets motion to static).
    pub prev_camera: Option<CameraDesc>,
    pub extent_px: Extent2D,
    pub scale_factor: f32,
    pub target_generation: u32,
    pub visibility_mask: u8,
    pub quality: ViewQuality,
    pub clear_color: [f32; 4],
    pub debug_mode: DebugViewMode,
    pub priority: u8,
    pub reset_history: bool,
}

impl Default for ViewRequest3D {
    fn default() -> Self {
        Self {
            view_id: ViewId(0),
            scene_id: SceneId::PRIMARY,
            scene_revision: 0,
            camera: CameraDesc::default(),
            prev_camera: None,
            extent_px: Extent2D::ZERO,
            scale_factor: 1.0,
            target_generation: 1,
            visibility_mask: 0xFF,
            quality: ViewQuality::balanced_default(),
            clear_color: [0.004, 0.005, 0.008, 1.0],
            debug_mode: DebugViewMode::Final,
            priority: 0,
            reset_history: false,
        }
    }
}

impl ViewRequest3D {
    /// Physical viewport aspect ratio (`width / height`), safely clamped when empty.
    #[inline]
    pub fn aspect_ratio(&self) -> f32 {
        if self.extent_px.is_empty() {
            1.0
        } else {
            self.extent_px.width as f32 / self.extent_px.height as f32
        }
    }

    /// Internal render extent scaled by `quality.internal_resolution_scale` (returns `ZERO` if output is empty).
    pub fn effective_internal_extent(&self) -> Extent2D {
        if self.extent_px.is_empty() {
            return Extent2D::ZERO;
        }
        let s = self.quality.internal_resolution_scale.clamp(0.25, 2.0);
        let w = ((self.extent_px.width as f32) * s).round().max(1.0) as u32;
        let h = ((self.extent_px.height as f32) * s).round().max(1.0) as u32;
        Extent2D::new(w, h)
    }
}

/// Measured per-view CPU/GPU execution timings and draw counters (§6.1).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ViewTimings {
    pub cpu_encode_ms: f64,
    pub gpu_total_ms: f64,
    pub shadow_ms: f64,
    pub forward_ms: f64,
    pub gtao_ms: f64,
    pub ssr_ms: f64,
    pub post_ms: f64,
    pub draw_calls: u32,
    pub triangle_count: u64,
    pub shadow_rendered: bool,
    pub taa_sample_index: u32,
}

/// Published output descriptor returned by `Renderer3dContract` for 2D composition (§2, §4.3).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PresentedView {
    pub source: ViewportSource,
    pub extent_px: Extent2D,
    pub target_generation: u32,
    pub scene_revision: u64,
    pub camera_revision: u64,
    pub quality_revision: u64,
    pub taa_converged: bool,
    pub timings: ViewTimings,
}

/// Outcome of `Renderer3dContract::request_view` (§2).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RequestViewResult {
    /// Existing published output already matches `(scene, camera, extent, quality)` with zero GPU work.
    Unchanged(PresentedView),
    /// A new render was queued / encoded for this submission (usable via same-submission dependency or after completion).
    Queued(PresentedView),
    /// All in-flight slots are occupied; caller should coalesce and wait for GPU completion without spinning.
    WouldBlock,
}

impl RequestViewResult {
    #[inline]
    pub const fn presented(&self) -> Option<&PresentedView> {
        match self {
            Self::Unchanged(v) | Self::Queued(v) => Some(v),
            Self::WouldBlock => None,
        }
    }

    #[inline]
    pub const fn is_unchanged(&self) -> bool {
        matches!(self, Self::Unchanged(_))
    }

    #[inline]
    pub const fn is_queued(&self) -> bool {
        matches!(self, Self::Queued(_))
    }

    #[inline]
    pub const fn is_would_block(&self) -> bool {
        matches!(self, Self::WouldBlock)
    }
}

/// Maximum steady-state image slots per active viewport (§4.3: at most 3 images).
pub const MAX_SLOTS_PER_VIEWPORT: usize = 3;

/// Explicit ownership state machine for each image slot in a viewport's ring (§4.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotState {
    Idle,
    ProducerWriting {
        content_revision: u64,
        target_generation: u32,
    },
    Ready {
        content_revision: u64,
        target_generation: u32,
    },
    ConsumerReading {
        content_revision: u64,
        target_generation: u32,
        lease: SampleLeaseId,
    },
    Retired {
        target_generation: u32,
    },
}

/// Enforces bounded 3-slot image ownership, stale generation retirement, producer failure handling,
/// and consumer lease protection for a single `ViewId` (§4.3).
#[derive(Debug, Clone)]
pub struct ViewportSlotRing {
    pub view_id: ViewId,
    pub max_slots: usize,
    pub active_generation: u32,
    pub active_extent: Extent2D,
    pub slots: Vec<SlotState>,
    pub displayed_slot: Option<usize>,
    pub pending_latest_revision: Option<u64>,
    pub retired_generation_count: usize,
    pub completed_renders: u64,
    pub failed_submits: u64,
}

impl ViewportSlotRing {
    pub fn new(view_id: ViewId, max_slots: usize) -> Self {
        let count = max_slots.clamp(1, MAX_SLOTS_PER_VIEWPORT);
        Self {
            view_id,
            max_slots: count,
            active_generation: 1,
            active_extent: Extent2D::ZERO,
            slots: vec![SlotState::Idle; count],
            displayed_slot: None,
            pending_latest_revision: None,
            retired_generation_count: 0,
            completed_renders: 0,
            failed_submits: 0,
        }
    }

    /// Updates target dimensions, advancing `active_generation` and marking non-displayed old slots retired
    /// while preserving `displayed_slot` until a new-generation image becomes `Ready`.
    pub fn resize(&mut self, extent_px: Extent2D) -> u32 {
        if extent_px == self.active_extent {
            return self.active_generation;
        }
        self.active_extent = extent_px;
        self.active_generation = self.active_generation.wrapping_add(1).max(1);
        for (idx, st) in self.slots.iter_mut().enumerate() {
            match *st {
                SlotState::Ready {
                    target_generation, ..
                } => {
                    if self.displayed_slot != Some(idx) {
                        *st = SlotState::Retired { target_generation };
                        self.retired_generation_count += 1;
                    }
                }
                SlotState::Idle => {}
                SlotState::ProducerWriting { .. }
                | SlotState::ConsumerReading { .. }
                | SlotState::Retired { .. } => {}
            }
        }
        self.active_generation
    }

    /// Attempts to claim an `Idle` (or recyclable `Retired`) slot for producer writing.
    /// Never overwrites `ProducerWriting` or `ConsumerReading`. If all slots are busy, records
    /// `pending_latest_revision` so only the newest request runs once a slot frees.
    pub fn acquire_for_producer(&mut self, content_revision: u64) -> Option<(usize, u32)> {
        if self.active_extent.is_empty() {
            return None;
        }
        // Prefer Idle, then Retired, then an un-displayed older Ready slot.
        let chosen = self
            .slots
            .iter()
            .position(|s| matches!(s, SlotState::Idle))
            .or_else(|| {
                self.slots
                    .iter()
                    .position(|s| matches!(s, SlotState::Retired { .. }))
            })
            .or_else(|| {
                self.slots.iter().enumerate().find_map(|(i, s)| {
                    (self.displayed_slot != Some(i) && matches!(s, SlotState::Ready { .. }))
                        .then_some(i)
                })
            });

        if let Some(idx) = chosen {
            let generation = self.active_generation;
            self.slots[idx] = SlotState::ProducerWriting {
                content_revision,
                target_generation: generation,
            };
            self.pending_latest_revision = None;
            Some((idx, generation))
        } else {
            self.pending_latest_revision = Some(content_revision);
            None
        }
    }

    /// Producer submit failed before GPU work was enqueued: return slot safely to `Idle`.
    pub fn mark_producer_failed(&mut self, slot_idx: usize) {
        if let Some(st) = self.slots.get_mut(slot_idx)
            && matches!(st, SlotState::ProducerWriting { .. })
        {
            *st = SlotState::Idle;
            self.failed_submits += 1;
        }
    }

    /// Producer finished GPU rendering for `(slot_idx, generation)`.
    /// Returns `true` if this image is now the latest published `Ready` frame, or `false` if stale and retired.
    pub fn mark_producer_ready(
        &mut self,
        slot_idx: usize,
        content_revision: u64,
        target_generation: u32,
    ) -> bool {
        let Some(cur_st) = self.slots.get(slot_idx).copied() else {
            return false;
        };
        if !matches!(
            cur_st,
            SlotState::ProducerWriting {
                content_revision: r,
                target_generation: g
            } if r == content_revision && g == target_generation
        ) {
            return false;
        }
        if target_generation < self.active_generation {
            self.slots[slot_idx] = SlotState::Retired { target_generation };
            self.retired_generation_count += 1;
            return false;
        }
        // Any older un-displayed Ready slot can return to Idle immediately
        for (i, other) in self.slots.iter_mut().enumerate() {
            if i != slot_idx
                && self.displayed_slot != Some(i)
                && matches!(other, SlotState::Ready { .. })
            {
                *other = SlotState::Idle;
            }
        }
        self.slots[slot_idx] = SlotState::Ready {
            content_revision,
            target_generation,
        };
        self.displayed_slot = Some(slot_idx);
        self.completed_renders += 1;
        true
    }

    /// Consumer begins reading the currently displayed slot with a valid `SampleLeaseId`.
    pub fn begin_consumer_read(&mut self, slot_idx: usize, lease: SampleLeaseId) -> bool {
        let Some(st) = self.slots.get_mut(slot_idx) else {
            return false;
        };
        match *st {
            SlotState::Ready {
                content_revision,
                target_generation,
            } => {
                *st = SlotState::ConsumerReading {
                    content_revision,
                    target_generation,
                    lease,
                };
                true
            }
            SlotState::ConsumerReading { .. } => true,
            _ => false,
        }
    }

    /// Consumer GPU command buffer completed reading `slot_idx`.
    /// If still the active displayed image of the current generation, stays `Ready` for hover reuse;
    /// otherwise transitions cleanly to `Idle` or `Retired`.
    pub fn finish_consumer_read(&mut self, slot_idx: usize) {
        let Some(st) = self.slots.get_mut(slot_idx) else {
            return;
        };
        if let SlotState::ConsumerReading {
            content_revision,
            target_generation,
            ..
        } = *st
        {
            if target_generation < self.active_generation || self.displayed_slot != Some(slot_idx) {
                *st = if target_generation < self.active_generation {
                    self.retired_generation_count += 1;
                    SlotState::Retired { target_generation }
                } else {
                    SlotState::Idle
                };
            } else {
                *st = SlotState::Ready {
                    content_revision,
                    target_generation,
                };
            }
        }
    }

    /// Returns whether the ring has a pending coalesced render revision waiting for a free slot.
    pub fn take_pending_revision(&mut self) -> Option<u64> {
        self.pending_latest_revision.take()
    }

    /// Resets all slots after device loss.
    pub fn reset_after_device_loss(&mut self) {
        self.slots.fill(SlotState::Idle);
        self.displayed_slot = None;
        self.pending_latest_revision = None;
    }
}
