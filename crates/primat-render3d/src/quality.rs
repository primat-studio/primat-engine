//! Quality profile selection, DRS buckets, and adaptive budget helpers (§6.2).

use primat_gpu::Extent2D;
use primat_view3d::{AaMode, AoQualityMode, ShadowQualityMode, ViewQuality};

/// Standard DRS adaptive resolution scale buckets (§6.2).
pub const DRS_ADAPTIVE_BUCKETS: [f32; 6] = [0.65, 0.75, 0.85, 1.00, 1.25, 1.50];

/// Number of static frames after which TAA converges and stops encoding idle renders (§5.5).
pub const TAA_CONVERGENCE_SAMPLES: u32 = 8;

/// Number of unused frames after which lazy auxiliary GPU targets are retired via deferred cleanup.
pub const AUX_TARGET_IDLE_RETIRE_FRAMES: u64 = 120;

/// Snaps an arbitrary scale factor to the nearest DRS adaptive bucket clamped to `[min_s, max_s]`.
pub fn snap_drs_bucket(scale: f32, min_scale: f32, max_scale: f32) -> f32 {
    let clamped = scale.clamp(min_scale, max_scale);
    let mut best = DRS_ADAPTIVE_BUCKETS[0].clamp(min_scale, max_scale);
    let mut best_dist = (best - clamped).abs();
    for &b in &DRS_ADAPTIVE_BUCKETS {
        if b < min_scale - 1e-4 || b > max_scale + 1e-4 {
            continue;
        }
        let d = (b - clamped).abs();
        if d < best_dist {
            best = b;
            best_dist = d;
        }
    }
    best
}

/// Computes the effective internal render extent for a viewport and quality profile.
#[inline]
pub fn effective_internal_extent(output_extent: Extent2D, quality: &ViewQuality) -> Extent2D {
    if output_extent.is_empty() {
        return Extent2D::ZERO;
    }
    let s = quality.internal_resolution_scale.clamp(0.25, 2.0);
    let w = ((output_extent.width as f32) * s).round().max(1.0) as u32;
    let h = ((output_extent.height as f32) * s).round().max(1.0) as u32;
    Extent2D::new(w, h)
}

/// Effective MSAA sample count negotiated against hardware capabilities (`1`, `2`, or `4`).
#[inline]
pub fn effective_msaa_samples(quality: &ViewQuality, supports_msaa_4x: bool) -> u32 {
    match quality.aa_mode {
        AaMode::Msaa4x if supports_msaa_4x => 4,
        AaMode::Msaa4x => 2,
        AaMode::Msaa2x => 2,
        AaMode::None | AaMode::TaaUltra | AaMode::SpatialEdge1x => 1,
    }
}

/// Returns `true` when the active quality settings require the 1× auxiliary depth / normal / velocity prepass.
#[inline]
pub fn requires_aux_prepass(quality: &ViewQuality, has_skin_parts: bool, msaa_samples: u32) -> bool {
    quality.ao_mode != AoQualityMode::Off
        || quality.contact_shadows_enabled
        || quality.ssr_enabled
        || (quality.sss_screen_space_enabled && has_skin_parts)
        || quality.uses_taa()
        || (quality.dof_enabled && msaa_samples > 1)
}

/// Returns `true` when the Hi-Z depth pyramid is needed for this view.
#[inline]
pub fn requires_hiz_pyramid(quality: &ViewQuality) -> bool {
    quality.ssr_enabled
}

/// Returns `true` when screen-space AO or contact shadow buffer is active.
#[inline]
pub fn requires_screen_ao_target(quality: &ViewQuality) -> bool {
    quality.ao_mode != AoQualityMode::Off || quality.contact_shadows_enabled
}

/// Effective shadow map edge resolution clamped to valid Metal bounds (`512..=4096`).
#[inline]
pub fn effective_shadow_map_size(quality: &ViewQuality) -> u32 {
    if quality.shadow_mode == ShadowQualityMode::Off {
        return 0;
    }
    (quality.shadow_map_size as u32).clamp(512, 4096)
}

/// GTAO slice and step counts matching §5.3 (6×4 half-res Balanced, 8×6 full-res Ultra).
#[inline]
pub fn gtao_slices_and_steps(mode: AoQualityMode) -> (u32, u32, bool) {
    match mode {
        AoQualityMode::Off => (0, 0, false),
        AoQualityMode::GtaoHalfBalanced => (6, 4, true),
        AoQualityMode::GtaoFullUltra => (8, 6, false),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drs_bucket_snapping_and_pass_requirements() {
        assert!((snap_drs_bucket(0.82, 0.65, 1.5) - 0.85).abs() < 1e-6);
        assert!((snap_drs_bucket(0.60, 0.65, 1.0) - 0.65).abs() < 1e-6);

        let mut bare = ViewQuality::balanced_default();
        bare.ao_mode = AoQualityMode::Off;
        bare.contact_shadows_enabled = false;
        bare.ssr_enabled = false;
        bare.sss_screen_space_enabled = false;
        bare.dof_enabled = false;
        bare.aa_mode = AaMode::Msaa4x;
        assert!(!requires_aux_prepass(&bare, true, 4));
        assert!(!requires_hiz_pyramid(&bare));
        assert!(!requires_screen_ao_target(&bare));

        let ultra = ViewQuality::ultra_default();
        assert!(requires_aux_prepass(&ultra, true, 1));
        assert!(requires_hiz_pyramid(&ultra));
        assert!(requires_screen_ao_target(&ultra));
    }
}
