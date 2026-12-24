use crate::resource::{
    Extent2D, GpuError, SurfaceId, SurfaceInfo, TextureFormat, clamp_scale_factor_f64,
};

/// Tracks surface sizing, hidden/minimized state, and resize generation lifecycle (§4.1, §8 M0).
#[derive(Debug, Clone)]
pub struct SurfaceState {
    pub id: SurfaceId,
    pub info: SurfaceInfo,
    pub visible: bool,
    pub needs_reconfigure: bool,
    pub retired_generations: Vec<u32>,
}

impl SurfaceState {
    pub fn new(id: SurfaceId, extent_px: Extent2D, scale_factor: f64, format: TextureFormat) -> Self {
        Self {
            id,
            info: SurfaceInfo {
                extent_px,
                scale_factor: clamp_scale_factor_f64(scale_factor),
                generation: 1,
                format,
            },
            visible: !extent_px.is_empty(),
            needs_reconfigure: false,
            retired_generations: Vec::new(),
        }
    }

    /// Updates extent/DPI. Advances surface generation only when physical dimensions or DPI change,
    /// queueing the old generation for retirement after GPU completion.
    pub fn resize(&mut self, extent_px: Extent2D, scale_factor: f64) -> Option<u32> {
        let clamped_scale = clamp_scale_factor_f64(scale_factor);
        if self.info.extent_px == extent_px
            && (self.info.scale_factor - clamped_scale).abs() < 1e-4
        {
            return None;
        }
        let old_gen = self.info.generation;
        self.info.extent_px = extent_px;
        self.info.scale_factor = clamped_scale;
        self.info.generation = self.info.generation.wrapping_add(1).max(1);
        self.visible = !extent_px.is_empty();
        self.needs_reconfigure = true;
        self.retired_generations.push(old_gen);
        Some(old_gen)
    }

    pub fn set_visible(&mut self, visible: bool) {
        self.visible = visible && !self.info.extent_px.is_empty();
    }

    /// Checks whether the surface can legally acquire a drawable right now.
    pub fn can_acquire(&self) -> Result<(), GpuError> {
        if !self.visible || self.info.extent_px.is_empty() {
            return Err(GpuError::ZeroExtent);
        }
        Ok(())
    }

    pub fn take_retired_generations(&mut self) -> Vec<u32> {
        std::mem::take(&mut self.retired_generations)
    }
}
