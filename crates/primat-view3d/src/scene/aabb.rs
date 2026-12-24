//! Axis-aligned 3D bounding box geometry (`Aabb3`, §2, §5.1).

use glam::{Mat4, Vec3};

/// Axis-aligned 3D bounding box in right-handed Y-up meters (§2, §5.1).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Aabb3 {
    pub min: Vec3,
    pub max: Vec3,
}

impl Default for Aabb3 {
    fn default() -> Self {
        Self::EMPTY
    }
}

impl Aabb3 {
    /// Sentinel invalid empty bounding box.
    pub const EMPTY: Self = Self {
        min: Vec3::splat(f32::INFINITY),
        max: Vec3::splat(f32::NEG_INFINITY),
    };

    #[inline]
    pub const fn new(min: Vec3, max: Vec3) -> Self {
        Self { min, max }
    }

    /// Computes a tight bounding box around all finite 3D positions.
    /// Returns `Aabb3::EMPTY` if `positions` is empty or contains no finite coordinates.
    pub fn from_positions(positions: &[[f32; 3]]) -> Self {
        let mut min = Vec3::splat(f32::INFINITY);
        let mut max = Vec3::splat(f32::NEG_INFINITY);
        let mut any = false;
        for &p in positions {
            let v = Vec3::from_array(p);
            if v.is_finite() {
                min = min.min(v);
                max = max.max(v);
                any = true;
            }
        }
        if any { Self { min, max } } else { Self::EMPTY }
    }

    /// Returns `true` if `min` and `max` are finite and `min <= max` along all 3 axes.
    #[inline]
    pub fn is_valid(&self) -> bool {
        self.min.is_finite()
            && self.max.is_finite()
            && self.min.x <= self.max.x
            && self.min.y <= self.max.y
            && self.min.z <= self.max.z
    }

    /// Returns the union of two bounding boxes, ignoring invalid/empty inputs.
    #[inline]
    pub fn union(&self, other: Self) -> Self {
        match (self.is_valid(), other.is_valid()) {
            (false, false) => Self::EMPTY,
            (false, true) => other,
            (true, false) => *self,
            (true, true) => Self {
                min: self.min.min(other.min),
                max: self.max.max(other.max),
            },
        }
    }

    /// Expands this bounding box in place to enclose a finite 3D point.
    #[inline]
    pub fn include_point(&mut self, point: Vec3) {
        if !point.is_finite() {
            return;
        }
        if !self.is_valid() {
            self.min = point;
            self.max = point;
        } else {
            self.min = self.min.min(point);
            self.max = self.max.max(point);
        }
    }

    /// Geometric center `(min + max) * 0.5`, or `Vec3::ZERO` if invalid.
    #[inline]
    pub fn center(&self) -> Vec3 {
        if self.is_valid() {
            (self.min + self.max) * 0.5
        } else {
            Vec3::ZERO
        }
    }

    /// Full axis-aligned extents `(max - min)` in meters, or `Vec3::ZERO` if invalid.
    #[inline]
    pub fn extents(&self) -> Vec3 {
        if self.is_valid() {
            self.max - self.min
        } else {
            Vec3::ZERO
        }
    }

    /// Half-extents `(max - min) * 0.5` in meters, or `Vec3::ZERO` if invalid.
    #[inline]
    pub fn half_extents(&self) -> Vec3 {
        self.extents() * 0.5
    }

    /// Bounding sphere radius around `center()`.
    #[inline]
    pub fn radius(&self) -> f32 {
        self.half_extents().length()
    }

    /// Returns `true` if both boxes are valid and overlap along all 3 axes.
    #[inline]
    pub fn intersects(&self, other: Self) -> bool {
        self.is_valid()
            && other.is_valid()
            && self.min.x <= other.max.x
            && self.max.x >= other.min.x
            && self.min.y <= other.max.y
            && self.max.y >= other.min.y
            && self.min.z <= other.max.z
            && self.max.z >= other.min.z
    }

    /// Expands `min` and `max` outward by `margin` (clamped non-negative per axis).
    #[inline]
    pub fn expand(&self, margin: Vec3) -> Self {
        if !self.is_valid() {
            return Self::EMPTY;
        }
        let m = margin.max(Vec3::ZERO);
        Self {
            min: self.min - m,
            max: self.max + m,
        }
    }

    /// Transforms this AABB by an affine transform `m` (exact tight enclosure of all 8 transformed corners,
    /// including rotations, non-uniform scaling, shears, and mirrored reflections).
    #[inline]
    pub fn transform(&self, m: Mat4) -> Self {
        if !self.is_valid() {
            return Self::EMPTY;
        }
        let center = self.center();
        let half = self.half_extents();
        let new_center = m.transform_point3(center);
        let col0 = m.x_axis.truncate().abs();
        let col1 = m.y_axis.truncate().abs();
        let col2 = m.z_axis.truncate().abs();
        let new_half = col0 * half.x + col1 * half.y + col2 * half.z;
        Self {
            min: new_center - new_half,
            max: new_center + new_half,
        }
    }
}
