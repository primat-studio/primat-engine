//! Mesh index buffers, surface/fiber attribute streams, and mesh creation/update payloads (§2, §3, §5.4).

use glam::Vec3;

use super::{Aabb3, MeshId};

/// Triangle index buffer payload supporting compact 16-bit and full 32-bit indices (§2).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IndexData {
    U16(Vec<u16>),
    U32(Vec<u32>),
}

impl Default for IndexData {
    fn default() -> Self {
        Self::U32(Vec::new())
    }
}

impl IndexData {
    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::U16(v) => v.len(),
            Self::U32(v) => v.len(),
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn triangle_count(&self) -> usize {
        self.len() / 3
    }

    #[inline]
    pub fn is_u16(&self) -> bool {
        matches!(self, Self::U16(_))
    }

    #[inline]
    pub fn byte_len(&self) -> usize {
        match self {
            Self::U16(v) => v.len() * std::mem::size_of::<u16>(),
            Self::U32(v) => v.len() * std::mem::size_of::<u32>(),
        }
    }

    #[inline]
    pub fn max_index(&self) -> Option<u32> {
        match self {
            Self::U16(v) => v.iter().copied().max().map(u32::from),
            Self::U32(v) => v.iter().copied().max(),
        }
    }
}

/// Explicit per-vertex layered surface & micro-detail attribute stream (§2).
///
/// Used by `LayeredSurface`, `WetSurface`, and compositional (`ComposableTissue`, `MineralizedWetSurface`) materials.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SurfaceAttributes {
    /// Rest-pose / reference 3D surface positions in meters (for deformation-invariant procedural micro-detail).
    pub reference_pos: Vec<[f32; 3]>,
    /// Signed mechanical surface strain per vertex (`[-0.65..0.65]`).
    pub strain: Vec<f32>,
    /// Explicitly indicates whether `reference_pos` contains valid reference-space coordinates.
    pub has_reference_pos: bool,
    /// Per-vertex 4-channel surface layer weights
    /// (e.g. `[subsurface_scatter, secondary_layer, translucency_thickness, micro_roughness_mask]`).
    pub layer_masks: Vec<[f32; 4]>,
    /// Auxiliary 2-channel surface region coordinates.
    pub region_uv: Vec<[f32; 2]>,
}

impl SurfaceAttributes {
    /// Creates a typed neutral default stream matching `vertex_count` vertices (§2).
    pub fn default_for_vertex_count(vertex_count: usize) -> Self {
        Self {
            reference_pos: vec![[0.0, 0.0, 0.0]; vertex_count],
            strain: vec![0.0; vertex_count],
            has_reference_pos: false,
            layer_masks: vec![[0.0, 0.0, 0.0, 0.0]; vertex_count],
            region_uv: vec![[0.0, 0.0]; vertex_count],
        }
    }

    /// Packs `(reference_pos.xyz, strain)` into GPU-upload-friendly `float4` elements.
    pub fn packed_reference_pos_strain(&self) -> Vec<[f32; 4]> {
        let len = self.reference_pos.len().max(self.strain.len());
        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            let p = self
                .reference_pos
                .get(i)
                .copied()
                .unwrap_or([0.0, 0.0, 0.0]);
            let s = self.strain.get(i).copied().unwrap_or(0.0);
            out.push([p[0], p[1], p[2], s]);
        }
        out
    }

    /// Validates that every populated attribute array matches `vertex_count` (and `reference_pos` is populated when `has_reference_pos`).
    pub fn validate_len(&self, vertex_count: usize) -> bool {
        let ref_ok = if self.has_reference_pos {
            self.reference_pos.len() == vertex_count
        } else {
            self.reference_pos.is_empty() || self.reference_pos.len() == vertex_count
        };
        let strain_ok = self.strain.is_empty() || self.strain.len() == vertex_count;
        let masks_ok = self.layer_masks.is_empty() || self.layer_masks.len() == vertex_count;
        let region_ok = self.region_uv.is_empty() || self.region_uv.len() == vertex_count;
        ref_ok && strain_ok && masks_ok && region_ok
    }
}

/// Distance-adaptive cylindrical strand LoD and shadow-casting profile for `FiberAttributes`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum FiberLodProfile {
    /// Fixed-width ribbon strip (`tag = 0`).
    #[default]
    Ribbon = 0,
    /// Dense long-strand canopy (`tag = 10`, casts shadows, optical-density-preserving LoD).
    DenseCanopy = 10,
    /// Short structural bristles / fine fibers (`tag = 11`, casts shadows, high silhouette retention).
    StructuralBristle = 11,
    /// Sparse short surface fibers (`tag = 12`, non-shadow-casting).
    SparseSurface = 12,
    /// Microscopic grazing surface fuzz (`tag = 13`, non-shadow-casting, skipped in opaque core/depth prepass).
    MicroFuzz = 13,
}

impl FiberLodProfile {
    #[inline]
    pub fn encode_with_seed(self, seed_01: f32) -> f32 {
        (self as u8 as f32) + seed_01.clamp(0.001, 0.999)
    }
}

/// Explicit fiber / hair ribbon attribute stream replacing legacy overloaded tangent channels (§2, §5.4).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct FiberAttributes {
    /// `xyz = unit strand tangent`, `w = signed physical half-width in meters (or vellus flag)`.
    pub tangent_width: Vec<[f32; 4]>,
    /// `(u_across, v_along)` ribbon parameterization.
    pub across_along_uv: Vec<[f32; 2]>,
    /// `(canopy_ao, tier_tag + strand_seed)`.
    pub canopy_ao_tier_seed: Vec<[f32; 2]>,
    /// Linear per-vertex fiber pigment RGBA.
    pub pigment_rgba: Vec<[f32; 4]>,
}

impl FiberAttributes {
    /// Creates a typed neutral default fiber stream matching `vertex_count` vertices (§2).
    pub fn default_for_vertex_count(vertex_count: usize) -> Self {
        Self {
            tangent_width: vec![[0.0, -1.0, 0.0, 0.0005]; vertex_count],
            across_along_uv: vec![[0.5, 0.0]; vertex_count],
            canopy_ao_tier_seed: vec![[1.0, 0.0]; vertex_count],
            pigment_rgba: vec![[1.0, 1.0, 1.0, 1.0]; vertex_count],
        }
    }

    /// Validates that `tangent_width` and any populated optional fiber streams match `vertex_count`.
    pub fn validate_len(&self, vertex_count: usize) -> bool {
        let tw_ok = self.tangent_width.len() == vertex_count;
        let uv_ok = self.across_along_uv.is_empty() || self.across_along_uv.len() == vertex_count;
        let ao_ok =
            self.canopy_ao_tier_seed.is_empty() || self.canopy_ao_tier_seed.len() == vertex_count;
        let pigment_ok = self.pigment_rgba.is_empty() || self.pigment_rgba.len() == vertex_count;
        tw_ok && uv_ok && ao_ok && pigment_ok
    }
}

/// Clean geometric and optional semantic vertex streams for a 3D mesh (§2).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct VertexStreams {
    /// Vertex positions in right-handed Y-up meters.
    pub positions: Vec<[f32; 3]>,
    /// Unit geometric surface normals.
    pub normals: Vec<[f32; 3]>,
    /// ALWAYS genuine orthonormal geometric tangent + handedness (`w = +1.0` or `-1.0`).
    pub tangents: Vec<[f32; 4]>,
    /// Primary UV coordinates (top-left origin).
    pub uv0: Vec<[f32; 2]>,
    /// Secondary UV coordinates.
    pub uv1: Vec<[f32; 2]>,
    /// Linear RGBA per-vertex color.
    pub color0: Vec<[f32; 4]>,
    /// Optional explicit layered / compositional surface attributes.
    pub surface_attrs: Option<SurfaceAttributes>,
    /// Optional explicit hair / fiber strand attributes.
    pub fiber_attrs: Option<FiberAttributes>,
}

impl VertexStreams {
    #[inline]
    pub fn vertex_count(&self) -> usize {
        self.positions.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }

    /// Structural stream validity: non-empty positions, matching normals, optional arrays either
    /// empty or exact `vertex_count`, and valid optional `surface_attrs` / `fiber_attrs`.
    pub fn is_valid(&self) -> bool {
        let n = self.positions.len();
        if n == 0 || self.normals.len() != n {
            return false;
        }
        if !self.tangents.is_empty() && self.tangents.len() != n {
            return false;
        }
        if !self.uv0.is_empty() && self.uv0.len() != n {
            return false;
        }
        if !self.uv1.is_empty() && self.uv1.len() != n {
            return false;
        }
        if !self.color0.is_empty() && self.color0.len() != n {
            return false;
        }
        if let Some(surface) = &self.surface_attrs
            && !surface.validate_len(n)
        {
            return false;
        }
        if let Some(fiber) = &self.fiber_attrs
            && !fiber.validate_len(n)
        {
            return false;
        }
        true
    }

    /// Verifies that every provided geometric tangent has finite near-unit `xyz` and handedness `w = ±1.0`.
    pub fn validate_tangents(&self) -> bool {
        if self.tangents.is_empty() {
            return true;
        }
        if self.tangents.len() != self.positions.len() {
            return false;
        }
        self.tangents.iter().all(|t| {
            let v = Vec3::new(t[0], t[1], t[2]);
            let len_sq = v.length_squared();
            v.is_finite()
                && t[3].is_finite()
                && (0.81..=1.21).contains(&len_sq)
                && (t[3].abs() - 1.0).abs() <= 1e-3
        })
    }

    /// Computes a tight local-space AABB from `self.positions`.
    pub fn compute_bounds(&self) -> Aabb3 {
        Aabb3::from_positions(&self.positions)
    }
}

/// Full mesh creation / topology replacement payload (§2, §3).
///
/// `topology_revision` MUST bump whenever index values or stream layout change even if counts remain equal.
#[derive(Debug, Clone, PartialEq)]
pub struct MeshCreate {
    pub mesh_id: MeshId,
    pub topology_revision: u64,
    pub vertex_revision: u64,
    pub streams: VertexStreams,
    pub indices: IndexData,
    pub bounds: Aabb3,
}

impl MeshCreate {
    /// Validates stream consistency, non-empty triangle indices, and in-bounds vertex indices.
    pub fn is_valid(&self) -> bool {
        if !self.streams.is_valid()
            || self.indices.is_empty()
            || !self.indices.len().is_multiple_of(3)
        {
            return false;
        }
        self.indices
            .max_index()
            .is_some_and(|max_i| (max_i as usize) < self.streams.vertex_count())
    }

    /// Returns `self.bounds` if valid, otherwise computes a tight AABB from `self.streams.positions`.
    pub fn effective_bounds(&self) -> Aabb3 {
        if self.bounds.is_valid() {
            self.bounds
        } else {
            self.streams.compute_bounds()
        }
    }
}

/// Incremental dynamic vertex-attribute update preserving existing static buffers and topology (§2, §3).
#[derive(Debug, Clone, PartialEq)]
pub struct MeshUpdate {
    pub mesh_id: MeshId,
    pub topology_revision: u64,
    pub vertex_revision: u64,
    pub positions: Option<Vec<[f32; 3]>>,
    pub normals: Option<Vec<[f32; 3]>>,
    pub tangents: Option<Vec<[f32; 4]>>,
    pub color0: Option<Vec<[f32; 4]>>,
    pub uv1: Option<Vec<[f32; 2]>>,
    pub surface_attrs: Option<SurfaceAttributes>,
    pub fiber_attrs: Option<FiberAttributes>,
    pub bounds: Aabb3,
}

impl MeshUpdate {
    /// Returns `true` if no vertex streams are attached to this update.
    pub fn is_empty(&self) -> bool {
        self.positions.is_none()
            && self.normals.is_none()
            && self.tangents.is_none()
            && self.color0.is_none()
            && self.uv1.is_none()
            && self.surface_attrs.is_none()
            && self.fiber_attrs.is_none()
    }

    /// Validates that every present dynamic stream matches the existing mesh `vertex_count`.
    pub fn validate_against_vertex_count(&self, vertex_count: usize) -> bool {
        if vertex_count == 0 {
            return false;
        }
        if let Some(p) = &self.positions
            && p.len() != vertex_count
        {
            return false;
        }
        if let Some(n) = &self.normals
            && n.len() != vertex_count
        {
            return false;
        }
        if let Some(t) = &self.tangents
            && t.len() != vertex_count
        {
            return false;
        }
        if let Some(c) = &self.color0
            && c.len() != vertex_count
        {
            return false;
        }
        if let Some(uv) = &self.uv1
            && uv.len() != vertex_count
        {
            return false;
        }
        if let Some(surface) = &self.surface_attrs
            && !surface.validate_len(vertex_count)
        {
            return false;
        }
        if let Some(fiber) = &self.fiber_attrs
            && !fiber.validate_len(vertex_count)
        {
            return false;
        }
        true
    }
}
