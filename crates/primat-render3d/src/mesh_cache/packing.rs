//! Pure CPU vertex stream packing (`GpuBaseVertex` + optional `GpuAuxVertex`) and zero-clone
//! in-place incremental `MeshUpdate` application (§2, §4.1).

use glam::Vec3;
use primat_view3d::{MeshUpdate, VertexStreams};

use crate::abi::{GpuAuxVertex, GpuBaseVertex};

/// Index element size for an indexed mesh draw.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MeshIndexType {
    U16,
    U32,
}

/// CPU-packed vertex buffers produced from `VertexStreams`.
#[derive(Debug, Clone)]
pub struct PackedMeshStreams {
    pub base: Vec<GpuBaseVertex>,
    pub aux: Option<Vec<GpuAuxVertex>>,
}

/// Packs clean `primat-view3d` `VertexStreams` into 80-byte `GpuBaseVertex` + optional 32-byte `GpuAuxVertex`.
///
/// Exact semantic mapping matching `shaders/forward.metal` and `shaders/glsl/`:
/// - `SurfaceAttributes`:
///   - `aux.attr0 = [reference_pos.xyz, encoded_strain_w]` (`w = 1.5 + clamp(strain, -0.65, 0.65)` when `has_reference_pos`, else `0.0`)
///   - `base.color0` takes `layer_masks` when populated, else `streams.color0`
///   - `base.uv1` takes `region_uv` when populated, else `streams.uv1`
/// - `FiberAttributes`:
///   - `aux.attr0 = tangent_width` (`xyz = strand tangent, w = signed half-width`)
///   - `base.uv0` takes `across_along_uv` when populated, else `streams.uv0`
///   - `base.uv1` takes `canopy_ao_tier_seed` when populated, else `streams.uv1`
///   - `base.color0` takes `pigment_rgba` when populated, else `streams.color0`
///   - `aux.attr1 = [uv0.x, uv0.y, uv1.x, uv1.y]`
pub fn pack_vertex_streams(streams: &VertexStreams) -> PackedMeshStreams {
    let n = streams.vertex_count();
    let mut base = Vec::with_capacity(n);

    let surface = streams.surface_attrs.as_ref();
    let fiber = streams.fiber_attrs.as_ref();
    let has_aux = surface.is_some() || fiber.is_some();
    let mut aux = if has_aux {
        Some(Vec::with_capacity(n))
    } else {
        None
    };

    for i in 0..n {
        let p = streams.positions[i];
        let nrm = streams.normals[i];
        let tang = streams
            .tangents
            .get(i)
            .copied()
            .unwrap_or_else(|| fallback_orthonormal_tangent(nrm));

        let mut color0 = streams
            .color0
            .get(i)
            .copied()
            .unwrap_or([1.0, 1.0, 1.0, 1.0]);
        let mut uv0 = streams.uv0.get(i).copied().unwrap_or([0.0, 0.0]);
        let mut uv1 = streams.uv1.get(i).copied().unwrap_or([0.0, 0.0]);

        if let Some(s) = surface {
            if let Some(&m) = s.layer_masks.get(i) {
                color0 = m;
            }
            if let Some(&z) = s.region_uv.get(i) {
                uv1 = z;
            }
        }
        if let Some(f) = fiber {
            if let Some(&u) = f.across_along_uv.get(i) {
                uv0 = u;
            }
            if let Some(&z) = f.canopy_ao_tier_seed.get(i) {
                uv1 = z;
            }
            if let Some(&c) = f.pigment_rgba.get(i) {
                color0 = c;
            }
        }

        base.push(GpuBaseVertex {
            pos_pad: [p[0], p[1], p[2], 1.0],
            normal_pad: [nrm[0], nrm[1], nrm[2], 0.0],
            tangent_w: tang,
            color0,
            uv0,
            uv1,
        });

        if let Some(aux_vec) = aux.as_mut() {
            if let Some(f) = fiber {
                let tw = f
                    .tangent_width
                    .get(i)
                    .copied()
                    .unwrap_or([0.0, -1.0, 0.0, 0.0]);
                aux_vec.push(GpuAuxVertex {
                    attr0: tw,
                    attr1: [uv0[0], uv0[1], uv1[0], uv1[1]],
                });
            } else if let Some(s) = surface {
                let attr0 = if s.has_reference_pos {
                    let cp = s.reference_pos.get(i).copied().unwrap_or(p);
                    let w = match s.strain.get(i).copied() {
                        Some(st) => 1.5 + st.clamp(-0.65, 0.65),
                        None => 1.0,
                    };
                    [cp[0], cp[1], cp[2], w]
                } else {
                    [0.0, 0.0, 0.0, 0.0]
                };
                aux_vec.push(GpuAuxVertex {
                    attr0,
                    attr1: color0,
                });
            }
        }
    }

    PackedMeshStreams { base, aux }
}

/// Applies an incremental `MeshUpdate` directly onto cached `base`/`aux` vertex arrays without
/// cloning or touching static index data. Returns `(base_modified, aux_modified)`.
pub fn apply_mesh_update_in_place(
    base: &mut [GpuBaseVertex],
    aux: &mut Option<Vec<GpuAuxVertex>>,
    upd: &MeshUpdate,
) -> (bool, bool) {
    let n = base.len();
    let mut base_dirty = false;
    let mut aux_dirty = false;

    if let (Some(positions), Some(normals), Some(tangents)) = (
        upd.positions.as_ref(),
        upd.normals.as_ref(),
        upd.tangents.as_ref(),
    ) {
        let len = n.min(positions.len()).min(normals.len()).min(tangents.len());
        for i in 0..len {
            let v = &mut base[i];
            let p = positions[i];
            let nrm = normals[i];
            v.pos_pad = [p[0], p[1], p[2], 1.0];
            v.normal_pad = [nrm[0], nrm[1], nrm[2], 0.0];
            v.tangent_w = tangents[i];
        }
        base_dirty = true;
    } else {
        if let Some(positions) = &upd.positions {
            for (v, &p) in base.iter_mut().zip(positions.iter()) {
                v.pos_pad = [p[0], p[1], p[2], 1.0];
            }
            base_dirty = true;
        }
        if let Some(normals) = &upd.normals {
            for (v, &nrm) in base.iter_mut().zip(normals.iter()) {
                v.normal_pad = [nrm[0], nrm[1], nrm[2], 0.0];
            }
            base_dirty = true;
        }
        if let Some(tangents) = &upd.tangents {
            for (v, &t) in base.iter_mut().zip(tangents.iter()) {
                v.tangent_w = t;
            }
            base_dirty = true;
        }
    }
    if let Some(colors) = &upd.color0 {
        for (v, &c) in base.iter_mut().zip(colors.iter()) {
            v.color0 = c;
        }
        base_dirty = true;
    }
    if let Some(uv1s) = &upd.uv1 {
        for (v, &u) in base.iter_mut().zip(uv1s.iter()) {
            v.uv1 = u;
        }
        base_dirty = true;
    }

    if let Some(s) = &upd.surface_attrs {
        if !s.layer_masks.is_empty() {
            for (v, &m) in base.iter_mut().zip(s.layer_masks.iter()) {
                v.color0 = m;
            }
            base_dirty = true;
        }
        if !s.region_uv.is_empty() {
            for (v, &z) in base.iter_mut().zip(s.region_uv.iter()) {
                v.uv1 = z;
            }
            base_dirty = true;
        }
        let aux_vec = aux.get_or_insert_with(|| vec![GpuAuxVertex::default(); n]);
        if aux_vec.len() != n {
            aux_vec.resize(n, GpuAuxVertex::default());
        }
        for i in 0..n {
            let attr0 = if s.has_reference_pos {
                let cp = s
                    .reference_pos
                    .get(i)
                    .copied()
                    .unwrap_or([base[i].pos_pad[0], base[i].pos_pad[1], base[i].pos_pad[2]]);
                let w = match s.strain.get(i).copied() {
                    Some(st) => 1.5 + st.clamp(-0.65, 0.65),
                    None => 1.0,
                };
                [cp[0], cp[1], cp[2], w]
            } else {
                [0.0, 0.0, 0.0, 0.0]
            };
            aux_vec[i].attr0 = attr0;
            aux_vec[i].attr1 = base[i].color0;
        }
        aux_dirty = true;
    }

    if let Some(f) = &upd.fiber_attrs {
        if !f.across_along_uv.is_empty() {
            for (v, &u) in base.iter_mut().zip(f.across_along_uv.iter()) {
                v.uv0 = u;
            }
            base_dirty = true;
        }
        if !f.canopy_ao_tier_seed.is_empty() {
            for (v, &z) in base.iter_mut().zip(f.canopy_ao_tier_seed.iter()) {
                v.uv1 = z;
            }
            base_dirty = true;
        }
        if !f.pigment_rgba.is_empty() {
            for (v, &c) in base.iter_mut().zip(f.pigment_rgba.iter()) {
                v.color0 = c;
            }
            base_dirty = true;
        }
        let aux_vec = aux.get_or_insert_with(|| vec![GpuAuxVertex::default(); n]);
        if aux_vec.len() != n {
            aux_vec.resize(n, GpuAuxVertex::default());
        }
        for i in 0..n {
            let tw = f
                .tangent_width
                .get(i)
                .copied()
                .unwrap_or([0.0, -1.0, 0.0, 0.0]);
            aux_vec[i].attr0 = tw;
            aux_vec[i].attr1 = [
                base[i].uv0[0],
                base[i].uv0[1],
                base[i].uv1[0],
                base[i].uv1[1],
            ];
        }
        aux_dirty = true;
    }

    (base_dirty, aux_dirty)
}

#[inline]
fn fallback_orthonormal_tangent(n_arr: [f32; 3]) -> [f32; 4] {
    let n = Vec3::from_array(n_arr).normalize_or(Vec3::Y);
    let s = if n.z >= 0.0 { 1.0 } else { -1.0 };
    let a = -1.0 / (s + n.z);
    let b = n.x * n.y * a;
    let t = Vec3::new(1.0 + s * n.x * n.x * a, s * b, -s * n.x).normalize_or(Vec3::X);
    [t.x, t.y, t.z, 1.0]
}

#[cfg(test)]
mod tests {
    use super::*;
    use primat_view3d::{Aabb3, FiberAttributes, MeshId, SurfaceAttributes};

    #[test]
    fn vertex_stream_packing_and_in_place_update_preserve_static_channels() {
        let streams = VertexStreams {
            positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            normals: vec![[0.0, 0.0, 1.0]; 3],
            tangents: vec![[1.0, 0.0, 0.0, 1.0]; 3],
            uv0: vec![[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]],
            uv1: vec![[0.0, 0.0]; 3],
            color0: vec![[1.0, 1.0, 1.0, 1.0]; 3],
            surface_attrs: Some(SurfaceAttributes {
                reference_pos: vec![[0.1, 0.2, 0.3]; 3],
                strain: vec![0.2, -0.1, 0.0],
                has_reference_pos: true,
                layer_masks: vec![[0.4, 0.5, 0.6, 0.7]; 3],
                region_uv: vec![[0.25, 0.75]; 3],
            }),
            fiber_attrs: None,
        };
        let mut packed = pack_vertex_streams(&streams);
        assert_eq!(packed.base.len(), 3);
        let aux = packed.aux.as_ref().unwrap();
        assert!((aux[0].attr0[3] - 1.7).abs() < 1e-5);
        assert!((aux[1].attr0[3] - 1.4).abs() < 1e-5);
        assert_eq!(packed.base[0].color0, [0.4, 0.5, 0.6, 0.7]);
        assert_eq!(packed.base[0].uv1, [0.25, 0.75]);

        // Incremental position-only update must preserve uv0, tangents, color0, and aux!
        let upd = MeshUpdate {
            mesh_id: MeshId(1),
            topology_revision: 1,
            vertex_revision: 2,
            positions: Some(vec![[2.0, 0.0, 0.0], [3.0, 0.0, 0.0], [2.0, 1.0, 0.0]]),
            normals: None,
            tangents: None,
            color0: None,
            uv1: None,
            surface_attrs: None,
            fiber_attrs: None,
            bounds: Aabb3::EMPTY,
        };
        let (b_dirty, a_dirty) =
            apply_mesh_update_in_place(&mut packed.base, &mut packed.aux, &upd);
        assert!(b_dirty);
        assert!(!a_dirty);
        assert_eq!(packed.base[0].pos_pad, [2.0, 0.0, 0.0, 1.0]);
        assert_eq!(packed.base[0].uv0, [0.1, 0.2]);
        assert_eq!(packed.base[0].color0, [0.4, 0.5, 0.6, 0.7]);

        // Fiber stream packing check
        let fiber_streams = VertexStreams {
            positions: vec![[0.0; 3]; 2],
            normals: vec![[0.0, 0.0, 1.0]; 2],
            tangents: vec![],
            uv0: vec![],
            uv1: vec![],
            color0: vec![],
            surface_attrs: None,
            fiber_attrs: Some(FiberAttributes {
                tangent_width: vec![[0.0, -1.0, 0.0, 0.001]; 2],
                across_along_uv: vec![[0.2, 0.8]; 2],
                canopy_ao_tier_seed: vec![[0.9, 2.35]; 2],
                pigment_rgba: vec![[0.3, 0.2, 0.1, 1.0]; 2],
            }),
        };
        let fp = pack_vertex_streams(&fiber_streams);
        assert_eq!(fp.base[0].uv0, [0.2, 0.8]);
        assert_eq!(fp.base[0].uv1, [0.9, 2.35]);
        assert_eq!(fp.base[0].color0, [0.3, 0.2, 0.1, 1.0]);
        assert_eq!(fp.aux.unwrap()[0].attr0, [0.0, -1.0, 0.0, 0.001]);
    }
}
