//! Modular Native Metal 3.1 GPU pass encoders: IBL/LUT bake, shadows, depth-velocity + skin-mask
//! prepass, screen-space Hi-Z/GTAO/SSR/SSS, forward PBR + 9-class compositional materials, and
//! post-FX (TAA, Bloom, DoF, Post-Tonemap).

pub mod forward;
pub mod ibl_bake;
pub mod post_fx;
pub mod prepass;
pub mod screen_space;
pub mod shadow;

use std::ptr::NonNull;

use primat_gpu::metal_sys::objc2::rc::Retained;
use primat_gpu::metal_sys::objc2::runtime::ProtocolObject;
use primat_gpu::metal_sys::objc2_metal::{
    MTLBuffer, MTLCullMode, MTLIndexType, MTLPrimitiveType, MTLRenderCommandEncoder, MTLViewport,
    MTLWinding,
};
use primat_gpu::{Extent2D, FrameTransaction, GpuError, MetalGpu, TextureId};

use crate::abi::{GpuLight, GpuShadowCascade};
use crate::mesh_cache::MeshIndexType;
use crate::plan::FramePlan3d;

pub use forward::{encode_forward_pass, encode_transparent_pass};
pub use ibl_bake::{bake_custom_environment, bake_studio_environment_assets};
pub use post_fx::{encode_bloom_passes, encode_dof_passes, encode_post_tonemap_pass, encode_taa_pass};
pub use prepass::{encode_depth_velocity_pass, encode_skin_mask_pass};
pub use screen_space::{
    encode_gtao_and_contact_shadows, encode_hiz_pyramid, encode_ssr_pass,
    encode_sss_separable_passes,
};
pub use shadow::encode_shadow_passes;

/// Per-view transient lighting, shadow cascade, and culled light-index slices allocated from
/// the active `FrameTransaction`'s staging ring.
pub struct ViewTransientBuffers {
    pub lights_buf: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub lights_offset: usize,
    pub shadows_buf: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub shadows_offset: usize,
    pub light_indices_buf: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub light_indices_offset: usize,
}

/// Stages per-view transient `gpu_lights`, `shadow_cascades`, and `light_indices` into `tx.slot()`.
pub fn stage_view_transient_buffers(
    gpu: &mut MetalGpu,
    tx: &FrameTransaction,
    plan: &FramePlan3d,
) -> Result<ViewTransientBuffers, GpuError> {
    let slot = tx.slot();
    let dummy_light = [GpuLight::default()];
    let lights_slice = if plan.packed_lights.gpu_lights.is_empty() {
        &dummy_light[..]
    } else {
        &plan.packed_lights.gpu_lights[..]
    };
    let (lights_buf, lights_offset) =
        gpu.stage_bytes(slot, bytemuck::cast_slice(lights_slice), 16)?;

    let dummy_cascade = [GpuShadowCascade::default()];
    let cascades_slice = if plan.packed_lights.shadow_cascades.is_empty() {
        &dummy_cascade[..]
    } else {
        &plan.packed_lights.shadow_cascades[..]
    };
    let (shadows_buf, shadows_offset) =
        gpu.stage_bytes(slot, bytemuck::cast_slice(cascades_slice), 16)?;

    let dummy_idx = [0u32];
    let idx_slice = if plan.light_indices.is_empty() {
        &dummy_idx[..]
    } else {
        &plan.light_indices[..]
    };
    let (light_indices_buf, light_indices_offset) =
        gpu.stage_bytes(slot, bytemuck::cast_slice(idx_slice), 16)?;

    Ok(ViewTransientBuffers {
        lights_buf,
        lights_offset,
        shadows_buf,
        shadows_offset,
        light_indices_buf,
        light_indices_offset,
    })
}

#[inline]
pub(super) fn mark_tx_texture(gpu: &MetalGpu, id: TextureId) {
    gpu.registry().record_texture_access_in_ring(id, gpu.ring());
}

#[inline]
pub(super) fn ceil_div(a: usize, b: usize) -> usize {
    a.div_ceil(b).max(1)
}

#[inline]
pub(super) fn bytes_ptr<T>(val: &T) -> NonNull<std::ffi::c_void> {
    NonNull::from(val).cast()
}

#[inline]
pub(super) fn set_viewport_extent(enc: &ProtocolObject<dyn MTLRenderCommandEncoder>, extent: Extent2D) {
    enc.setViewport(MTLViewport {
        originX: 0.0,
        originY: 0.0,
        width: extent.width.max(1) as f64,
        height: extent.height.max(1) as f64,
        znear: 0.0,
        zfar: 1.0,
    });
}

#[inline]
pub(super) fn set_cull_and_winding(
    enc: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    double_sided: bool,
    mirrored_winding: bool,
) {
    enc.setFrontFacingWinding(if mirrored_winding {
        MTLWinding::Clockwise
    } else {
        MTLWinding::CounterClockwise
    });
    enc.setCullMode(if double_sided {
        MTLCullMode::None
    } else {
        MTLCullMode::Back
    });
}

#[inline]
pub(super) unsafe fn draw_indexed_mesh(
    enc: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    index_count: u32,
    index_type: MeshIndexType,
    ib_mtl: &ProtocolObject<dyn MTLBuffer>,
) {
    let mtl_idx_type = match index_type {
        MeshIndexType::U16 => MTLIndexType::UInt16,
        MeshIndexType::U32 => MTLIndexType::UInt32,
    };
    unsafe {
        enc.drawIndexedPrimitives_indexCount_indexType_indexBuffer_indexBufferOffset(
            MTLPrimitiveType::Triangle,
            index_count as usize,
            mtl_idx_type,
            ib_mtl,
            0,
        );
    }
}
