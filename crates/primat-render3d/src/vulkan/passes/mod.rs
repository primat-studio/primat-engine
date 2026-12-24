//! Modular Vulkan 1.4 GPU pass encoders: IBL/LUT bake, shadows, depth-velocity + skin-mask
//! prepass, screen-space Hi-Z/GTAO/SSR/SSS, forward PBR + 9-class compositional materials, and
//! post-FX (TAA, Bloom, DoF, Post-Tonemap).

pub mod forward;
pub mod ibl_bake;
pub mod post_fx;
pub mod prepass;
pub mod screen_space;
pub mod shadow;

use primat_gpu::vulkan_sys::{ash, vk};
use primat_gpu::{BufferId, Extent2D, FrameTransaction, GpuError, TextureId, VulkanGpu};

use crate::abi::{FrameUniforms, GpuLight, GpuShadowCascade, PartUniforms};
use crate::environment::EnvironmentAssets;
use crate::mesh_cache::MeshIndexType;
use crate::plan::FramePlan3d;
use crate::vulkan::descriptors::VulkanDescriptors;

pub use forward::{encode_forward_pass, encode_transparent_pass};
pub use ibl_bake::{bake_custom_environment, bake_studio_environment_assets};
pub use post_fx::{
    encode_bloom_passes, encode_dof_passes, encode_post_tonemap_pass, encode_taa_pass,
};
pub use prepass::{encode_depth_velocity_pass, encode_skin_mask_pass};
pub use screen_space::{
    encode_gtao_and_contact_shadows, encode_hiz_pyramid, encode_ssr_pass,
    encode_sss_separable_passes,
};
pub use shadow::encode_shadow_passes;

pub const STAGE_ALIGN: usize = 256;

/// Per-view transient UBO + SSBO slices allocated from the active `FrameTransaction`'s staging ring.
pub struct ViewTransientBuffers {
    pub frame_buf: vk::Buffer,
    pub frame_offset: u64,
    pub frame_size: u64,
    pub lights_buf: vk::Buffer,
    pub lights_offset: u64,
    pub lights_size: u64,
    pub shadows_buf: vk::Buffer,
    pub shadows_offset: u64,
    pub shadows_size: u64,
    pub light_indices_buf: vk::Buffer,
    pub light_indices_offset: u64,
    pub light_indices_size: u64,
}

pub fn stage_view_transient_buffers(
    gpu: &mut VulkanGpu,
    tx: &FrameTransaction,
    plan: &FramePlan3d,
) -> Result<ViewTransientBuffers, GpuError> {
    let slot = tx.slot();
    let frame_bytes = bytemuck::bytes_of(&plan.frame_uniforms);
    let (frame_buf, frame_off) = gpu.stage_bytes(slot, frame_bytes, STAGE_ALIGN)?;

    let dummy_light = [GpuLight::default()];
    let lights_slice = if plan.packed_lights.gpu_lights.is_empty() {
        &dummy_light[..]
    } else {
        &plan.packed_lights.gpu_lights[..]
    };
    let lights_bytes: &[u8] = bytemuck::cast_slice(lights_slice);
    let (lights_buf, lights_off) = gpu.stage_bytes(slot, lights_bytes, STAGE_ALIGN)?;

    let dummy_cascade = [GpuShadowCascade::default()];
    let cascades_slice = if plan.packed_lights.shadow_cascades.is_empty() {
        &dummy_cascade[..]
    } else {
        &plan.packed_lights.shadow_cascades[..]
    };
    let shadows_bytes: &[u8] = bytemuck::cast_slice(cascades_slice);
    let (shadows_buf, shadows_off) = gpu.stage_bytes(slot, shadows_bytes, STAGE_ALIGN)?;

    let dummy_idx = [0u32];
    let idx_slice = if plan.light_indices.is_empty() {
        &dummy_idx[..]
    } else {
        &plan.light_indices[..]
    };
    let idx_bytes: &[u8] = bytemuck::cast_slice(idx_slice);
    let (light_indices_buf, idx_off) = gpu.stage_bytes(slot, idx_bytes, STAGE_ALIGN)?;

    Ok(ViewTransientBuffers {
        frame_buf,
        frame_offset: frame_off as u64,
        frame_size: std::mem::size_of::<FrameUniforms>() as u64,
        lights_buf,
        lights_offset: lights_off as u64,
        lights_size: lights_bytes.len() as u64,
        shadows_buf,
        shadows_offset: shadows_off as u64,
        shadows_size: shadows_bytes.len() as u64,
        light_indices_buf,
        light_indices_offset: idx_off as u64,
        light_indices_size: idx_bytes.len() as u64,
    })
}

#[inline]
pub(super) fn ceil_div_u32(a: u32, b: u32) -> u32 {
    a.div_ceil(b).max(1)
}

#[inline]
pub(super) fn mark_tx_texture(gpu: &VulkanGpu, id: TextureId) {
    gpu.registry().record_texture_access_in_ring(id, gpu.ring());
}

/// Sets a negative-height Vulkan 1.1+ viewport (`y = H, height = -H`) so `+Y`-up clip coordinates,
/// CCW front-face winding, `gl_FragCoord.xy`, `dFdy`, and fullscreen triangle UVs match Metal 1:1.
#[inline]
pub(super) fn set_flipped_viewport_and_scissor(
    device: &ash::Device,
    cmd_buf: vk::CommandBuffer,
    extent: Extent2D,
) {
    let w = extent.width.max(1);
    let h = extent.height.max(1);
    let vp = [vk::Viewport {
        x: 0.0,
        y: h as f32,
        width: w as f32,
        height: -(h as f32),
        min_depth: 0.0,
        max_depth: 1.0,
    }];
    let sc = [vk::Rect2D {
        offset: vk::Offset2D { x: 0, y: 0 },
        extent: vk::Extent2D {
            width: w,
            height: h,
        },
    }];
    unsafe {
        device.cmd_set_viewport(cmd_buf, 0, &vp);
        device.cmd_set_scissor(cmd_buf, 0, &sc);
    }
}

#[inline]
pub(super) unsafe fn draw_indexed_mesh_vk(
    device: &ash::Device,
    cmd_buf: vk::CommandBuffer,
    index_count: u32,
    index_type: MeshIndexType,
    ib: vk::Buffer,
) {
    let vk_idx = match index_type {
        MeshIndexType::U16 => vk::IndexType::UINT16,
        MeshIndexType::U32 => vk::IndexType::UINT32,
    };
    unsafe {
        device.cmd_bind_index_buffer(cmd_buf, ib, 0, vk_idx);
        device.cmd_draw_indexed(cmd_buf, index_count, 1, 0, 0, 0);
    }
}

/// Allocates and populates `Set 0` (`scene_set0_layout`) for raster passes.
#[allow(clippy::too_many_arguments)]
pub(super) fn allocate_scene_set0(
    gpu: &mut VulkanGpu,
    desc: &mut VulkanDescriptors,
    slot: usize,
    transient: &ViewTransientBuffers,
    tissue_mats_id: BufferId,
    env: &EnvironmentAssets,
    ibl_cube_tex: TextureId,
    shadow_map_tex: TextureId,
    screen_ao_tex: TextureId,
) -> Result<vk::DescriptorSet, GpuError> {
    let set0 = desc.allocate(slot, desc.scene_set0_layout)?;
    let tissue_buf = gpu.vk_buffer(tissue_mats_id)?;
    let ibl_view = gpu.vk_image_info(ibl_cube_tex)?.default_view;
    let dfg_view = gpu.vk_image_info(env.dfg_lut)?.default_view;
    let sss_view = gpu.vk_image_info(env.skin_sss_lut)?.default_view;
    let shadow_view = gpu.vk_image_info(shadow_map_tex)?.default_view;
    let ao_view = gpu.vk_image_info(screen_ao_tex)?.default_view;

    let b0 = [vk::DescriptorBufferInfo {
        buffer: transient.frame_buf,
        offset: transient.frame_offset,
        range: transient.frame_size,
    }];
    let b1 = [vk::DescriptorBufferInfo {
        buffer: transient.lights_buf,
        offset: transient.lights_offset,
        range: transient.lights_size,
    }];
    let b2 = [vk::DescriptorBufferInfo {
        buffer: transient.shadows_buf,
        offset: transient.shadows_offset,
        range: transient.shadows_size,
    }];
    let b3 = [vk::DescriptorBufferInfo {
        buffer: transient.light_indices_buf,
        offset: transient.light_indices_offset,
        range: transient.light_indices_size,
    }];
    let b4 = [vk::DescriptorBufferInfo {
        buffer: tissue_buf,
        offset: 0,
        range: vk::WHOLE_SIZE,
    }];

    let ro = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
    let i5 = [vk::DescriptorImageInfo {
        sampler: vk::Sampler::null(),
        image_view: ibl_view,
        image_layout: ro,
    }];
    let i6 = [vk::DescriptorImageInfo {
        sampler: vk::Sampler::null(),
        image_view: dfg_view,
        image_layout: ro,
    }];
    let i7 = [vk::DescriptorImageInfo {
        sampler: vk::Sampler::null(),
        image_view: sss_view,
        image_layout: ro,
    }];
    let i8 = [vk::DescriptorImageInfo {
        sampler: vk::Sampler::null(),
        image_view: shadow_view,
        image_layout: ro,
    }];
    let i9 = [vk::DescriptorImageInfo {
        sampler: vk::Sampler::null(),
        image_view: ao_view,
        image_layout: ro,
    }];
    let s10 = [vk::DescriptorImageInfo {
        sampler: gpu.linear_clamp_sampler(),
        image_view: vk::ImageView::null(),
        image_layout: vk::ImageLayout::UNDEFINED,
    }];
    let s11 = [vk::DescriptorImageInfo {
        sampler: gpu.linear_repeat_sampler(),
        image_view: vk::ImageView::null(),
        image_layout: vk::ImageLayout::UNDEFINED,
    }];
    let s12 = [vk::DescriptorImageInfo {
        sampler: desc.shadow_cmp_ge_sampler,
        image_view: vk::ImageView::null(),
        image_layout: vk::ImageLayout::UNDEFINED,
    }];

    let writes = [
        w_buf(set0, 0, vk::DescriptorType::UNIFORM_BUFFER, &b0),
        w_buf(set0, 1, vk::DescriptorType::STORAGE_BUFFER, &b1),
        w_buf(set0, 2, vk::DescriptorType::STORAGE_BUFFER, &b2),
        w_buf(set0, 3, vk::DescriptorType::STORAGE_BUFFER, &b3),
        w_buf(set0, 4, vk::DescriptorType::STORAGE_BUFFER, &b4),
        w_img(set0, 5, vk::DescriptorType::SAMPLED_IMAGE, &i5),
        w_img(set0, 6, vk::DescriptorType::SAMPLED_IMAGE, &i6),
        w_img(set0, 7, vk::DescriptorType::SAMPLED_IMAGE, &i7),
        w_img(set0, 8, vk::DescriptorType::SAMPLED_IMAGE, &i8),
        w_img(set0, 9, vk::DescriptorType::SAMPLED_IMAGE, &i9),
        w_img(set0, 10, vk::DescriptorType::SAMPLER, &s10),
        w_img(set0, 11, vk::DescriptorType::SAMPLER, &s11),
        w_img(set0, 12, vk::DescriptorType::SAMPLER, &s12),
    ];
    unsafe {
        gpu.vk_device().update_descriptor_sets(&writes, &[]);
    }
    Ok(set0)
}

/// Allocates and populates per-draw `Set 1` (`scene_set1_layout`).
#[allow(clippy::too_many_arguments)]
pub(super) fn allocate_scene_set1(
    gpu: &mut VulkanGpu,
    desc: &mut VulkanDescriptors,
    slot: usize,
    part: &PartUniforms,
    base_vb: vk::Buffer,
    aux_vb: vk::Buffer,
    prev_vb: vk::Buffer,
    mat_buf: vk::Buffer,
    albedo_view: vk::ImageView,
    normal_view: vk::ImageView,
    orm_view: vk::ImageView,
    emissive_view: vk::ImageView,
) -> Result<vk::DescriptorSet, GpuError> {
    let (part_buf, part_off) = gpu.stage_bytes(slot, bytemuck::bytes_of(part), STAGE_ALIGN)?;
    let set1 = desc.allocate(slot, desc.scene_set1_layout)?;

    let b0 = [vk::DescriptorBufferInfo {
        buffer: part_buf,
        offset: part_off as u64,
        range: std::mem::size_of::<PartUniforms>() as u64,
    }];
    let b1 = [vk::DescriptorBufferInfo {
        buffer: base_vb,
        offset: 0,
        range: vk::WHOLE_SIZE,
    }];
    let b2 = [vk::DescriptorBufferInfo {
        buffer: aux_vb,
        offset: 0,
        range: vk::WHOLE_SIZE,
    }];
    let b3 = [vk::DescriptorBufferInfo {
        buffer: prev_vb,
        offset: 0,
        range: vk::WHOLE_SIZE,
    }];
    let b4 = [vk::DescriptorBufferInfo {
        buffer: mat_buf,
        offset: 0,
        range: vk::WHOLE_SIZE,
    }];

    let ro = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
    let i5 = [vk::DescriptorImageInfo {
        sampler: vk::Sampler::null(),
        image_view: albedo_view,
        image_layout: ro,
    }];
    let i6 = [vk::DescriptorImageInfo {
        sampler: vk::Sampler::null(),
        image_view: normal_view,
        image_layout: ro,
    }];
    let i7 = [vk::DescriptorImageInfo {
        sampler: vk::Sampler::null(),
        image_view: orm_view,
        image_layout: ro,
    }];
    let i8 = [vk::DescriptorImageInfo {
        sampler: vk::Sampler::null(),
        image_view: emissive_view,
        image_layout: ro,
    }];

    let writes = [
        w_buf(set1, 0, vk::DescriptorType::UNIFORM_BUFFER, &b0),
        w_buf(set1, 1, vk::DescriptorType::STORAGE_BUFFER, &b1),
        w_buf(set1, 2, vk::DescriptorType::STORAGE_BUFFER, &b2),
        w_buf(set1, 3, vk::DescriptorType::STORAGE_BUFFER, &b3),
        w_buf(set1, 4, vk::DescriptorType::STORAGE_BUFFER, &b4),
        w_img(set1, 5, vk::DescriptorType::SAMPLED_IMAGE, &i5),
        w_img(set1, 6, vk::DescriptorType::SAMPLED_IMAGE, &i6),
        w_img(set1, 7, vk::DescriptorType::SAMPLED_IMAGE, &i7),
        w_img(set1, 8, vk::DescriptorType::SAMPLED_IMAGE, &i8),
    ];
    unsafe {
        gpu.vk_device().update_descriptor_sets(&writes, &[]);
    }
    Ok(set1)
}

#[inline]
pub(super) fn w_buf<'a>(
    dst_set: vk::DescriptorSet,
    dst_binding: u32,
    ty: vk::DescriptorType,
    info: &'a [vk::DescriptorBufferInfo],
) -> vk::WriteDescriptorSet<'a> {
    vk::WriteDescriptorSet::default()
        .dst_set(dst_set)
        .dst_binding(dst_binding)
        .descriptor_type(ty)
        .buffer_info(info)
}

#[inline]
pub(super) fn w_img<'a>(
    dst_set: vk::DescriptorSet,
    dst_binding: u32,
    ty: vk::DescriptorType,
    info: &'a [vk::DescriptorImageInfo],
) -> vk::WriteDescriptorSet<'a> {
    vk::WriteDescriptorSet::default()
        .dst_set(dst_set)
        .dst_binding(dst_binding)
        .descriptor_type(ty)
        .image_info(info)
}
