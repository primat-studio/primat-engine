//! Vulkan 1.4 descriptor set layouts, pipeline layouts, Reversed-Z shadow comparison sampler,
//! and per-frame-slot growing descriptor pool arenas for `primat-render3d`.

use std::sync::Arc;

use primat_gpu::vulkan_sys::{ash, vk};
use primat_gpu::{FRAME_SLOT_COUNT, GpuError, TransactionId, VulkanGpu};

use crate::abi::{
    BloomParams, DofParams, HiZParams, IblBakeParams, ShadowPassUniforms, SssSeparableParams,
    TaaParams,
};

struct SlotDescriptorArena {
    active_pools: Vec<vk::DescriptorPool>,
    current_idx: usize,
    last_reset_tx: Option<TransactionId>,
}

impl SlotDescriptorArena {
    fn new() -> Self {
        Self {
            active_pools: Vec::new(),
            current_idx: 0,
            last_reset_tx: None,
        }
    }
}

/// Owns all immutable `VkDescriptorSetLayout`s, `VkPipelineLayout`s, the Reversed-Z `GREATER_OR_EQUAL`
/// shadow comparison sampler, and per-slot descriptor pool arenas.
pub struct VulkanDescriptors {
    device: ash::Device,
    pub shadow_cmp_ge_sampler: vk::Sampler,

    // Set layouts
    pub scene_set0_layout: vk::DescriptorSetLayout,
    pub scene_set1_layout: vk::DescriptorSetLayout,
    pub ibl_single_storage_set_layout: vk::DescriptorSetLayout,
    pub ibl_filter_set_layout: vk::DescriptorSetLayout,
    pub hiz_set_layout: vk::DescriptorSetLayout,
    pub gtao_set_layout: vk::DescriptorSetLayout,
    pub gtao_upsample_set_layout: vk::DescriptorSetLayout,
    pub ssr_set_layout: vk::DescriptorSetLayout,
    pub sss_set_layout: vk::DescriptorSetLayout,
    pub taa_set_layout: vk::DescriptorSetLayout,
    pub bloom_down_set_layout: vk::DescriptorSetLayout,
    pub bloom_up_set_layout: vk::DescriptorSetLayout,
    pub post_tonemap_set_layout: vk::DescriptorSetLayout,

    // Pipeline layouts
    pub scene_pipeline_layout: vk::PipelineLayout,
    pub ibl_single_storage_pipeline_layout: vk::PipelineLayout,
    pub ibl_filter_pipeline_layout: vk::PipelineLayout,
    pub hiz_pipeline_layout: vk::PipelineLayout,
    pub gtao_pipeline_layout: vk::PipelineLayout,
    pub gtao_upsample_pipeline_layout: vk::PipelineLayout,
    pub ssr_pipeline_layout: vk::PipelineLayout,
    pub sss_pipeline_layout: vk::PipelineLayout,
    pub taa_pipeline_layout: vk::PipelineLayout,
    pub bloom_down_pipeline_layout: vk::PipelineLayout,
    pub bloom_up_pipeline_layout: vk::PipelineLayout,
    pub post_tonemap_pipeline_layout: vk::PipelineLayout,

    arenas: [SlotDescriptorArena; FRAME_SLOT_COUNT],
    destroyed: bool,
}

impl VulkanDescriptors {
    pub fn new(gpu: &VulkanGpu) -> Result<Self, GpuError> {
        let device = gpu.vk_device().clone();

        // Dedicated Reversed-Z shadow comparison sampler (`GREATER_OR_EQUAL`, `CLAMP_TO_EDGE`)
        let cmp_info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::LINEAR)
            .min_filter(vk::Filter::LINEAR)
            .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .compare_enable(true)
            .compare_op(vk::CompareOp::GREATER_OR_EQUAL)
            .min_lod(0.0)
            .max_lod(0.0);
        let shadow_cmp_ge_sampler = unsafe { device.create_sampler(&cmp_info, None) }
            .map_err(|e| GpuError::Backend(format!("vkCreateSampler(shadow_cmp_ge) failed: {e}")))?;

        let vf = vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT;
        let comp = vk::ShaderStageFlags::COMPUTE;

        let scene_set0_layout = create_set_layout(
            &device,
            &[
                b(0, vk::DescriptorType::UNIFORM_BUFFER, vf),
                b(1, vk::DescriptorType::STORAGE_BUFFER, vf),
                b(2, vk::DescriptorType::STORAGE_BUFFER, vf),
                b(3, vk::DescriptorType::STORAGE_BUFFER, vf),
                b(4, vk::DescriptorType::STORAGE_BUFFER, vf),
                b(5, vk::DescriptorType::SAMPLED_IMAGE, vf),
                b(6, vk::DescriptorType::SAMPLED_IMAGE, vf),
                b(7, vk::DescriptorType::SAMPLED_IMAGE, vf),
                b(8, vk::DescriptorType::SAMPLED_IMAGE, vf),
                b(9, vk::DescriptorType::SAMPLED_IMAGE, vf),
                b(10, vk::DescriptorType::SAMPLER, vf),
                b(11, vk::DescriptorType::SAMPLER, vf),
                b(12, vk::DescriptorType::SAMPLER, vf),
            ],
        )?;

        let scene_set1_layout = create_set_layout(
            &device,
            &[
                b(0, vk::DescriptorType::UNIFORM_BUFFER, vf),
                b(1, vk::DescriptorType::STORAGE_BUFFER, vf),
                b(2, vk::DescriptorType::STORAGE_BUFFER, vf),
                b(3, vk::DescriptorType::STORAGE_BUFFER, vf),
                b(4, vk::DescriptorType::STORAGE_BUFFER, vf),
                b(5, vk::DescriptorType::SAMPLED_IMAGE, vf),
                b(6, vk::DescriptorType::SAMPLED_IMAGE, vf),
                b(7, vk::DescriptorType::SAMPLED_IMAGE, vf),
                b(8, vk::DescriptorType::SAMPLED_IMAGE, vf),
            ],
        )?;

        let ibl_single_storage_set_layout =
            create_set_layout(&device, &[b(0, vk::DescriptorType::STORAGE_IMAGE, comp)])?;

        let ibl_filter_set_layout = create_set_layout(
            &device,
            &[
                b(0, vk::DescriptorType::SAMPLED_IMAGE, comp),
                b(1, vk::DescriptorType::STORAGE_IMAGE, comp),
                b(2, vk::DescriptorType::SAMPLER, comp),
            ],
        )?;

        let hiz_set_layout = create_set_layout(
            &device,
            &[
                b(0, vk::DescriptorType::SAMPLED_IMAGE, comp),
                b(1, vk::DescriptorType::STORAGE_IMAGE, comp),
            ],
        )?;

        let gtao_set_layout = create_set_layout(
            &device,
            &[
                b(0, vk::DescriptorType::UNIFORM_BUFFER, comp),
                b(1, vk::DescriptorType::SAMPLED_IMAGE, comp),
                b(2, vk::DescriptorType::SAMPLED_IMAGE, comp),
                b(3, vk::DescriptorType::STORAGE_IMAGE, comp),
                b(4, vk::DescriptorType::SAMPLER, comp),
            ],
        )?;

        let gtao_upsample_set_layout = create_set_layout(
            &device,
            &[
                b(0, vk::DescriptorType::UNIFORM_BUFFER, comp),
                b(1, vk::DescriptorType::SAMPLED_IMAGE, comp),
                b(2, vk::DescriptorType::SAMPLED_IMAGE, comp),
                b(3, vk::DescriptorType::SAMPLED_IMAGE, comp),
                b(4, vk::DescriptorType::STORAGE_IMAGE, comp),
                b(5, vk::DescriptorType::SAMPLER, comp),
            ],
        )?;

        let ssr_set_layout = create_set_layout(
            &device,
            &[
                b(0, vk::DescriptorType::UNIFORM_BUFFER, comp),
                b(1, vk::DescriptorType::SAMPLED_IMAGE, comp),
                b(2, vk::DescriptorType::SAMPLED_IMAGE, comp),
                b(3, vk::DescriptorType::SAMPLED_IMAGE, comp),
                b(4, vk::DescriptorType::SAMPLED_IMAGE, comp),
                b(5, vk::DescriptorType::SAMPLED_IMAGE, comp),
                b(6, vk::DescriptorType::SAMPLED_IMAGE, comp),
                b(7, vk::DescriptorType::STORAGE_IMAGE, comp),
                b(8, vk::DescriptorType::SAMPLER, comp),
            ],
        )?;

        let sss_set_layout = create_set_layout(
            &device,
            &[
                b(0, vk::DescriptorType::UNIFORM_BUFFER, comp),
                b(1, vk::DescriptorType::SAMPLED_IMAGE, comp),
                b(2, vk::DescriptorType::SAMPLED_IMAGE, comp),
                b(3, vk::DescriptorType::SAMPLED_IMAGE, comp),
                b(4, vk::DescriptorType::SAMPLED_IMAGE, comp),
                b(5, vk::DescriptorType::STORAGE_IMAGE, comp),
                b(6, vk::DescriptorType::SAMPLER, comp),
            ],
        )?;

        let taa_set_layout = create_set_layout(
            &device,
            &[
                b(0, vk::DescriptorType::UNIFORM_BUFFER, comp),
                b(1, vk::DescriptorType::SAMPLED_IMAGE, comp),
                b(2, vk::DescriptorType::SAMPLED_IMAGE, comp),
                b(3, vk::DescriptorType::SAMPLED_IMAGE, comp),
                b(4, vk::DescriptorType::SAMPLED_IMAGE, comp),
                b(5, vk::DescriptorType::SAMPLED_IMAGE, comp),
                b(6, vk::DescriptorType::SAMPLED_IMAGE, comp),
                b(7, vk::DescriptorType::SAMPLED_IMAGE, comp),
                b(8, vk::DescriptorType::STORAGE_IMAGE, comp),
                b(9, vk::DescriptorType::SAMPLER, comp),
            ],
        )?;

        let bloom_down_set_layout = create_set_layout(
            &device,
            &[
                b(0, vk::DescriptorType::SAMPLED_IMAGE, comp),
                b(1, vk::DescriptorType::STORAGE_IMAGE, comp),
                b(2, vk::DescriptorType::SAMPLER, comp),
            ],
        )?;

        let bloom_up_set_layout = create_set_layout(
            &device,
            &[
                b(0, vk::DescriptorType::SAMPLED_IMAGE, comp),
                b(1, vk::DescriptorType::SAMPLED_IMAGE, comp),
                b(2, vk::DescriptorType::STORAGE_IMAGE, comp),
                b(3, vk::DescriptorType::SAMPLER, comp),
            ],
        )?;

        let post_tonemap_set_layout = create_set_layout(
            &device,
            &[
                b(0, vk::DescriptorType::UNIFORM_BUFFER, vf),
                b(1, vk::DescriptorType::SAMPLED_IMAGE, vk::ShaderStageFlags::FRAGMENT),
                b(2, vk::DescriptorType::SAMPLED_IMAGE, vk::ShaderStageFlags::FRAGMENT),
                b(3, vk::DescriptorType::SAMPLED_IMAGE, vk::ShaderStageFlags::FRAGMENT),
                b(4, vk::DescriptorType::SAMPLED_IMAGE, vk::ShaderStageFlags::FRAGMENT),
                b(5, vk::DescriptorType::SAMPLER, vk::ShaderStageFlags::FRAGMENT),
            ],
        )?;

        let scene_pipeline_layout = create_pipeline_layout(
            &device,
            &[scene_set0_layout, scene_set1_layout],
            Some((vf, std::mem::size_of::<ShadowPassUniforms>() as u32)),
        )?;
        let ibl_single_storage_pipeline_layout = create_pipeline_layout(
            &device,
            &[ibl_single_storage_set_layout],
            Some((comp, std::mem::size_of::<IblBakeParams>() as u32)),
        )?;
        let ibl_filter_pipeline_layout = create_pipeline_layout(
            &device,
            &[ibl_filter_set_layout],
            Some((comp, std::mem::size_of::<IblBakeParams>() as u32)),
        )?;
        let hiz_pipeline_layout = create_pipeline_layout(
            &device,
            &[hiz_set_layout],
            Some((comp, std::mem::size_of::<HiZParams>() as u32)),
        )?;
        let gtao_pipeline_layout = create_pipeline_layout(
            &device,
            &[gtao_set_layout],
            Some((comp, std::mem::size_of::<DofParams>() as u32)),
        )?;
        let gtao_upsample_pipeline_layout =
            create_pipeline_layout(&device, &[gtao_upsample_set_layout], None)?;
        let ssr_pipeline_layout = create_pipeline_layout(&device, &[ssr_set_layout], None)?;
        let sss_pipeline_layout = create_pipeline_layout(
            &device,
            &[sss_set_layout],
            Some((comp, std::mem::size_of::<SssSeparableParams>() as u32)),
        )?;
        let taa_pipeline_layout = create_pipeline_layout(
            &device,
            &[taa_set_layout],
            Some((comp, std::mem::size_of::<TaaParams>() as u32)),
        )?;
        let bloom_down_pipeline_layout = create_pipeline_layout(
            &device,
            &[bloom_down_set_layout],
            Some((comp, std::mem::size_of::<BloomParams>() as u32)),
        )?;
        let bloom_up_pipeline_layout = create_pipeline_layout(
            &device,
            &[bloom_up_set_layout],
            Some((comp, std::mem::size_of::<BloomParams>() as u32)),
        )?;
        let post_tonemap_pipeline_layout =
            create_pipeline_layout(&device, &[post_tonemap_set_layout], None)?;

        let mut arenas = [SlotDescriptorArena::new(), SlotDescriptorArena::new()];
        for arena in &mut arenas {
            arena.active_pools.push(create_chunk_pool(&device)?);
        }

        Ok(Self {
            device,
            shadow_cmp_ge_sampler,
            scene_set0_layout,
            scene_set1_layout,
            ibl_single_storage_set_layout,
            ibl_filter_set_layout,
            hiz_set_layout,
            gtao_set_layout,
            gtao_upsample_set_layout,
            ssr_set_layout,
            sss_set_layout,
            taa_set_layout,
            bloom_down_set_layout,
            bloom_up_set_layout,
            post_tonemap_set_layout,
            scene_pipeline_layout,
            ibl_single_storage_pipeline_layout,
            ibl_filter_pipeline_layout,
            hiz_pipeline_layout,
            gtao_pipeline_layout,
            gtao_upsample_pipeline_layout,
            ssr_pipeline_layout,
            sss_pipeline_layout,
            taa_pipeline_layout,
            bloom_down_pipeline_layout,
            bloom_up_pipeline_layout,
            post_tonemap_pipeline_layout,
            arenas,
            destroyed: false,
        })
    }

    /// Resets the descriptor pools for `frame_slot` once per unique `tx_id` (so multiple views
    /// encoded into the same `FrameTransaction` coexist in the same arena without resetting each other).
    pub fn begin_transaction(
        &mut self,
        frame_slot: usize,
        tx_id: TransactionId,
    ) -> Result<(), GpuError> {
        let idx = frame_slot % FRAME_SLOT_COUNT;
        let arena = &mut self.arenas[idx];
        if arena.last_reset_tx == Some(tx_id) {
            return Ok(());
        }
        for &pool in &arena.active_pools {
            unsafe {
                self.device
                    .reset_descriptor_pool(pool, vk::DescriptorPoolResetFlags::empty())
            }
            .map_err(|e| GpuError::Backend(format!("vkResetDescriptorPool failed: {e}")))?;
        }
        arena.current_idx = 0;
        arena.last_reset_tx = Some(tx_id);
        Ok(())
    }

    /// Allocates one `VkDescriptorSet` of `layout` from `frame_slot`'s growing pool arena.
    pub fn allocate(
        &mut self,
        frame_slot: usize,
        layout: vk::DescriptorSetLayout,
    ) -> Result<vk::DescriptorSet, GpuError> {
        let idx = frame_slot % FRAME_SLOT_COUNT;
        let arena = &mut self.arenas[idx];
        if arena.active_pools.is_empty() {
            arena.active_pools.push(create_chunk_pool(&self.device)?);
            arena.current_idx = 0;
        }
        let layouts = [layout];
        loop {
            let pool = arena.active_pools[arena.current_idx];
            let alloc_info = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(pool)
                .set_layouts(&layouts);
            match unsafe { self.device.allocate_descriptor_sets(&alloc_info) } {
                Ok(sets) => return Ok(sets[0]),
                Err(vk::Result::ERROR_OUT_OF_POOL_MEMORY | vk::Result::ERROR_FRAGMENTED_POOL) => {
                    if arena.current_idx + 1 < arena.active_pools.len() {
                        arena.current_idx += 1;
                    } else {
                        let new_pool = create_chunk_pool(&self.device)?;
                        arena.active_pools.push(new_pool);
                        arena.current_idx = arena.active_pools.len() - 1;
                    }
                }
                Err(e) => {
                    return Err(GpuError::Backend(format!(
                        "vkAllocateDescriptorSets failed: {e}"
                    )));
                }
            }
        }
    }

    pub fn destroy(&mut self) {
        if self.destroyed {
            return;
        }
        self.destroyed = true;
        unsafe {
            let _ = self.device.device_wait_idle();
            for arena in &mut self.arenas {
                for pool in arena.active_pools.drain(..) {
                    self.device.destroy_descriptor_pool(pool, None);
                }
            }
            for pl in [
                self.scene_pipeline_layout,
                self.ibl_single_storage_pipeline_layout,
                self.ibl_filter_pipeline_layout,
                self.hiz_pipeline_layout,
                self.gtao_pipeline_layout,
                self.gtao_upsample_pipeline_layout,
                self.ssr_pipeline_layout,
                self.sss_pipeline_layout,
                self.taa_pipeline_layout,
                self.bloom_down_pipeline_layout,
                self.bloom_up_pipeline_layout,
                self.post_tonemap_pipeline_layout,
            ] {
                self.device.destroy_pipeline_layout(pl, None);
            }
            for sl in [
                self.scene_set0_layout,
                self.scene_set1_layout,
                self.ibl_single_storage_set_layout,
                self.ibl_filter_set_layout,
                self.hiz_set_layout,
                self.gtao_set_layout,
                self.gtao_upsample_set_layout,
                self.ssr_set_layout,
                self.sss_set_layout,
                self.taa_set_layout,
                self.bloom_down_set_layout,
                self.bloom_up_set_layout,
                self.post_tonemap_set_layout,
            ] {
                self.device.destroy_descriptor_set_layout(sl, None);
            }
            self.device.destroy_sampler(self.shadow_cmp_ge_sampler, None);
        }
        let _ = Arc::<()>::strong_count;
    }
}

impl Drop for VulkanDescriptors {
    fn drop(&mut self) {
        self.destroy();
    }
}

#[inline]
fn b(
    binding: u32,
    ty: vk::DescriptorType,
    stage_flags: vk::ShaderStageFlags,
) -> vk::DescriptorSetLayoutBinding<'static> {
    vk::DescriptorSetLayoutBinding::default()
        .binding(binding)
        .descriptor_type(ty)
        .descriptor_count(1)
        .stage_flags(stage_flags)
}

fn create_set_layout(
    device: &ash::Device,
    bindings: &[vk::DescriptorSetLayoutBinding<'_>],
) -> Result<vk::DescriptorSetLayout, GpuError> {
    let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(bindings);
    unsafe { device.create_descriptor_set_layout(&info, None) }
        .map_err(|e| GpuError::Backend(format!("vkCreateDescriptorSetLayout failed: {e}")))
}

fn create_pipeline_layout(
    device: &ash::Device,
    set_layouts: &[vk::DescriptorSetLayout],
    push: Option<(vk::ShaderStageFlags, u32)>,
) -> Result<vk::PipelineLayout, GpuError> {
    let pc_ranges = push
        .map(|(stage_flags, size)| {
            vec![vk::PushConstantRange {
                stage_flags,
                offset: 0,
                size,
            }]
        })
        .unwrap_or_default();
    let info = vk::PipelineLayoutCreateInfo::default()
        .set_layouts(set_layouts)
        .push_constant_ranges(&pc_ranges);
    unsafe { device.create_pipeline_layout(&info, None) }
        .map_err(|e| GpuError::Backend(format!("vkCreatePipelineLayout failed: {e}")))
}

fn create_chunk_pool(device: &ash::Device) -> Result<vk::DescriptorPool, GpuError> {
    let sizes = [
        vk::DescriptorPoolSize {
            ty: vk::DescriptorType::UNIFORM_BUFFER,
            descriptor_count: 1024,
        },
        vk::DescriptorPoolSize {
            ty: vk::DescriptorType::STORAGE_BUFFER,
            descriptor_count: 4096,
        },
        vk::DescriptorPoolSize {
            ty: vk::DescriptorType::SAMPLED_IMAGE,
            descriptor_count: 4096,
        },
        vk::DescriptorPoolSize {
            ty: vk::DescriptorType::STORAGE_IMAGE,
            descriptor_count: 512,
        },
        vk::DescriptorPoolSize {
            ty: vk::DescriptorType::SAMPLER,
            descriptor_count: 1024,
        },
    ];
    let info = vk::DescriptorPoolCreateInfo::default()
        .max_sets(1024)
        .pool_sizes(&sizes);
    unsafe { device.create_descriptor_pool(&info, None) }
        .map_err(|e| GpuError::Backend(format!("vkCreateDescriptorPool failed: {e}")))
}
