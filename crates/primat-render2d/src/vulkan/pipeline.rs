use std::collections::HashMap;
use std::ffi::CStr;

use primat_gpu::vulkan_sys::{ash, vk};
use primat_gpu::{FRAME_SLOT_COUNT, GpuError, TransactionId, VulkanGpu};

const VS_ANALYTIC_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vs_analytic.vert.spv"));
const FS_ANALYTIC_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/fs_analytic.frag.spv"));
const VS_PATH_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vs_path.vert.spv"));
const FS_PATH_DIRECT_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/fs_path_direct.frag.spv"));
const VS_FULLSCREEN_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/vs_fullscreen.vert.spv"));
const FS_GAUSSIAN_BLUR_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/fs_gaussian_blur.frag.spv"));

const ENTRY_MAIN: &CStr = c"main";

#[derive(Clone, Copy)]
pub(super) struct FormatPipelines {
    pub(super) analytic_1x: vk::Pipeline,
    pub(super) path_1x: vk::Pipeline,
    pub(super) analytic_msaa4: Option<vk::Pipeline>,
    pub(super) path_msaa4: Option<vk::Pipeline>,
    pub(super) blur_1x: vk::Pipeline,
}

impl FormatPipelines {
    #[inline]
    pub(super) fn supports_msaa4(&self) -> bool {
        self.analytic_msaa4.is_some() && self.path_msaa4.is_some()
    }
}

pub(super) struct SlotDescriptorArena {
    pools: Vec<(vk::DescriptorPool, u32)>,
    current_pool_idx: usize,
    active_tx_id: Option<TransactionId>,
}

impl SlotDescriptorArena {
    fn new(device: &ash::Device) -> Result<Self, GpuError> {
        let initial_sets = 128u32;
        let pool = create_descriptor_pool(device, initial_sets)?;
        Ok(Self {
            pools: vec![(pool, initial_sets)],
            current_pool_idx: 0,
            active_tx_id: None,
        })
    }

    pub(super) fn begin_transaction(
        &mut self,
        device: &ash::Device,
        tx_id: TransactionId,
    ) -> Result<(), GpuError> {
        if self.active_tx_id == Some(tx_id) {
            return Ok(());
        }
        for &(pool, _) in &self.pools {
            unsafe {
                device
                    .reset_descriptor_pool(pool, vk::DescriptorPoolResetFlags::empty())
                    .map_err(|e| GpuError::Backend(format!("vkResetDescriptorPool failed: {e}")))?;
            }
        }
        self.current_pool_idx = 0;
        self.active_tx_id = Some(tx_id);
        Ok(())
    }

    pub(super) fn allocate_set(
        &mut self,
        device: &ash::Device,
        set_layout: vk::DescriptorSetLayout,
    ) -> Result<vk::DescriptorSet, GpuError> {
        let layouts = [set_layout];
        loop {
            let pool = self.pools[self.current_pool_idx].0;
            let alloc_info = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(pool)
                .set_layouts(&layouts);
            match unsafe { device.allocate_descriptor_sets(&alloc_info) } {
                Ok(sets) => return Ok(sets[0]),
                Err(vk::Result::ERROR_OUT_OF_POOL_MEMORY | vk::Result::ERROR_FRAGMENTED_POOL) => {
                    self.current_pool_idx += 1;
                    if self.current_pool_idx >= self.pools.len() {
                        let prev_cap = self.pools.last().map(|&(_, c)| c).unwrap_or(128);
                        let next_cap = (prev_cap.saturating_mul(2)).min(4096);
                        let new_pool = create_descriptor_pool(device, next_cap)?;
                        self.pools.push((new_pool, next_cap));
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

    fn destroy(&mut self, device: &ash::Device) {
        for (pool, _) in self.pools.drain(..) {
            unsafe {
                device.destroy_descriptor_pool(pool, None);
            }
        }
    }
}

fn create_descriptor_pool(
    device: &ash::Device,
    max_sets: u32,
) -> Result<vk::DescriptorPool, GpuError> {
    let pool_sizes = [
        vk::DescriptorPoolSize {
            ty: vk::DescriptorType::UNIFORM_BUFFER,
            descriptor_count: max_sets * 2,
        },
        vk::DescriptorPoolSize {
            ty: vk::DescriptorType::STORAGE_BUFFER,
            descriptor_count: max_sets * 2,
        },
        vk::DescriptorPoolSize {
            ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            descriptor_count: max_sets * 2,
        },
    ];
    let info = vk::DescriptorPoolCreateInfo::default()
        .max_sets(max_sets)
        .pool_sizes(&pool_sizes);
    unsafe { device.create_descriptor_pool(&info, None) }
        .map_err(|e| GpuError::Backend(format!("vkCreateDescriptorPool failed: {e}")))
}

pub(super) struct VulkanOwnedObjects {
    pub(super) device: ash::Device,
    pub(super) analytic_set_layout: vk::DescriptorSetLayout,
    pub(super) path_set_layout: vk::DescriptorSetLayout,
    pub(super) blur_set_layout: vk::DescriptorSetLayout,
    pub(super) analytic_layout: vk::PipelineLayout,
    pub(super) path_layout: vk::PipelineLayout,
    pub(super) blur_layout: vk::PipelineLayout,
    pub(super) pipelines_by_format: HashMap<vk::Format, FormatPipelines>,
    pub(super) slot_arenas: [SlotDescriptorArena; FRAME_SLOT_COUNT],
}

impl VulkanOwnedObjects {
    pub(super) fn new(gpu: &VulkanGpu) -> Result<Self, GpuError> {
        let device = gpu.vk_device().clone();

        let analytic_bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(3)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(4)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        ];
        let analytic_set_layout = create_set_layout(&device, &analytic_bindings)?;

        let path_bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::VERTEX),
            vk::DescriptorSetLayoutBinding::default()
                .binding(2)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(3)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(4)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        ];
        let path_set_layout = match create_set_layout(&device, &path_bindings) {
            Ok(l) => l,
            Err(err) => {
                unsafe { device.destroy_descriptor_set_layout(analytic_set_layout, None) };
                return Err(err);
            }
        };

        let blur_bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        ];
        let blur_set_layout = match create_set_layout(&device, &blur_bindings) {
            Ok(l) => l,
            Err(err) => {
                unsafe {
                    device.destroy_descriptor_set_layout(analytic_set_layout, None);
                    device.destroy_descriptor_set_layout(path_set_layout, None);
                }
                return Err(err);
            }
        };

        let cleanup_set_layouts = |d: &ash::Device| unsafe {
            d.destroy_descriptor_set_layout(analytic_set_layout, None);
            d.destroy_descriptor_set_layout(path_set_layout, None);
            d.destroy_descriptor_set_layout(blur_set_layout, None);
        };

        let analytic_layout = match create_pipeline_layout(&device, analytic_set_layout) {
            Ok(l) => l,
            Err(err) => {
                cleanup_set_layouts(&device);
                return Err(err);
            }
        };
        let path_layout = match create_pipeline_layout(&device, path_set_layout) {
            Ok(l) => l,
            Err(err) => {
                unsafe { device.destroy_pipeline_layout(analytic_layout, None) };
                cleanup_set_layouts(&device);
                return Err(err);
            }
        };
        let blur_layout = match create_pipeline_layout(&device, blur_set_layout) {
            Ok(l) => l,
            Err(err) => {
                unsafe {
                    device.destroy_pipeline_layout(analytic_layout, None);
                    device.destroy_pipeline_layout(path_layout, None);
                }
                cleanup_set_layouts(&device);
                return Err(err);
            }
        };

        let arena0 = match SlotDescriptorArena::new(&device) {
            Ok(a) => a,
            Err(err) => {
                unsafe {
                    device.destroy_pipeline_layout(analytic_layout, None);
                    device.destroy_pipeline_layout(path_layout, None);
                    device.destroy_pipeline_layout(blur_layout, None);
                }
                cleanup_set_layouts(&device);
                return Err(err);
            }
        };
        let arena1 = match SlotDescriptorArena::new(&device) {
            Ok(a) => a,
            Err(err) => {
                let mut a0 = arena0;
                a0.destroy(&device);
                unsafe {
                    device.destroy_pipeline_layout(analytic_layout, None);
                    device.destroy_pipeline_layout(path_layout, None);
                    device.destroy_pipeline_layout(blur_layout, None);
                }
                cleanup_set_layouts(&device);
                return Err(err);
            }
        };

        Ok(Self {
            device,
            analytic_set_layout,
            path_set_layout,
            blur_set_layout,
            analytic_layout,
            path_layout,
            blur_layout,
            pipelines_by_format: HashMap::new(),
            slot_arenas: [arena0, arena1],
        })
    }

    pub(super) fn ensure_pipelines_for_format(
        &mut self,
        gpu: &VulkanGpu,
        vk_format: vk::Format,
    ) -> Result<FormatPipelines, GpuError> {
        if let Some(&existing) = self.pipelines_by_format.get(&vk_format) {
            return Ok(existing);
        }

        let vs_analytic = gpu.load_spirv_module(VS_ANALYTIC_SPV)?;
        let fs_analytic = match gpu.load_spirv_module(FS_ANALYTIC_SPV) {
            Ok(m) => m,
            Err(e) => {
                unsafe { self.device.destroy_shader_module(vs_analytic, None) };
                return Err(e);
            }
        };
        let vs_path = match gpu.load_spirv_module(VS_PATH_SPV) {
            Ok(m) => m,
            Err(e) => {
                unsafe {
                    self.device.destroy_shader_module(vs_analytic, None);
                    self.device.destroy_shader_module(fs_analytic, None);
                }
                return Err(e);
            }
        };
        let fs_path = match gpu.load_spirv_module(FS_PATH_DIRECT_SPV) {
            Ok(m) => m,
            Err(e) => {
                unsafe {
                    self.device.destroy_shader_module(vs_analytic, None);
                    self.device.destroy_shader_module(fs_analytic, None);
                    self.device.destroy_shader_module(vs_path, None);
                }
                return Err(e);
            }
        };
        let vs_full = match gpu.load_spirv_module(VS_FULLSCREEN_SPV) {
            Ok(m) => m,
            Err(e) => {
                unsafe {
                    self.device.destroy_shader_module(vs_analytic, None);
                    self.device.destroy_shader_module(fs_analytic, None);
                    self.device.destroy_shader_module(vs_path, None);
                    self.device.destroy_shader_module(fs_path, None);
                }
                return Err(e);
            }
        };
        let fs_blur = match gpu.load_spirv_module(FS_GAUSSIAN_BLUR_SPV) {
            Ok(m) => m,
            Err(e) => {
                unsafe {
                    self.device.destroy_shader_module(vs_analytic, None);
                    self.device.destroy_shader_module(fs_analytic, None);
                    self.device.destroy_shader_module(vs_path, None);
                    self.device.destroy_shader_module(fs_path, None);
                    self.device.destroy_shader_module(vs_full, None);
                }
                return Err(e);
            }
        };

        let destroy_modules = |d: &ash::Device| unsafe {
            for m in [vs_analytic, fs_analytic, vs_path, fs_path, vs_full, fs_blur] {
                d.destroy_shader_module(m, None);
            }
        };

        let format_supports_msaa4 = gpu.capabilities().supports_msaa_4x
            && unsafe {
                gpu.vk_instance().get_physical_device_image_format_properties(
                    gpu.vk_physical_device(),
                    vk_format,
                    vk::ImageType::TYPE_2D,
                    vk::ImageTiling::OPTIMAL,
                    vk::ImageUsageFlags::COLOR_ATTACHMENT,
                    vk::ImageCreateFlags::empty(),
                )
            }
            .map(|p| p.sample_counts.contains(vk::SampleCountFlags::TYPE_4))
            .unwrap_or(false);

        let build_res = (|| -> Result<FormatPipelines, GpuError> {
            let analytic_1x = build_graphics_pipeline(
                &self.device,
                self.analytic_layout,
                vs_analytic,
                fs_analytic,
                vk_format,
                vk::SampleCountFlags::TYPE_1,
                true,
            )?;
            let path_1x = match build_graphics_pipeline(
                &self.device,
                self.path_layout,
                vs_path,
                fs_path,
                vk_format,
                vk::SampleCountFlags::TYPE_1,
                true,
            ) {
                Ok(p) => p,
                Err(e) => {
                    unsafe { self.device.destroy_pipeline(analytic_1x, None) };
                    return Err(e);
                }
            };
            let blur_1x = match build_graphics_pipeline(
                &self.device,
                self.blur_layout,
                vs_full,
                fs_blur,
                vk_format,
                vk::SampleCountFlags::TYPE_1,
                false,
            ) {
                Ok(p) => p,
                Err(e) => {
                    unsafe {
                        self.device.destroy_pipeline(analytic_1x, None);
                        self.device.destroy_pipeline(path_1x, None);
                    }
                    return Err(e);
                }
            };

            let (analytic_msaa4, path_msaa4) = if format_supports_msaa4 {
                let a4 = build_graphics_pipeline(
                    &self.device,
                    self.analytic_layout,
                    vs_analytic,
                    fs_analytic,
                    vk_format,
                    vk::SampleCountFlags::TYPE_4,
                    true,
                )
                .ok();
                let p4 = build_graphics_pipeline(
                    &self.device,
                    self.path_layout,
                    vs_path,
                    fs_path,
                    vk_format,
                    vk::SampleCountFlags::TYPE_4,
                    true,
                )
                .ok();
                match (a4, p4) {
                    (Some(pa), Some(pp)) => (Some(pa), Some(pp)),
                    (pa, pp) => {
                        unsafe {
                            if let Some(p) = pa {
                                self.device.destroy_pipeline(p, None);
                            }
                            if let Some(p) = pp {
                                self.device.destroy_pipeline(p, None);
                            }
                        }
                        (None, None)
                    }
                }
            } else {
                (None, None)
            };

            Ok(FormatPipelines {
                analytic_1x,
                path_1x,
                analytic_msaa4,
                path_msaa4,
                blur_1x,
            })
        })();

        destroy_modules(&self.device);
        let built = build_res?;
        self.pipelines_by_format.insert(vk_format, built);
        Ok(built)
    }

    pub(super) fn destroy_immediate(mut self) {
        for arena in &mut self.slot_arenas {
            arena.destroy(&self.device);
        }
        unsafe {
            for (_, fp) in self.pipelines_by_format.drain() {
                self.device.destroy_pipeline(fp.analytic_1x, None);
                self.device.destroy_pipeline(fp.path_1x, None);
                self.device.destroy_pipeline(fp.blur_1x, None);
                if let Some(p) = fp.analytic_msaa4 {
                    self.device.destroy_pipeline(p, None);
                }
                if let Some(p) = fp.path_msaa4 {
                    self.device.destroy_pipeline(p, None);
                }
            }
            self.device.destroy_pipeline_layout(self.analytic_layout, None);
            self.device.destroy_pipeline_layout(self.path_layout, None);
            self.device.destroy_pipeline_layout(self.blur_layout, None);
            self.device
                .destroy_descriptor_set_layout(self.analytic_set_layout, None);
            self.device
                .destroy_descriptor_set_layout(self.path_set_layout, None);
            self.device
                .destroy_descriptor_set_layout(self.blur_set_layout, None);
        }
    }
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
    set_layout: vk::DescriptorSetLayout,
) -> Result<vk::PipelineLayout, GpuError> {
    let set_layouts = [set_layout];
    let info = vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts);
    unsafe { device.create_pipeline_layout(&info, None) }
        .map_err(|e| GpuError::Backend(format!("vkCreatePipelineLayout failed: {e}")))
}

fn build_graphics_pipeline(
    device: &ash::Device,
    layout: vk::PipelineLayout,
    vs_module: vk::ShaderModule,
    fs_module: vk::ShaderModule,
    color_format: vk::Format,
    samples: vk::SampleCountFlags,
    premul_alpha_blend: bool,
) -> Result<vk::Pipeline, GpuError> {
    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vs_module)
            .name(ENTRY_MAIN),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(fs_module)
            .name(ENTRY_MAIN),
    ];

    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST)
        .primitive_restart_enable(false);
    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let rasterization = vk::PipelineRasterizationStateCreateInfo::default()
        .depth_clamp_enable(false)
        .rasterizer_discard_enable(false)
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::NONE)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
        .depth_bias_enable(false)
        .line_width(1.0);
    let multisample = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(samples)
        .sample_shading_enable(false);
    let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(false)
        .depth_write_enable(false)
        .stencil_test_enable(false);

    let blend_att = if premul_alpha_blend {
        [vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(true)
            .src_color_blend_factor(vk::BlendFactor::ONE)
            .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .color_blend_op(vk::BlendOp::ADD)
            .src_alpha_blend_factor(vk::BlendFactor::ONE)
            .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .alpha_blend_op(vk::BlendOp::ADD)
            .color_write_mask(vk::ColorComponentFlags::RGBA)]
    } else {
        [vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(false)
            .color_write_mask(vk::ColorComponentFlags::RGBA)]
    };
    let color_blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_att);

    let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic_state = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);

    let color_formats = [color_format];
    let mut rendering_info =
        vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&color_formats);

    let gp_info = [vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&input_assembly)
        .viewport_state(&viewport_state)
        .rasterization_state(&rasterization)
        .multisample_state(&multisample)
        .depth_stencil_state(&depth_stencil)
        .color_blend_state(&color_blend)
        .dynamic_state(&dynamic_state)
        .layout(layout)
        .push_next(&mut rendering_info)];

    match unsafe {
        device.create_graphics_pipelines(vk::PipelineCache::null(), &gp_info, None)
    } {
        Ok(pipes) => Ok(pipes[0]),
        Err((pipes, e)) => {
            for p in pipes {
                if p != vk::Pipeline::null() {
                    unsafe { device.destroy_pipeline(p, None) };
                }
            }
            Err(GpuError::Backend(format!(
                "vkCreateGraphicsPipelines({color_format:?}, {samples:?}) failed: {e}"
            )))
        }
    }
}
