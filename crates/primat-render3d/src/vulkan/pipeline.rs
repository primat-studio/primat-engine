//! Vulkan 1.4 Dynamic Rendering & Compute PSO cache built from SPIR-V (`$OUT_DIR/*.spv`)
//! with `VkSpecializationInfo` compile-time specialization (`0..=13`) and static `(cull_mode, front_face)`
//! state keys (zero `extendedDynamicState` required).

use std::collections::HashMap;
use std::ffi::CStr;

use primat_gpu::vulkan_sys::{ash, vk};
use primat_gpu::{GpuError, VulkanGpu};

use crate::abi::{
    FC_HAS_VERTEX_DISPLACEMENT, FC_SPECIALIZATION_COUNT, MAT_CLASS_COMPOSABLE_TISSUE,
    MAT_CLASS_DIELECTRIC_SHELL, MAT_CLASS_LAYERED_SURFACE, MAT_CLASS_MINERALIZED_WET,
    MAT_CLASS_REFRACTIVE_CHAMBER, MAT_CLASS_STANDARD, MAT_CLASS_UNLIT, MAT_CLASS_WET_SURFACE,
};
use crate::plan::{FramePlan3d, PlannedDrawItem};
use crate::vulkan::descriptors::VulkanDescriptors;

const ENTRY_MAIN: &CStr = c"main";

macro_rules! include_spv {
    ($name:literal) => {
        include_bytes!(concat!(env!("OUT_DIR"), "/", $name))
    };
}

/// Static rasterizer cull & winding key (`VulkanGpu` enables core Vulkan 1.3 dynamicRendering, not extendedDynamicState).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RasterCullKey {
    pub double_sided: bool,
    pub mirrored_winding: bool,
}

impl RasterCullKey {
    #[inline]
    pub fn from_item(item: &PlannedDrawItem) -> Self {
        Self {
            double_sided: item.double_sided,
            mirrored_winding: item.mirrored_winding,
        }
    }

    #[inline]
    pub fn fiber(item: &PlannedDrawItem) -> Self {
        Self {
            double_sided: true,
            mirrored_winding: item.mirrored_winding,
        }
    }

    #[inline]
    pub fn to_vk(self) -> (vk::CullModeFlags, vk::FrontFace) {
        let cull = if self.double_sided {
            vk::CullModeFlags::NONE
        } else {
            vk::CullModeFlags::BACK
        };
        let front = if self.mirrored_winding {
            vk::FrontFace::CLOCKWISE
        } else {
            vk::FrontFace::COUNTER_CLOCKWISE
        };
        (cull, front)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AuxPassKind {
    ShadowOpaque { disp: bool },
    ShadowMaskedStandard,
    ShadowMaskedUnlit,
    ShadowFiber,
    DepthVelocityOpaque { disp: bool },
    DepthVelocityMaskedStandard,
    DepthVelocityMaskedUnlit,
    DepthVelocityFiber,
    SkinMask { disp: bool },
    OverdrawMain { disp: bool },
    OverdrawFiber,
    XRayMain { disp: bool },
    XRayFiber,
    WireframeMain { disp: bool },
    PointCloudDepth { disp: bool },
    PointsMain { disp: bool },
    ClayMain { sample_count: u32, disp: bool },
    ClayFiber { sample_count: u32 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AuxPsoKey {
    pub kind: AuxPassKind,
    pub cull: RasterCullKey,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ForwardVkPsoKey {
    pub sample_count: u32,
    pub material_class: u32,
    pub spec_bits: u32,
    pub premultiplied_alpha: bool,
    pub alpha_to_coverage: bool,
    pub cull: RasterCullKey,
}

impl ForwardVkPsoKey {
    #[inline]
    pub fn for_opaque_item(item: &PlannedDrawItem, sample_count: u32) -> Self {
        let a2c = item.alpha_to_coverage
            && sample_count > 1
            && matches!(item.material_class, MAT_CLASS_STANDARD | MAT_CLASS_UNLIT);
        Self {
            sample_count,
            material_class: item.material_class,
            spec_bits: item.spec_bits,
            premultiplied_alpha: false,
            alpha_to_coverage: a2c,
            cull: RasterCullKey::from_item(item),
        }
    }

    #[inline]
    pub fn for_transparent_item(item: &PlannedDrawItem, sample_count: u32) -> Self {
        Self {
            sample_count,
            material_class: item.material_class,
            spec_bits: item.spec_bits,
            premultiplied_alpha: true,
            alpha_to_coverage: false,
            cull: RasterCullKey::from_item(item),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FiberVkPsoKey {
    pub sample_count: u32,
    pub is_fringe: bool,
    pub mirrored_winding: bool,
}

struct ShaderModules {
    shadow_opaque_vs: vk::ShaderModule,
    shadow_masked_vs: vk::ShaderModule,
    shadow_masked_std_fs: vk::ShaderModule,
    shadow_masked_unlit_fs: vk::ShaderModule,
    shadow_fiber_vs: vk::ShaderModule,
    shadow_fiber_fs: vk::ShaderModule,

    dv_vs: vk::ShaderModule,
    dv_fs: vk::ShaderModule,
    dv_masked_vs: vk::ShaderModule,
    dv_masked_std_fs: vk::ShaderModule,
    dv_masked_unlit_fs: vk::ShaderModule,
    dv_fiber_vs: vk::ShaderModule,
    dv_fiber_fs: vk::ShaderModule,

    forward_main_vs: vk::ShaderModule,
    forward_fiber_vs: vk::ShaderModule,
    forward_fiber_core_vs: vk::ShaderModule,
    forward_standard_fs: vk::ShaderModule,
    forward_layered_fs: vk::ShaderModule,
    forward_shell_fs: vk::ShaderModule,
    forward_wet_fs: vk::ShaderModule,
    forward_fiber_core_fs: vk::ShaderModule,
    forward_fiber_fringe_fs: vk::ShaderModule,
    forward_unlit_fs: vk::ShaderModule,
    forward_tissue_fs: vk::ShaderModule,
    forward_chamber_fs: vk::ShaderModule,
    forward_mineralized_fs: vk::ShaderModule,
    forward_overdraw_fs: vk::ShaderModule,
    forward_clay_fs: vk::ShaderModule,
    forward_xray_fs: vk::ShaderModule,
    forward_wireframe_vs: vk::ShaderModule,
    forward_wireframe_fs: vk::ShaderModule,
    forward_pointcloud_depth_fs: vk::ShaderModule,
    forward_points_vs: vk::ShaderModule,
    forward_points_fs: vk::ShaderModule,
    skin_mask_fs: vk::ShaderModule,
    skybox_vs: vk::ShaderModule,
    skybox_fs: vk::ShaderModule,
    fullscreen_vs: vk::ShaderModule,
    post_tonemap_fs: vk::ShaderModule,
}

impl ShaderModules {
    fn all(&self) -> [vk::ShaderModule; 39] {
        [
            self.shadow_opaque_vs,
            self.shadow_masked_vs,
            self.shadow_masked_std_fs,
            self.shadow_masked_unlit_fs,
            self.shadow_fiber_vs,
            self.shadow_fiber_fs,
            self.dv_vs,
            self.dv_fs,
            self.dv_masked_vs,
            self.dv_masked_std_fs,
            self.dv_masked_unlit_fs,
            self.dv_fiber_vs,
            self.dv_fiber_fs,
            self.forward_main_vs,
            self.forward_fiber_vs,
            self.forward_fiber_core_vs,
            self.forward_standard_fs,
            self.forward_layered_fs,
            self.forward_shell_fs,
            self.forward_wet_fs,
            self.forward_fiber_core_fs,
            self.forward_fiber_fringe_fs,
            self.forward_unlit_fs,
            self.forward_tissue_fs,
            self.forward_chamber_fs,
            self.forward_mineralized_fs,
            self.forward_overdraw_fs,
            self.forward_clay_fs,
            self.forward_xray_fs,
            self.forward_wireframe_vs,
            self.forward_wireframe_fs,
            self.forward_pointcloud_depth_fs,
            self.forward_points_vs,
            self.forward_points_fs,
            self.skin_mask_fs,
            self.skybox_vs,
            self.skybox_fs,
            self.fullscreen_vs,
            self.post_tonemap_fs,
        ]
    }
}

pub struct VulkanPipelines {
    device: ash::Device,
    scene_layout: vk::PipelineLayout,
    modules: ShaderModules,

    aux_psos: HashMap<AuxPsoKey, vk::Pipeline>,
    forward_psos: HashMap<ForwardVkPsoKey, vk::Pipeline>,
    fiber_psos: HashMap<FiberVkPsoKey, vk::Pipeline>,
    skybox_psos: HashMap<u32, vk::Pipeline>,

    pub post_tonemap: vk::Pipeline,

    // Compute pipelines
    pub cs_bake_studio_cubemap: vk::Pipeline,
    pub cs_equirect_to_cubemap: vk::Pipeline,
    pub cs_prefilter_ggx_cubemap: vk::Pipeline,
    pub cs_bake_dfg_lut: vk::Pipeline,
    pub cs_bake_skin_sss_lut: vk::Pipeline,
    pub cs_hiz_init: vk::Pipeline,
    pub cs_hiz_downsample: vk::Pipeline,
    pub cs_gtao: vk::Pipeline,
    pub cs_gtao_upsample: vk::Pipeline,
    pub cs_ssr: vk::Pipeline,
    pub cs_sss_separable: vk::Pipeline,
    pub cs_taa: vk::Pipeline,
    pub cs_bloom_downsample: vk::Pipeline,
    pub cs_bloom_upsample: vk::Pipeline,
    pub cs_dof_coc: vk::Pipeline,
    pub cs_dof_gather: vk::Pipeline,

    destroyed: bool,
}

impl VulkanPipelines {
    pub fn new(gpu: &VulkanGpu, desc: &VulkanDescriptors) -> Result<Self, GpuError> {
        let device = gpu.vk_device().clone();

        let modules = ShaderModules {
            shadow_opaque_vs: gpu.load_spirv_module(include_spv!("shadow_opaque_vert.spv"))?,
            shadow_masked_vs: gpu.load_spirv_module(include_spv!("shadow_masked_vert.spv"))?,
            shadow_masked_std_fs: gpu
                .load_spirv_module(include_spv!("shadow_masked_standard_frag.spv"))?,
            shadow_masked_unlit_fs: gpu
                .load_spirv_module(include_spv!("shadow_masked_unlit_frag.spv"))?,
            shadow_fiber_vs: gpu.load_spirv_module(include_spv!("shadow_fiber_vert.spv"))?,
            shadow_fiber_fs: gpu.load_spirv_module(include_spv!("shadow_fiber_frag.spv"))?,

            dv_vs: gpu.load_spirv_module(include_spv!("depth_velocity_vert.spv"))?,
            dv_fs: gpu.load_spirv_module(include_spv!("depth_velocity_frag.spv"))?,
            dv_masked_vs: gpu.load_spirv_module(include_spv!("depth_velocity_masked_vert.spv"))?,
            dv_masked_std_fs: gpu
                .load_spirv_module(include_spv!("depth_velocity_masked_standard_frag.spv"))?,
            dv_masked_unlit_fs: gpu
                .load_spirv_module(include_spv!("depth_velocity_masked_unlit_frag.spv"))?,
            dv_fiber_vs: gpu.load_spirv_module(include_spv!("depth_velocity_fiber_vert.spv"))?,
            dv_fiber_fs: gpu.load_spirv_module(include_spv!("depth_velocity_fiber_frag.spv"))?,

            forward_main_vs: gpu.load_spirv_module(include_spv!("forward_main_vert.spv"))?,
            forward_fiber_vs: gpu.load_spirv_module(include_spv!("forward_fiber_vert.spv"))?,
            forward_fiber_core_vs: gpu
                .load_spirv_module(include_spv!("forward_fiber_core_vert.spv"))?,
            forward_standard_fs: gpu
                .load_spirv_module(include_spv!("forward_standard_frag.spv"))?,
            forward_layered_fs: gpu
                .load_spirv_module(include_spv!("forward_layered_surface_frag.spv"))?,
            forward_shell_fs: gpu
                .load_spirv_module(include_spv!("forward_dielectric_shell_frag.spv"))?,
            forward_wet_fs: gpu.load_spirv_module(include_spv!("forward_wet_surface_frag.spv"))?,
            forward_fiber_core_fs: gpu
                .load_spirv_module(include_spv!("forward_fiber_core_frag.spv"))?,
            forward_fiber_fringe_fs: gpu
                .load_spirv_module(include_spv!("forward_fiber_fringe_frag.spv"))?,
            forward_unlit_fs: gpu.load_spirv_module(include_spv!("forward_unlit_frag.spv"))?,
            forward_tissue_fs: gpu
                .load_spirv_module(include_spv!("forward_composable_tissue_frag.spv"))?,
            forward_chamber_fs: gpu
                .load_spirv_module(include_spv!("forward_refractive_chamber_frag.spv"))?,
            forward_mineralized_fs: gpu
                .load_spirv_module(include_spv!("forward_mineralized_wet_frag.spv"))?,
            forward_overdraw_fs: gpu
                .load_spirv_module(include_spv!("forward_overdraw_frag.spv"))?,
            forward_clay_fs: gpu.load_spirv_module(include_spv!("forward_clay_frag.spv"))?,
            forward_xray_fs: gpu.load_spirv_module(include_spv!("forward_xray_frag.spv"))?,
            forward_wireframe_vs: gpu
                .load_spirv_module(include_spv!("forward_wireframe_vert.spv"))?,
            forward_wireframe_fs: gpu
                .load_spirv_module(include_spv!("forward_wireframe_frag.spv"))?,
            forward_pointcloud_depth_fs: gpu
                .load_spirv_module(include_spv!("forward_pointcloud_depth_frag.spv"))?,
            forward_points_vs: gpu.load_spirv_module(include_spv!("forward_points_vert.spv"))?,
            forward_points_fs: gpu.load_spirv_module(include_spv!("forward_points_frag.spv"))?,
            skin_mask_fs: gpu.load_spirv_module(include_spv!("skin_mask_frag.spv"))?,
            skybox_vs: gpu.load_spirv_module(include_spv!("skybox_vert.spv"))?,
            skybox_fs: gpu.load_spirv_module(include_spv!("skybox_frag.spv"))?,
            fullscreen_vs: gpu.load_spirv_module(include_spv!("fullscreen_vert.spv"))?,
            post_tonemap_fs: gpu.load_spirv_module(include_spv!("post_tonemap_frag.spv"))?,
        };

        let post_tonemap = build_graphics_pso(
            &device,
            desc.post_tonemap_pipeline_layout,
            modules.fullscreen_vs,
            Some(modules.post_tonemap_fs),
            0,
            &[vk::Format::B8G8R8A8_SRGB],
            None,
            1,
            BlendMode::Opaque,
            false,
            false,
            false,
            RasterCullKey {
                double_sided: true,
                mirrored_winding: false,
            },
        )?;

        let cs_bake_studio_cubemap = build_compute_one(
            gpu,
            desc.ibl_single_storage_pipeline_layout,
            include_spv!("ibl_studio_cube_comp.spv"),
        )?;
        let cs_equirect_to_cubemap = build_compute_one(
            gpu,
            desc.ibl_filter_pipeline_layout,
            include_spv!("ibl_equirect_to_cube_comp.spv"),
        )?;
        let cs_prefilter_ggx_cubemap = build_compute_one(
            gpu,
            desc.ibl_filter_pipeline_layout,
            include_spv!("ibl_prefilter_ggx_comp.spv"),
        )?;
        let cs_bake_dfg_lut = build_compute_one(
            gpu,
            desc.ibl_single_storage_pipeline_layout,
            include_spv!("ibl_dfg_lut_comp.spv"),
        )?;
        let cs_bake_skin_sss_lut = build_compute_one(
            gpu,
            desc.ibl_single_storage_pipeline_layout,
            include_spv!("ibl_skin_sss_lut_comp.spv"),
        )?;
        let cs_hiz_init = build_compute_one(
            gpu,
            desc.hiz_pipeline_layout,
            include_spv!("hiz_init_comp.spv"),
        )?;
        let cs_hiz_downsample = build_compute_one(
            gpu,
            desc.hiz_pipeline_layout,
            include_spv!("hiz_downsample_comp.spv"),
        )?;
        let cs_gtao = build_compute_one(
            gpu,
            desc.gtao_pipeline_layout,
            include_spv!("gtao_comp.spv"),
        )?;
        let cs_gtao_upsample = build_compute_one(
            gpu,
            desc.gtao_upsample_pipeline_layout,
            include_spv!("gtao_upsample_comp.spv"),
        )?;
        let cs_ssr = build_compute_one(gpu, desc.ssr_pipeline_layout, include_spv!("ssr_comp.spv"))?;
        let cs_sss_separable = build_compute_one(
            gpu,
            desc.sss_pipeline_layout,
            include_spv!("sss_separable_comp.spv"),
        )?;
        let cs_taa = build_compute_one(gpu, desc.taa_pipeline_layout, include_spv!("taa_comp.spv"))?;
        let cs_bloom_downsample = build_compute_one(
            gpu,
            desc.bloom_down_pipeline_layout,
            include_spv!("bloom_downsample_comp.spv"),
        )?;
        let cs_bloom_upsample = build_compute_one(
            gpu,
            desc.bloom_up_pipeline_layout,
            include_spv!("bloom_upsample_comp.spv"),
        )?;
        let cs_dof_coc = build_compute_one(
            gpu,
            desc.gtao_pipeline_layout,
            include_spv!("dof_coc_comp.spv"),
        )?;
        let cs_dof_gather = build_compute_one(
            gpu,
            desc.bloom_down_pipeline_layout,
            include_spv!("dof_gather_comp.spv"),
        )?;

        let mut this = Self {
            device,
            scene_layout: desc.scene_pipeline_layout,
            modules,
            aux_psos: HashMap::new(),
            forward_psos: HashMap::new(),
            fiber_psos: HashMap::new(),
            skybox_psos: HashMap::new(),
            post_tonemap,
            cs_bake_studio_cubemap,
            cs_equirect_to_cubemap,
            cs_prefilter_ggx_cubemap,
            cs_bake_dfg_lut,
            cs_bake_skin_sss_lut,
            cs_hiz_init,
            cs_hiz_downsample,
            cs_gtao,
            cs_gtao_upsample,
            cs_ssr,
            cs_sss_separable,
            cs_taa,
            cs_bloom_downsample,
            cs_bloom_upsample,
            cs_dof_coc,
            cs_dof_gather,
            destroyed: false,
        };

        this.ensure_skybox_pso(1)?;
        if gpu.capabilities().supports_msaa_4x {
            this.ensure_skybox_pso(4)?;
        }

        Ok(this)
    }

    pub fn ensure_plan_psos(&mut self, plan: &FramePlan3d, use_msaa: bool) -> Result<(), GpuError> {
        let active_samples = if use_msaa { plan.msaa_samples } else { 1 };
        self.ensure_skybox_pso(active_samples)?;

        // Shadow PSOs
        if plan.run_shadows {
            for item in &plan.shadow_casters_opaque {
                let kind = if item.alpha_masked {
                    if item.material_class == MAT_CLASS_UNLIT {
                        AuxPassKind::ShadowMaskedUnlit
                    } else {
                        AuxPassKind::ShadowMaskedStandard
                    }
                } else {
                    AuxPassKind::ShadowOpaque {
                        disp: has_disp(item.spec_bits),
                    }
                };
                self.ensure_aux_pso(AuxPsoKey {
                    kind,
                    cull: RasterCullKey::from_item(item),
                })?;
            }
            for item in &plan.shadow_casters_fiber {
                self.ensure_aux_pso(AuxPsoKey {
                    kind: AuxPassKind::ShadowFiber,
                    cull: RasterCullKey::fiber(item),
                })?;
            }
        }

        // Prepass + Skin mask PSOs
        if plan.run_aux_prepass {
            for item in &plan.opaque_draws {
                let kind = if item.alpha_masked {
                    if item.material_class == MAT_CLASS_UNLIT {
                        AuxPassKind::DepthVelocityMaskedUnlit
                    } else {
                        AuxPassKind::DepthVelocityMaskedStandard
                    }
                } else {
                    AuxPassKind::DepthVelocityOpaque {
                        disp: has_disp(item.spec_bits),
                    }
                };
                self.ensure_aux_pso(AuxPsoKey {
                    kind,
                    cull: RasterCullKey::from_item(item),
                })?;
            }
            for item in &plan.masked_fiber_draws {
                self.ensure_aux_pso(AuxPsoKey {
                    kind: AuxPassKind::DepthVelocityFiber,
                    cull: RasterCullKey::fiber(item),
                })?;
            }
            if plan.run_skin_mask {
                for item in &plan.skin_mask_draws {
                    self.ensure_aux_pso(AuxPsoKey {
                        kind: AuxPassKind::SkinMask {
                            disp: has_disp(item.spec_bits),
                        },
                        cull: RasterCullKey::from_item(item),
                    })?;
                }
            }
        }

        // Overdraw, X-Ray, Wireframe, PointCloud, Clay or Forward/Transparent PSOs
        if plan.run_overdraw {
            for item in plan.opaque_draws.iter().chain(plan.transparent_draws.iter()) {
                self.ensure_aux_pso(AuxPsoKey {
                    kind: AuxPassKind::OverdrawMain {
                        disp: has_disp(item.spec_bits),
                    },
                    cull: RasterCullKey::from_item(item),
                })?;
            }
            for item in &plan.masked_fiber_draws {
                self.ensure_aux_pso(AuxPsoKey {
                    kind: AuxPassKind::OverdrawFiber,
                    cull: RasterCullKey::fiber(item),
                })?;
            }
        } else if plan.run_xray {
            for item in plan.opaque_draws.iter().chain(plan.transparent_draws.iter()) {
                self.ensure_aux_pso(AuxPsoKey {
                    kind: AuxPassKind::XRayMain {
                        disp: has_disp(item.spec_bits),
                    },
                    cull: RasterCullKey::from_item(item),
                })?;
            }
            for item in &plan.masked_fiber_draws {
                self.ensure_aux_pso(AuxPsoKey {
                    kind: AuxPassKind::XRayFiber,
                    cull: RasterCullKey::fiber(item),
                })?;
            }
        } else if plan.run_wireframe {
            for item in plan.opaque_draws.iter().chain(plan.masked_fiber_draws.iter()) {
                self.ensure_aux_pso(AuxPsoKey {
                    kind: AuxPassKind::WireframeMain {
                        disp: has_disp(item.spec_bits),
                    },
                    cull: RasterCullKey::from_item(item),
                })?;
            }
        } else if plan.run_point_cloud {
            for item in &plan.opaque_draws {
                self.ensure_aux_pso(AuxPsoKey {
                    kind: AuxPassKind::PointCloudDepth {
                        disp: has_disp(item.spec_bits),
                    },
                    cull: RasterCullKey::from_item(item),
                })?;
            }
            for item in plan.opaque_draws.iter().chain(plan.masked_fiber_draws.iter()) {
                self.ensure_aux_pso(AuxPsoKey {
                    kind: AuxPassKind::PointsMain {
                        disp: has_disp(item.spec_bits),
                    },
                    cull: RasterCullKey {
                        double_sided: true,
                        mirrored_winding: false,
                    },
                })?;
            }
        } else if plan.run_clay {
            for item in &plan.opaque_draws {
                self.ensure_aux_pso(AuxPsoKey {
                    kind: AuxPassKind::ClayMain {
                        sample_count: active_samples,
                        disp: has_disp(item.spec_bits),
                    },
                    cull: RasterCullKey::from_item(item),
                })?;
            }
            for item in &plan.masked_fiber_draws {
                self.ensure_aux_pso(AuxPsoKey {
                    kind: AuxPassKind::ClayFiber {
                        sample_count: active_samples,
                    },
                    cull: RasterCullKey::fiber(item),
                })?;
            }
        } else {
            for item in &plan.opaque_draws {
                self.ensure_forward_pso(ForwardVkPsoKey::for_opaque_item(item, active_samples))?;
            }
            for item in &plan.masked_fiber_draws {
                self.ensure_fiber_pso(FiberVkPsoKey {
                    sample_count: active_samples,
                    is_fringe: false,
                    mirrored_winding: item.mirrored_winding,
                })?;
            }
            let trans_samples = if plan.split_transparent_pass {
                1
            } else {
                active_samples
            };
            for item in &plan.fiber_fringe_draws {
                self.ensure_fiber_pso(FiberVkPsoKey {
                    sample_count: trans_samples,
                    is_fringe: true,
                    mirrored_winding: item.mirrored_winding,
                })?;
            }
            for item in &plan.transparent_draws {
                self.ensure_forward_pso(ForwardVkPsoKey::for_transparent_item(
                    item,
                    trans_samples,
                ))?;
            }
        }

        Ok(())
    }

    fn ensure_skybox_pso(&mut self, sample_count: u32) -> Result<(), GpuError> {
        if self.skybox_psos.contains_key(&sample_count) {
            return Ok(());
        }
        let pso = build_graphics_pso(
            &self.device,
            self.scene_layout,
            self.modules.skybox_vs,
            Some(self.modules.skybox_fs),
            0,
            &[vk::Format::R16G16B16A16_SFLOAT],
            Some(vk::Format::D32_SFLOAT),
            sample_count,
            BlendMode::Opaque,
            false,
            true,
            false,
            RasterCullKey {
                double_sided: true,
                mirrored_winding: false,
            },
        )?;
        self.skybox_psos.insert(sample_count, pso);
        Ok(())
    }

    fn ensure_fiber_pso(&mut self, key: FiberVkPsoKey) -> Result<(), GpuError> {
        if self.fiber_psos.contains_key(&key) {
            return Ok(());
        }
        let (vs, fs, blend, depth_write) = if key.is_fringe {
            (
                self.modules.forward_fiber_vs,
                self.modules.forward_fiber_fringe_fs,
                BlendMode::PremultipliedAlpha,
                false,
            )
        } else {
            (
                self.modules.forward_fiber_core_vs,
                self.modules.forward_fiber_core_fs,
                BlendMode::Opaque,
                true,
            )
        };
        let pso = build_graphics_pso(
            &self.device,
            self.scene_layout,
            vs,
            Some(fs),
            0,
            &[vk::Format::R16G16B16A16_SFLOAT],
            Some(vk::Format::D32_SFLOAT),
            key.sample_count,
            blend,
            false,
            true,
            depth_write,
            RasterCullKey {
                double_sided: true,
                mirrored_winding: key.mirrored_winding,
            },
        )?;
        self.fiber_psos.insert(key, pso);
        Ok(())
    }

    fn ensure_forward_pso(&mut self, key: ForwardVkPsoKey) -> Result<(), GpuError> {
        if self.forward_psos.contains_key(&key) {
            return Ok(());
        }
        let fs = match key.material_class {
            MAT_CLASS_STANDARD => self.modules.forward_standard_fs,
            MAT_CLASS_LAYERED_SURFACE => self.modules.forward_layered_fs,
            MAT_CLASS_DIELECTRIC_SHELL => self.modules.forward_shell_fs,
            MAT_CLASS_WET_SURFACE => self.modules.forward_wet_fs,
            MAT_CLASS_UNLIT => self.modules.forward_unlit_fs,
            MAT_CLASS_COMPOSABLE_TISSUE => self.modules.forward_tissue_fs,
            MAT_CLASS_REFRACTIVE_CHAMBER => self.modules.forward_chamber_fs,
            MAT_CLASS_MINERALIZED_WET => self.modules.forward_mineralized_fs,
            _ => self.modules.forward_standard_fs,
        };
        let (blend, depth_write) = if key.premultiplied_alpha {
            (BlendMode::PremultipliedAlpha, false)
        } else {
            (BlendMode::Opaque, true)
        };
        let pso = build_graphics_pso(
            &self.device,
            self.scene_layout,
            self.modules.forward_main_vs,
            Some(fs),
            key.spec_bits,
            &[vk::Format::R16G16B16A16_SFLOAT],
            Some(vk::Format::D32_SFLOAT),
            key.sample_count,
            blend,
            key.alpha_to_coverage,
            true,
            depth_write,
            key.cull,
        )?;
        self.forward_psos.insert(key, pso);
        Ok(())
    }

    fn ensure_aux_pso(&mut self, key: AuxPsoKey) -> Result<(), GpuError> {
        if self.aux_psos.contains_key(&key) {
            return Ok(());
        }
        let disp_bit = 1u32 << FC_HAS_VERTEX_DISPLACEMENT;
        let pso = match key.kind {
            AuxPassKind::ShadowOpaque { disp } => build_graphics_pso(
                &self.device,
                self.scene_layout,
                self.modules.shadow_opaque_vs,
                None,
                if disp { disp_bit } else { 0 },
                &[],
                Some(vk::Format::D32_SFLOAT),
                1,
                BlendMode::Opaque,
                false,
                true,
                true,
                key.cull,
            )?,
            AuxPassKind::ShadowMaskedStandard => build_graphics_pso(
                &self.device,
                self.scene_layout,
                self.modules.shadow_masked_vs,
                Some(self.modules.shadow_masked_std_fs),
                0,
                &[],
                Some(vk::Format::D32_SFLOAT),
                1,
                BlendMode::Opaque,
                false,
                true,
                true,
                key.cull,
            )?,
            AuxPassKind::ShadowMaskedUnlit => build_graphics_pso(
                &self.device,
                self.scene_layout,
                self.modules.shadow_masked_vs,
                Some(self.modules.shadow_masked_unlit_fs),
                0,
                &[],
                Some(vk::Format::D32_SFLOAT),
                1,
                BlendMode::Opaque,
                false,
                true,
                true,
                key.cull,
            )?,
            AuxPassKind::ShadowFiber => build_graphics_pso(
                &self.device,
                self.scene_layout,
                self.modules.shadow_fiber_vs,
                Some(self.modules.shadow_fiber_fs),
                0,
                &[],
                Some(vk::Format::D32_SFLOAT),
                1,
                BlendMode::Opaque,
                false,
                true,
                true,
                key.cull,
            )?,
            AuxPassKind::DepthVelocityOpaque { disp } => build_graphics_pso(
                &self.device,
                self.scene_layout,
                self.modules.dv_vs,
                Some(self.modules.dv_fs),
                if disp { disp_bit } else { 0 },
                &[vk::Format::R16G16B16A16_SFLOAT, vk::Format::R16G16_SFLOAT],
                Some(vk::Format::D32_SFLOAT),
                1,
                BlendMode::Opaque,
                false,
                true,
                true,
                key.cull,
            )?,
            AuxPassKind::DepthVelocityMaskedStandard => build_graphics_pso(
                &self.device,
                self.scene_layout,
                self.modules.dv_masked_vs,
                Some(self.modules.dv_masked_std_fs),
                0,
                &[vk::Format::R16G16B16A16_SFLOAT, vk::Format::R16G16_SFLOAT],
                Some(vk::Format::D32_SFLOAT),
                1,
                BlendMode::Opaque,
                false,
                true,
                true,
                key.cull,
            )?,
            AuxPassKind::DepthVelocityMaskedUnlit => build_graphics_pso(
                &self.device,
                self.scene_layout,
                self.modules.dv_masked_vs,
                Some(self.modules.dv_masked_unlit_fs),
                0,
                &[vk::Format::R16G16B16A16_SFLOAT, vk::Format::R16G16_SFLOAT],
                Some(vk::Format::D32_SFLOAT),
                1,
                BlendMode::Opaque,
                false,
                true,
                true,
                key.cull,
            )?,
            AuxPassKind::DepthVelocityFiber => build_graphics_pso(
                &self.device,
                self.scene_layout,
                self.modules.dv_fiber_vs,
                Some(self.modules.dv_fiber_fs),
                0,
                &[vk::Format::R16G16B16A16_SFLOAT, vk::Format::R16G16_SFLOAT],
                Some(vk::Format::D32_SFLOAT),
                1,
                BlendMode::Opaque,
                false,
                true,
                true,
                key.cull,
            )?,
            AuxPassKind::SkinMask { disp } => build_graphics_pso(
                &self.device,
                self.scene_layout,
                self.modules.forward_main_vs,
                Some(self.modules.skin_mask_fs),
                if disp { disp_bit } else { 0 },
                &[vk::Format::R8_UNORM],
                Some(vk::Format::D32_SFLOAT),
                1,
                BlendMode::Opaque,
                false,
                true,
                false,
                key.cull,
            )?,
            AuxPassKind::OverdrawMain { disp } => build_graphics_pso(
                &self.device,
                self.scene_layout,
                self.modules.forward_main_vs,
                Some(self.modules.forward_overdraw_fs),
                if disp { disp_bit } else { 0 },
                &[vk::Format::R16G16B16A16_SFLOAT],
                Some(vk::Format::D32_SFLOAT),
                1,
                BlendMode::Additive,
                false,
                false,
                false,
                key.cull,
            )?,
            AuxPassKind::OverdrawFiber => build_graphics_pso(
                &self.device,
                self.scene_layout,
                self.modules.forward_fiber_vs,
                Some(self.modules.forward_overdraw_fs),
                0,
                &[vk::Format::R16G16B16A16_SFLOAT],
                Some(vk::Format::D32_SFLOAT),
                1,
                BlendMode::Additive,
                false,
                false,
                false,
                key.cull,
            )?,
            AuxPassKind::XRayMain { disp } => build_graphics_pso(
                &self.device,
                self.scene_layout,
                self.modules.forward_main_vs,
                Some(self.modules.forward_xray_fs),
                if disp { disp_bit } else { 0 },
                &[vk::Format::R16G16B16A16_SFLOAT],
                Some(vk::Format::D32_SFLOAT),
                1,
                BlendMode::Additive,
                false,
                false,
                false,
                key.cull,
            )?,
            AuxPassKind::XRayFiber => build_graphics_pso(
                &self.device,
                self.scene_layout,
                self.modules.forward_fiber_vs,
                Some(self.modules.forward_xray_fs),
                0,
                &[vk::Format::R16G16B16A16_SFLOAT],
                Some(vk::Format::D32_SFLOAT),
                1,
                BlendMode::Additive,
                false,
                false,
                false,
                key.cull,
            )?,
            AuxPassKind::WireframeMain { disp } => build_graphics_pso(
                &self.device,
                self.scene_layout,
                self.modules.forward_wireframe_vs,
                Some(self.modules.forward_wireframe_fs),
                if disp { disp_bit } else { 0 },
                &[vk::Format::R16G16B16A16_SFLOAT],
                Some(vk::Format::D32_SFLOAT),
                1,
                BlendMode::Opaque,
                false,
                true,
                true,
                key.cull,
            )?,
            AuxPassKind::PointCloudDepth { disp } => build_graphics_pso(
                &self.device,
                self.scene_layout,
                self.modules.forward_main_vs,
                Some(self.modules.forward_pointcloud_depth_fs),
                if disp { disp_bit } else { 0 },
                &[vk::Format::R16G16B16A16_SFLOAT],
                Some(vk::Format::D32_SFLOAT),
                1,
                BlendMode::Opaque,
                false,
                true,
                true,
                key.cull,
            )?,
            AuxPassKind::PointsMain { disp } => build_graphics_pso(
                &self.device,
                self.scene_layout,
                self.modules.forward_points_vs,
                Some(self.modules.forward_points_fs),
                if disp { disp_bit } else { 0 },
                &[vk::Format::R16G16B16A16_SFLOAT],
                Some(vk::Format::D32_SFLOAT),
                1,
                BlendMode::Opaque,
                false,
                true,
                false,
                key.cull,
            )?,
            AuxPassKind::ClayMain { sample_count, disp } => build_graphics_pso(
                &self.device,
                self.scene_layout,
                self.modules.forward_main_vs,
                Some(self.modules.forward_clay_fs),
                if disp { disp_bit } else { 0 },
                &[vk::Format::R16G16B16A16_SFLOAT],
                Some(vk::Format::D32_SFLOAT),
                sample_count,
                BlendMode::Opaque,
                false,
                true,
                true,
                key.cull,
            )?,
            AuxPassKind::ClayFiber { sample_count } => build_graphics_pso(
                &self.device,
                self.scene_layout,
                self.modules.forward_fiber_vs,
                Some(self.modules.forward_clay_fs),
                0,
                &[vk::Format::R16G16B16A16_SFLOAT],
                Some(vk::Format::D32_SFLOAT),
                sample_count,
                BlendMode::Opaque,
                false,
                true,
                true,
                key.cull,
            )?,
        };
        self.aux_psos.insert(key, pso);
        Ok(())
    }

    #[inline]
    pub fn aux_pso(&self, key: AuxPsoKey) -> vk::Pipeline {
        self.aux_psos[&key]
    }

    #[inline]
    pub fn forward_pso(&self, key: ForwardVkPsoKey) -> vk::Pipeline {
        self.forward_psos[&key]
    }

    #[inline]
    pub fn fiber_pso(&self, key: FiberVkPsoKey) -> vk::Pipeline {
        self.fiber_psos[&key]
    }

    #[inline]
    pub fn skybox_pso(&self, sample_count: u32) -> vk::Pipeline {
        self.skybox_psos
            .get(&sample_count)
            .copied()
            .unwrap_or_else(|| self.skybox_psos[&1])
    }

    pub fn destroy(&mut self) {
        if self.destroyed {
            return;
        }
        self.destroyed = true;
        unsafe {
            let _ = self.device.device_wait_idle();
            for (_, p) in self.aux_psos.drain() {
                self.device.destroy_pipeline(p, None);
            }
            for (_, p) in self.forward_psos.drain() {
                self.device.destroy_pipeline(p, None);
            }
            for (_, p) in self.fiber_psos.drain() {
                self.device.destroy_pipeline(p, None);
            }
            for (_, p) in self.skybox_psos.drain() {
                self.device.destroy_pipeline(p, None);
            }
            for p in [
                self.post_tonemap,
                self.cs_bake_studio_cubemap,
                self.cs_equirect_to_cubemap,
                self.cs_prefilter_ggx_cubemap,
                self.cs_bake_dfg_lut,
                self.cs_bake_skin_sss_lut,
                self.cs_hiz_init,
                self.cs_hiz_downsample,
                self.cs_gtao,
                self.cs_gtao_upsample,
                self.cs_ssr,
                self.cs_sss_separable,
                self.cs_taa,
                self.cs_bloom_downsample,
                self.cs_bloom_upsample,
                self.cs_dof_coc,
                self.cs_dof_gather,
            ] {
                self.device.destroy_pipeline(p, None);
            }
            for m in self.modules.all() {
                self.device.destroy_shader_module(m, None);
            }
        }
    }
}

impl Drop for VulkanPipelines {
    fn drop(&mut self) {
        self.destroy();
    }
}

#[inline]
pub fn has_disp(spec_bits: u32) -> bool {
    (spec_bits & (1u32 << FC_HAS_VERTEX_DISPLACEMENT)) != 0
}

#[derive(Clone, Copy)]
enum BlendMode {
    Opaque,
    PremultipliedAlpha,
    Additive,
}

fn build_compute_one(
    gpu: &VulkanGpu,
    layout: vk::PipelineLayout,
    spv: &[u8],
) -> Result<vk::Pipeline, GpuError> {
    let module = gpu.load_spirv_module(spv)?;
    let dev = gpu.vk_device();
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(ENTRY_MAIN);
    let info = [vk::ComputePipelineCreateInfo::default()
        .stage(stage)
        .layout(layout)];
    let res = unsafe {
        dev.create_compute_pipelines(vk::PipelineCache::null(), &info, None)
            .map_err(|(_, e)| GpuError::Backend(format!("vkCreateComputePipelines failed: {e}")))
    };
    unsafe {
        dev.destroy_shader_module(module, None);
    }
    Ok(res?[0])
}

#[allow(clippy::too_many_arguments)]
fn build_graphics_pso(
    device: &ash::Device,
    layout: vk::PipelineLayout,
    vs: vk::ShaderModule,
    fs: Option<vk::ShaderModule>,
    spec_bits: u32,
    color_formats: &[vk::Format],
    depth_format: Option<vk::Format>,
    sample_count: u32,
    blend: BlendMode,
    alpha_to_coverage: bool,
    depth_test: bool,
    depth_write: bool,
    cull: RasterCullKey,
) -> Result<vk::Pipeline, GpuError> {
    // SPIR-V bool specialization constants use 4-byte `VkBool32` values (`0` or `1`)!
    let mut entries = [vk::SpecializationMapEntry::default(); FC_SPECIALIZATION_COUNT];
    let mut values = [0u32; FC_SPECIALIZATION_COUNT];
    for i in 0..FC_SPECIALIZATION_COUNT {
        entries[i] = vk::SpecializationMapEntry {
            constant_id: i as u32,
            offset: (i * 4) as u32,
            size: 4,
        };
        values[i] = u32::from((spec_bits & (1u32 << i)) != 0);
    }
    let val_bytes: &[u8] = bytemuck::cast_slice(&values);
    let spec_info = vk::SpecializationInfo::default()
        .map_entries(&entries)
        .data(val_bytes);

    let mut stages = Vec::with_capacity(2);
    stages.push(
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vs)
            .name(ENTRY_MAIN)
            .specialization_info(&spec_info),
    );
    if let Some(fs_mod) = fs {
        stages.push(
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(fs_mod)
                .name(ENTRY_MAIN)
                .specialization_info(&spec_info),
        );
    }

    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);

    let (cull_mode, front_face) = cull.to_vk();
    let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
        .depth_clamp_enable(false)
        .rasterizer_discard_enable(false)
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(cull_mode)
        .front_face(front_face)
        .line_width(1.0);

    let vk_samples = match sample_count {
        4 => vk::SampleCountFlags::TYPE_4,
        2 => vk::SampleCountFlags::TYPE_2,
        _ => vk::SampleCountFlags::TYPE_1,
    };
    let multisample = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk_samples)
        .alpha_to_coverage_enable(alpha_to_coverage && sample_count > 1);

    let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(depth_test && depth_format.is_some())
        .depth_write_enable(depth_write && depth_format.is_some())
        .depth_compare_op(if depth_test {
            vk::CompareOp::GREATER_OR_EQUAL
        } else {
            vk::CompareOp::ALWAYS
        });

    let att_template = match blend {
        BlendMode::Opaque => vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(false)
            .color_write_mask(vk::ColorComponentFlags::RGBA),
        BlendMode::PremultipliedAlpha => vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(true)
            .src_color_blend_factor(vk::BlendFactor::ONE)
            .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .color_blend_op(vk::BlendOp::ADD)
            .src_alpha_blend_factor(vk::BlendFactor::ONE)
            .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .alpha_blend_op(vk::BlendOp::ADD)
            .color_write_mask(vk::ColorComponentFlags::RGBA),
        BlendMode::Additive => vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(true)
            .src_color_blend_factor(vk::BlendFactor::ONE)
            .dst_color_blend_factor(vk::BlendFactor::ONE)
            .color_blend_op(vk::BlendOp::ADD)
            .src_alpha_blend_factor(vk::BlendFactor::ONE)
            .dst_alpha_blend_factor(vk::BlendFactor::ONE)
            .alpha_blend_op(vk::BlendOp::ADD)
            .color_write_mask(vk::ColorComponentFlags::RGBA),
    };
    let blend_atts = vec![att_template; color_formats.len()];
    let color_blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_atts);

    let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic_state =
        vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);

    let mut rendering_info = vk::PipelineRenderingCreateInfo::default()
        .color_attachment_formats(color_formats)
        .depth_attachment_format(depth_format.unwrap_or(vk::Format::UNDEFINED));

    let gp_info = [vk::GraphicsPipelineCreateInfo::default()
        .push_next(&mut rendering_info)
        .stages(&stages)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&input_assembly)
        .viewport_state(&viewport_state)
        .rasterization_state(&rasterizer)
        .multisample_state(&multisample)
        .depth_stencil_state(&depth_stencil)
        .color_blend_state(&color_blend)
        .dynamic_state(&dynamic_state)
        .layout(layout)];

    let res = unsafe {
        device
            .create_graphics_pipelines(vk::PipelineCache::null(), &gp_info, None)
            .map_err(|(_, e)| GpuError::Backend(format!("vkCreateGraphicsPipelines failed: {e}")))
    }?;
    Ok(res[0])
}
