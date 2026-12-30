//! Metal 3.1 render & compute pipeline cache built from precompiled `render3d.metallib` (§4.2)
//! with `MTLFunctionConstantValues` compile-time specialization (`0..=13`) across all 9 material classes.

use std::collections::HashMap;
use std::ptr::NonNull;

use primat_gpu::metal_sys::objc2::rc::Retained;
use primat_gpu::metal_sys::objc2::runtime::ProtocolObject;
use primat_gpu::metal_sys::objc2_foundation::NSString;
use primat_gpu::metal_sys::objc2_metal::{
    MTLBlendFactor, MTLBlendOperation, MTLCompareFunction, MTLComputePipelineState, MTLDataType,
    MTLDepthStencilDescriptor, MTLDepthStencilState, MTLDevice, MTLFunction,
    MTLFunctionConstantValues, MTLLibrary, MTLPixelFormat, MTLRenderPipelineDescriptor,
    MTLRenderPipelineState,
};
use primat_gpu::{GpuError, MetalGpu};

use crate::abi::{
    FC_HAS_VERTEX_DISPLACEMENT, FC_SPECIALIZATION_COUNT, MAT_CLASS_COMPOSABLE_TISSUE,
    MAT_CLASS_DIELECTRIC_SHELL, MAT_CLASS_LAYERED_SURFACE, MAT_CLASS_MINERALIZED_WET,
    MAT_CLASS_REFRACTIVE_CHAMBER, MAT_CLASS_STANDARD, MAT_CLASS_UNLIT, MAT_CLASS_WET_SURFACE,
};
use crate::plan::{FramePlan3d, PlannedDrawItem};

#[cfg(primat_has_render3d_metallib)]
const PREBUILT_RENDER3D_METALLIB: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/render3d.metallib"));

/// Specialization cache key for non-fiber forward PBR & compositional material PSOs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ForwardPsoKey {
    pub sample_count: u32,
    pub material_class: u32,
    pub spec_bits: u32,
    pub premultiplied_alpha: bool,
    pub alpha_to_coverage: bool,
}

impl ForwardPsoKey {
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
        }
    }
}

/// Fixed per-sample-count forward pipelines for fibers, clay, and skybox.
pub struct FixedForwardSet {
    pub fiber_core: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    pub fiber_fringe: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    pub clay_main: [Retained<ProtocolObject<dyn MTLRenderPipelineState>>; 2],
    pub clay_fiber: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    pub skybox: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
}

/// Complete cache of Metal render pipelines, specialized material PSOs, compute kernels, and depth-stencil states.
pub struct MetalPipelines {
    library: Retained<ProtocolObject<dyn MTLLibrary>>,

    // Depth-stencil states (Reversed-Z: near=1.0, far=0.0, clear=0.0)
    pub depth_write_ge: Retained<ProtocolObject<dyn MTLDepthStencilState>>,
    pub depth_read_ge: Retained<ProtocolObject<dyn MTLDepthStencilState>>,
    pub depth_disabled: Retained<ProtocolObject<dyn MTLDepthStencilState>>,

    // Shadow pipelines (1x Depth32Float); `[0]` = no displacement, `[1]` = vertex displacement
    pub shadow_opaque: [Retained<ProtocolObject<dyn MTLRenderPipelineState>>; 2],
    pub shadow_masked_standard: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    pub shadow_masked_unlit: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    pub shadow_fiber: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,

    // Aux Depth / Normal-Roughness / Velocity prepass pipelines (1x)
    pub depth_velocity_opaque: [Retained<ProtocolObject<dyn MTLRenderPipelineState>>; 2],
    pub depth_velocity_masked_standard: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    pub depth_velocity_masked_unlit: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    pub depth_velocity_fiber: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,

    // Additive Overdraw & X-Ray Debug pipelines (1x RGBA16Float, ONE + ONE)
    pub overdraw_main: [Retained<ProtocolObject<dyn MTLRenderPipelineState>>; 2],
    pub overdraw_fiber: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    pub xray_main: [Retained<ProtocolObject<dyn MTLRenderPipelineState>>; 2],
    pub xray_fiber: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,

    // Portable Wireframe & Point Cloud pipelines (1x RGBA16Float + Depth32Float)
    pub wireframe_main: [Retained<ProtocolObject<dyn MTLRenderPipelineState>>; 2],
    pub pointcloud_depth: [Retained<ProtocolObject<dyn MTLRenderPipelineState>>; 2],
    pub points_main: [Retained<ProtocolObject<dyn MTLRenderPipelineState>>; 2],

    // SSS mask pass pipelines (`vs_forward_main` + `fs_skin_mask`, 1x R8Unorm + Depth32Float read)
    pub skin_mask: [Retained<ProtocolObject<dyn MTLRenderPipelineState>>; 2],

    // Fixed forward pipelines keyed by sample count (1, 2, 4) and specialized material PSO cache
    fixed_forward_sets: HashMap<u32, FixedForwardSet>,
    specialized_forward: HashMap<ForwardPsoKey, Retained<ProtocolObject<dyn MTLRenderPipelineState>>>,

    // Final Post-Tonemap pipeline (1x BGRA8Unorm_sRGB)
    pub post_tonemap: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,

    // Compute pipelines: IBL & LUT bake
    pub cs_bake_studio_cubemap: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub cs_equirect_to_cubemap: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub cs_prefilter_ggx_cubemap: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub cs_bake_dfg_lut: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub cs_bake_skin_sss_lut: Retained<ProtocolObject<dyn MTLComputePipelineState>>,

    // Compute pipelines: Screen-space effects & post-FX
    pub cs_hiz_init: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub cs_hiz_downsample: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub cs_gtao: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub cs_gtao_upsample: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub cs_ssr: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub cs_sss_separable: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub cs_taa: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub cs_bloom_downsample: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub cs_bloom_upsample: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub cs_dof_coc: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub cs_dof_gather: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
}

impl MetalPipelines {
    pub fn new(gpu: &MetalGpu) -> Result<Self, GpuError> {
        let library = load_render3d_library(gpu)?;
        let dev = gpu.mtl_device();

        let depth_write_ge = build_depth_state(dev, MTLCompareFunction::GreaterEqual, true)?;
        let depth_read_ge = build_depth_state(dev, MTLCompareFunction::GreaterEqual, false)?;
        let depth_disabled = build_depth_state(dev, MTLCompareFunction::Always, false)?;

        let disp_bit = 1u32 << FC_HAS_VERTEX_DISPLACEMENT;

        // Shadow pipelines
        let shadow_opaque = [
            build_shadow_pipeline(dev, &library, "vs_shadow_opaque", None, 0)?,
            build_shadow_pipeline(dev, &library, "vs_shadow_opaque", None, disp_bit)?,
        ];
        let shadow_masked_standard = build_shadow_pipeline(
            dev,
            &library,
            "vs_shadow_masked",
            Some("fs_shadow_masked_standard"),
            0,
        )?;
        let shadow_masked_unlit = build_shadow_pipeline(
            dev,
            &library,
            "vs_shadow_masked",
            Some("fs_shadow_masked_unlit"),
            0,
        )?;
        let shadow_fiber = build_shadow_pipeline(
            dev,
            &library,
            "vs_shadow_fiber",
            Some("fs_shadow_fiber"),
            0,
        )?;

        // Aux depth/normal/velocity pipelines
        let depth_velocity_opaque = [
            build_depth_velocity_pipeline(dev, &library, "vs_depth_velocity", "fs_depth_velocity", 0)?,
            build_depth_velocity_pipeline(
                dev,
                &library,
                "vs_depth_velocity",
                "fs_depth_velocity",
                disp_bit,
            )?,
        ];
        let depth_velocity_masked_standard = build_depth_velocity_pipeline(
            dev,
            &library,
            "vs_depth_velocity_masked",
            "fs_depth_velocity_masked_standard",
            0,
        )?;
        let depth_velocity_masked_unlit = build_depth_velocity_pipeline(
            dev,
            &library,
            "vs_depth_velocity_masked",
            "fs_depth_velocity_masked_unlit",
            0,
        )?;
        let depth_velocity_fiber = build_depth_velocity_pipeline(
            dev,
            &library,
            "vs_depth_velocity_fiber",
            "fs_depth_velocity_fiber",
            0,
        )?;

        // Additive overdraw & X-Ray debug pipelines
        let overdraw_main = [
            build_additive_overdraw_pipeline(dev, &library, "vs_forward_main", "fs_forward_overdraw", 0)?,
            build_additive_overdraw_pipeline(
                dev,
                &library,
                "vs_forward_main",
                "fs_forward_overdraw",
                disp_bit,
            )?,
        ];
        let overdraw_fiber =
            build_additive_overdraw_pipeline(dev, &library, "vs_forward_fiber", "fs_forward_overdraw", 0)?;
        let xray_main = [
            build_additive_overdraw_pipeline(dev, &library, "vs_forward_main", "fs_forward_xray", 0)?,
            build_additive_overdraw_pipeline(
                dev,
                &library,
                "vs_forward_main",
                "fs_forward_xray",
                disp_bit,
            )?,
        ];
        let xray_fiber =
            build_additive_overdraw_pipeline(dev, &library, "vs_forward_fiber", "fs_forward_xray", 0)?;

        // Portable Wireframe & Point Cloud diagnostic pipelines (1x)
        let wireframe_main = [
            build_render_pipeline_specialized(
                dev,
                &library,
                "vs_forward_wireframe",
                "fs_forward_wireframe",
                0,
                MTLPixelFormat::RGBA16Float,
                Some(MTLPixelFormat::Depth32Float),
                1,
                false,
                false,
            )?,
            build_render_pipeline_specialized(
                dev,
                &library,
                "vs_forward_wireframe",
                "fs_forward_wireframe",
                disp_bit,
                MTLPixelFormat::RGBA16Float,
                Some(MTLPixelFormat::Depth32Float),
                1,
                false,
                false,
            )?,
        ];
        let pointcloud_depth = [
            build_render_pipeline_specialized(
                dev,
                &library,
                "vs_forward_main",
                "fs_forward_pointcloud_depth",
                0,
                MTLPixelFormat::RGBA16Float,
                Some(MTLPixelFormat::Depth32Float),
                1,
                false,
                false,
            )?,
            build_render_pipeline_specialized(
                dev,
                &library,
                "vs_forward_main",
                "fs_forward_pointcloud_depth",
                disp_bit,
                MTLPixelFormat::RGBA16Float,
                Some(MTLPixelFormat::Depth32Float),
                1,
                false,
                false,
            )?,
        ];
        let points_main = [
            build_render_pipeline_specialized(
                dev,
                &library,
                "vs_forward_points",
                "fs_forward_points",
                0,
                MTLPixelFormat::RGBA16Float,
                Some(MTLPixelFormat::Depth32Float),
                1,
                false,
                false,
            )?,
            build_render_pipeline_specialized(
                dev,
                &library,
                "vs_forward_points",
                "fs_forward_points",
                disp_bit,
                MTLPixelFormat::RGBA16Float,
                Some(MTLPixelFormat::Depth32Float),
                1,
                false,
                false,
            )?,
        ];

        // SSS mask pipelines (`vs_forward_main` + `fs_skin_mask`)
        let skin_mask = [
            build_render_pipeline_specialized(
                dev,
                &library,
                "vs_forward_main",
                "fs_skin_mask",
                0,
                MTLPixelFormat::R8Unorm,
                Some(MTLPixelFormat::Depth32Float),
                1,
                false,
                false,
            )?,
            build_render_pipeline_specialized(
                dev,
                &library,
                "vs_forward_main",
                "fs_skin_mask",
                disp_bit,
                MTLPixelFormat::R8Unorm,
                Some(MTLPixelFormat::Depth32Float),
                1,
                false,
                false,
            )?,
        ];

        let mut fixed_forward_sets = HashMap::new();
        fixed_forward_sets.insert(1, build_fixed_forward_set(dev, &library, 1)?);
        if gpu.capabilities().supports_msaa_4x {
            fixed_forward_sets.insert(4, build_fixed_forward_set(dev, &library, 4)?);
        }

        let post_tonemap = build_render_pipeline_specialized(
            dev,
            &library,
            "vs_fullscreen",
            "fs_post_tonemap",
            0,
            MTLPixelFormat::BGRA8Unorm_sRGB,
            None,
            1,
            false,
            false,
        )?;

        // Compute kernels
        let cs_bake_studio_cubemap =
            build_compute_pipeline(dev, &library, "cs_bake_studio_cubemap")?;
        let cs_equirect_to_cubemap =
            build_compute_pipeline(dev, &library, "cs_equirect_to_cubemap")?;
        let cs_prefilter_ggx_cubemap =
            build_compute_pipeline(dev, &library, "cs_prefilter_ggx_cubemap")?;
        let cs_bake_dfg_lut = build_compute_pipeline(dev, &library, "cs_bake_dfg_lut")?;
        let cs_bake_skin_sss_lut = build_compute_pipeline(dev, &library, "cs_bake_skin_sss_lut")?;

        let cs_hiz_init = build_compute_pipeline(dev, &library, "cs_hiz_init")?;
        let cs_hiz_downsample = build_compute_pipeline(dev, &library, "cs_hiz_downsample")?;
        let cs_gtao = build_compute_pipeline(dev, &library, "cs_gtao")?;
        let cs_gtao_upsample = build_compute_pipeline(dev, &library, "cs_gtao_upsample")?;
        let cs_ssr = build_compute_pipeline(dev, &library, "cs_ssr")?;
        let cs_sss_separable = build_compute_pipeline(dev, &library, "cs_sss_separable")?;
        let cs_taa = build_compute_pipeline(dev, &library, "cs_taa")?;
        let cs_bloom_downsample = build_compute_pipeline(dev, &library, "cs_bloom_downsample")?;
        let cs_bloom_upsample = build_compute_pipeline(dev, &library, "cs_bloom_upsample")?;
        let cs_dof_coc = build_compute_pipeline(dev, &library, "cs_dof_coc")?;
        let cs_dof_gather = build_compute_pipeline(dev, &library, "cs_dof_gather")?;

        let mut this = Self {
            library,
            depth_write_ge,
            depth_read_ge,
            depth_disabled,
            shadow_opaque,
            shadow_masked_standard,
            shadow_masked_unlit,
            shadow_fiber,
            depth_velocity_opaque,
            depth_velocity_masked_standard,
            depth_velocity_masked_unlit,
            depth_velocity_fiber,
            overdraw_main,
            overdraw_fiber,
            xray_main,
            xray_fiber,
            wireframe_main,
            pointcloud_depth,
            points_main,
            skin_mask,
            fixed_forward_sets,
            specialized_forward: HashMap::new(),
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
        };

        // Pre-warm baseline unspecialized Standard & Unlit PSOs for 1x (and 4x if supported)
        let warm_samples: Vec<u32> = this.fixed_forward_sets.keys().copied().collect();
        for sc in warm_samples {
            for &(mc, premul) in &[
                (MAT_CLASS_STANDARD, false),
                (MAT_CLASS_STANDARD, true),
                (MAT_CLASS_UNLIT, false),
                (MAT_CLASS_UNLIT, true),
            ] {
                this.ensure_forward_pso(
                    dev,
                    ForwardPsoKey {
                        sample_count: sc,
                        material_class: mc,
                        spec_bits: 0,
                        premultiplied_alpha: premul,
                        alpha_to_coverage: false,
                    },
                )?;
            }
        }

        Ok(this)
    }

    /// Ensures all fixed and specialized forward/transparent PSOs needed by `plan` are compiled and cached.
    pub fn ensure_plan_psos(
        &mut self,
        device: &ProtocolObject<dyn MTLDevice>,
        plan: &FramePlan3d,
        use_msaa: bool,
    ) -> Result<(), GpuError> {
        let active_samples = if use_msaa { plan.msaa_samples } else { 1 };
        if !self.fixed_forward_sets.contains_key(&active_samples) {
            let set = build_fixed_forward_set(device, &self.library, active_samples as usize)?;
            self.fixed_forward_sets.insert(active_samples, set);
        }
        if plan.split_transparent_pass && !self.fixed_forward_sets.contains_key(&1) {
            let set = build_fixed_forward_set(device, &self.library, 1)?;
            self.fixed_forward_sets.insert(1, set);
        }

        if !plan.run_overdraw && !plan.run_xray && !plan.run_wireframe && !plan.run_point_cloud && !plan.run_clay {
            for item in &plan.opaque_draws {
                let key = ForwardPsoKey::for_opaque_item(item, active_samples);
                self.ensure_forward_pso(device, key)?;
            }
            let trans_samples = if plan.split_transparent_pass {
                1
            } else {
                active_samples
            };
            for item in &plan.transparent_draws {
                let key = ForwardPsoKey::for_transparent_item(item, trans_samples);
                self.ensure_forward_pso(device, key)?;
            }
        }
        Ok(())
    }

    pub fn ensure_forward_pso(
        &mut self,
        device: &ProtocolObject<dyn MTLDevice>,
        key: ForwardPsoKey,
    ) -> Result<(), GpuError> {
        if self.specialized_forward.contains_key(&key) {
            return Ok(());
        }
        let fs_name = forward_fs_name_for_class(key.material_class);
        let pso = build_render_pipeline_specialized(
            device,
            &self.library,
            "vs_forward_main",
            fs_name,
            key.spec_bits,
            MTLPixelFormat::RGBA16Float,
            Some(MTLPixelFormat::Depth32Float),
            key.sample_count as usize,
            key.premultiplied_alpha,
            key.alpha_to_coverage,
        )?;
        self.specialized_forward.insert(key, pso);
        Ok(())
    }

    #[inline]
    pub fn fixed_forward_set(&self, sample_count: u32) -> &FixedForwardSet {
        self.fixed_forward_sets
            .get(&sample_count)
            .unwrap_or_else(|| &self.fixed_forward_sets[&1])
    }

    #[inline]
    pub fn forward_pso(&self, key: ForwardPsoKey) -> &ProtocolObject<dyn MTLRenderPipelineState> {
        &self.specialized_forward[&key]
    }

    #[inline]
    pub fn shadow_opaque_pso(
        &self,
        spec_bits: u32,
    ) -> &ProtocolObject<dyn MTLRenderPipelineState> {
        let idx = usize::from((spec_bits & (1u32 << FC_HAS_VERTEX_DISPLACEMENT)) != 0);
        &self.shadow_opaque[idx]
    }

    #[inline]
    pub fn depth_velocity_opaque_pso(
        &self,
        spec_bits: u32,
    ) -> &ProtocolObject<dyn MTLRenderPipelineState> {
        let idx = usize::from((spec_bits & (1u32 << FC_HAS_VERTEX_DISPLACEMENT)) != 0);
        &self.depth_velocity_opaque[idx]
    }

    #[inline]
    pub fn skin_mask_pso(&self, spec_bits: u32) -> &ProtocolObject<dyn MTLRenderPipelineState> {
        let idx = usize::from((spec_bits & (1u32 << FC_HAS_VERTEX_DISPLACEMENT)) != 0);
        &self.skin_mask[idx]
    }

    #[inline]
    pub fn overdraw_main_pso(&self, spec_bits: u32) -> &ProtocolObject<dyn MTLRenderPipelineState> {
        let idx = usize::from((spec_bits & (1u32 << FC_HAS_VERTEX_DISPLACEMENT)) != 0);
        &self.overdraw_main[idx]
    }

    #[inline]
    pub fn xray_main_pso(&self, spec_bits: u32) -> &ProtocolObject<dyn MTLRenderPipelineState> {
        let idx = usize::from((spec_bits & (1u32 << FC_HAS_VERTEX_DISPLACEMENT)) != 0);
        &self.xray_main[idx]
    }

    #[inline]
    pub fn wireframe_main_pso(&self, spec_bits: u32) -> &ProtocolObject<dyn MTLRenderPipelineState> {
        let idx = usize::from((spec_bits & (1u32 << FC_HAS_VERTEX_DISPLACEMENT)) != 0);
        &self.wireframe_main[idx]
    }

    #[inline]
    pub fn pointcloud_depth_pso(
        &self,
        spec_bits: u32,
    ) -> &ProtocolObject<dyn MTLRenderPipelineState> {
        let idx = usize::from((spec_bits & (1u32 << FC_HAS_VERTEX_DISPLACEMENT)) != 0);
        &self.pointcloud_depth[idx]
    }

    #[inline]
    pub fn points_main_pso(&self, spec_bits: u32) -> &ProtocolObject<dyn MTLRenderPipelineState> {
        let idx = usize::from((spec_bits & (1u32 << FC_HAS_VERTEX_DISPLACEMENT)) != 0);
        &self.points_main[idx]
    }
}

#[inline]
fn forward_fs_name_for_class(material_class: u32) -> &'static str {
    match material_class {
        MAT_CLASS_STANDARD => "fs_forward_standard",
        MAT_CLASS_LAYERED_SURFACE => "fs_forward_layered_surface",
        MAT_CLASS_DIELECTRIC_SHELL => "fs_forward_dielectric_shell",
        MAT_CLASS_WET_SURFACE => "fs_forward_wet_surface",
        MAT_CLASS_UNLIT => "fs_forward_unlit",
        MAT_CLASS_COMPOSABLE_TISSUE => "fs_forward_composable_tissue",
        MAT_CLASS_REFRACTIVE_CHAMBER => "fs_forward_refractive_chamber",
        MAT_CLASS_MINERALIZED_WET => "fs_forward_mineralized_wet",
        _ => "fs_forward_standard",
    }
}

fn load_render3d_library(
    gpu: &MetalGpu,
) -> Result<Retained<ProtocolObject<dyn MTLLibrary>>, GpuError> {
    #[cfg(primat_has_render3d_metallib)]
    {
        gpu.load_metallib_bytes(PREBUILT_RENDER3D_METALLIB)
    }
    #[cfg(not(primat_has_render3d_metallib))]
    {
        let _ = gpu;
        Err(GpuError::Backend(
            "render3d.metallib was not compiled by build.rs".into(),
        ))
    }
}

fn build_function_constants(spec_bits: u32) -> Retained<MTLFunctionConstantValues> {
    let values = MTLFunctionConstantValues::new();
    for idx in 0..FC_SPECIALIZATION_COUNT {
        let flag: u8 = u8::from((spec_bits & (1u32 << idx)) != 0);
        unsafe {
            values.setConstantValue_type_atIndex(
                NonNull::from(&flag).cast(),
                MTLDataType::Bool,
                idx,
            );
        }
    }
    values
}

fn load_specialized_function(
    lib: &ProtocolObject<dyn MTLLibrary>,
    name: &str,
    spec_bits: u32,
) -> Result<Retained<ProtocolObject<dyn MTLFunction>>, GpuError> {
    let constants = build_function_constants(spec_bits);
    lib.newFunctionWithName_constantValues_error(&NSString::from_str(name), &constants)
        .map_err(|e| {
            GpuError::Backend(format!(
                "failed specializing Metal function `{name}` (0x{spec_bits:04X}): {e}"
            ))
        })
}

fn build_depth_state(
    device: &ProtocolObject<dyn MTLDevice>,
    compare: MTLCompareFunction,
    write_enabled: bool,
) -> Result<Retained<ProtocolObject<dyn MTLDepthStencilState>>, GpuError> {
    let desc = MTLDepthStencilDescriptor::new();
    desc.setDepthCompareFunction(compare);
    desc.setDepthWriteEnabled(write_enabled);
    device
        .newDepthStencilStateWithDescriptor(&desc)
        .ok_or_else(|| GpuError::Backend("failed creating MTLDepthStencilState".into()))
}

fn build_shadow_pipeline(
    device: &ProtocolObject<dyn MTLDevice>,
    lib: &ProtocolObject<dyn MTLLibrary>,
    vs_name: &str,
    fs_name: Option<&str>,
    spec_bits: u32,
) -> Result<Retained<ProtocolObject<dyn MTLRenderPipelineState>>, GpuError> {
    let vs = load_specialized_function(lib, vs_name, spec_bits)?;
    let desc = MTLRenderPipelineDescriptor::new();
    desc.setVertexFunction(Some(&vs));
    if let Some(fs_n) = fs_name {
        let fs = load_specialized_function(lib, fs_n, spec_bits)?;
        desc.setFragmentFunction(Some(&fs));
    }
    desc.setRasterSampleCount(1);
    desc.setDepthAttachmentPixelFormat(MTLPixelFormat::Depth32Float);
    device
        .newRenderPipelineStateWithDescriptor_error(&desc)
        .map_err(|e| GpuError::Backend(format!("shadow pipeline `{vs_name}` failed: {e}")))
}

fn build_depth_velocity_pipeline(
    device: &ProtocolObject<dyn MTLDevice>,
    lib: &ProtocolObject<dyn MTLLibrary>,
    vs_name: &str,
    fs_name: &str,
    spec_bits: u32,
) -> Result<Retained<ProtocolObject<dyn MTLRenderPipelineState>>, GpuError> {
    let vs = load_specialized_function(lib, vs_name, spec_bits)?;
    let fs = load_specialized_function(lib, fs_name, spec_bits)?;
    let desc = MTLRenderPipelineDescriptor::new();
    desc.setVertexFunction(Some(&vs));
    desc.setFragmentFunction(Some(&fs));
    desc.setRasterSampleCount(1);
    unsafe {
        desc.colorAttachments()
            .objectAtIndexedSubscript(0)
            .setPixelFormat(MTLPixelFormat::RGBA16Float);
        desc.colorAttachments()
            .objectAtIndexedSubscript(1)
            .setPixelFormat(MTLPixelFormat::RG16Float);
    }
    desc.setDepthAttachmentPixelFormat(MTLPixelFormat::Depth32Float);
    device
        .newRenderPipelineStateWithDescriptor_error(&desc)
        .map_err(|e| GpuError::Backend(format!("depth-velocity pipeline `{vs_name}` failed: {e}")))
}

fn build_fixed_forward_set(
    device: &ProtocolObject<dyn MTLDevice>,
    lib: &ProtocolObject<dyn MTLLibrary>,
    sample_count: usize,
) -> Result<FixedForwardSet, GpuError> {
    let hdr = MTLPixelFormat::RGBA16Float;
    let depth = Some(MTLPixelFormat::Depth32Float);
    let disp_bit = 1u32 << FC_HAS_VERTEX_DISPLACEMENT;
    Ok(FixedForwardSet {
        fiber_core: build_render_pipeline_specialized(
            device,
            lib,
            "vs_forward_fiber_core",
            "fs_forward_fiber_core",
            0,
            hdr,
            depth,
            sample_count,
            false,
            false,
        )?,
        fiber_fringe: build_render_pipeline_specialized(
            device,
            lib,
            "vs_forward_fiber",
            "fs_forward_fiber_fringe",
            0,
            hdr,
            depth,
            sample_count,
            true,
            false,
        )?,
        clay_main: [
            build_render_pipeline_specialized(
                device,
                lib,
                "vs_forward_main",
                "fs_forward_clay",
                0,
                hdr,
                depth,
                sample_count,
                false,
                false,
            )?,
            build_render_pipeline_specialized(
                device,
                lib,
                "vs_forward_main",
                "fs_forward_clay",
                disp_bit,
                hdr,
                depth,
                sample_count,
                false,
                false,
            )?,
        ],
        clay_fiber: build_render_pipeline_specialized(
            device,
            lib,
            "vs_forward_fiber",
            "fs_forward_clay",
            0,
            hdr,
            depth,
            sample_count,
            false,
            false,
        )?,
        skybox: build_render_pipeline_specialized(
            device,
            lib,
            "vs_skybox",
            "fs_skybox",
            0,
            hdr,
            depth,
            sample_count,
            false,
            false,
        )?,
    })
}

fn build_additive_overdraw_pipeline(
    device: &ProtocolObject<dyn MTLDevice>,
    lib: &ProtocolObject<dyn MTLLibrary>,
    vs_name: &str,
    fs_name: &str,
    spec_bits: u32,
) -> Result<Retained<ProtocolObject<dyn MTLRenderPipelineState>>, GpuError> {
    let vs = load_specialized_function(lib, vs_name, spec_bits)?;
    let fs = load_specialized_function(lib, fs_name, spec_bits)?;
    let desc = MTLRenderPipelineDescriptor::new();
    desc.setVertexFunction(Some(&vs));
    desc.setFragmentFunction(Some(&fs));
    desc.setRasterSampleCount(1);
    desc.setDepthAttachmentPixelFormat(MTLPixelFormat::Depth32Float);
    unsafe {
        let ca = desc.colorAttachments().objectAtIndexedSubscript(0);
        ca.setPixelFormat(MTLPixelFormat::RGBA16Float);
        ca.setBlendingEnabled(true);
        ca.setSourceRGBBlendFactor(MTLBlendFactor::One);
        ca.setDestinationRGBBlendFactor(MTLBlendFactor::One);
        ca.setRgbBlendOperation(MTLBlendOperation::Add);
        ca.setSourceAlphaBlendFactor(MTLBlendFactor::One);
        ca.setDestinationAlphaBlendFactor(MTLBlendFactor::One);
        ca.setAlphaBlendOperation(MTLBlendOperation::Add);
    }
    device
        .newRenderPipelineStateWithDescriptor_error(&desc)
        .map_err(|e| GpuError::Backend(format!("overdraw pipeline `{vs_name}` failed: {e}")))
}

#[allow(clippy::too_many_arguments)]
fn build_render_pipeline_specialized(
    device: &ProtocolObject<dyn MTLDevice>,
    lib: &ProtocolObject<dyn MTLLibrary>,
    vs_name: &str,
    fs_name: &str,
    spec_bits: u32,
    color_format: MTLPixelFormat,
    depth_format: Option<MTLPixelFormat>,
    sample_count: usize,
    premultiplied_alpha: bool,
    alpha_to_coverage: bool,
) -> Result<Retained<ProtocolObject<dyn MTLRenderPipelineState>>, GpuError> {
    let vs = load_specialized_function(lib, vs_name, spec_bits)?;
    let fs = load_specialized_function(lib, fs_name, spec_bits)?;

    let desc = MTLRenderPipelineDescriptor::new();
    desc.setVertexFunction(Some(&vs));
    desc.setFragmentFunction(Some(&fs));
    desc.setRasterSampleCount(sample_count.max(1));
    desc.setAlphaToCoverageEnabled(alpha_to_coverage && sample_count > 1);

    unsafe {
        let ca = desc.colorAttachments().objectAtIndexedSubscript(0);
        ca.setPixelFormat(color_format);
        if premultiplied_alpha {
            ca.setBlendingEnabled(true);
            ca.setSourceRGBBlendFactor(MTLBlendFactor::One);
            ca.setDestinationRGBBlendFactor(MTLBlendFactor::OneMinusSourceAlpha);
            ca.setRgbBlendOperation(MTLBlendOperation::Add);
            ca.setSourceAlphaBlendFactor(MTLBlendFactor::One);
            ca.setDestinationAlphaBlendFactor(MTLBlendFactor::OneMinusSourceAlpha);
            ca.setAlphaBlendOperation(MTLBlendOperation::Add);
        }
    }

    if let Some(df) = depth_format {
        desc.setDepthAttachmentPixelFormat(df);
    }

    device
        .newRenderPipelineStateWithDescriptor_error(&desc)
        .map_err(|e| {
            GpuError::Backend(format!(
                "render pipeline `{vs_name}` + `{fs_name}` (samples={sample_count}, spec=0x{spec_bits:04X}) failed: {e}"
            ))
        })
}

fn build_compute_pipeline(
    device: &ProtocolObject<dyn MTLDevice>,
    lib: &ProtocolObject<dyn MTLLibrary>,
    fn_name: &str,
) -> Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>, GpuError> {
    let f = lib
        .newFunctionWithName(&NSString::from_str(fn_name))
        .ok_or_else(|| GpuError::Backend(format!("missing compute fn `{fn_name}`")))?;
    device
        .newComputePipelineStateWithFunction_error(&f)
        .map_err(|e| GpuError::Backend(format!("compute pipeline `{fn_name}` failed: {e}")))
}
