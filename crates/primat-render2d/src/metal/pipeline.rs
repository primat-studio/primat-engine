use primat_gpu::metal_sys::objc2::rc::Retained;
use primat_gpu::metal_sys::objc2::runtime::ProtocolObject;
use primat_gpu::metal_sys::objc2_foundation::NSString;
use primat_gpu::metal_sys::objc2_metal::{
    MTLBlendFactor, MTLBlendOperation, MTLClearColor, MTLDevice, MTLLibrary, MTLLoadAction,
    MTLPixelFormat, MTLRenderPassDescriptor, MTLRenderPipelineDescriptor, MTLRenderPipelineState,
    MTLStoreAction, MTLTexture,
};
use primat_gpu::{GpuError, LinearClearColor, MetalGpu};

#[cfg(primat_has_metallib)]
const PREBUILT_METALLIB_BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/render2d.metallib"));

pub(super) fn load_shader_library(
    gpu: &MetalGpu,
) -> Result<Retained<ProtocolObject<dyn MTLLibrary>>, GpuError> {
    #[cfg(primat_has_metallib)]
    {
        gpu.load_metallib_bytes(PREBUILT_METALLIB_BYTES)
    }
    #[cfg(not(primat_has_metallib))]
    {
        let shared_h = include_str!("../../shaders/render2d_shared.h");
        let metal_src = include_str!("../../shaders/render2d.metal")
            .replace("#include \"render2d_shared.h\"", shared_h);
        gpu.compile_msl_source(&metal_src)
    }
}

pub(super) fn make_msaa_resolve_render_pass(
    msaa_target: &ProtocolObject<dyn MTLTexture>,
    resolve_target: &ProtocolObject<dyn MTLTexture>,
    clear: LinearClearColor,
) -> Retained<MTLRenderPassDescriptor> {
    let rpd = MTLRenderPassDescriptor::new();
    let att = unsafe { rpd.colorAttachments().objectAtIndexedSubscript(0) };
    att.setTexture(Some(msaa_target));
    att.setResolveTexture(Some(resolve_target));
    att.setLoadAction(MTLLoadAction::Clear);
    att.setStoreAction(MTLStoreAction::MultisampleResolve);
    att.setClearColor(MTLClearColor {
        red: clear.r as f64,
        green: clear.g as f64,
        blue: clear.b as f64,
        alpha: clear.a as f64,
    });
    rpd
}

pub(super) fn build_pipeline(
    device: &ProtocolObject<dyn MTLDevice>,
    lib: &ProtocolObject<dyn MTLLibrary>,
    vs_name: &str,
    fs_name: &str,
    pixel_format: MTLPixelFormat,
    sample_count: usize,
    premul_alpha_blend: bool,
) -> Result<Retained<ProtocolObject<dyn MTLRenderPipelineState>>, GpuError> {
    let vs = lib
        .newFunctionWithName(&NSString::from_str(vs_name))
        .ok_or_else(|| GpuError::Backend(format!("missing vertex shader `{vs_name}`")))?;
    let fs = lib
        .newFunctionWithName(&NSString::from_str(fs_name))
        .ok_or_else(|| GpuError::Backend(format!("missing fragment shader `{fs_name}`")))?;
    let desc = MTLRenderPipelineDescriptor::new();
    desc.setVertexFunction(Some(&vs));
    desc.setFragmentFunction(Some(&fs));
    desc.setRasterSampleCount(sample_count);

    let att = unsafe { desc.colorAttachments().objectAtIndexedSubscript(0) };
    att.setPixelFormat(pixel_format);
    if premul_alpha_blend {
        att.setBlendingEnabled(true);
        att.setRgbBlendOperation(MTLBlendOperation::Add);
        att.setAlphaBlendOperation(MTLBlendOperation::Add);
        att.setSourceRGBBlendFactor(MTLBlendFactor::One);
        att.setDestinationRGBBlendFactor(MTLBlendFactor::OneMinusSourceAlpha);
        att.setSourceAlphaBlendFactor(MTLBlendFactor::One);
        att.setDestinationAlphaBlendFactor(MTLBlendFactor::OneMinusSourceAlpha);
    }

    device
        .newRenderPipelineStateWithDescriptor_error(&desc)
        .map_err(|e| GpuError::Backend(format!("pipeline `{vs_name}`/`{fs_name}` failed: {e}")))
}
