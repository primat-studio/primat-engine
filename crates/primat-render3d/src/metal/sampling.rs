//! Metal sampler states (`linear_clamp`, `linear_repeat`, `nearest_clamp`, Reversed-Z `shadow_cmp`) (§5.3).

use primat_gpu::GpuError;
use primat_gpu::metal_sys::objc2::rc::Retained;
use primat_gpu::metal_sys::objc2::runtime::ProtocolObject;
use primat_gpu::metal_sys::objc2_metal::{
    MTLCompareFunction, MTLDevice, MTLSamplerAddressMode, MTLSamplerDescriptor,
    MTLSamplerMinMagFilter, MTLSamplerMipFilter, MTLSamplerState,
};

/// Shared immutable Metal sampler state set bound across forward, shadow, IBL, and post-FX passes.
pub struct MetalSamplers {
    pub linear_clamp: Retained<ProtocolObject<dyn MTLSamplerState>>,
    pub linear_repeat: Retained<ProtocolObject<dyn MTLSamplerState>>,
    pub nearest_clamp: Retained<ProtocolObject<dyn MTLSamplerState>>,
    pub shadow_cmp: Retained<ProtocolObject<dyn MTLSamplerState>>,
}

impl MetalSamplers {
    pub fn new(device: &ProtocolObject<dyn MTLDevice>) -> Result<Self, GpuError> {
        let linear_clamp = make_sampler(
            device,
            MTLSamplerMinMagFilter::Linear,
            MTLSamplerMipFilter::Linear,
            MTLSamplerAddressMode::ClampToEdge,
            None,
        )?;
        let linear_repeat = make_sampler(
            device,
            MTLSamplerMinMagFilter::Linear,
            MTLSamplerMipFilter::Linear,
            MTLSamplerAddressMode::Repeat,
            None,
        )?;
        let nearest_clamp = make_sampler(
            device,
            MTLSamplerMinMagFilter::Nearest,
            MTLSamplerMipFilter::Nearest,
            MTLSamplerAddressMode::ClampToEdge,
            None,
        )?;
        // Hardware Reversed-Z shadow comparison sampler: returns 1.0 (lit) when z_ref >= shadow_depth.
        let shadow_cmp = make_sampler(
            device,
            MTLSamplerMinMagFilter::Linear,
            MTLSamplerMipFilter::NotMipmapped,
            MTLSamplerAddressMode::ClampToEdge,
            Some(MTLCompareFunction::GreaterEqual),
        )?;

        Ok(Self {
            linear_clamp,
            linear_repeat,
            nearest_clamp,
            shadow_cmp,
        })
    }
}

fn make_sampler(
    device: &ProtocolObject<dyn MTLDevice>,
    filter: MTLSamplerMinMagFilter,
    mip_filter: MTLSamplerMipFilter,
    address: MTLSamplerAddressMode,
    compare_func: Option<MTLCompareFunction>,
) -> Result<Retained<ProtocolObject<dyn MTLSamplerState>>, GpuError> {
    let desc = MTLSamplerDescriptor::new();
    desc.setMinFilter(filter);
    desc.setMagFilter(filter);
    desc.setMipFilter(mip_filter);
    desc.setSAddressMode(address);
    desc.setTAddressMode(address);
    desc.setRAddressMode(address);
    if let Some(cmp) = compare_func {
        desc.setCompareFunction(cmp);
    }
    device
        .newSamplerStateWithDescriptor(&desc)
        .ok_or_else(|| GpuError::Backend("failed creating MTLSamplerState".into()))
}
