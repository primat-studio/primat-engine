//! Metal 3.1 studio IBL cubemap, DFG LUT, Skin SSS LUT, and custom HDRI environment GPU baker.

use primat_gpu::metal_sys::objc2::rc::Retained;
use primat_gpu::metal_sys::objc2::runtime::ProtocolObject;
use primat_gpu::metal_sys::objc2_foundation::NSRange;
use primat_gpu::metal_sys::objc2_metal::{
    MTLBlitCommandEncoder, MTLCommandBuffer, MTLCommandEncoder, MTLComputeCommandEncoder,
    MTLLoadAction, MTLPixelFormat, MTLRenderPassDescriptor, MTLSize, MTLStoreAction, MTLTexture,
    MTLTextureType,
};
use primat_gpu::{
    Extent2D, GpuError, MetalGpu, TextureDescEx, TextureFormat, TextureId, TextureRegion,
    TextureUsage,
};
use primat_view3d::{EnvironmentCreate, EnvironmentImageSource, decode_radiance_hdr_rgbe};

use crate::abi::IblBakeParams;
use crate::environment::{
    BakedEnvironmentRecord, DFG_LUT_SIZE, EnvironmentAssets, SKIN_SSS_LUT_SIZE,
    STUDIO_IBL_CUBE_SIZE, STUDIO_IBL_MIP_LEVELS, compute_ibl_checksum,
    compute_sh_from_cubemap_faces, compute_sh_from_equirectangular, compute_studio_sh_irradiance,
};
use crate::metal::passes::{bytes_ptr, ceil_div, mark_tx_texture};
use crate::metal::pipeline::MetalPipelines;
use crate::metal::sampling::MetalSamplers;
use crate::view_state::{pack_rgb_to_rgba16f_bytes, rgba16f_pixel_bytes};

fn cube_mip_array_view(
    tex: &ProtocolObject<dyn MTLTexture>,
    format: MTLPixelFormat,
    mip_level: u32,
) -> Result<Retained<ProtocolObject<dyn MTLTexture>>, GpuError> {
    unsafe {
        tex.newTextureViewWithPixelFormat_textureType_levels_slices(
            format,
            MTLTextureType::Type2DArray,
            NSRange::new(mip_level as usize, 1),
            NSRange::new(0, 6),
        )
    }
    .ok_or_else(|| GpuError::Backend("failed creating Type2DArray view over cubemap mip".into()))
}

/// Bakes all shared studio IBL textures, DFG LUT, Skin SSS LUT, and 1×1 fallback textures once at startup.
pub fn bake_studio_environment_assets(
    gpu: &mut MetalGpu,
    pipelines: &MetalPipelines,
    samplers: &MetalSamplers,
) -> Result<EnvironmentAssets, GpuError> {
    let studio_sh = compute_studio_sh_irradiance();
    let checksum = compute_ibl_checksum(&studio_sh, STUDIO_IBL_CUBE_SIZE, STUDIO_IBL_MIP_LEVELS);

    let cube_desc = TextureDescEx {
        extent_px: Extent2D::new(STUDIO_IBL_CUBE_SIZE, STUDIO_IBL_CUBE_SIZE),
        format: TextureFormat::Rgba16Float,
        usage: TextureUsage::SAMPLED | TextureUsage::STORAGE_WRITE | TextureUsage::TRANSFER_DST,
        samples: 1,
        mip_levels: STUDIO_IBL_MIP_LEVELS,
        array_layers: 1,
        is_cube: true,
        memoryless_allowed: false,
    };
    let (src_cube, _) = gpu.create_texture_ex(cube_desc, false)?;
    let (studio_ibl_cube, _) = gpu.create_texture_ex(cube_desc, false)?;

    let (dfg_lut, _) = gpu.create_texture_ex(
        TextureDescEx {
            extent_px: Extent2D::new(DFG_LUT_SIZE, DFG_LUT_SIZE),
            format: TextureFormat::Rg16Float,
            usage: TextureUsage::SAMPLED | TextureUsage::STORAGE_WRITE | TextureUsage::TRANSFER_SRC,
            samples: 1,
            mip_levels: 1,
            array_layers: 1,
            is_cube: false,
            memoryless_allowed: false,
        },
        false,
    )?;
    let (skin_sss_lut, _) = gpu.create_texture_ex(
        TextureDescEx {
            extent_px: Extent2D::new(SKIN_SSS_LUT_SIZE, SKIN_SSS_LUT_SIZE),
            format: TextureFormat::Rgba16Float,
            usage: TextureUsage::SAMPLED | TextureUsage::STORAGE_WRITE | TextureUsage::TRANSFER_SRC,
            samples: 1,
            mip_levels: 1,
            array_layers: 1,
            is_cube: false,
            memoryless_allowed: false,
        },
        false,
    )?;

    let mk_1x1 = |gpu: &mut MetalGpu, fmt: TextureFormat| -> Result<TextureId, GpuError> {
        let (t, _) = gpu.create_texture_ex(
            TextureDescEx {
                extent_px: Extent2D::new(1, 1),
                format: fmt,
                usage: TextureUsage::SAMPLED | TextureUsage::TRANSFER_DST,
                samples: 1,
                mip_levels: 1,
                array_layers: 1,
                is_cube: false,
                memoryless_allowed: false,
            },
            false,
        )?;
        Ok(t)
    };
    let dummy_white_rgba8 = mk_1x1(gpu, TextureFormat::Rgba8Unorm)?;
    let dummy_flat_normal_rgba8 = mk_1x1(gpu, TextureFormat::Rgba8Unorm)?;
    let dummy_black_hdr = mk_1x1(gpu, TextureFormat::Rgba16Float)?;
    let dummy_screen_ao = mk_1x1(gpu, TextureFormat::Rgba16Float)?;
    let dummy_skin_mask_r8 = mk_1x1(gpu, TextureFormat::R8Unorm)?;
    let (dummy_shadow_array, _) = gpu.create_texture_ex(
        TextureDescEx {
            extent_px: Extent2D::new(2, 2),
            format: TextureFormat::Depth32Float,
            usage: TextureUsage::RENDER_TARGET | TextureUsage::SAMPLED,
            samples: 1,
            mip_levels: 1,
            array_layers: 2,
            is_cube: false,
            memoryless_allowed: false,
        },
        false,
    )?;

    if !gpu.ring().is_next_slot_ready() {
        gpu.wait_for_next_slot_if_blocking();
    }
    let tx = gpu.try_begin_frame()?;

    let encode_res: Result<(), GpuError> = (|| {
        let slot = tx.slot();
        let cb_ptr: *const ProtocolObject<dyn MTLCommandBuffer> = tx.command_buffer();
        let cb = unsafe { &*cb_ptr };

        {
            let blit = gpu.begin_blit_encoder(cb)?;
            let up_res: Result<(), GpuError> = (|| {
                gpu.encode_texture_upload_with_encoder(
                    &blit,
                    slot,
                    dummy_white_rgba8,
                    TextureRegion::full(Extent2D::new(1, 1)),
                    4,
                    &[255, 255, 255, 255],
                )?;
                gpu.encode_texture_upload_with_encoder(
                    &blit,
                    slot,
                    dummy_flat_normal_rgba8,
                    TextureRegion::full(Extent2D::new(1, 1)),
                    4,
                    &[128, 128, 255, 255],
                )?;
                gpu.encode_texture_upload_with_encoder(
                    &blit,
                    slot,
                    dummy_black_hdr,
                    TextureRegion::full(Extent2D::new(1, 1)),
                    8,
                    &rgba16f_pixel_bytes([0.0, 0.0, 0.0, 0.0]),
                )?;
                gpu.encode_texture_upload_with_encoder(
                    &blit,
                    slot,
                    dummy_screen_ao,
                    TextureRegion::full(Extent2D::new(1, 1)),
                    8,
                    &rgba16f_pixel_bytes([1.0, 1.0, 0.5, 0.5]),
                )?;
                gpu.encode_texture_upload_with_encoder(
                    &blit,
                    slot,
                    dummy_skin_mask_r8,
                    TextureRegion::full(Extent2D::new(1, 1)),
                    1,
                    &[0],
                )?;
                Ok(())
            })();
            blit.endEncoding();
            up_res?;
        }

        {
            let sh_mtl = gpu.mtl_texture(dummy_shadow_array)?;
            for slice in 0..2usize {
                let rpd = MTLRenderPassDescriptor::new();
                let d_att = rpd.depthAttachment();
                d_att.setTexture(Some(sh_mtl));
                d_att.setSlice(slice);
                d_att.setLoadAction(MTLLoadAction::Clear);
                d_att.setStoreAction(MTLStoreAction::Store);
                d_att.setClearDepth(0.0);
                let enc = cb
                    .renderCommandEncoderWithDescriptor(&rpd)
                    .ok_or_else(|| {
                        GpuError::Backend("failed creating dummy shadow clear pass".into())
                    })?;
                enc.endEncoding();
            }
        }

        {
            let src_cube_mtl = gpu.mtl_texture(src_cube)?;
            let src_mip0_view =
                cube_mip_array_view(src_cube_mtl, MTLPixelFormat::RGBA16Float, 0)?;
            let dfg_mtl = gpu.mtl_texture(dfg_lut)?;
            let sss_mtl = gpu.mtl_texture(skin_sss_lut)?;

            let enc = cb
                .computeCommandEncoder()
                .ok_or_else(|| GpuError::Backend("failed creating IBL bake compute encoder".into()))?;

            let cube_params = IblBakeParams {
                dims_mip_samples: [STUDIO_IBL_CUBE_SIZE, 0, STUDIO_IBL_MIP_LEVELS, 128],
                roughness_and_sss: [0.0, 125.0, 1.0, 0.0],
            };
            enc.setComputePipelineState(&pipelines.cs_bake_studio_cubemap);
            unsafe {
                enc.setBytes_length_atIndex(
                    bytes_ptr(&cube_params),
                    std::mem::size_of::<IblBakeParams>(),
                    0,
                );
                enc.setTexture_atIndex(Some(&src_mip0_view), 0);
                enc.dispatchThreadgroups_threadsPerThreadgroup(
                    MTLSize {
                        width: ceil_div(STUDIO_IBL_CUBE_SIZE as usize, 8),
                        height: ceil_div(STUDIO_IBL_CUBE_SIZE as usize, 8),
                        depth: 6,
                    },
                    MTLSize {
                        width: 8,
                        height: 8,
                        depth: 1,
                    },
                );
            }

            let dfg_params = IblBakeParams {
                dims_mip_samples: [DFG_LUT_SIZE, 0, 1, 256],
                roughness_and_sss: [0.0, 0.0, 0.0, 0.0],
            };
            enc.setComputePipelineState(&pipelines.cs_bake_dfg_lut);
            unsafe {
                enc.setBytes_length_atIndex(
                    bytes_ptr(&dfg_params),
                    std::mem::size_of::<IblBakeParams>(),
                    0,
                );
                enc.setTexture_atIndex(Some(dfg_mtl), 0);
                enc.dispatchThreadgroups_threadsPerThreadgroup(
                    MTLSize {
                        width: ceil_div(DFG_LUT_SIZE as usize, 8),
                        height: ceil_div(DFG_LUT_SIZE as usize, 8),
                        depth: 1,
                    },
                    MTLSize {
                        width: 8,
                        height: 8,
                        depth: 1,
                    },
                );
            }

            let sss_params = IblBakeParams {
                dims_mip_samples: [SKIN_SSS_LUT_SIZE, 0, 1, 256],
                roughness_and_sss: [0.0, 125.0, 1.0, 0.0],
            };
            enc.setComputePipelineState(&pipelines.cs_bake_skin_sss_lut);
            unsafe {
                enc.setBytes_length_atIndex(
                    bytes_ptr(&sss_params),
                    std::mem::size_of::<IblBakeParams>(),
                    0,
                );
                enc.setTexture_atIndex(Some(sss_mtl), 0);
                enc.dispatchThreadgroups_threadsPerThreadgroup(
                    MTLSize {
                        width: ceil_div(SKIN_SSS_LUT_SIZE as usize, 8),
                        height: ceil_div(SKIN_SSS_LUT_SIZE as usize, 8),
                        depth: 1,
                    },
                    MTLSize {
                        width: 8,
                        height: 8,
                        depth: 1,
                    },
                );
            }
            enc.endEncoding();
        }

        {
            let src_cube_mtl = gpu.mtl_texture(src_cube)?;
            let blit = cb
                .blitCommandEncoder()
                .ok_or_else(|| GpuError::Backend("failed creating mipgen blit encoder".into()))?;
            blit.generateMipmapsForTexture(src_cube_mtl);
            blit.endEncoding();
        }

        encode_ggx_prefilter_chain(
            gpu,
            cb,
            pipelines,
            samplers,
            src_cube,
            studio_ibl_cube,
            STUDIO_IBL_CUBE_SIZE,
            STUDIO_IBL_MIP_LEVELS,
        )?;

        mark_tx_texture(gpu, src_cube);
        mark_tx_texture(gpu, studio_ibl_cube);
        mark_tx_texture(gpu, dfg_lut);
        mark_tx_texture(gpu, skin_sss_lut);
        Ok(())
    })();

    if let Err(err) = encode_res {
        gpu.cancel_frame(tx);
        for t in [
            src_cube,
            studio_ibl_cube,
            dfg_lut,
            skin_sss_lut,
            dummy_white_rgba8,
            dummy_flat_normal_rgba8,
            dummy_black_hdr,
            dummy_screen_ao,
            dummy_skin_mask_r8,
            dummy_shadow_array,
        ] {
            let _ = gpu.destroy_texture_deferred(t);
        }
        return Err(err);
    }

    gpu.commit_frame(tx, None, true);
    let _ = gpu.destroy_texture_deferred(src_cube);
    gpu.ring_mut().collect_completed_retirements();

    Ok(EnvironmentAssets {
        studio_ibl_cube,
        white_furnace_cube: None,
        sh_override_cube: None,
        custom_environments: std::collections::HashMap::new(),
        ibl_mip_levels: STUDIO_IBL_MIP_LEVELS,
        studio_sh,
        dfg_lut,
        skin_sss_lut,
        dummy_white_rgba8,
        dummy_flat_normal_rgba8,
        dummy_black_hdr,
        dummy_screen_ao,
        dummy_skin_mask_r8,
        dummy_shadow_array,
        checksum,
    })
}

/// Uploads and GPU-bakes a custom HDRI `EnvironmentCreate` into a GGX-prefiltered cubemap + L2 SH record.
pub fn bake_custom_environment(
    gpu: &mut MetalGpu,
    pipelines: &MetalPipelines,
    samplers: &MetalSamplers,
    create: &EnvironmentCreate,
) -> Result<BakedEnvironmentRecord, GpuError> {
    let dst_size = if create.prefilter_cube_size == 0 {
        STUDIO_IBL_CUBE_SIZE
    } else {
        create.prefilter_cube_size.clamp(16, 1024).next_power_of_two()
    };
    let dst_mips = (dst_size.ilog2() + 1).clamp(1, 9);

    enum PreparedSource<'a> {
        Equirect {
            width: u32,
            height: u32,
            bytes: Vec<u8>,
            sh: [[f32; 4]; 9],
        },
        CubeFaces {
            face_size: u32,
            faces: &'a [Vec<[f32; 3]>; 6],
            sh: [[f32; 4]; 9],
        },
    }

    let prepared = match &create.source {
        EnvironmentImageSource::EquirectangularLinearRgb {
            width,
            height,
            pixels,
        } => {
            let expected = (*width as usize)
                .checked_mul(*height as usize)
                .ok_or_else(|| GpuError::Backend("equirectangular dimensions overflow".into()))?;
            if *width == 0 || *height == 0 || pixels.len() != expected {
                return Err(GpuError::Backend(format!(
                    "invalid equirectangular HDRI {:?}: {}x{} with {} pixels",
                    create.env_id,
                    width,
                    height,
                    pixels.len()
                )));
            }
            let sh = compute_sh_from_equirectangular(*width, *height, pixels);
            PreparedSource::Equirect {
                width: *width,
                height: *height,
                bytes: pack_rgb_to_rgba16f_bytes(pixels),
                sh,
            }
        }
        EnvironmentImageSource::RadianceHdrBytes(hdr_bytes) => {
            let (width, height, pixels) =
                decode_radiance_hdr_rgbe(hdr_bytes).map_err(GpuError::Backend)?;
            let sh = compute_sh_from_equirectangular(width, height, &pixels);
            PreparedSource::Equirect {
                width,
                height,
                bytes: pack_rgb_to_rgba16f_bytes(&pixels),
                sh,
            }
        }
        EnvironmentImageSource::CubemapFacesLinearRgb { face_size, faces } => {
            let sz = *face_size;
            let expected = (sz as usize)
                .checked_mul(sz as usize)
                .ok_or_else(|| GpuError::Backend("cubemap face size overflow".into()))?;
            if sz == 0 || faces.iter().any(|f| f.len() != expected) {
                return Err(GpuError::Backend(format!(
                    "invalid cubemap HDRI {:?}: face_size={sz}",
                    create.env_id
                )));
            }
            let sh = compute_sh_from_cubemap_faces(sz, faces);
            PreparedSource::CubeFaces {
                face_size: sz,
                faces,
                sh,
            }
        }
    };

    let sh_irradiance = match &prepared {
        PreparedSource::Equirect { sh, .. } | PreparedSource::CubeFaces { sh, .. } => *sh,
    };
    let checksum = compute_ibl_checksum(&sh_irradiance, dst_size, dst_mips);

    let src_cube_size = match &prepared {
        PreparedSource::Equirect { .. } => dst_size,
        PreparedSource::CubeFaces { face_size, .. } => *face_size,
    };
    let src_mips =
        TextureDescEx::max_mip_levels_for(Extent2D::new(src_cube_size, src_cube_size)).clamp(1, 10);

    let (src_cube, _) = gpu.create_texture_ex(
        TextureDescEx {
            extent_px: Extent2D::new(src_cube_size, src_cube_size),
            format: TextureFormat::Rgba16Float,
            usage: TextureUsage::SAMPLED | TextureUsage::STORAGE_WRITE | TextureUsage::TRANSFER_DST,
            samples: 1,
            mip_levels: src_mips,
            array_layers: 1,
            is_cube: true,
            memoryless_allowed: false,
        },
        false,
    )?;
    let (dst_cube, _) = match gpu.create_texture_ex(
        TextureDescEx {
            extent_px: Extent2D::new(dst_size, dst_size),
            format: TextureFormat::Rgba16Float,
            usage: TextureUsage::SAMPLED | TextureUsage::STORAGE_WRITE | TextureUsage::TRANSFER_DST,
            samples: 1,
            mip_levels: dst_mips,
            array_layers: 1,
            is_cube: true,
            memoryless_allowed: false,
        },
        false,
    ) {
        Ok(pair) => pair,
        Err(err) => {
            let _ = gpu.destroy_texture_deferred(src_cube);
            return Err(err);
        }
    };

    let mut temp_eq_tex: Option<TextureId> = None;
    if let PreparedSource::Equirect { width, height, .. } = &prepared {
        match gpu.create_texture_ex(
            TextureDescEx {
                extent_px: Extent2D::new(*width, *height),
                format: TextureFormat::Rgba16Float,
                usage: TextureUsage::SAMPLED | TextureUsage::TRANSFER_DST,
                samples: 1,
                mip_levels: 1,
                array_layers: 1,
                is_cube: false,
                memoryless_allowed: false,
            },
            false,
        ) {
            Ok((eq_id, _)) => temp_eq_tex = Some(eq_id),
            Err(err) => {
                let _ = gpu.destroy_texture_deferred(src_cube);
                let _ = gpu.destroy_texture_deferred(dst_cube);
                return Err(err);
            }
        }
    }

    if !gpu.ring().is_next_slot_ready() {
        gpu.wait_for_next_slot_if_blocking();
    }
    let tx = match gpu.try_begin_frame() {
        Ok(tx) => tx,
        Err(err) => {
            if let Some(eq) = temp_eq_tex {
                let _ = gpu.destroy_texture_deferred(eq);
            }
            let _ = gpu.destroy_texture_deferred(src_cube);
            let _ = gpu.destroy_texture_deferred(dst_cube);
            return Err(err);
        }
    };

    let encode_res: Result<(), GpuError> = (|| {
        let slot = tx.slot();
        let cb_ptr: *const ProtocolObject<dyn MTLCommandBuffer> = tx.command_buffer();
        let cb = unsafe { &*cb_ptr };

        match &prepared {
            PreparedSource::Equirect {
                width,
                height,
                bytes,
                ..
            } => {
                let eq_id = temp_eq_tex.unwrap();
                gpu.encode_texture_upload(
                    cb,
                    slot,
                    eq_id,
                    TextureRegion::full(Extent2D::new(*width, *height)),
                    width * 8,
                    bytes,
                )?;
                let eq_mtl = gpu.mtl_texture(eq_id)?;
                let src_cube_mtl = gpu.mtl_texture(src_cube)?;
                let src_mip0_view =
                    cube_mip_array_view(src_cube_mtl, MTLPixelFormat::RGBA16Float, 0)?;
                let enc = cb.computeCommandEncoder().ok_or_else(|| {
                    GpuError::Backend("failed creating cs_equirect_to_cubemap encoder".into())
                })?;
                let params = IblBakeParams {
                    dims_mip_samples: [src_cube_size, 0, src_mips, 1],
                    roughness_and_sss: [0.0; 4],
                };
                enc.setComputePipelineState(&pipelines.cs_equirect_to_cubemap);
                unsafe {
                    enc.setBytes_length_atIndex(
                        bytes_ptr(&params),
                        std::mem::size_of::<IblBakeParams>(),
                        0,
                    );
                    enc.setTexture_atIndex(Some(eq_mtl), 0);
                    enc.setTexture_atIndex(Some(&src_mip0_view), 1);
                    enc.setSamplerState_atIndex(Some(&samplers.linear_clamp), 0);
                    enc.dispatchThreadgroups_threadsPerThreadgroup(
                        MTLSize {
                            width: ceil_div(src_cube_size as usize, 8),
                            height: ceil_div(src_cube_size as usize, 8),
                            depth: 6,
                        },
                        MTLSize {
                            width: 8,
                            height: 8,
                            depth: 1,
                        },
                    );
                }
                enc.endEncoding();
            }
            PreparedSource::CubeFaces {
                face_size, faces, ..
            } => {
                let blit = gpu.begin_blit_encoder(cb)?;
                let bpr = face_size * 8;
                let bpi = bpr * face_size;
                let up_res: Result<(), GpuError> = (|| {
                    for (face_idx, face_px) in faces.iter().enumerate() {
                        let face_bytes = pack_rgb_to_rgba16f_bytes(face_px);
                        gpu.encode_texture_upload_ex_with_encoder(
                            &blit,
                            slot,
                            src_cube,
                            0,
                            face_idx as u32,
                            TextureRegion::full(Extent2D::new(*face_size, *face_size)),
                            bpr,
                            bpi,
                            &face_bytes,
                        )?;
                    }
                    Ok(())
                })();
                blit.endEncoding();
                up_res?;
            }
        }

        if src_mips > 1 {
            let blit = gpu.begin_blit_encoder(cb)?;
            let src_cube_mtl = gpu.mtl_texture(src_cube)?;
            blit.generateMipmapsForTexture(src_cube_mtl);
            blit.endEncoding();
        }

        encode_ggx_prefilter_chain(
            gpu, cb, pipelines, samplers, src_cube, dst_cube, dst_size, dst_mips,
        )?;

        mark_tx_texture(gpu, src_cube);
        mark_tx_texture(gpu, dst_cube);
        if let Some(eq_id) = temp_eq_tex {
            mark_tx_texture(gpu, eq_id);
        }
        Ok(())
    })();

    if let Err(err) = encode_res {
        gpu.cancel_frame(tx);
        if let Some(eq) = temp_eq_tex {
            let _ = gpu.destroy_texture_deferred(eq);
        }
        let _ = gpu.destroy_texture_deferred(src_cube);
        let _ = gpu.destroy_texture_deferred(dst_cube);
        return Err(err);
    }

    gpu.commit_frame(tx, None, false);
    if let Some(eq) = temp_eq_tex {
        let _ = gpu.destroy_texture_deferred(eq);
    }
    let _ = gpu.destroy_texture_deferred(src_cube);
    gpu.ring_mut().collect_completed_retirements();

    Ok(BakedEnvironmentRecord {
        cube_tex: dst_cube,
        cube_size: dst_size,
        mip_levels: dst_mips,
        sh_irradiance,
        checksum,
    })
}

#[allow(clippy::too_many_arguments)]
fn encode_ggx_prefilter_chain(
    gpu: &MetalGpu,
    cb: &ProtocolObject<dyn MTLCommandBuffer>,
    pipelines: &MetalPipelines,
    samplers: &MetalSamplers,
    src_cube: TextureId,
    dst_cube: TextureId,
    dst_size: u32,
    dst_mips: u32,
) -> Result<(), GpuError> {
    let src_cube_mtl = gpu.mtl_texture(src_cube)?;
    let dst_cube_mtl = gpu.mtl_texture(dst_cube)?;
    let enc = cb
        .computeCommandEncoder()
        .ok_or_else(|| GpuError::Backend("failed creating GGX prefilter encoder".into()))?;
    enc.setComputePipelineState(&pipelines.cs_prefilter_ggx_cubemap);
    unsafe {
        enc.setTexture_atIndex(Some(src_cube_mtl), 0);
        enc.setSamplerState_atIndex(Some(&samplers.linear_clamp), 0);
    }
    for mip in 0..dst_mips {
        let sz = (dst_size >> mip).max(1);
        let roughness = if dst_mips > 1 {
            (mip as f32) / ((dst_mips - 1) as f32)
        } else {
            0.0
        };
        let dst_view = cube_mip_array_view(dst_cube_mtl, MTLPixelFormat::RGBA16Float, mip)?;
        let params = IblBakeParams {
            dims_mip_samples: [sz, mip, dst_mips, 128],
            roughness_and_sss: [roughness, 0.0, 0.0, 0.0],
        };
        unsafe {
            enc.setBytes_length_atIndex(
                bytes_ptr(&params),
                std::mem::size_of::<IblBakeParams>(),
                0,
            );
            enc.setTexture_atIndex(Some(&dst_view), 1);
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: ceil_div(sz as usize, 8),
                    height: ceil_div(sz as usize, 8),
                    depth: 6,
                },
                MTLSize {
                    width: 8,
                    height: 8,
                    depth: 1,
                },
            );
        }
    }
    enc.endEncoding();
    Ok(())
}
