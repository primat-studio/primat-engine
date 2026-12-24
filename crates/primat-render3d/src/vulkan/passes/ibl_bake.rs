//! Vulkan 1.4 studio IBL cubemap, DFG LUT, Skin SSS LUT, and custom HDRI environment GPU baker.

use primat_gpu::vulkan_sys::vk;
use primat_gpu::{
    Extent2D, GpuError, TextureDescEx, TextureFormat, TextureId, TextureRegion, TextureUsage,
    VulkanGpu,
};
use primat_view3d::{EnvironmentCreate, EnvironmentImageSource, decode_radiance_hdr_rgbe};

use crate::abi::IblBakeParams;
use crate::environment::{
    BakedEnvironmentRecord, DFG_LUT_SIZE, EnvironmentAssets, SKIN_SSS_LUT_SIZE,
    STUDIO_IBL_CUBE_SIZE, STUDIO_IBL_MIP_LEVELS, compute_ibl_checksum,
    compute_sh_from_cubemap_faces, compute_sh_from_equirectangular, compute_studio_sh_irradiance,
};
use crate::view_state::{pack_rgb_to_rgba16f_bytes, rgba16f_pixel_bytes};
use crate::vulkan::descriptors::VulkanDescriptors;
use crate::vulkan::passes::{ceil_div_u32, mark_tx_texture, w_img};
use crate::vulkan::pipeline::VulkanPipelines;

pub fn bake_studio_environment_assets(
    gpu: &mut VulkanGpu,
    pipelines: &VulkanPipelines,
    desc: &mut VulkanDescriptors,
) -> Result<EnvironmentAssets, GpuError> {
    let studio_sh = compute_studio_sh_irradiance();
    let checksum = compute_ibl_checksum(&studio_sh, STUDIO_IBL_CUBE_SIZE, STUDIO_IBL_MIP_LEVELS);

    let src_cube_desc = TextureDescEx {
        extent_px: Extent2D::new(STUDIO_IBL_CUBE_SIZE, STUDIO_IBL_CUBE_SIZE),
        format: TextureFormat::Rgba16Float,
        usage: TextureUsage::SAMPLED
            | TextureUsage::STORAGE_WRITE
            | TextureUsage::TRANSFER_SRC
            | TextureUsage::TRANSFER_DST,
        samples: 1,
        mip_levels: STUDIO_IBL_MIP_LEVELS,
        array_layers: 1,
        is_cube: true,
        memoryless_allowed: false,
    };
    let dst_cube_desc = TextureDescEx {
        extent_px: Extent2D::new(STUDIO_IBL_CUBE_SIZE, STUDIO_IBL_CUBE_SIZE),
        format: TextureFormat::Rgba16Float,
        usage: TextureUsage::SAMPLED | TextureUsage::STORAGE_WRITE | TextureUsage::TRANSFER_DST,
        samples: 1,
        mip_levels: STUDIO_IBL_MIP_LEVELS,
        array_layers: 1,
        is_cube: true,
        memoryless_allowed: false,
    };
    let (src_cube, _) = gpu.create_texture_ex(src_cube_desc, false)?;
    let (studio_ibl_cube, _) = gpu.create_texture_ex(dst_cube_desc, false)?;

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

    let mk_1x1 = |gpu: &mut VulkanGpu, fmt: TextureFormat| -> Result<TextureId, GpuError> {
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
        let cmd = tx.command_buffer();
        desc.begin_transaction(slot, tx.tx_id())?;

        // Upload 1x1 dummy textures via UploadEncoder (leaves them in SHADER_READ_ONLY_OPTIMAL!)
        {
            let mut up = gpu.begin_upload_encoder(&tx)?;
            let r: Result<(), GpuError> = (|| {
                gpu.encode_texture_upload_in_batch(
                    &mut up,
                    dummy_white_rgba8,
                    TextureRegion::full(Extent2D::new(1, 1)),
                    4,
                    &[255, 255, 255, 255],
                )?;
                gpu.encode_texture_upload_in_batch(
                    &mut up,
                    dummy_flat_normal_rgba8,
                    TextureRegion::full(Extent2D::new(1, 1)),
                    4,
                    &[128, 128, 255, 255],
                )?;
                gpu.encode_texture_upload_in_batch(
                    &mut up,
                    dummy_black_hdr,
                    TextureRegion::full(Extent2D::new(1, 1)),
                    8,
                    &rgba16f_pixel_bytes([0.0, 0.0, 0.0, 0.0]),
                )?;
                gpu.encode_texture_upload_in_batch(
                    &mut up,
                    dummy_screen_ao,
                    TextureRegion::full(Extent2D::new(1, 1)),
                    8,
                    &rgba16f_pixel_bytes([1.0, 1.0, 0.5, 0.5]),
                )?;
                gpu.encode_texture_upload_in_batch(
                    &mut up,
                    dummy_skin_mask_r8,
                    TextureRegion::full(Extent2D::new(1, 1)),
                    1,
                    &[0],
                )?;
                Ok(())
            })();
            let fin = gpu.finish_upload_encoder(up);
            r.and(fin)?;
        }

        // Clear both slices of `dummy_shadow_array` to Reversed-Z 0.0 via Dynamic Rendering, then transition to SHADER_READ_ONLY_OPTIMAL
        {
            gpu.transition_image(
                cmd,
                dummy_shadow_array,
                vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            )?;
            for slice in 0..2u32 {
                let slice_view = gpu.create_vk_mip_slice_view(dummy_shadow_array, 0, slice)?;
                let depth_att = vk::RenderingAttachmentInfo::default()
                    .image_view(slice_view)
                    .image_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .clear_value(vk::ClearValue {
                        depth_stencil: vk::ClearDepthStencilValue {
                            depth: 0.0,
                            stencil: 0,
                        },
                    });
                let render_info = vk::RenderingInfo::default()
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D {
                            width: 2,
                            height: 2,
                        },
                    })
                    .layer_count(1)
                    .depth_attachment(&depth_att);
                unsafe {
                    gpu.vk_device().cmd_begin_rendering(cmd, &render_info);
                    gpu.vk_device().cmd_end_rendering(cmd);
                }
            }
            gpu.transition_image(
                cmd,
                dummy_shadow_array,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            )?;
        }

        // Bake studio cubemap mip 0, DFG LUT, and Skin SSS LUT
        gpu.transition_image_subresource(cmd, src_cube, 0, 1, 0, 6, vk::ImageLayout::GENERAL)?;
        gpu.transition_image(cmd, dfg_lut, vk::ImageLayout::GENERAL)?;
        gpu.transition_image(cmd, skin_sss_lut, vk::ImageLayout::GENERAL)?;

        {
            let src_mip0_view = gpu.create_vk_cube_mip_array_view(src_cube, 0)?;
            let cube_params = IblBakeParams {
                dims_mip_samples: [STUDIO_IBL_CUBE_SIZE, 0, STUDIO_IBL_MIP_LEVELS, 128],
                roughness_and_sss: [0.0, 125.0, 1.0, 0.0],
            };
            dispatch_ibl_single_storage(
                gpu,
                desc,
                slot,
                cmd,
                pipelines.cs_bake_studio_cubemap,
                src_mip0_view,
                &cube_params,
                [
                    ceil_div_u32(STUDIO_IBL_CUBE_SIZE, 8),
                    ceil_div_u32(STUDIO_IBL_CUBE_SIZE, 8),
                    6,
                ],
            )?;

            let dfg_view = gpu.vk_image_info(dfg_lut)?.default_view;
            let dfg_params = IblBakeParams {
                dims_mip_samples: [DFG_LUT_SIZE, 0, 1, 256],
                roughness_and_sss: [0.0, 0.0, 0.0, 0.0],
            };
            dispatch_ibl_single_storage(
                gpu,
                desc,
                slot,
                cmd,
                pipelines.cs_bake_dfg_lut,
                dfg_view,
                &dfg_params,
                [ceil_div_u32(DFG_LUT_SIZE, 8), ceil_div_u32(DFG_LUT_SIZE, 8), 1],
            )?;

            let sss_view = gpu.vk_image_info(skin_sss_lut)?.default_view;
            let sss_params = IblBakeParams {
                dims_mip_samples: [SKIN_SSS_LUT_SIZE, 0, 1, 256],
                roughness_and_sss: [0.0, 125.0, 1.0, 0.0],
            };
            dispatch_ibl_single_storage(
                gpu,
                desc,
                slot,
                cmd,
                pipelines.cs_bake_skin_sss_lut,
                sss_view,
                &sss_params,
                [
                    ceil_div_u32(SKIN_SSS_LUT_SIZE, 8),
                    ceil_div_u32(SKIN_SSS_LUT_SIZE, 8),
                    1,
                ],
            )?;
        }

        gpu.transition_image(cmd, dfg_lut, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)?;
        gpu.transition_image(cmd, skin_sss_lut, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)?;

        generate_cubemap_mipmaps(
            gpu,
            cmd,
            src_cube,
            STUDIO_IBL_CUBE_SIZE,
            STUDIO_IBL_MIP_LEVELS,
        )?;

        encode_ggx_prefilter_chain_vk(
            gpu,
            desc,
            slot,
            cmd,
            pipelines.cs_prefilter_ggx_cubemap,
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

pub fn bake_custom_environment(
    gpu: &mut VulkanGpu,
    pipelines: &VulkanPipelines,
    desc: &mut VulkanDescriptors,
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
            usage: TextureUsage::SAMPLED
                | TextureUsage::STORAGE_WRITE
                | TextureUsage::TRANSFER_SRC
                | TextureUsage::TRANSFER_DST,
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
        let cmd = tx.command_buffer();
        desc.begin_transaction(slot, tx.tx_id())?;

        match &prepared {
            PreparedSource::Equirect {
                width,
                height,
                bytes,
                ..
            } => {
                let eq_id = temp_eq_tex.unwrap();
                let mut up = gpu.begin_upload_encoder(&tx)?;
                let r = gpu.encode_texture_upload_in_batch(
                    &mut up,
                    eq_id,
                    TextureRegion::full(Extent2D::new(*width, *height)),
                    width * 8,
                    bytes,
                );
                let fin = gpu.finish_upload_encoder(up);
                r.and(fin)?;

                gpu.transition_image_subresource(
                    cmd,
                    src_cube,
                    0,
                    1,
                    0,
                    6,
                    vk::ImageLayout::GENERAL,
                )?;
                let eq_view = gpu.vk_image_info(eq_id)?.default_view;
                let src_mip0_view = gpu.create_vk_cube_mip_array_view(src_cube, 0)?;
                let params = IblBakeParams {
                    dims_mip_samples: [src_cube_size, 0, src_mips, 1],
                    roughness_and_sss: [0.0; 4],
                };
                dispatch_ibl_filter(
                    gpu,
                    desc,
                    slot,
                    cmd,
                    pipelines.cs_equirect_to_cubemap,
                    eq_view,
                    src_mip0_view,
                    &params,
                    [
                        ceil_div_u32(src_cube_size, 8),
                        ceil_div_u32(src_cube_size, 8),
                        6,
                    ],
                )?;
            }
            PreparedSource::CubeFaces {
                face_size, faces, ..
            } => {
                let mut up = gpu.begin_upload_encoder(&tx)?;
                let bpr = face_size * 8;
                let bpi = bpr * face_size;
                let r: Result<(), GpuError> = (|| {
                    for (face_idx, face_px) in faces.iter().enumerate() {
                        let face_bytes = pack_rgb_to_rgba16f_bytes(face_px);
                        gpu.encode_texture_upload_ex_in_batch(
                            &mut up,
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
                let fin = gpu.finish_upload_encoder(up);
                r.and(fin)?;
            }
        }

        generate_cubemap_mipmaps(gpu, cmd, src_cube, src_cube_size, src_mips)?;
        encode_ggx_prefilter_chain_vk(
            gpu,
            desc,
            slot,
            cmd,
            pipelines.cs_prefilter_ggx_cubemap,
            src_cube,
            dst_cube,
            dst_size,
            dst_mips,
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
fn dispatch_ibl_single_storage(
    gpu: &VulkanGpu,
    desc: &mut VulkanDescriptors,
    slot: usize,
    cmd: vk::CommandBuffer,
    pso: vk::Pipeline,
    dst_view: vk::ImageView,
    params: &IblBakeParams,
    groups: [u32; 3],
) -> Result<(), GpuError> {
    let set = desc.allocate(slot, desc.ibl_single_storage_set_layout)?;
    let i0 = [vk::DescriptorImageInfo {
        sampler: vk::Sampler::null(),
        image_view: dst_view,
        image_layout: vk::ImageLayout::GENERAL,
    }];
    let writes = [w_img(set, 0, vk::DescriptorType::STORAGE_IMAGE, &i0)];
    let dev = gpu.vk_device();
    unsafe {
        dev.update_descriptor_sets(&writes, &[]);
        dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pso);
        dev.cmd_bind_descriptor_sets(
            cmd,
            vk::PipelineBindPoint::COMPUTE,
            desc.ibl_single_storage_pipeline_layout,
            0,
            &[set],
            &[],
        );
        dev.cmd_push_constants(
            cmd,
            desc.ibl_single_storage_pipeline_layout,
            vk::ShaderStageFlags::COMPUTE,
            0,
            bytemuck::bytes_of(params),
        );
        dev.cmd_dispatch(cmd, groups[0], groups[1], groups[2]);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn dispatch_ibl_filter(
    gpu: &VulkanGpu,
    desc: &mut VulkanDescriptors,
    slot: usize,
    cmd: vk::CommandBuffer,
    pso: vk::Pipeline,
    src_view: vk::ImageView,
    dst_view: vk::ImageView,
    params: &IblBakeParams,
    groups: [u32; 3],
) -> Result<(), GpuError> {
    let set = desc.allocate(slot, desc.ibl_filter_set_layout)?;
    let i0 = [vk::DescriptorImageInfo {
        sampler: vk::Sampler::null(),
        image_view: src_view,
        image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
    }];
    let i1 = [vk::DescriptorImageInfo {
        sampler: vk::Sampler::null(),
        image_view: dst_view,
        image_layout: vk::ImageLayout::GENERAL,
    }];
    let s2 = [vk::DescriptorImageInfo {
        sampler: gpu.linear_clamp_sampler(),
        image_view: vk::ImageView::null(),
        image_layout: vk::ImageLayout::UNDEFINED,
    }];
    let writes = [
        w_img(set, 0, vk::DescriptorType::SAMPLED_IMAGE, &i0),
        w_img(set, 1, vk::DescriptorType::STORAGE_IMAGE, &i1),
        w_img(set, 2, vk::DescriptorType::SAMPLER, &s2),
    ];
    let dev = gpu.vk_device();
    unsafe {
        dev.update_descriptor_sets(&writes, &[]);
        dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pso);
        dev.cmd_bind_descriptor_sets(
            cmd,
            vk::PipelineBindPoint::COMPUTE,
            desc.ibl_filter_pipeline_layout,
            0,
            &[set],
            &[],
        );
        dev.cmd_push_constants(
            cmd,
            desc.ibl_filter_pipeline_layout,
            vk::ShaderStageFlags::COMPUTE,
            0,
            bytemuck::bytes_of(params),
        );
        dev.cmd_dispatch(cmd, groups[0], groups[1], groups[2]);
    }
    Ok(())
}

fn generate_cubemap_mipmaps(
    gpu: &mut VulkanGpu,
    cmd: vk::CommandBuffer,
    cube_id: TextureId,
    base_size: u32,
    mip_levels: u32,
) -> Result<(), GpuError> {
    if mip_levels <= 1 {
        return gpu.transition_image(cmd, cube_id, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
    }
    let img = gpu.vk_image_info(cube_id)?.image;
    let mut src_dim = base_size.max(1) as i32;
    for mip in 1..mip_levels {
        let dst_dim = (src_dim / 2).max(1);
        gpu.transition_image_subresource(
            cmd,
            cube_id,
            mip - 1,
            1,
            0,
            6,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        )?;
        gpu.transition_image_subresource(
            cmd,
            cube_id,
            mip,
            1,
            0,
            6,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        )?;
        let region = [vk::ImageBlit2::default()
            .src_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: mip - 1,
                base_array_layer: 0,
                layer_count: 6,
            })
            .src_offsets([
                vk::Offset3D { x: 0, y: 0, z: 0 },
                vk::Offset3D {
                    x: src_dim,
                    y: src_dim,
                    z: 1,
                },
            ])
            .dst_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: mip,
                base_array_layer: 0,
                layer_count: 6,
            })
            .dst_offsets([
                vk::Offset3D { x: 0, y: 0, z: 0 },
                vk::Offset3D {
                    x: dst_dim,
                    y: dst_dim,
                    z: 1,
                },
            ])];
        let blit_info = vk::BlitImageInfo2::default()
            .src_image(img)
            .src_image_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
            .dst_image(img)
            .dst_image_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .regions(&region)
            .filter(vk::Filter::LINEAR);
        unsafe {
            gpu.vk_device().cmd_blit_image2(cmd, &blit_info);
        }
        src_dim = dst_dim;
    }
    gpu.transition_image(cmd, cube_id, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
}

#[allow(clippy::too_many_arguments)]
fn encode_ggx_prefilter_chain_vk(
    gpu: &mut VulkanGpu,
    desc: &mut VulkanDescriptors,
    slot: usize,
    cmd: vk::CommandBuffer,
    pso: vk::Pipeline,
    src_cube: TextureId,
    dst_cube: TextureId,
    dst_size: u32,
    dst_mips: u32,
) -> Result<(), GpuError> {
    gpu.transition_image(cmd, src_cube, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)?;
    gpu.transition_image(cmd, dst_cube, vk::ImageLayout::GENERAL)?;
    let src_view = gpu.vk_image_info(src_cube)?.default_view;

    for mip in 0..dst_mips {
        let sz = (dst_size >> mip).max(1);
        let roughness = if dst_mips > 1 {
            (mip as f32) / ((dst_mips - 1) as f32)
        } else {
            0.0
        };
        let dst_view = gpu.create_vk_cube_mip_array_view(dst_cube, mip)?;
        let params = IblBakeParams {
            dims_mip_samples: [sz, mip, dst_mips, 128],
            roughness_and_sss: [roughness, 0.0, 0.0, 0.0],
        };
        dispatch_ibl_filter(
            gpu,
            desc,
            slot,
            cmd,
            pso,
            src_view,
            dst_view,
            &params,
            [ceil_div_u32(sz, 8), ceil_div_u32(sz, 8), 6],
        )?;
    }

    gpu.transition_image(cmd, dst_cube, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
}
