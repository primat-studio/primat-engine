use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBlitCommandEncoder, MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLDevice, MTLLibrary,
    MTLOrigin, MTLPixelFormat, MTLPrimitiveType, MTLRenderCommandEncoder,
    MTLRenderPipelineDescriptor, MTLRenderPipelineState, MTLResourceOptions, MTLSize,
};

use super::{MetalGpu, make_clear_render_pass};
use crate::backend::f16_to_f32;
use crate::frame::{FrameDiagnostics, LinearClearColor};
use crate::resource::{Extent2D, GpuError, TextureDesc, TextureFormat, TextureId, TextureUsage};

impl MetalGpu {
    /// Encodes a clear (and optional MSAA resolve) pass onto `tx` for `target`.
    pub fn encode_clear_color_target(
        &mut self,
        tx: &super::FrameTransaction,
        target: TextureId,
        resolve_target: Option<TextureId>,
        clear: LinearClearColor,
    ) -> Result<(), GpuError> {
        use objc2_metal::{MTLClearColor, MTLLoadAction, MTLRenderPassDescriptor, MTLStoreAction};

        self.check_operational()?;
        self.registry
            .validate_texture(target, TextureUsage::RENDER_TARGET, None)?;
        if let Some(res_id) = resolve_target {
            self.registry
                .validate_texture(res_id, TextureUsage::RENDER_TARGET, None)?;
        }
        let target_mtl = self.mtl_texture(target)?;
        let rpd = MTLRenderPassDescriptor::new();
        let att = unsafe { rpd.colorAttachments().objectAtIndexedSubscript(0) };
        att.setTexture(Some(target_mtl));
        att.setLoadAction(MTLLoadAction::Clear);
        if let Some(res_id) = resolve_target {
            let res_mtl = self.mtl_texture(res_id)?;
            att.setResolveTexture(Some(res_mtl));
            att.setStoreAction(MTLStoreAction::MultisampleResolve);
        } else {
            att.setStoreAction(MTLStoreAction::Store);
        }
        att.setClearColor(MTLClearColor {
            red: clear.r as f64,
            green: clear.g as f64,
            blue: clear.b as f64,
            alpha: clear.a as f64,
        });
        let enc = tx
            .command_buffer()
            .renderCommandEncoderWithDescriptor(&rpd)
            .ok_or_else(|| GpuError::Backend("failed creating clear render encoder".into()))?;
        enc.endEncoding();
        Ok(())
    }

    /// Copies `size` bytes between two GPU buffers in a single synchronous submission strictly for tests.
    pub fn copy_buffer_for_test(
        &mut self,
        src: crate::resource::BufferId,
        dst: crate::resource::BufferId,
        size: usize,
    ) -> Result<(), GpuError> {
        self.registry
            .validate_buffer(src, crate::resource::BufferUsage::TRANSFER_SRC)?;
        self.registry
            .validate_buffer(dst, crate::resource::BufferUsage::TRANSFER_DST)?;
        if !self.ring.is_next_slot_ready() {
            self.wait_for_next_slot_if_blocking();
        }
        let tx = self.try_begin_frame()?;
        {
            let Some(blit) = tx.command_buffer().blitCommandEncoder() else {
                self.cancel_frame(tx);
                return Err(GpuError::Backend("failed creating blit encoder".into()));
            };
            let src_mtl = match self.mtl_buffer(src) {
                Ok(b) => b,
                Err(e) => {
                    blit.endEncoding();
                    self.cancel_frame(tx);
                    return Err(e);
                }
            };
            let dst_mtl = match self.mtl_buffer(dst) {
                Ok(b) => b,
                Err(e) => {
                    blit.endEncoding();
                    self.cancel_frame(tx);
                    return Err(e);
                }
            };
            unsafe {
                blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                    src_mtl, 0, dst_mtl, 0, size,
                );
            }
            blit.endEncoding();
        }
        self.commit_frame(tx, None, true);
        Ok(())
    }

    /// Reads `len` bytes from a CPU-visible (`StorageModeShared`) buffer strictly for tests.
    pub fn read_buffer_bytes_for_test(
        &self,
        id: crate::resource::BufferId,
        len: usize,
    ) -> Result<Vec<u8>, GpuError> {
        self.registry
            .validate_buffer(id, crate::resource::BufferUsage::default())?;
        let obj = self
            .buffers
            .get(&id.slot)
            .ok_or(GpuError::InvalidHandle {
                kind: "MTLBuffer",
                slot: id.slot,
            })?;
        if obj.is_private {
            return Err(GpuError::Backend(
                "cannot directly CPU-read StorageModePrivate buffer".into(),
            ));
        }
        if len > obj.logical_size_bytes {
            return Err(GpuError::Backend("read_buffer_bytes_for_test out of bounds".into()));
        }
        let mut out = vec![0u8; len];
        if len > 0 {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    obj.buffer.contents().as_ptr() as *const u8,
                    out.as_mut_ptr(),
                    len,
                );
            }
        }
        Ok(out)
    }

    /// Reads raw bytes of mip 0, slice 0 of any non-memoryless texture strictly for tests (§8.1, §8.2).
    pub fn readback_texture_raw_bytes_for_test(
        &mut self,
        id: TextureId,
    ) -> Result<Vec<u8>, GpuError> {
        self.readback_texture_mip_slice_raw_bytes_for_test(id, 0, 0)
    }

    /// Reads raw pixel bytes of a specific mip level and slice strictly for tests (BRDF / IBL / HDR checks).
    pub fn readback_texture_mip_slice_raw_bytes_for_test(
        &mut self,
        id: TextureId,
        mip_level: u32,
        slice: u32,
    ) -> Result<Vec<u8>, GpuError> {
        let meta = self
            .registry
            .validate_texture(id, TextureUsage::default(), None)?
            .clone();
        if meta.desc_ex.is_effectively_memoryless() {
            return Err(GpuError::Backend(
                "cannot read back a Memoryless render target".into(),
            ));
        }
        let w = ((meta.desc_ex.extent_px.width >> mip_level).max(1)) as usize;
        let h = ((meta.desc_ex.extent_px.height >> mip_level).max(1)) as usize;
        let bpp = meta.desc_ex.format.bytes_per_pixel();
        let row_bytes = w * bpp;
        let total = row_bytes * h;

        let read_buf = self
            .device
            .newBufferWithLength_options(total.max(16), MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| GpuError::Backend("failed creating readback buffer".into()))?;
        if !self.ring.is_next_slot_ready() {
            self.wait_for_next_slot_if_blocking();
        }
        let tx = self.try_begin_frame()?;
        {
            let src_tex = match self.textures.get(&id.slot) {
                Some(t) => t,
                None => {
                    self.cancel_frame(tx);
                    return Err(GpuError::InvalidHandle {
                        kind: "MTLTexture",
                        slot: id.slot,
                    });
                }
            };
            let Some(blit) = tx.command_buffer().blitCommandEncoder() else {
                self.cancel_frame(tx);
                return Err(GpuError::Backend("failed creating blit encoder".into()));
            };
            unsafe {
                blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(
                    &src_tex.texture,
                    slice as usize,
                    mip_level as usize,
                    MTLOrigin { x: 0, y: 0, z: 0 },
                    MTLSize { width: w, height: h, depth: 1 },
                    &read_buf,
                    0,
                    row_bytes,
                    total,
                );
            }
            blit.endEncoding();
        }
        self.commit_frame(tx, None, true);

        let mut out = vec![0u8; total];
        unsafe {
            std::ptr::copy_nonoverlapping(
                read_buf.contents().as_ptr() as *const u8,
                out.as_mut_ptr(),
                total,
            );
        }
        Ok(out)
    }

    /// Reads back an `Rgba16Float` HDR texture as linear `[f32; 4]` pixels strictly for numerical tests (§8.2).
    pub fn readback_texture_f16_for_test(
        &mut self,
        id: TextureId,
    ) -> Result<Vec<[f32; 4]>, GpuError> {
        let meta = self
            .registry
            .validate_texture(id, TextureUsage::default(), Some(TextureFormat::Rgba16Float))?
            .clone();
        let raw = self.readback_texture_raw_bytes_for_test(id)?;
        let count = meta.desc.extent_px.pixel_count();
        let mut out = Vec::with_capacity(count);
        for px in raw.as_chunks::<8>().0 {
            let r = f16_to_f32(u16::from_le_bytes([px[0], px[1]]));
            let g = f16_to_f32(u16::from_le_bytes([px[2], px[3]]));
            let b = f16_to_f32(u16::from_le_bytes([px[4], px[5]]));
            let a = f16_to_f32(u16::from_le_bytes([px[6], px[7]]));
            out.push([r, g, b, a]);
        }
        Ok(out)
    }

    /// Reads back pixels from a CPU-readable (`Shared`) or blit-copied texture strictly for test harnesses (§8).
    /// Supports `Rgba8Unorm`, `Rgba8UnormSrgb`, `Bgra8Unorm`, `Bgra8UnormSrgb`, `R8Unorm`, and `Rgba16Float`.
    pub fn readback_texture_rgba8_for_test(&mut self, id: TextureId) -> Result<Vec<u8>, GpuError> {
        let meta = self
            .registry
            .validate_texture(id, TextureUsage::default(), None)?
            .clone();
        let mut raw = self.readback_texture_raw_bytes_for_test(id)?;
        if meta.desc.format == TextureFormat::Rgba16Float {
            let mut rgba8 = Vec::with_capacity(meta.desc.extent_px.pixel_count() * 4);
            for px in raw.as_chunks::<8>().0 {
                for ch in 0..4 {
                    let bits = u16::from_le_bytes([px[ch * 2], px[ch * 2 + 1]]);
                    let v = (f16_to_f32(bits).clamp(0.0, 1.0) * 255.0).round() as u8;
                    rgba8.push(v);
                }
            }
            return Ok(rgba8);
        }
        if meta.desc.format.is_bgra() {
            for px in raw.as_chunks_mut::<4>().0 {
                px.swap(0, 2);
            }
        }
        Ok(raw)
    }

    /// M0 built-in verification: renders a native colored triangle into an offscreen Private texture,
    /// then composites that offscreen texture into a second sRGB target texture on GPU and returns readback bytes.
    pub fn run_m0_triangle_and_offscreen_composite_test(
        &mut self,
        extent: Extent2D,
    ) -> Result<(Vec<u8>, FrameDiagnostics), GpuError> {
        const M0_MSL: &str = r#"
            #include <metal_stdlib>
            using namespace metal;

            struct TriOut {
                float4 pos [[position]];
                float4 color;
            };

            vertex TriOut vs_tri(uint vid [[vertex_id]]) {
                const float2 positions[3] = {
                    float2( 0.0,  0.75),
                    float2(-0.75, -0.75),
                    float2( 0.75, -0.75),
                };
                const float4 colors[3] = {
                    float4(1.0, 0.2, 0.1, 1.0),
                    float4(0.1, 0.9, 0.2, 1.0),
                    float4(0.1, 0.3, 1.0, 1.0),
                };
                TriOut out;
                out.pos = float4(positions[vid], 0.0, 1.0);
                out.color = colors[vid];
                return out;
            }

            fragment float4 fs_tri(TriOut in [[stage_in]]) {
                return in.color;
            }

            struct QuadOut {
                float4 pos [[position]];
                float2 uv;
            };

            vertex QuadOut vs_blit(uint vid [[vertex_id]]) {
                const float2 pos[3] = {
                    float2(-1.0, -1.0),
                    float2( 3.0, -1.0),
                    float2(-1.0,  3.0),
                };
                const float2 uv[3] = {
                    float2(0.0, 1.0),
                    float2(2.0, 1.0),
                    float2(0.0, -1.0),
                };
                QuadOut out;
                out.pos = float4(pos[vid], 0.0, 1.0);
                out.uv = uv[vid];
                return out;
            }

            fragment float4 fs_blit(
                QuadOut in [[stage_in]],
                texture2d<float> src [[texture(0)]],
                sampler samp [[sampler(0)]]
            ) {
                return src.sample(samp, in.uv);
            }
        "#;

        let lib = self.compile_msl_source(M0_MSL)?;
        let tri_pipe = create_simple_pipeline(
            &self.device,
            &lib,
            "vs_tri",
            "fs_tri",
            MTLPixelFormat::BGRA8Unorm_sRGB,
        )?;
        let blit_pipe = create_simple_pipeline(
            &self.device,
            &lib,
            "vs_blit",
            "fs_blit",
            MTLPixelFormat::BGRA8Unorm_sRGB,
        )?;

        let desc = TextureDesc {
            extent_px: extent,
            format: TextureFormat::Bgra8UnormSrgb,
            usage: TextureUsage::RENDER_TARGET | TextureUsage::SAMPLED | TextureUsage::TRANSFER_SRC,
            samples: 1,
        };
        let (offscreen_tex, _off_view) = self.create_texture(desc, false)?;
        let (final_tex, _final_view) = self.create_texture(desc, false)?;

        let tx = self.try_begin_frame()?;
        let encode_res: Result<(), GpuError> = (|| {
            let cmd_buf = tx.command_buffer();
            let off_mtl = self.mtl_texture(offscreen_tex)?;
            let rpd1 = make_clear_render_pass(off_mtl, LinearClearColor::DARK_DEFAULT);
            let enc1 = cmd_buf
                .renderCommandEncoderWithDescriptor(&rpd1)
                .ok_or_else(|| GpuError::Backend("failed creating pass1 encoder".into()))?;
            enc1.setRenderPipelineState(&tri_pipe);
            unsafe {
                enc1.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, 3);
            }
            enc1.endEncoding();

            let final_mtl = self.mtl_texture(final_tex)?;
            let rpd2 = make_clear_render_pass(final_mtl, LinearClearColor::TRANSPARENT);
            let enc2 = cmd_buf
                .renderCommandEncoderWithDescriptor(&rpd2)
                .ok_or_else(|| GpuError::Backend("failed creating pass2 encoder".into()))?;
            enc2.setRenderPipelineState(&blit_pipe);
            unsafe {
                enc2.setFragmentTexture_atIndex(Some(off_mtl), 0);
                enc2.setFragmentSamplerState_atIndex(Some(&self.linear_sampler), 0);
                enc2.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, 3);
            }
            enc2.endEncoding();
            Ok(())
        })();
        if let Err(err) = encode_res {
            self.cancel_frame(tx);
            return Err(err);
        }
        let diag = self.commit_frame(tx, None, true);
        let pixels = self.readback_texture_rgba8_for_test(final_tex)?;

        self.destroy_texture_deferred(offscreen_tex)?;
        self.destroy_texture_deferred(final_tex)?;
        self.ring.collect_completed_retirements();
        Ok((pixels, diag))
    }
}

fn create_simple_pipeline(
    device: &ProtocolObject<dyn MTLDevice>,
    lib: &ProtocolObject<dyn MTLLibrary>,
    vs: &str,
    fs: &str,
    format: MTLPixelFormat,
) -> Result<Retained<ProtocolObject<dyn MTLRenderPipelineState>>, GpuError> {
    let vs_fn = lib
        .newFunctionWithName(&NSString::from_str(vs))
        .ok_or_else(|| GpuError::Backend(format!("missing shader function {vs}")))?;
    let fs_fn = lib
        .newFunctionWithName(&NSString::from_str(fs))
        .ok_or_else(|| GpuError::Backend(format!("missing shader function {fs}")))?;
    let desc = MTLRenderPipelineDescriptor::new();
    desc.setVertexFunction(Some(&vs_fn));
    desc.setFragmentFunction(Some(&fs_fn));
    let att = unsafe { desc.colorAttachments().objectAtIndexedSubscript(0) };
    att.setPixelFormat(format);
    device
        .newRenderPipelineStateWithDescriptor_error(&desc)
        .map_err(|e| GpuError::Backend(format!("pipeline compile error: {e}")))
}
