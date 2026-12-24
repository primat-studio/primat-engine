use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use primat_gpu::*;

fn expected_backend_kind() -> GpuBackendKind {
    #[cfg(all(target_os = "macos", not(feature = "test-vulkan")))]
    {
        GpuBackendKind::Metal
    }
    #[cfg(any(not(target_os = "macos"), feature = "test-vulkan"))]
    {
        GpuBackendKind::Vulkan
    }
}

#[test]
fn m0_native_triangle_offscreen_composite_and_lifecycle() {
    let mut gpu = NativeGpu::create_system_default().expect("native GPU default device");
    let caps = gpu.capabilities();
    assert_eq!(caps.backend, expected_backend_kind());
    assert_ne!(caps.device_id, DeviceId(0));

    // Verify generic GpuDevice & GpuFrameContext downcast contracts
    {
        let dyn_dev: &dyn GpuDevice = &gpu;
        assert!(downcast_native_gpu(dyn_dev).is_ok());
    }
    {
        let dyn_dev_mut: &mut dyn GpuDevice = &mut gpu;
        assert!(downcast_native_gpu_mut(dyn_dev_mut).is_ok());
    }

    let extent = Extent2D::new(128, 128);
    let (rgba, diag) = gpu
        .run_m0_triangle_and_offscreen_composite_test(extent)
        .expect("M0 native triangle + offscreen composite");
    assert_eq!(rgba.len(), 128 * 128 * 4);
    assert!(diag.serial.0 >= 1);

    // Center pixel (64, 64) lies inside the RGB triangle and must be brightly lit vs dark studio clear
    let center = (64 * 128 + 64) * 4;
    let sum = rgba[center] as u32 + rgba[center + 1] as u32 + rgba[center + 2] as u32;
    assert!(
        sum > 150,
        "expected bright composited triangle center pixel, got {:?}",
        &rgba[center..center + 4]
    );

    // Top-left corner (2, 2) must be dark studio clear background
    let corner = (2 * 128 + 2) * 4;
    assert!(
        rgba[corner] < 25 && rgba[corner + 1] < 25 && rgba[corner + 2] < 30,
        "expected dark background corner, got {:?}",
        &rgba[corner..corner + 4]
    );

    assert_eq!(gpu.registry().active_texture_count(), 0);
    assert_eq!(gpu.ring().pending_retirement_count(), 0);
}

#[test]
fn r1_native_nonblocking_would_block_preserves_staging_sentinels() {
    let mut gpu = NativeGpu::create_system_default().expect("native GPU default device");

    let sentinel_0: Vec<u8> = (0..256)
        .map(|i| (i as u8).wrapping_mul(3).wrapping_add(0x11))
        .collect();
    let sentinel_1: Vec<u8> = (0..256)
        .map(|i| (i as u8).wrapping_mul(7).wrapping_add(0xA5))
        .collect();

    let tx0 = gpu.try_begin_frame().expect("slot 0 reservation");
    assert_eq!((tx0.slot(), tx0.serial()), (0, SubmissionSerial(1)));
    assert!(downcast_native_frame(&tx0).is_ok());
    let (_b0, off0) = gpu.stage_bytes(tx0.slot(), &sentinel_0, 16).unwrap();
    let slot0_used = gpu.staging_offset(0);
    assert!(matches!(gpu.try_begin_frame(), Err(GpuError::WouldBlock)));
    assert_eq!(gpu.staging_offset(0), slot0_used);
    assert_eq!(
        gpu.read_staging_bytes_for_test(0, off0, sentinel_0.len())
            .unwrap(),
        sentinel_0
    );
    assert_eq!(
        gpu.commit_reservation_without_submit_for_test(tx0),
        SubmissionSerial(1)
    );

    let tx1 = gpu.try_begin_frame().expect("slot 1 reservation");
    assert_eq!((tx1.slot(), tx1.serial()), (1, SubmissionSerial(2)));
    let (_b1, off1) = gpu.stage_bytes(tx1.slot(), &sentinel_1, 16).unwrap();
    let slot1_used = gpu.staging_offset(1);
    assert_eq!(
        gpu.commit_reservation_without_submit_for_test(tx1),
        SubmissionSerial(2)
    );

    for _ in 0..3 {
        assert!(matches!(gpu.try_begin_frame(), Err(GpuError::WouldBlock)));
        assert_eq!(gpu.ring().next_slot_index(), 0);
        assert_eq!(gpu.ring().last_submitted_serial(), SubmissionSerial(2));
        assert_eq!(gpu.staging_offset(0), slot0_used);
        assert_eq!(gpu.staging_offset(1), slot1_used);
        assert_eq!(
            gpu.read_staging_bytes_for_test(0, off0, sentinel_0.len())
                .unwrap(),
            sentinel_0,
            "slot 0 staging sentinel bytes must be 100% untouched after WouldBlock"
        );
        assert_eq!(
            gpu.read_staging_bytes_for_test(1, off1, sentinel_1.len())
                .unwrap(),
            sentinel_1,
            "slot 1 staging sentinel bytes must be 100% untouched after WouldBlock"
        );
    }

    gpu.ring().mark_completed(SubmissionSerial(1), Some(0.5));
    let tx2 = gpu
        .try_begin_frame()
        .expect("slot 0 available after serial 1 completed");
    assert_eq!((tx2.slot(), tx2.serial()), (0, SubmissionSerial(3)));
    assert_eq!(
        gpu.read_staging_bytes_for_test(1, off1, sentinel_1.len())
            .unwrap(),
        sentinel_1,
        "slot 1 sentinel must stay intact while slot 0 is reused"
    );
    gpu.commit_frame_present(tx2, None, true);
    assert_eq!(gpu.ring().completed_serial(), SubmissionSerial(3));
}

#[test]
fn r1_native_cancel_frame_rolls_back_slot_serial_and_staging() {
    let mut gpu = NativeGpu::create_system_default().expect("native GPU default device");

    let tx_init = gpu.try_begin_frame().unwrap();
    assert_eq!((tx_init.slot(), tx_init.serial()), (0, SubmissionSerial(1)));
    gpu.stage_bytes(tx_init.slot(), &[0x42u8; 64], 16).unwrap();
    let slot0_prev_offset = gpu.staging_offset(0);
    gpu.commit_frame_present(tx_init, None, true);

    let tx_cancel = gpu.try_begin_frame().unwrap();
    assert_eq!(
        (tx_cancel.slot(), tx_cancel.serial()),
        (1, SubmissionSerial(2))
    );
    let slot1_prev_offset = 0usize;
    gpu.stage_bytes(tx_cancel.slot(), &[0x99u8; 128], 16)
        .unwrap();
    assert!(gpu.staging_offset(1) >= 128);
    gpu.cancel_frame(tx_cancel);

    assert!(!gpu.ring().has_active_reservation());
    assert_eq!(gpu.ring().next_slot_index(), 1);
    assert_eq!(gpu.ring().last_submitted_serial(), SubmissionSerial(1));
    assert_eq!(gpu.staging_offset(1), slot1_prev_offset);
    assert_eq!(gpu.staging_offset(0), slot0_prev_offset);

    let tx_retry = gpu.try_begin_frame().unwrap();
    assert_eq!(
        (tx_retry.slot(), tx_retry.serial()),
        (1, SubmissionSerial(2))
    );
    gpu.commit_frame_present(tx_retry, None, true);
    assert_eq!(gpu.ring().completed_serial(), SubmissionSerial(2));
}

#[test]
fn r1_native_staging_ring_growth_mid_frame_defers_old_buffer_safely() {
    let mut gpu = NativeGpu::create_system_default().expect("native GPU default device");

    let pattern_a: Vec<u8> = (0..(128 * 1024)).map(|i| (i & 0xFF) as u8).collect();
    let pattern_b: Vec<u8> = (0..(300 * 1024))
        .map(|i| ((i * 3 + 7) & 0xFF) as u8)
        .collect();

    let dst_a = gpu
        .create_buffer_private(
            pattern_a.len(),
            BufferUsage::VERTEX | BufferUsage::TRANSFER_DST | BufferUsage::TRANSFER_SRC,
        )
        .unwrap();
    let dst_b = gpu
        .create_buffer_private(
            pattern_b.len(),
            BufferUsage::VERTEX | BufferUsage::TRANSFER_DST | BufferUsage::TRANSFER_SRC,
        )
        .unwrap();

    // CPU write_buffer must reject GPU-private buffers on both Metal and Vulkan
    assert!(gpu.write_buffer(dst_a, 0, &[1, 2, 3, 4]).is_err());

    let tx = gpu.try_begin_frame().unwrap();
    let slot = tx.slot();
    let mut up = gpu.begin_upload_encoder(&tx).unwrap();

    gpu.encode_buffer_upload_in_batch(&mut up, dst_a, 0, &pattern_a)
        .unwrap();
    let initial_cap = gpu.staging_capacity(slot);
    assert_eq!(initial_cap, 256 * 1024);

    // Exceeding 256 KiB grows the staging ring mid-frame and defers the old buffer until frame completion
    gpu.encode_buffer_upload_in_batch(&mut up, dst_b, 0, &pattern_b)
        .unwrap();
    assert!(gpu.staging_capacity(slot) > initial_cap);
    assert!(
        gpu.ring().pending_retirement_count() >= 1,
        "old staging buffer must stay deferred until frame completion"
    );
    gpu.finish_upload_encoder(up).unwrap();

    gpu.commit_frame_present(tx, None, true);
    assert_eq!(gpu.ring().pending_retirement_count(), 0);

    let read_a = gpu
        .create_buffer(pattern_a.len(), BufferUsage::TRANSFER_DST)
        .unwrap();
    let read_b = gpu
        .create_buffer(pattern_b.len(), BufferUsage::TRANSFER_DST)
        .unwrap();
    gpu.copy_buffer_for_test(dst_a, read_a, pattern_a.len())
        .unwrap();
    gpu.copy_buffer_for_test(dst_b, read_b, pattern_b.len())
        .unwrap();

    assert_eq!(
        gpu.read_buffer_bytes_for_test(read_a, pattern_a.len())
            .unwrap(),
        pattern_a
    );
    assert_eq!(
        gpu.read_buffer_bytes_for_test(read_b, pattern_b.len())
            .unwrap(),
        pattern_b
    );

    for id in [dst_a, dst_b, read_a, read_b] {
        gpu.destroy_buffer_deferred(id).unwrap();
    }
    gpu.ring_mut().collect_completed_retirements();
    assert_eq!(gpu.registry().active_buffer_count(), 0);
    assert_eq!(gpu.registry().total_buffer_bytes(), 0);
    assert_eq!(gpu.ring().pending_retirement_count(), 0);
}

#[test]
fn r1_native_async_fence_completion_wakeup_and_timestamps() {
    let mut gpu = NativeGpu::create_system_default().expect("native GPU default device");
    gpu.set_profiling_level(ProfilingLevel::Basic);

    let woken_serial = Arc::new(AtomicU64::new(0));
    let woken_clone = Arc::clone(&woken_serial);
    gpu.set_completion_wakeup(Arc::new(move |ser| {
        woken_clone.fetch_max(ser.0, Ordering::AcqRel);
    }));

    let (target, _) = gpu
        .create_texture(
            TextureDesc {
                extent_px: Extent2D::new(32, 32),
                format: TextureFormat::Rgba8UnormSrgb,
                usage: TextureUsage::RENDER_TARGET | TextureUsage::SAMPLED,
                samples: 1,
            },
            false,
        )
        .unwrap();

    // Submit 2 non-blocking frames (`wait_for_completion = false`) occupying both ring slots
    let tx1 = gpu.try_begin_frame().unwrap();
    gpu.encode_clear_color_target(&tx1, target, None, LinearClearColor::DARK_DEFAULT)
        .unwrap();
    let d1 = gpu.commit_frame_present(tx1, None, false);
    assert_eq!(d1.serial, SubmissionSerial(1));

    let tx2 = gpu.try_begin_frame().unwrap();
    gpu.encode_clear_color_target(&tx2, target, None, LinearClearColor::DARK_DEFAULT)
        .unwrap();
    let d2 = gpu.commit_frame_present(tx2, None, false);
    assert_eq!(d2.serial, SubmissionSerial(2));

    // Wait for background completion notifier to wake up with serial 2
    let deadline = Instant::now() + Duration::from_secs(3);
    while woken_serial.load(Ordering::Acquire) < 2 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(2));
    }
    assert_eq!(woken_serial.load(Ordering::Acquire), 2);
    assert_eq!(gpu.completed_serial(), SubmissionSerial(2));
    assert!(gpu.ring().last_gpu_exec_ms() > 0.0);

    gpu.destroy_texture_deferred(target).unwrap();
    gpu.wait_for_idle();
    assert_eq!(gpu.registry().active_texture_count(), 0);
}

#[test]
fn r1_native_simulated_device_loss_and_recovery() {
    let mut gpu = NativeGpu::create_system_default().expect("native GPU default device");

    gpu.simulate_device_loss();
    assert!(matches!(gpu.try_begin_frame(), Err(GpuError::DeviceLost(_))));
    let desc = TextureDesc {
        extent_px: Extent2D::new(32, 32),
        format: TextureFormat::Bgra8UnormSrgb,
        usage: TextureUsage::RENDER_TARGET,
        samples: 1,
    };
    assert!(matches!(
        gpu.create_texture(desc, false),
        Err(GpuError::DeviceLost(_))
    ));

    gpu.recover_device().expect("device recovery must succeed");
    let (rgba, diag) = gpu
        .run_m0_triangle_and_offscreen_composite_test(Extent2D::new(64, 64))
        .expect("rendering must resume cleanly after device recovery");
    assert_eq!(rgba.len(), 64 * 64 * 4);
    assert!(diag.serial.0 >= 1);
    assert_eq!(gpu.registry().active_texture_count(), 0);
    assert_eq!(gpu.ring().pending_retirement_count(), 0);
}

#[test]
fn r1_native_extended_formats_memoryless_msaa_cube_mip_views_and_zero_leaks() {
    let mut gpu = NativeGpu::create_system_default().expect("native GPU default device");

    // 1. Memoryless 4x MSAA Rgba16Float target resolved into 1x Rgba16Float texture
    let msaa_desc = TextureDescEx {
        extent_px: Extent2D::new(16, 16),
        format: TextureFormat::Rgba16Float,
        usage: TextureUsage::RENDER_TARGET,
        samples: 4,
        mip_levels: 1,
        array_layers: 1,
        is_cube: false,
        memoryless_allowed: true,
    };
    assert_eq!(msaa_desc.estimated_bytes(), 0);
    let (msaa_tex, _) = gpu.create_texture_ex(msaa_desc, false).unwrap();

    let resolve_desc = TextureDescEx {
        extent_px: Extent2D::new(16, 16),
        format: TextureFormat::Rgba16Float,
        usage: TextureUsage::RENDER_TARGET
            | TextureUsage::SAMPLED
            | TextureUsage::STORAGE_WRITE
            | TextureUsage::TRANSFER_SRC,
        samples: 1,
        mip_levels: 1,
        array_layers: 1,
        is_cube: false,
        memoryless_allowed: false,
    };
    let (resolve_tex, _) = gpu.create_texture_ex(resolve_desc, false).unwrap();

    let tx = gpu.try_begin_frame().unwrap();
    gpu.encode_clear_color_target(
        &tx,
        msaa_tex,
        Some(resolve_tex),
        LinearClearColor {
            r: 0.5,
            g: 0.25,
            b: 1.5, // HDR > 1.0 preserved in Rgba16Float!
            a: 1.0,
        },
    )
    .unwrap();
    gpu.commit_frame_present(tx, None, true);

    let hdr_px = gpu.readback_texture_f16_for_test(resolve_tex).unwrap();
    assert_eq!(hdr_px.len(), 16 * 16);
    assert!((hdr_px[0][0] - 0.5).abs() < 1e-2);
    assert!((hdr_px[0][1] - 0.25).abs() < 1e-2);
    assert!((hdr_px[0][2] - 1.5).abs() < 1e-2);

    // 2. All shared formats including R8Unorm, Depth32Float, Rg16Float, R32Float, R16Uint
    let (r8_tex, _) = gpu
        .create_texture(
            TextureDesc {
                extent_px: Extent2D::new(8, 8),
                format: TextureFormat::R8Unorm,
                usage: TextureUsage::SAMPLED | TextureUsage::TRANSFER_DST,
                samples: 1,
            },
            false,
        )
        .unwrap();
    let (depth_tex, _) = gpu
        .create_texture(
            TextureDesc {
                extent_px: Extent2D::new(16, 16),
                format: TextureFormat::Depth32Float,
                usage: TextureUsage::RENDER_TARGET | TextureUsage::SAMPLED,
                samples: 1,
            },
            false,
        )
        .unwrap();
    let (rg16_tex, _) = gpu
        .create_texture_ex(
            TextureDescEx {
                extent_px: Extent2D::new(8, 8),
                format: TextureFormat::Rg16Float,
                usage: TextureUsage::SAMPLED
                    | TextureUsage::TRANSFER_DST
                    | TextureUsage::STORAGE_WRITE,
                samples: 1,
                mip_levels: 1,
                array_layers: 1,
                is_cube: false,
                memoryless_allowed: false,
            },
            false,
        )
        .unwrap();
    let (r32_tex, _) = gpu
        .create_texture_ex(
            TextureDescEx {
                extent_px: Extent2D::new(8, 8),
                format: TextureFormat::R32Float,
                usage: TextureUsage::RENDER_TARGET
                    | TextureUsage::SAMPLED
                    | TextureUsage::TRANSFER_DST,
                samples: 1,
                mip_levels: 1,
                array_layers: 1,
                is_cube: false,
                memoryless_allowed: false,
            },
            false,
        )
        .unwrap();
    let (r16u_tex, _) = gpu
        .create_texture_ex(
            TextureDescEx {
                extent_px: Extent2D::new(8, 8),
                format: TextureFormat::R16Uint,
                usage: TextureUsage::RENDER_TARGET
                    | TextureUsage::SAMPLED
                    | TextureUsage::TRANSFER_DST,
                samples: 1,
                mip_levels: 1,
                array_layers: 1,
                is_cube: false,
                memoryless_allowed: false,
            },
            false,
        )
        .unwrap();

    // 3. Cubemap with mip chain + mip/slice view + compute 2D-array mip view + upload & readback
    let cube_desc = TextureDescEx {
        extent_px: Extent2D::new(32, 32),
        format: TextureFormat::Rgba16Float,
        usage: TextureUsage::SAMPLED
            | TextureUsage::STORAGE_WRITE
            | TextureUsage::TRANSFER_DST
            | TextureUsage::TRANSFER_SRC,
        samples: 1,
        mip_levels: 4, // 32, 16, 8, 4
        array_layers: 1,
        is_cube: true,
        memoryless_allowed: false,
    };
    let (cube_tex, _) = gpu.create_texture_ex(cube_desc, false).unwrap();
    let _mip_view = gpu.create_texture_mip_view(cube_tex, 2, 3).unwrap();

    #[cfg(any(not(target_os = "macos"), feature = "test-vulkan"))]
    {
        let _arr_view = gpu.create_vk_cube_mip_array_view(cube_tex, 2).unwrap();
        assert!(gpu.min_ubo_alignment() >= 1);
        assert!(gpu.max_push_constants_size() >= 128);
    }

    let r32_vals: Vec<f32> = (0..64).map(|i| 0.5 + i as f32 * 0.25).collect();
    let r16u_vals: Vec<u16> = (0..64).map(|i| 100 + i as u16).collect();
    let cube_mip2_bytes: Vec<u8> = (0..(8 * 8 * 8))
        .map(|i| ((i * 5 + 3) & 0xFF) as u8)
        .collect();

    let tx_up = gpu.try_begin_frame().unwrap();
    let mut up = gpu.begin_upload_encoder(&tx_up).unwrap();
    gpu.encode_texture_upload_in_batch(
        &mut up,
        r32_tex,
        TextureRegion::full(Extent2D::new(8, 8)),
        8 * 4,
        bytemuck::cast_slice(&r32_vals),
    )
    .unwrap();
    gpu.encode_texture_upload_in_batch(
        &mut up,
        r16u_tex,
        TextureRegion::full(Extent2D::new(8, 8)),
        8 * 2,
        bytemuck::cast_slice(&r16u_vals),
    )
    .unwrap();
    gpu.encode_texture_upload_ex_in_batch(
        &mut up,
        cube_tex,
        2,
        3,
        TextureRegion::full(Extent2D::new(8, 8)),
        8 * 8,
        8 * 8 * 8,
        &cube_mip2_bytes,
    )
    .unwrap();
    gpu.finish_upload_encoder(up).unwrap();
    gpu.commit_frame_present(tx_up, None, true);

    let got_r32 = gpu.readback_texture_raw_bytes_for_test(r32_tex).unwrap();
    assert_eq!(got_r32.as_slice(), bytemuck::cast_slice::<f32, u8>(&r32_vals));
    let got_r16u = gpu.readback_texture_raw_bytes_for_test(r16u_tex).unwrap();
    assert_eq!(got_r16u.as_slice(), bytemuck::cast_slice::<u16, u8>(&r16u_vals));
    let got_cube = gpu
        .readback_texture_mip_slice_raw_bytes_for_test(cube_tex, 2, 3)
        .unwrap();
    assert_eq!(got_cube, cube_mip2_bytes);

    let stats = gpu.memory_stats();
    assert!(stats.theoretical_texture_bytes > 0);
    assert!(stats.metal_allocated_bytes > 0);
    assert!(stats.budget_3d_bytes > 0);
    let _timing = gpu.pass_timing_support();
    let _ = gpu.create_timestamp_sample_buffer(4, "r1_test_ts").unwrap();

    for tid in [
        msaa_tex,
        resolve_tex,
        r8_tex,
        depth_tex,
        rg16_tex,
        r32_tex,
        r16u_tex,
        cube_tex,
    ] {
        gpu.destroy_texture_deferred(tid).unwrap();
    }
    gpu.ring_mut().collect_completed_retirements();
    assert_eq!(gpu.registry().active_texture_count(), 0);
    assert_eq!(gpu.registry().total_texture_bytes(), 0);
    assert_eq!(gpu.ring().pending_retirement_count(), 0);
}

#[test]
fn p2_native_shared_buffer_sync_staging_validation_external_import_and_recovery() {
    let mut gpu = NativeGpu::create_system_default().expect("native GPU default device");

    // 1. Shared buffer write synchronization & staging validation
    let buf = gpu.create_buffer(16, BufferUsage::UNIFORM).unwrap();
    gpu.write_buffer(buf, 0, &[11, 22, 33, 44]).unwrap();
    assert!(gpu.write_buffer(buf, 14, &[1, 2, 3, 4]).is_err());
    assert!(gpu.stage_bytes(0, &[1, 2, 3, 4], 16).is_err());

    let tx = gpu.try_begin_frame().unwrap();
    let slot = tx.slot();
    assert!(gpu.stage_bytes(FRAME_SLOT_COUNT, &[1, 2], 16).is_err());
    assert!(gpu.stage_bytes(1 - slot, &[1, 2], 16).is_err());
    assert!(gpu.stage_bytes(slot, &[1, 2], 0).is_err());
    assert!(gpu.stage_bytes(slot, &[1, 2], 6).is_err());

    // Accessing native buffer handle inside `tx` marks `buf` in-use for `tx`!
    #[cfg(all(target_os = "macos", not(feature = "test-vulkan")))]
    let _ = gpu.mtl_buffer(buf).unwrap();
    #[cfg(any(not(target_os = "macos"), feature = "test-vulkan"))]
    let _ = gpu.vk_buffer_info(buf).unwrap();

    assert!(matches!(
        gpu.write_buffer(buf, 0, &[99, 99, 99, 99]),
        Err(GpuError::ResourceInUse { .. })
    ));
    let in_flight_ser = gpu.commit_reservation_without_submit_for_test(tx);
    assert!(matches!(
        gpu.write_buffer(buf, 0, &[99, 99, 99, 99]),
        Err(GpuError::ResourceInUse { .. })
    ));
    assert_eq!(
        gpu.read_buffer_bytes_for_test(buf, 4).unwrap(),
        &[11, 22, 33, 44]
    );

    gpu.ring().mark_completed(in_flight_ser, Some(0.1));
    gpu.write_buffer(buf, 0, &[55, 66, 77, 88]).unwrap();

    // 2. Real external texture import, ownership accounting, and `SampleLeaseId` reader tracking
    let owned_tex_before = gpu.registry().total_texture_bytes();
    let ext_desc = TextureDesc {
        extent_px: Extent2D::new(4, 4),
        format: TextureFormat::Rgba8UnormSrgb,
        usage: TextureUsage::SAMPLED | TextureUsage::EXTERNAL_IMPORT,
        samples: 1,
    };

    #[cfg(all(target_os = "macos", not(feature = "test-vulkan")))]
    let (ext_view, ext_lease) = {
        use metal_sys::objc2_metal::{
            MTLDevice, MTLPixelFormat, MTLStorageMode, MTLTextureDescriptor, MTLTextureUsage,
        };
        let ext_desc_mtl = MTLTextureDescriptor::new();
        ext_desc_mtl.setPixelFormat(MTLPixelFormat::RGBA8Unorm_sRGB);
        unsafe {
            ext_desc_mtl.setWidth(4);
            ext_desc_mtl.setHeight(4);
        }
        ext_desc_mtl.setStorageMode(MTLStorageMode::Shared);
        ext_desc_mtl.setUsage(MTLTextureUsage::ShaderRead);
        let raw_ext_tex = gpu
            .mtl_device()
            .newTextureWithDescriptor(&ext_desc_mtl)
            .expect("external MTLTexture");
        gpu.import_external_mtl_texture(raw_ext_tex, ext_desc)
            .expect("import external MTLTexture")
    };

    #[cfg(any(not(target_os = "macos"), feature = "test-vulkan"))]
    let (ext_view, ext_lease) = {
        use vulkan_sys::vk;
        let dev = gpu.vk_device().clone();
        let img_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_SRGB)
            .extent(vk::Extent3D {
                width: 4,
                height: 4,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let raw_img = unsafe { dev.create_image(&img_info, None) }.unwrap();
        let reqs = unsafe { dev.get_image_memory_requirements(raw_img) };
        let mem_idx = reqs.memory_type_bits.trailing_zeros();
        let raw_mem = unsafe {
            dev.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(reqs.size)
                    .memory_type_index(mem_idx),
                None,
            )
        }
        .unwrap();
        unsafe { dev.bind_image_memory(raw_img, raw_mem, 0) }.unwrap();
        let raw_view = unsafe {
            dev.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(raw_img)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(vk::Format::R8G8B8A8_SRGB)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    }),
                None,
            )
        }
        .unwrap();
        let dev_id = gpu.device_id();
        gpu.import_external_vk_image(
            dev_id,
            raw_img,
            raw_view,
            ext_desc,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            Some(Box::new(move || unsafe {
                dev.destroy_image_view(raw_view, None);
                dev.destroy_image(raw_img, None);
                dev.free_memory(raw_mem, None);
            })),
        )
        .expect("import external VkImage")
    };

    assert_eq!(
        gpu.registry().total_texture_bytes(),
        owned_tex_before,
        "external texture bytes must NOT be counted as engine-owned allocations"
    );
    assert_eq!(gpu.registry().external_texture_bytes(), 4 * 4 * 4);
    assert!(
        gpu.destroy_texture_deferred(TextureId {
            slot: ext_view.slot,
            generation: ext_view.generation
        })
        .is_err(),
        "imported external textures must not be destroyable via destroy_texture_deferred"
    );

    #[cfg(all(target_os = "macos", not(feature = "test-vulkan")))]
    assert!(gpu.mtl_texture_for_view(ext_view, TextureUsage::SAMPLED).is_ok());
    #[cfg(any(not(target_os = "macos"), feature = "test-vulkan"))]
    assert!(gpu.vk_view_info(ext_view, TextureUsage::SAMPLED).is_ok());

    let vp = ViewportSource {
        slot: ViewportId(0),
        output: ext_view,
        extent_px: Extent2D::new(4, 4),
        content_revision: 1,
        target_generation: 1,
        color: ColorEncoding::Srgb,
        alpha: AlphaMode::Opaque,
        origin: TextureOrigin::TopLeft,
        source_uv: Rect::UNIT_UV,
        ready: GpuDependency::ExternalProducerReady {
            device_id: gpu.device_id(),
            producer_serial: 1,
        },
        lease: ext_lease,
    };

    let tx_c = gpu.try_begin_frame().unwrap();
    gpu.validate_viewports(&[vp], tx_c.serial()).unwrap();
    assert_eq!(gpu.registry().lease_active_readers(ext_lease, gpu.ring()), 1);
    gpu.cancel_frame(tx_c);
    assert_eq!(gpu.registry().lease_active_readers(ext_lease, gpu.ring()), 0);

    let tx_live = gpu.try_begin_frame().unwrap();
    gpu.validate_viewports(&[vp], tx_live.serial()).unwrap();
    assert_eq!(gpu.registry().lease_active_readers(ext_lease, gpu.ring()), 1);
    let live_ser = gpu.commit_reservation_without_submit_for_test(tx_live);
    assert_eq!(gpu.registry().lease_active_readers(ext_lease, gpu.ring()), 1);
    gpu.release_external_lease(ext_lease).unwrap();
    assert_eq!(gpu.ring().pending_retirement_count(), 1);
    gpu.ring().mark_completed(live_ser, Some(0.1));
    assert_eq!(gpu.collect_completed_retirements(), 1);
    assert_eq!(gpu.registry().external_texture_bytes(), 0);

    // 3. Device loss recovery MUST invalidate pre-loss `buf` handle so stale resources fail cleanly
    gpu.simulate_device_loss();
    gpu.recover_device().unwrap();
    #[cfg(all(target_os = "macos", not(feature = "test-vulkan")))]
    assert!(matches!(
        gpu.mtl_buffer(buf),
        Err(GpuError::StaleGeneration { .. })
    ));
    #[cfg(any(not(target_os = "macos"), feature = "test-vulkan"))]
    assert!(matches!(
        gpu.vk_buffer_info(buf),
        Err(GpuError::StaleGeneration { .. })
    ));

    let post_buf = gpu.create_buffer(32, BufferUsage::UNIFORM).unwrap();
    gpu.write_buffer(post_buf, 0, &[7, 8, 9, 10]).unwrap();
    gpu.destroy_buffer_deferred(post_buf).unwrap();
    gpu.collect_completed_retirements();
}

#[test]
fn p3_native_coalesced_uploads_and_profiling_levels() {
    let mut gpu = NativeGpu::create_system_default().expect("native GPU default device");
    assert_eq!(gpu.profiling_level(), ProfilingLevel::Off);

    let (_, diag_off) = gpu
        .run_m0_triangle_and_offscreen_composite_test(Extent2D::new(32, 32))
        .unwrap();
    assert_eq!(diag_off.cpu_encode_ms, 0.0);
    assert_eq!(diag_off.gpu_exec_ms, 0.0);

    gpu.set_profiling_level(ProfilingLevel::Basic);
    let (_, diag_basic) = gpu
        .run_m0_triangle_and_offscreen_composite_test(Extent2D::new(32, 32))
        .unwrap();
    assert!(diag_basic.cpu_encode_ms > 0.0);
    assert!(diag_basic.gpu_exec_ms > 0.0);
    gpu.set_profiling_level(ProfilingLevel::Off);

    // Coalesce 2 buffer uploads + 2 texture uploads (including padded non-multiple row stride!) into 1 UploadEncoder
    let b0 = gpu
        .create_buffer_private(
            64,
            BufferUsage::VERTEX | BufferUsage::TRANSFER_DST | BufferUsage::TRANSFER_SRC,
        )
        .unwrap();
    let b1 = gpu
        .create_buffer_private(
            64,
            BufferUsage::INDEX | BufferUsage::TRANSFER_DST | BufferUsage::TRANSFER_SRC,
        )
        .unwrap();
    let (t0, _) = gpu
        .create_texture(
            TextureDesc {
                extent_px: Extent2D::new(4, 4),
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::SAMPLED
                    | TextureUsage::TRANSFER_DST
                    | TextureUsage::TRANSFER_SRC,
                samples: 1,
            },
            false,
        )
        .unwrap();
    let (t1, _) = gpu
        .create_texture(
            TextureDesc {
                extent_px: Extent2D::new(4, 4),
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::SAMPLED
                    | TextureUsage::TRANSFER_DST
                    | TextureUsage::TRANSFER_SRC,
                samples: 1,
            },
            false,
        )
        .unwrap();

    // Padded row stride (19 bytes/row for 4x4 RGBA8 = 16 bytes/row) exercises non-bpp-divisible repacking on Vulkan too!
    let mut padded_t1 = vec![0xEEu8; 19 * 4];
    for row in 0..4 {
        padded_t1[row * 19..row * 19 + 16].fill(0x44);
    }

    gpu.reset_blit_encoder_count();
    let tx = gpu.try_begin_frame().unwrap();
    let mut enc = gpu.begin_upload_encoder(&tx).unwrap();
    gpu.encode_buffer_upload_in_batch(&mut enc, b0, 0, &[0x11; 64])
        .unwrap();
    gpu.encode_buffer_upload_in_batch(&mut enc, b1, 0, &[0x22; 64])
        .unwrap();
    gpu.encode_texture_upload_in_batch(
        &mut enc,
        t0,
        TextureRegion::full(Extent2D::new(4, 4)),
        16,
        &[0x33; 64],
    )
    .unwrap();
    gpu.encode_texture_upload_in_batch(
        &mut enc,
        t1,
        TextureRegion::full(Extent2D::new(4, 4)),
        19,
        &padded_t1,
    )
    .unwrap();
    gpu.finish_upload_encoder(enc).unwrap();
    assert_eq!(
        gpu.blit_encoder_count(),
        1,
        "all 4 uploads must share 1 coalesced UploadEncoder"
    );
    gpu.commit_frame_present(tx, None, true);

    assert_eq!(
        gpu.readback_texture_raw_bytes_for_test(t0).unwrap(),
        vec![0x33; 64]
    );
    assert_eq!(
        gpu.readback_texture_raw_bytes_for_test(t1).unwrap(),
        vec![0x44; 64]
    );

    let rb = gpu.create_buffer(64, BufferUsage::TRANSFER_DST).unwrap();
    gpu.copy_buffer_for_test(b0, rb, 64).unwrap();
    assert_eq!(gpu.read_buffer_bytes_for_test(rb, 64).unwrap(), &[0x11; 64]);

    for id in [b0, b1, rb] {
        gpu.destroy_buffer_deferred(id).unwrap();
    }
    for id in [t0, t1] {
        gpu.destroy_texture_deferred(id).unwrap();
    }
    gpu.collect_completed_retirements();
}

#[cfg(target_os = "macos")]
#[test]
fn r1_native_surface_swapchain_present_resize_and_lifecycle() {
    let mut gpu = NativeGpu::create_system_default().expect("native GPU default device");
    let surf = gpu
        .create_headless_test_surface(Extent2D::new(320, 240), 2.0, false)
        .expect("headless CAMetalLayer surface");

    let info = gpu.surface_info(surf).unwrap();
    assert_eq!(info.extent_px, Extent2D::new(320, 240));
    assert_eq!(info.generation, 1);

    // Present multiple frames cycling past swapchain image count (3) to verify semaphore reuse!
    for i in 0..5 {
        gpu.wait_for_next_slot_if_blocking();
        let tx = gpu.try_begin_frame().unwrap();
        let sf = gpu.acquire_surface_frame(surf).unwrap();
        assert_eq!(sf.surface_id(), surf);
        assert_eq!(sf.extent_px(), Extent2D::new(320, 240));
        gpu.encode_clear_surface_frame(&tx, &sf, LinearClearColor::DARK_DEFAULT)
            .unwrap();
        let wait = i == 4;
        gpu.commit_frame_present(tx, Some(sf), wait);
    }
    assert!(gpu.ring().presented_serial().0 >= 1);

    // Live resize recreates swapchain & bumps generation cleanly
    let old_gen = gpu
        .resize_surface(surf, Extent2D::new(640, 360), 2.0)
        .unwrap();
    assert_eq!(old_gen, Some(1));
    assert_eq!(gpu.surface_info(surf).unwrap().generation, 2);

    gpu.wait_for_next_slot_if_blocking();
    let tx_rs = gpu.try_begin_frame().unwrap();
    let sf_rs = gpu.acquire_surface_frame(surf).unwrap();
    assert_eq!(sf_rs.extent_px(), Extent2D::new(640, 360));
    gpu.encode_clear_surface_frame(&tx_rs, &sf_rs, LinearClearColor::DARK_DEFAULT)
        .unwrap();
    gpu.commit_frame_present(tx_rs, Some(sf_rs), true);

    // Minimize (0x0) rejects acquire with ZeroExtent, then restore resumes cleanly
    gpu.resize_surface(surf, Extent2D::ZERO, 2.0).unwrap();
    assert!(matches!(
        gpu.acquire_surface_frame(surf),
        Err(GpuError::ZeroExtent)
    ));
    gpu.resize_surface(surf, Extent2D::new(256, 256), 2.0)
        .unwrap();
    let tx_rest = gpu.try_begin_frame().unwrap();
    let sf_rest = gpu.acquire_surface_frame(surf).unwrap();
    gpu.encode_clear_surface_frame(&tx_rest, &sf_rest, LinearClearColor::DARK_DEFAULT)
        .unwrap();
    gpu.commit_frame_present(tx_rest, Some(sf_rest), true);

    gpu.destroy_surface(surf);
    assert!(gpu.surface_info(surf).is_none());
}

