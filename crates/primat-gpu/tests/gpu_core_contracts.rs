use primat_gpu::*;

#[test]
fn m0_cpu_lifecycle_stale_generation_and_foreign_device_rejected() {
    let mut dev = RecordingDevice::new(DeviceId(42));
    let surface = dev.create_surface(Extent2D::new(1280, 720), 2.0);

    let desc = TextureDesc {
        extent_px: Extent2D::new(256, 256),
        format: TextureFormat::Bgra8UnormSrgb,
        usage: TextureUsage::SAMPLED | TextureUsage::RENDER_TARGET | TextureUsage::TRANSFER_DST,
        samples: 1,
    };
    let (tex1, _view1) = dev.create_texture(desc).unwrap();
    dev.destroy_texture_deferred(tex1).unwrap();
    let (tex2, view2) = dev.create_texture(desc).unwrap();
    assert_eq!(tex1.slot, tex2.slot);
    assert_ne!(tex1.generation, tex2.generation);

    let err = dev
        .registry()
        .validate_texture(tex1, TextureUsage::SAMPLED, None)
        .unwrap_err();
    assert!(matches!(err, GpuError::StaleGeneration { .. }));

    let foreign_err = dev
        .import_external_texture(DeviceId(999), desc)
        .unwrap_err();
    assert!(matches!(
        foreign_err,
        GpuError::DeviceMismatch {
            expected: DeviceId(42),
            got: DeviceId(999)
        }
    ));

    let (ext_view, lease) = dev.import_external_texture(DeviceId(42), desc).unwrap();
    let vp = ViewportSource {
        slot: ViewportId(0),
        output: ext_view,
        extent_px: desc.extent_px,
        content_revision: 1,
        target_generation: 1,
        color: ColorEncoding::Srgb,
        alpha: AlphaMode::Opaque,
        origin: TextureOrigin::TopLeft,
        source_uv: Rect::UNIT_UV,
        ready: GpuDependency::ExternalProducerReady {
            device_id: DeviceId(42),
            producer_serial: 1,
        },
        lease,
    };
    let mut plan = FramePlan {
        offscreen_targets: vec![view2],
        present_surface: true,
        ..Default::default()
    };
    let diag = dev.submit_frame(Some(surface), &plan, &[vp], true).unwrap();
    assert_eq!(diag.serial, SubmissionSerial(1));

    let old_gen = dev.resize_surface(surface, Extent2D::ZERO, 2.0).unwrap();
    assert_eq!(old_gen, Some(1));
    assert!(matches!(
        dev.submit_frame(Some(surface), &plan, &[], true),
        Err(GpuError::ZeroExtent)
    ));

    dev.set_surface_visible(surface, false).unwrap();
    dev.resize_surface(surface, Extent2D::new(1920, 1080), 2.0)
        .unwrap();
    dev.set_surface_visible(surface, true).unwrap();
    plan.offscreen_targets.clear();
    let diag2 = dev.submit_frame(Some(surface), &plan, &[vp], true).unwrap();
    assert_eq!(diag2.serial, SubmissionSerial(2));

    dev.release_external_lease(lease).unwrap();
    assert!(matches!(
        dev.submit_frame(Some(surface), &plan, &[vp], true),
        Err(GpuError::StaleGeneration { .. })
    ));
}

#[test]
fn m0_cache_budget_never_evicts_pinned_or_inflight_allocations() {
    let mut budget = CacheBudgetTracker::new(1024);
    budget.record_allocation(1, 400, true, SubmissionSerial(1));
    budget.record_allocation(2, 400, false, SubmissionSerial(2));
    budget.record_allocation(3, 200, false, SubmissionSerial(5));

    let evicted = budget.collect_evictions(300, SubmissionSerial(3));
    assert_eq!(evicted, vec![2]);
    assert_eq!(budget.used_bytes(), 600);
}

#[test]
fn gpu_device_and_frame_context_contracts_work_headlessly() {
    fn exercise_generic_gpu(dev: &mut dyn GpuDevice) -> Result<(), GpuError> {
        assert_eq!(dev.backend_kind(), GpuBackendKind::Recording);
        assert_eq!(dev.device_id(), DeviceId(77));
        let (tex, view) = dev.create_texture(
            TextureDesc {
                extent_px: Extent2D::new(64, 64),
                format: TextureFormat::Rgba8UnormSrgb,
                usage: TextureUsage::SAMPLED | TextureUsage::RENDER_TARGET,
                samples: 1,
            },
            false,
        )?;
        let buf = dev.create_buffer(32, BufferUsage::UNIFORM)?;
        dev.write_buffer(buf, 8, &[1, 2, 3, 4])?;
        assert!(dev.write_buffer(buf, 30, &[1, 2, 3, 4]).is_err());

        let vp = ViewportSource {
            slot: ViewportId(0),
            output: view,
            extent_px: Extent2D::new(64, 64),
            content_revision: 1,
            target_generation: 1,
            color: ColorEncoding::Srgb,
            alpha: AlphaMode::Opaque,
            origin: TextureOrigin::TopLeft,
            source_uv: Rect::UNIT_UV,
            ready: GpuDependency::SameSubmissionSerial(SubmissionSerial(1)),
            lease: SampleLeaseId(0),
        };
        dev.validate_viewport_source(&vp, SubmissionSerial(1))?;
        dev.destroy_texture_deferred(tex)?;
        dev.destroy_buffer_deferred(buf)?;
        dev.collect_completed_retirements();
        assert_eq!(dev.registry().active_texture_count(), 0);
        assert_eq!(dev.registry().active_buffer_count(), 0);
        Ok(())
    }

    let mut rec = RecordingDevice::new(DeviceId(77));
    exercise_generic_gpu(&mut rec).unwrap();
    let frame = rec.try_begin_recording_frame().unwrap();
    let frame_dyn: &dyn GpuFrameContext = &frame;
    assert_eq!(frame_dyn.backend_kind(), GpuBackendKind::Recording);
    assert_eq!(frame_dyn.device_id(), DeviceId(77));
    assert_eq!(frame_dyn.submission_serial(), SubmissionSerial(1));
    let committed = rec.commit_recording_frame(frame, true);
    assert_eq!(committed, SubmissionSerial(1));
}

#[test]
fn r1_out_of_order_completions_and_error_status_never_deadlock() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    let mut ring = FrameSlotRing::new();
    let retired = Arc::new(AtomicUsize::new(0));

    let r1 = ring.try_reserve_submission().unwrap();
    assert_eq!((r1.slot, r1.serial), (0, SubmissionSerial(1)));
    assert!(matches!(
        ring.try_reserve_submission(),
        Err(GpuError::WouldBlock)
    ));
    ring.commit_reservation(r1);
    let c1 = Arc::clone(&retired);
    ring.defer_retire(SubmissionSerial(1), move || {
        c1.fetch_add(1, Ordering::Relaxed);
    });

    let r2 = ring.try_reserve_submission().unwrap();
    assert_eq!((r2.slot, r2.serial), (1, SubmissionSerial(2)));
    ring.commit_reservation(r2);
    let c2 = Arc::clone(&retired);
    ring.defer_retire(SubmissionSerial(2), move || {
        c2.fetch_add(1, Ordering::Relaxed);
    });

    assert!(matches!(
        ring.try_reserve_submission(),
        Err(GpuError::WouldBlock)
    ));
    assert_eq!(ring.next_slot_index(), 0);
    assert_eq!(ring.last_submitted_serial(), SubmissionSerial(2));
    assert_eq!(ring.pending_retirement_count(), 2);

    ring.mark_completed(SubmissionSerial(2), Some(0.8));
    assert_eq!(ring.completed_serial(), SubmissionSerial(2));
    assert_eq!(ring.collect_completed_retirements(), 2);
    assert_eq!(retired.load(Ordering::Relaxed), 2);
    assert_eq!(ring.pending_retirement_count(), 0);

    ring.mark_completed(SubmissionSerial(1), Some(0.4));
    assert_eq!(ring.completed_serial(), SubmissionSerial(2));

    let r3 = ring.try_reserve_submission().unwrap();
    assert_eq!((r3.slot, r3.serial), (0, SubmissionSerial(3)));
    ring.commit_reservation(r3);
    let c3 = Arc::clone(&retired);
    ring.defer_retire(SubmissionSerial(3), move || {
        c3.fetch_add(1, Ordering::Relaxed);
    });
    assert_eq!(ring.failed_submissions(), 0);
    ring.mark_completed_with_status(SubmissionSerial(3), false, None);
    assert_eq!(ring.failed_submissions(), 1);
    assert_eq!(ring.completed_serial(), SubmissionSerial(3));
    assert_eq!(ring.collect_completed_retirements(), 1);
    assert_eq!(retired.load(Ordering::Relaxed), 3);

    assert_eq!(ring.presented_serial(), SubmissionSerial(0));
    ring.mark_presented(SubmissionSerial(2));
    ring.mark_presented(SubmissionSerial(1));
    assert_eq!(ring.presented_serial(), SubmissionSerial(2));
}

#[test]
fn r1_viewport_dependency_and_registry_accounting() {
    let mut dev = RecordingDevice::new(DeviceId(7));
    let desc_ex = TextureDescEx {
        extent_px: Extent2D::new(64, 64),
        format: TextureFormat::Rgba16Float,
        usage: TextureUsage::RENDER_TARGET | TextureUsage::SAMPLED | TextureUsage::STORAGE_WRITE,
        samples: 1,
        mip_levels: 3,
        array_layers: 1,
        is_cube: false,
        memoryless_allowed: false,
    };
    assert_eq!(desc_ex.estimated_bytes(), (4096 + 1024 + 256) * 8);
    let (tex, view) = dev.create_texture_ex(desc_ex).unwrap();
    assert_eq!(
        dev.registry().total_texture_bytes(),
        desc_ex.estimated_bytes()
    );

    let memless = TextureDescEx {
        extent_px: Extent2D::new(64, 64),
        format: TextureFormat::Rgba16Float,
        usage: TextureUsage::RENDER_TARGET,
        samples: 4,
        mip_levels: 1,
        array_layers: 1,
        is_cube: false,
        memoryless_allowed: true,
    };
    assert_eq!(memless.estimated_bytes(), 0);
    let (ml_tex, _) = dev.create_texture_ex(memless).unwrap();
    assert_eq!(
        dev.registry().total_texture_bytes(),
        desc_ex.estimated_bytes()
    );

    let buf = dev
        .create_buffer(4096, BufferUsage::VERTEX | BufferUsage::STAGING)
        .unwrap();
    assert_eq!(dev.registry().total_buffer_bytes(), 4096);

    let make_vp = |ready: GpuDependency| ViewportSource {
        slot: ViewportId(0),
        output: view,
        extent_px: Extent2D::new(64, 64),
        content_revision: 1,
        target_generation: 1,
        color: ColorEncoding::Linear,
        alpha: AlphaMode::Opaque,
        origin: TextureOrigin::TopLeft,
        source_uv: Rect::UNIT_UV,
        ready,
        lease: SampleLeaseId(0),
    };
    let plan = FramePlan::default();

    assert!(
        dev.submit_frame(
            None,
            &plan,
            &[make_vp(GpuDependency::SameSubmissionSerial(
                SubmissionSerial(99)
            ))],
            true,
        )
        .is_err()
    );
    assert_eq!(dev.ring().last_submitted_serial(), SubmissionSerial(0));

    let d1 = dev
        .submit_frame(
            None,
            &plan,
            &[make_vp(GpuDependency::SameSubmissionSerial(
                SubmissionSerial(1),
            ))],
            true,
        )
        .unwrap();
    assert_eq!(d1.serial, SubmissionSerial(1));

    assert!(
        dev.submit_frame(
            None,
            &plan,
            &[make_vp(GpuDependency::CompletedSubmission(
                SubmissionSerial(0)
            ))],
            true,
        )
        .is_err()
    );
    assert!(
        dev.submit_frame(
            None,
            &plan,
            &[make_vp(GpuDependency::CompletedSubmission(
                SubmissionSerial(2)
            ))],
            true,
        )
        .is_err()
    );
    let d2 = dev
        .submit_frame(
            None,
            &plan,
            &[make_vp(GpuDependency::CompletedSubmission(
                SubmissionSerial(1),
            ))],
            true,
        )
        .unwrap();
    assert_eq!(d2.serial, SubmissionSerial(2));

    dev.destroy_texture_deferred(tex).unwrap();
    dev.destroy_texture_deferred(ml_tex).unwrap();
    dev.destroy_buffer_deferred(buf).unwrap();
    dev.ring_mut().collect_completed_retirements();
    assert_eq!(dev.registry().total_texture_bytes(), 0);
    assert_eq!(dev.registry().total_buffer_bytes(), 0);
    assert_eq!(dev.registry().active_texture_count(), 0);
    assert_eq!(dev.registry().active_buffer_count(), 0);
}

#[test]
#[should_panic(expected = "dropped without being finalized")]
fn p2_reservation_dropped_without_finalization_panics_cleanly() {
    let mut ring = FrameSlotRing::new();
    let _unfinalized = ring.try_reserve_submission().unwrap();
}

#[test]
fn p2_recording_inter_submission_dependencies_queue_ownership_and_cancelled_producers() {
    let mut dev = RecordingDevice::new(DeviceId(91));
    let desc = TextureDesc {
        extent_px: Extent2D::new(64, 64),
        format: TextureFormat::Bgra8UnormSrgb,
        usage: TextureUsage::RENDER_TARGET | TextureUsage::SAMPLED,
        samples: 1,
    };
    let (vp_tex, vp_view) = dev.create_texture(desc).unwrap();
    let make_vp = |ready: GpuDependency| ViewportSource {
        slot: ViewportId(0),
        output: vp_view,
        extent_px: desc.extent_px,
        content_revision: 1,
        target_generation: 1,
        color: ColorEncoding::Srgb,
        alpha: AlphaMode::Opaque,
        origin: TextureOrigin::TopLeft,
        source_uv: Rect::UNIT_UV,
        ready,
        lease: SampleLeaseId(0),
    };

    let prod_plan = FramePlan {
        offscreen_targets: vec![vp_view],
        ..Default::default()
    };
    let d1 = dev.submit_frame(None, &prod_plan, &[], false).unwrap();
    assert_eq!(d1.serial, SubmissionSerial(1));
    assert_eq!(dev.completed_serial(), SubmissionSerial(0));
    assert_eq!(dev.last_submitted_serial(), SubmissionSerial(1));

    let empty_plan = FramePlan::default();
    assert!(
        dev.submit_frame(
            None,
            &empty_plan,
            &[make_vp(GpuDependency::CompletedSubmission(
                SubmissionSerial(1)
            ))],
            false,
        )
        .is_err()
    );

    let foreign_queue = QueueId::allocate();
    let cross_err = dev
        .submit_frame(
            None,
            &empty_plan,
            &[make_vp(GpuDependency::OrderedQueueSubmission {
                queue_id: foreign_queue,
                serial: SubmissionSerial(1),
            })],
            false,
        )
        .unwrap_err();
    assert!(matches!(
        cross_err,
        GpuError::QueueMismatch {
            expected,
            got
        } if expected == dev.queue_id() && got == foreign_queue
    ));

    let d2 = dev
        .submit_frame(
            None,
            &empty_plan,
            &[make_vp(GpuDependency::OrderedQueueSubmission {
                queue_id: dev.queue_id(),
                serial: SubmissionSerial(1),
            })],
            false,
        )
        .unwrap();
    assert_eq!(d2.serial, SubmissionSerial(2));

    dev.ring_mut().mark_completed(SubmissionSerial(2), Some(0.4));
    dev.collect_completed_retirements();

    let cancelled_ctx = dev.try_begin_recording_frame().unwrap();
    assert_eq!(cancelled_ctx.serial(), SubmissionSerial(3));
    dev.cancel_recording_frame(cancelled_ctx);
    assert!(
        dev.submit_frame(
            None,
            &empty_plan,
            &[make_vp(GpuDependency::OrderedQueueSubmission {
                queue_id: dev.queue_id(),
                serial: SubmissionSerial(3),
            })],
            true,
        )
        .is_err()
    );

    let d3 = dev.submit_frame(None, &prod_plan, &[], false).unwrap();
    assert_eq!(d3.serial, SubmissionSerial(3));
    dev.ring_mut()
        .mark_completed_with_status(SubmissionSerial(3), false, None);
    assert!(
        dev.submit_frame(
            None,
            &empty_plan,
            &[make_vp(GpuDependency::CompletedSubmission(
                SubmissionSerial(3)
            ))],
            true,
        )
        .is_err()
    );
    assert!(
        dev.submit_frame(
            None,
            &empty_plan,
            &[make_vp(GpuDependency::OrderedQueueSubmission {
                queue_id: dev.queue_id(),
                serial: SubmissionSerial(3),
            })],
            true,
        )
        .is_err()
    );

    dev.destroy_texture_deferred(vp_tex).unwrap();
    dev.collect_completed_retirements();
}

#[test]
fn p2_recording_resource_lifetime_inflight_destruction_and_cancelled_retirement_cleanup() {
    let mut dev = RecordingDevice::new(DeviceId(92));
    let tex_desc = TextureDesc {
        extent_px: Extent2D::new(32, 32),
        format: TextureFormat::Rgba8UnormSrgb,
        usage: TextureUsage::SAMPLED | TextureUsage::RENDER_TARGET,
        samples: 1,
    };

    let (tex1, _view1) = dev.create_texture(tex_desc).unwrap();
    let buf1 = dev.create_buffer(128, BufferUsage::VERTEX).unwrap();
    let f1 = dev.try_begin_recording_frame().unwrap();
    dev.record_texture_use(&f1, tex1, TextureUsage::SAMPLED)
        .unwrap();
    dev.record_buffer_use(&f1, buf1, BufferUsage::VERTEX)
        .unwrap();
    assert_eq!(dev.commit_recording_frame(f1, true), SubmissionSerial(1));
    assert_eq!(dev.completed_serial(), SubmissionSerial(1));

    let f2 = dev.try_begin_recording_frame().unwrap();
    dev.record_texture_use(&f2, tex1, TextureUsage::SAMPLED)
        .unwrap();
    dev.record_buffer_use(&f2, buf1, BufferUsage::VERTEX)
        .unwrap();
    assert_eq!(dev.commit_recording_frame(f2, false), SubmissionSerial(2));
    assert_eq!(dev.completed_serial(), SubmissionSerial(1));

    dev.destroy_texture_deferred(tex1).unwrap();
    dev.destroy_buffer_deferred(buf1).unwrap();
    assert!(
        dev.registry()
            .validate_texture(tex1, TextureUsage::SAMPLED, None)
            .is_err()
    );
    assert!(
        dev.registry()
            .validate_buffer(buf1, BufferUsage::VERTEX)
            .is_err()
    );
    assert!(dev.is_texture_allocation_resident(tex1));
    assert!(dev.is_buffer_allocation_resident(buf1));
    assert_eq!(dev.ring().pending_retirement_count(), 2);

    assert_eq!(dev.collect_completed_retirements(), 0);
    assert!(dev.is_texture_allocation_resident(tex1));
    assert!(dev.is_buffer_allocation_resident(buf1));

    dev.ring_mut().mark_completed(SubmissionSerial(2), Some(0.3));
    assert_eq!(dev.collect_completed_retirements(), 2);
    assert!(!dev.is_texture_allocation_resident(tex1));
    assert!(!dev.is_buffer_allocation_resident(buf1));
    assert_eq!(dev.ring().pending_retirement_count(), 0);

    let (tex2, _) = dev.create_texture(tex_desc).unwrap();
    let buf2 = dev.create_buffer(128, BufferUsage::INDEX).unwrap();
    let (tex3, _) = dev.create_texture(tex_desc).unwrap();
    let buf3 = dev.create_buffer(128, BufferUsage::UNIFORM).unwrap();

    let f3 = dev.try_begin_recording_frame().unwrap();
    assert_eq!(f3.serial(), SubmissionSerial(3));
    dev.record_texture_use(&f3, tex2, TextureUsage::SAMPLED)
        .unwrap();
    dev.record_buffer_use(&f3, buf2, BufferUsage::INDEX)
        .unwrap();
    dev.record_texture_use(&f3, tex3, TextureUsage::SAMPLED)
        .unwrap();
    dev.record_buffer_use(&f3, buf3, BufferUsage::UNIFORM)
        .unwrap();

    dev.destroy_texture_deferred(tex2).unwrap();
    dev.destroy_buffer_deferred(buf2).unwrap();
    assert!(dev.is_texture_allocation_resident(tex2));
    assert!(dev.is_buffer_allocation_resident(buf2));
    assert_eq!(dev.ring().pending_retirement_count(), 2);

    dev.cancel_recording_frame(f3);
    assert_eq!(dev.completed_serial(), SubmissionSerial(2));
    assert_eq!(dev.ring().pending_retirement_count(), 0);
    assert!(!dev.is_texture_allocation_resident(tex2));
    assert!(!dev.is_buffer_allocation_resident(buf2));

    dev.destroy_texture_deferred(tex3).unwrap();
    dev.destroy_buffer_deferred(buf3).unwrap();
    assert_eq!(dev.ring().pending_retirement_count(), 0);
    assert_eq!(dev.resident_texture_allocation_count(), 0);
    assert_eq!(dev.resident_buffer_allocation_count(), 0);

    let buf4 = dev.create_buffer(64, BufferUsage::VERTEX).unwrap();
    let f4 = dev.try_begin_recording_frame().unwrap();
    assert_eq!(f4.serial(), SubmissionSerial(3));
    dev.record_buffer_use(&f4, buf4, BufferUsage::VERTEX)
        .unwrap();
    dev.commit_recording_frame(f4, false);

    let f5 = dev.try_begin_recording_frame().unwrap();
    assert_eq!(f5.serial(), SubmissionSerial(4));
    dev.record_buffer_use(&f5, buf4, BufferUsage::VERTEX)
        .unwrap();
    dev.destroy_buffer_deferred(buf4).unwrap();
    dev.cancel_recording_frame(f5);
    assert!(dev.is_buffer_allocation_resident(buf4));
    dev.ring_mut().mark_completed(SubmissionSerial(3), Some(0.2));
    assert_eq!(dev.collect_completed_retirements(), 1);
    assert!(!dev.is_buffer_allocation_resident(buf4));
    assert_eq!(dev.ring().pending_retirement_count(), 0);
}

#[test]
fn p2_recording_shared_buffer_write_synchronization_and_staging_validation() {
    let mut dev = RecordingDevice::new(DeviceId(93));
    let buf = dev.create_buffer(16, BufferUsage::UNIFORM).unwrap();
    dev.write_buffer(buf, 0, &[10, 20, 30, 40]).unwrap();

    assert!(dev.stage_recording_bytes(0, 32, 16).is_err());

    let ctx = dev.try_begin_recording_frame().unwrap();
    assert_eq!(ctx.slot(), 0);
    assert!(dev.stage_recording_bytes(FRAME_SLOT_COUNT, 32, 16).is_err());
    assert!(dev.stage_recording_bytes(1, 32, 16).is_err());
    assert!(dev.stage_recording_bytes(0, 32, 0).is_err());
    assert!(dev.stage_recording_bytes(0, 32, 12).is_err());
    assert_eq!(dev.stage_recording_bytes(0, 32, 16).unwrap(), 0);

    dev.record_buffer_use(&ctx, buf, BufferUsage::UNIFORM)
        .unwrap();
    assert!(matches!(
        dev.write_buffer(buf, 0, &[99, 99, 99, 99]),
        Err(GpuError::ResourceInUse { .. })
    ));
    assert_eq!(&dev.read_buffer_copy(buf).unwrap()[..4], &[10, 20, 30, 40]);

    dev.cancel_recording_frame(ctx);
    dev.write_buffer(buf, 0, &[50, 60, 70, 80]).unwrap();
    assert_eq!(&dev.read_buffer_copy(buf).unwrap()[..4], &[50, 60, 70, 80]);

    let ctx2 = dev.try_begin_recording_frame().unwrap();
    dev.record_buffer_use(&ctx2, buf, BufferUsage::UNIFORM)
        .unwrap();
    let ser = dev.commit_recording_frame(ctx2, false);
    assert!(matches!(
        dev.write_buffer(buf, 0, &[1, 2, 3, 4]),
        Err(GpuError::ResourceInUse { .. })
    ));
    assert_eq!(&dev.read_buffer_copy(buf).unwrap()[..4], &[50, 60, 70, 80]);

    dev.ring_mut().mark_completed(ser, Some(0.1));
    dev.write_buffer(buf, 0, &[1, 2, 3, 4]).unwrap();
    assert_eq!(&dev.read_buffer_copy(buf).unwrap()[..4], &[1, 2, 3, 4]);
}

#[test]
fn p3_dpi_scale_clamping_and_profiling_level_contracts() {
    assert!((clamp_scale_factor_f64(0.75) - 0.75).abs() < 1e-6);
    assert!((clamp_scale_factor_f64(0.10) - MIN_SCALE_FACTOR).abs() < 1e-6);
    assert!((clamp_scale_factor_f64(f64::NAN) - 1.0).abs() < 1e-6);
    assert!((clamp_scale_factor_f32(0.75) - 0.75).abs() < 1e-6);

    let mut s = SurfaceState::new(
        SurfaceId(1),
        Extent2D::new(800, 600),
        0.75,
        TextureFormat::Bgra8UnormSrgb,
    );
    assert!((s.info.scale_factor - 0.75).abs() < 1e-6);
    assert_eq!(s.resize(Extent2D::new(800, 600), 0.75), None);

    let mut rec = RecordingDevice::new(DeviceId(101));
    assert_eq!(rec.profiling_level(), ProfilingLevel::Off);
    let d_off = rec
        .submit_frame(None, &FramePlan::default(), &[], true)
        .unwrap();
    assert_eq!(d_off.cpu_encode_ms, 0.0);
    assert_eq!(d_off.gpu_exec_ms, 0.0);

    rec.set_profiling_level(ProfilingLevel::Basic);
    let d_basic = rec
        .submit_frame(None, &FramePlan::default(), &[], true)
        .unwrap();
    assert!(d_basic.cpu_encode_ms > 0.0);
    assert!(d_basic.gpu_exec_ms > 0.0);
}
