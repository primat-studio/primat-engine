use std::ffi::c_void;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_app_kit::NSView;
use objc2_core_foundation::CGSize;
use objc2_metal::{MTLPixelFormat, MTLTexture};
use objc2_quartz_core::{CALayer, CAMetalDrawable, CAMetalLayer};
use raw_window_handle::{RawDisplayHandle, RawWindowHandle};

use super::MetalGpu;
use crate::resource::{
    Extent2D, GpuError, SurfaceId, SurfaceInfo, TextureFormat, clamp_scale_factor_f64,
};
use crate::surface::SurfaceState;

pub(super) struct MetalSurfaceObject {
    pub(super) state: SurfaceState,
    pub(super) layer: Retained<CAMetalLayer>,
}

/// Acquired presentation frame wrapping a `CAMetalDrawable` on Metal.
pub struct SurfaceFrame {
    surface_id: SurfaceId,
    extent_px: Extent2D,
    format: TextureFormat,
    drawable: Retained<ProtocolObject<dyn CAMetalDrawable>>,
}

impl SurfaceFrame {
    #[inline]
    pub fn surface_id(&self) -> SurfaceId {
        self.surface_id
    }

    #[inline]
    pub fn extent_px(&self) -> Extent2D {
        self.extent_px
    }

    #[inline]
    pub fn format(&self) -> TextureFormat {
        self.format
    }

    #[inline]
    pub fn drawable(&self) -> &ProtocolObject<dyn CAMetalDrawable> {
        &self.drawable
    }

    #[inline]
    pub fn texture(&self) -> Retained<ProtocolObject<dyn MTLTexture>> {
        self.drawable.texture()
    }
}

impl MetalGpu {
    /// Attaches a presentation surface from platform-independent `raw_window_handle` handles.
    ///
    /// # Safety
    /// Must be called on the main thread with a valid window handle that outlives the `SurfaceId`.
    pub unsafe fn attach_raw_window(
        &mut self,
        _display: RawDisplayHandle,
        window: RawWindowHandle,
        extent_px: Extent2D,
        scale_factor: f64,
        vsync: bool,
    ) -> Result<SurfaceId, GpuError> {
        match window {
            RawWindowHandle::AppKit(handle) => unsafe {
                self.attach_ns_view_internal(
                    handle.ns_view.as_ptr(),
                    extent_px,
                    scale_factor,
                    true,
                    vsync,
                )
            },
            _ => Err(GpuError::UnsupportedBackend(
                "MetalGpu requires an AppKit RawWindowHandle".into(),
            )),
        }
    }

    /// Attaches a `CAMetalLayer` to a macOS `NSView` on the main thread (§4.2).
    ///
    /// # Safety
    /// Must be called on the macOS main thread with a valid `NSView*` pointer.
    pub unsafe fn attach_ns_view(
        &mut self,
        ns_view_ptr: *mut c_void,
        extent_px: Extent2D,
        scale_factor: f64,
        framebuffer_only: bool,
    ) -> Result<SurfaceId, GpuError> {
        unsafe {
            self.attach_ns_view_internal(ns_view_ptr, extent_px, scale_factor, framebuffer_only, true)
        }
    }

    unsafe fn attach_ns_view_internal(
        &mut self,
        ns_view_ptr: *mut c_void,
        extent_px: Extent2D,
        scale_factor: f64,
        framebuffer_only: bool,
        vsync: bool,
    ) -> Result<SurfaceId, GpuError> {
        if ns_view_ptr.is_null() {
            return Err(GpuError::Backend("NSView pointer is null".into()));
        }
        let ns_view = unsafe { &*(ns_view_ptr as *const NSView) };
        let layer = CAMetalLayer::new();
        ns_view.setWantsLayer(true);
        let ca_layer: &CALayer = layer.as_ref();
        ns_view.setLayer(Some(ca_layer));
        self.attach_ca_metal_layer_internal(layer, extent_px, scale_factor, framebuffer_only, vsync)
    }

    /// Attaches an existing `CAMetalLayer` directly as a presentation surface (used by macOS window glue & headless surface tests).
    pub fn attach_ca_metal_layer(
        &mut self,
        layer: Retained<CAMetalLayer>,
        extent_px: Extent2D,
        scale_factor: f64,
        vsync: bool,
    ) -> Result<SurfaceId, GpuError> {
        self.attach_ca_metal_layer_internal(layer, extent_px, scale_factor, true, vsync)
    }

    fn attach_ca_metal_layer_internal(
        &mut self,
        layer: Retained<CAMetalLayer>,
        extent_px: Extent2D,
        scale_factor: f64,
        framebuffer_only: bool,
        vsync: bool,
    ) -> Result<SurfaceId, GpuError> {
        self.check_operational()?;
        layer.setDevice(Some(&self.device));
        layer.setPixelFormat(MTLPixelFormat::BGRA8Unorm_sRGB);
        layer.setFramebufferOnly(framebuffer_only);
        layer.setMaximumDrawableCount(3);
        layer.setDisplaySyncEnabled(vsync);
        let scale = clamp_scale_factor_f64(scale_factor);
        layer.setContentsScale(scale);
        layer.setDrawableSize(CGSize::new(extent_px.width as f64, extent_px.height as f64));
        layer.setOpaque(true);

        let id = SurfaceId(self.next_surface_id);
        self.next_surface_id += 1;
        let state = SurfaceState::new(id, extent_px, scale, TextureFormat::Bgra8UnormSrgb);
        self.surfaces
            .insert(id, MetalSurfaceObject { state, layer });
        Ok(id)
    }

    /// Updates a window surface's physical extent & DPI, advancing surface generation and retiring the old one.
    pub fn resize_surface(
        &mut self,
        id: SurfaceId,
        extent_px: Extent2D,
        scale_factor: f64,
    ) -> Result<Option<u32>, GpuError> {
        let surf = self.surfaces.get_mut(&id).ok_or(GpuError::InvalidHandle {
            kind: "SurfaceId",
            slot: id.0,
        })?;
        let old_gen = surf.state.resize(extent_px, scale_factor);
        if old_gen.is_some() {
            surf.layer.setContentsScale(surf.state.info.scale_factor);
            surf.layer.setDrawableSize(CGSize::new(
                extent_px.width as f64,
                extent_px.height as f64,
            ));
            surf.state.needs_reconfigure = false;
            surf.state.take_retired_generations();
        }
        Ok(old_gen)
    }

    pub fn set_surface_visible(&mut self, id: SurfaceId, visible: bool) -> Result<(), GpuError> {
        let surf = self.surfaces.get_mut(&id).ok_or(GpuError::InvalidHandle {
            kind: "SurfaceId",
            slot: id.0,
        })?;
        surf.state.set_visible(visible);
        Ok(())
    }

    pub fn surface_info(&self, id: SurfaceId) -> Option<SurfaceInfo> {
        self.surfaces.get(&id).map(|s| s.state.info)
    }

    pub fn destroy_surface(&mut self, id: SurfaceId) {
        self.surfaces.remove(&id);
    }

    /// Late drawable acquisition right before encoding a frame (§4.2).
    pub fn acquire_surface_drawable(
        &self,
        id: SurfaceId,
    ) -> Result<Retained<ProtocolObject<dyn CAMetalDrawable>>, GpuError> {
        self.check_operational()?;
        let surf = self.surfaces.get(&id).ok_or(GpuError::InvalidHandle {
            kind: "SurfaceId",
            slot: id.0,
        })?;
        surf.state.can_acquire()?;
        surf.layer
            .nextDrawable()
            .ok_or(GpuError::DrawableUnavailable)
    }

    /// Creates a headless `CAMetalLayer`-backed surface strictly for automated swapchain/drawable tests on macOS.
    pub fn create_headless_test_surface(
        &mut self,
        extent_px: Extent2D,
        scale_factor: f64,
        vsync: bool,
    ) -> Result<SurfaceId, GpuError> {
        self.attach_ca_metal_layer(CAMetalLayer::new(), extent_px, scale_factor, vsync)
    }

    /// Clears an acquired `SurfaceFrame` to `clear` and leaves it ready for presentation.
    pub fn encode_clear_surface_frame(
        &self,
        tx: &super::FrameTransaction,
        sf: &SurfaceFrame,
        clear: crate::frame::LinearClearColor,
    ) -> Result<(), GpuError> {
        use objc2_metal::{MTLCommandBuffer, MTLCommandEncoder};
        self.check_operational()?;
        let tex = sf.texture();
        let rpd = super::make_clear_render_pass(&tex, clear);
        let enc = tx
            .command_buffer()
            .renderCommandEncoderWithDescriptor(&rpd)
            .ok_or_else(|| GpuError::Backend("failed creating surface clear encoder".into()))?;
        enc.endEncoding();
        Ok(())
    }

    /// Unified presentation surface acquisition returning a `SurfaceFrame`.
    pub fn acquire_surface_frame(&mut self, id: SurfaceId) -> Result<SurfaceFrame, GpuError> {
        self.check_operational()?;
        let (extent_px, format) = {
            let surf = self.surfaces.get(&id).ok_or(GpuError::InvalidHandle {
                kind: "SurfaceId",
                slot: id.0,
            })?;
            surf.state.can_acquire()?;
            (surf.state.info.extent_px, surf.state.info.format)
        };
        let drawable = self.acquire_surface_drawable(id)?;
        Ok(SurfaceFrame {
            surface_id: id,
            extent_px,
            format,
            drawable,
        })
    }
}
