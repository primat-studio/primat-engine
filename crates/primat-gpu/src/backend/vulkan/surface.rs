use std::sync::Arc;

use ash::vk;
use raw_window_handle::{RawDisplayHandle, RawWindowHandle};

use super::VulkanGpu;
use super::loader::VulkanDeviceCore;
use crate::resource::{
    Extent2D, GpuError, SurfaceId, SurfaceInfo, TextureFormat, clamp_scale_factor_f64,
};
use crate::surface::SurfaceState;

pub(super) struct VulkanSwapchainBundle {
    pub(super) swapchain: vk::SwapchainKHR,
    pub(super) extent_px: Extent2D,
    pub(super) vk_format: vk::Format,
    pub(super) images: Vec<vk::Image>,
    pub(super) views: Vec<vk::ImageView>,
    pub(super) acquire_semaphores: Vec<vk::Semaphore>,
    pub(super) next_acquire_idx: usize,
    pub(super) render_finished_semaphores: Vec<vk::Semaphore>,
}

impl VulkanSwapchainBundle {
    pub(super) fn destroy_views_and_semaphores(&mut self, core: &VulkanDeviceCore) {
        unsafe {
            for v in self.views.drain(..) {
                core.device.destroy_image_view(v, None);
            }
            for s in self.acquire_semaphores.drain(..) {
                core.device.destroy_semaphore(s, None);
            }
            for s in self.render_finished_semaphores.drain(..) {
                core.device.destroy_semaphore(s, None);
            }
        }
    }

    pub(super) fn destroy_all(mut self, core: &VulkanDeviceCore) {
        self.destroy_views_and_semaphores(core);
        if let Some(ref sw_loader) = core.swapchain_loader
            && self.swapchain != vk::SwapchainKHR::null()
        {
            unsafe {
                sw_loader.destroy_swapchain(self.swapchain, None);
            }
        }
    }
}

pub(super) struct VulkanSurfaceObject {
    pub(super) state: SurfaceState,
    pub(super) surface: vk::SurfaceKHR,
    pub(super) vk_format: vk::Format,
    pub(super) color_space: vk::ColorSpaceKHR,
    pub(super) vsync: bool,
    pub(super) bundle: Option<VulkanSwapchainBundle>,
    #[cfg(target_os = "macos")]
    pub(super) metal_layer: Option<objc2::rc::Retained<objc2_quartz_core::CAMetalLayer>>,
}

impl VulkanSurfaceObject {
    pub(super) fn destroy_immediate(mut self, core: &VulkanDeviceCore) {
        if let Some(bundle) = self.bundle.take() {
            bundle.destroy_all(core);
        }
        if self.surface != vk::SurfaceKHR::null() {
            unsafe {
                core.surface_loader.destroy_surface(self.surface, None);
            }
        }
    }
}

/// Acquired presentation frame wrapping a Vulkan swapchain image, view, and acquire/present semaphores.
pub struct SurfaceFrame {
    pub(super) surface_id: SurfaceId,
    pub(super) swapchain: vk::SwapchainKHR,
    pub(super) image_index: u32,
    pub(super) image: vk::Image,
    pub(super) view: vk::ImageView,
    pub(super) extent_px: Extent2D,
    pub(super) format: TextureFormat,
    pub(super) vk_format: vk::Format,
    pub(super) acquire_semaphore: vk::Semaphore,
    pub(super) render_finished_semaphore: vk::Semaphore,
    pub(super) suboptimal: bool,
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
    pub fn vk_format(&self) -> vk::Format {
        self.vk_format
    }

    #[inline]
    pub fn image(&self) -> vk::Image {
        self.image
    }

    #[inline]
    pub fn image_view(&self) -> vk::ImageView {
        self.view
    }

    #[inline]
    pub fn image_index(&self) -> u32 {
        self.image_index
    }

    #[inline]
    pub fn suboptimal(&self) -> bool {
        self.suboptimal
    }
}

impl VulkanGpu {
    /// Attaches a native Vulkan window surface + swapchain from `raw_window_handle` handles.
    ///
    /// # Safety
    /// Must be called with valid platform display/window handles that outlive the returned `SurfaceId`.
    pub unsafe fn attach_raw_window(
        &mut self,
        display: RawDisplayHandle,
        window: RawWindowHandle,
        extent_px: Extent2D,
        scale_factor: f64,
        vsync: bool,
    ) -> Result<SurfaceId, GpuError> {
        self.check_operational()?;
        if self.core.swapchain_loader.is_none() {
            return Err(GpuError::UnsupportedBackend(
                "Vulkan device does not support VK_KHR_swapchain".into(),
            ));
        }

        let scale = clamp_scale_factor_f64(scale_factor);
        let (surface, macos_layer) =
            unsafe { create_platform_vk_surface(&self.core, display, window, extent_px, scale)? };
        self.finish_attach_vk_surface(surface, macos_layer, extent_px, scale, vsync)
    }

    /// Attaches an existing macOS `CAMetalLayer` via `VK_EXT_metal_surface` + `VK_KHR_swapchain`.
    #[cfg(target_os = "macos")]
    pub fn attach_ca_metal_layer(
        &mut self,
        layer: objc2::rc::Retained<objc2_quartz_core::CAMetalLayer>,
        extent_px: Extent2D,
        scale_factor: f64,
        vsync: bool,
    ) -> Result<SurfaceId, GpuError> {
        self.check_operational()?;
        if self.core.swapchain_loader.is_none() {
            return Err(GpuError::UnsupportedBackend(
                "Vulkan device does not support VK_KHR_swapchain".into(),
            ));
        }
        let scale = clamp_scale_factor_f64(scale_factor);
        layer.setContentsScale(scale);
        layer.setDrawableSize(objc2_core_foundation::CGSize::new(
            extent_px.width as f64,
            extent_px.height as f64,
        ));
        layer.setOpaque(true);

        let layer_ptr = objc2::rc::Retained::as_ptr(&layer) as *const vk::CAMetalLayer;
        let create_info = vk::MetalSurfaceCreateInfoEXT::default().layer(layer_ptr);
        let ext = ash::ext::metal_surface::Instance::new(&self.core.entry, &self.core.instance);
        let surface = unsafe { ext.create_metal_surface(&create_info, None) }
            .map_err(|e| GpuError::Backend(format!("vkCreateMetalSurfaceEXT failed: {e}")))?;
        self.finish_attach_vk_surface(surface, Some(layer), extent_px, scale, vsync)
    }

    fn finish_attach_vk_surface(
        &mut self,
        surface: vk::SurfaceKHR,
        macos_layer: PlatformMacosLayer,
        extent_px: Extent2D,
        scale: f64,
        vsync: bool,
    ) -> Result<SurfaceId, GpuError> {
        let present_ok = unsafe {
            self.core.surface_loader.get_physical_device_surface_support(
                self.core.physical_device,
                self.core.graphics_queue_family,
                surface,
            )
        }
        .unwrap_or(false);
        if !present_ok {
            unsafe { self.core.surface_loader.destroy_surface(surface, None) };
            return Err(GpuError::UnsupportedBackend(
                "selected Vulkan graphics queue family does not support presentation on this surface"
                    .into(),
            ));
        }

        let formats = unsafe {
            self.core
                .surface_loader
                .get_physical_device_surface_formats(self.core.physical_device, surface)
        }
        .map_err(|e| {
            unsafe { self.core.surface_loader.destroy_surface(surface, None) };
            GpuError::Backend(format!("vkGetPhysicalDeviceSurfaceFormatsKHR failed: {e}"))
        })?;

        let (vk_format, color_space, tex_format) = choose_surface_format(&formats);
        let id = SurfaceId(self.next_surface_id);
        self.next_surface_id += 1;

        let mut state = SurfaceState::new(id, extent_px, scale, tex_format);
        state.needs_reconfigure = !extent_px.is_empty();

        let surf_obj = VulkanSurfaceObject {
            state,
            surface,
            vk_format,
            color_space,
            vsync,
            bundle: None,
            #[cfg(target_os = "macos")]
            metal_layer: macos_layer,
        };
        #[cfg(not(target_os = "macos"))]
        let _ = macos_layer;

        self.surfaces.insert(id, surf_obj);
        if !extent_px.is_empty() {
            self.reconfigure_surface(id)?;
        }
        Ok(id)
    }

    /// Creates a headless `CAMetalLayer`-backed Vulkan swapchain surface strictly for automated swapchain tests on macOS.
    #[cfg(target_os = "macos")]
    pub fn create_headless_test_surface(
        &mut self,
        extent_px: Extent2D,
        scale_factor: f64,
        vsync: bool,
    ) -> Result<SurfaceId, GpuError> {
        self.attach_ca_metal_layer(
            objc2_quartz_core::CAMetalLayer::new(),
            extent_px,
            scale_factor,
            vsync,
        )
    }

    /// Clears an acquired `SurfaceFrame` swapchain image via `vkCmdBeginRendering` and transitions it to `PRESENT_SRC_KHR`.
    pub fn encode_clear_surface_frame(
        &self,
        tx: &super::FrameTransaction,
        sf: &SurfaceFrame,
        clear: crate::frame::LinearClearColor,
    ) -> Result<(), GpuError> {
        self.check_operational()?;
        let cmd = tx.command_buffer();
        self.transition_surface_for_render(cmd, sf);
        let att = [vk::RenderingAttachmentInfo::default()
            .image_view(sf.view)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(vk::ClearValue {
                color: vk::ClearColorValue {
                    float32: [clear.r, clear.g, clear.b, clear.a],
                },
            })];
        let render_info = vk::RenderingInfo::default()
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D {
                    width: sf.extent_px.width,
                    height: sf.extent_px.height,
                },
            })
            .layer_count(1)
            .color_attachments(&att);
        unsafe {
            self.core.device.cmd_begin_rendering(cmd, &render_info);
            self.core.device.cmd_end_rendering(cmd);
        }
        self.transition_surface_for_present(cmd, sf);
        Ok(())
    }

    /// Transitions an acquired `SurfaceFrame` swapchain image from `UNDEFINED` to `COLOR_ATTACHMENT_OPTIMAL`.
    pub fn transition_surface_for_render(&self, cmd_buf: vk::CommandBuffer, sf: &SurfaceFrame) {
        self.cmd_transition_vk_image(
            cmd_buf,
            sf.image,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            0,
            1,
            0,
            1,
        );
    }

    /// Transitions an acquired `SurfaceFrame` swapchain image from `COLOR_ATTACHMENT_OPTIMAL` to `PRESENT_SRC_KHR`.
    pub fn transition_surface_for_present(&self, cmd_buf: vk::CommandBuffer, sf: &SurfaceFrame) {
        self.cmd_transition_vk_image(
            cmd_buf,
            sf.image,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            vk::ImageLayout::PRESENT_SRC_KHR,
            0,
            1,
            0,
            1,
        );
    }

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
            #[cfg(target_os = "macos")]
            if let Some(ref ml) = surf.metal_layer {
                ml.setContentsScale(surf.state.info.scale_factor);
                ml.setDrawableSize(objc2_core_foundation::CGSize::new(
                    extent_px.width as f64,
                    extent_px.height as f64,
                ));
            }
            surf.state.take_retired_generations();
            if !extent_px.is_empty() && !self.is_device_lost() {
                self.reconfigure_surface(id)?;
            }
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
        if let Some(surf) = self.surfaces.remove(&id) {
            self.wait_for_idle();
            surf.destroy_immediate(&self.core);
        }
    }

    /// Acquires the next swapchain image and synchronization semaphores for presentation.
    pub fn acquire_surface_frame(&mut self, id: SurfaceId) -> Result<SurfaceFrame, GpuError> {
        self.check_operational()?;
        {
            let surf = self.surfaces.get(&id).ok_or(GpuError::InvalidHandle {
                kind: "SurfaceId",
                slot: id.0,
            })?;
            surf.state.can_acquire()?;
            if surf.state.needs_reconfigure || surf.bundle.is_none() {
                // Reconfigure below
            }
        }
        if self
            .surfaces
            .get(&id)
            .is_some_and(|s| s.state.needs_reconfigure || s.bundle.is_none())
        {
            self.reconfigure_surface(id)?;
        }

        match self.try_acquire_once(id) {
            Ok(frame) => Ok(frame),
            Err(AcquireOutcome::OutOfDate) => {
                self.reconfigure_surface(id)?;
                self.try_acquire_once(id).map_err(|o| match o {
                    AcquireOutcome::OutOfDate => GpuError::DrawableUnavailable,
                    AcquireOutcome::Error(e) => e,
                })
            }
            Err(AcquireOutcome::Error(e)) => Err(e),
        }
    }

    fn try_acquire_once(&mut self, id: SurfaceId) -> Result<SurfaceFrame, AcquireOutcome> {
        let sw_loader = self
            .core
            .swapchain_loader
            .as_ref()
            .ok_or_else(|| AcquireOutcome::Error(GpuError::UnsupportedBackend("no swapchain".into())))?;
        let surf = self.surfaces.get_mut(&id).ok_or(AcquireOutcome::Error(
            GpuError::InvalidHandle {
                kind: "SurfaceId",
                slot: id.0,
            },
        ))?;
        let format = surf.state.info.format;
        let bundle = surf
            .bundle
            .as_mut()
            .ok_or(AcquireOutcome::Error(GpuError::DrawableUnavailable))?;

        let sem_idx = bundle.next_acquire_idx % bundle.acquire_semaphores.len();
        let acquire_sem = bundle.acquire_semaphores[sem_idx];

        match unsafe {
            sw_loader.acquire_next_image(
                bundle.swapchain,
                10_000_000, // 10ms timeout
                acquire_sem,
                vk::Fence::null(),
            )
        } {
            Ok((image_index, suboptimal)) => {
                bundle.next_acquire_idx = bundle.next_acquire_idx.wrapping_add(1);
                if suboptimal {
                    surf.state.needs_reconfigure = true;
                }
                let idx = image_index as usize;
                Ok(SurfaceFrame {
                    surface_id: id,
                    swapchain: bundle.swapchain,
                    image_index,
                    image: bundle.images[idx],
                    view: bundle.views[idx],
                    extent_px: bundle.extent_px,
                    format,
                    vk_format: bundle.vk_format,
                    acquire_semaphore: acquire_sem,
                    render_finished_semaphore: bundle.render_finished_semaphores[idx],
                    suboptimal,
                })
            }
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                surf.state.needs_reconfigure = true;
                Err(AcquireOutcome::OutOfDate)
            }
            Err(vk::Result::TIMEOUT | vk::Result::NOT_READY) => {
                Err(AcquireOutcome::Error(GpuError::DrawableUnavailable))
            }
            Err(vk::Result::ERROR_DEVICE_LOST) => {
                self.device_lost = true;
                Err(AcquireOutcome::Error(GpuError::DeviceLost(
                    "vkAcquireNextImageKHR reported VK_ERROR_DEVICE_LOST".into(),
                )))
            }
            Err(e) => Err(AcquireOutcome::Error(GpuError::Backend(format!(
                "vkAcquireNextImageKHR failed: {e}"
            )))),
        }
    }

    pub(super) fn reconfigure_surface(&mut self, id: SurfaceId) -> Result<(), GpuError> {
        let Some(ref sw_loader) = self.core.swapchain_loader else {
            return Err(GpuError::UnsupportedBackend("no VK_KHR_swapchain".into()));
        };
        let surf = self.surfaces.get_mut(&id).ok_or(GpuError::InvalidHandle {
            kind: "SurfaceId",
            slot: id.0,
        })?;
        if surf.state.info.extent_px.is_empty() {
            return Ok(());
        }

        let caps = unsafe {
            self.core
                .surface_loader
                .get_physical_device_surface_capabilities(self.core.physical_device, surf.surface)
        }
        .map_err(|e| {
            GpuError::Backend(format!(
                "vkGetPhysicalDeviceSurfaceCapabilitiesKHR failed: {e}"
            ))
        })?;

        if caps.max_image_extent.width == 0 || caps.max_image_extent.height == 0 {
            return Ok(());
        }

        let width = surf
            .state
            .info
            .extent_px
            .width
            .clamp(caps.min_image_extent.width.max(1), caps.max_image_extent.width.max(1));
        let height = surf
            .state
            .info
            .extent_px
            .height
            .clamp(caps.min_image_extent.height.max(1), caps.max_image_extent.height.max(1));
        let extent_px = Extent2D::new(width, height);

        let present_modes = unsafe {
            self.core
                .surface_loader
                .get_physical_device_surface_present_modes(self.core.physical_device, surf.surface)
        }
        .unwrap_or_else(|_| vec![vk::PresentModeKHR::FIFO]);
        let present_mode = choose_present_mode(&present_modes, surf.vsync);

        let desired_images = 3u32.max(caps.min_image_count);
        let min_image_count = if caps.max_image_count > 0 {
            desired_images.min(caps.max_image_count)
        } else {
            desired_images
        };

        let composite_alpha = [
            vk::CompositeAlphaFlagsKHR::OPAQUE,
            vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED,
            vk::CompositeAlphaFlagsKHR::POST_MULTIPLIED,
            vk::CompositeAlphaFlagsKHR::INHERIT,
        ]
        .into_iter()
        .find(|&c| caps.supported_composite_alpha.contains(c))
        .unwrap_or(vk::CompositeAlphaFlagsKHR::OPAQUE);

        let usage = vk::ImageUsageFlags::COLOR_ATTACHMENT
            | (caps.supported_usage_flags
                & (vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC));

        let pre_transform = if caps
            .supported_transforms
            .contains(vk::SurfaceTransformFlagsKHR::IDENTITY)
        {
            vk::SurfaceTransformFlagsKHR::IDENTITY
        } else {
            caps.current_transform
        };

        let old_swapchain = surf
            .bundle
            .as_ref()
            .map(|b| b.swapchain)
            .unwrap_or(vk::SwapchainKHR::null());

        let create_info = vk::SwapchainCreateInfoKHR::default()
            .surface(surf.surface)
            .min_image_count(min_image_count)
            .image_format(surf.vk_format)
            .image_color_space(surf.color_space)
            .image_extent(vk::Extent2D { width, height })
            .image_array_layers(1)
            .image_usage(usage)
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(pre_transform)
            .composite_alpha(composite_alpha)
            .present_mode(present_mode)
            .clipped(true)
            .old_swapchain(old_swapchain);

        let swapchain = unsafe { sw_loader.create_swapchain(&create_info, None) }
            .map_err(|e| GpuError::Backend(format!("vkCreateSwapchainKHR failed: {e}")))?;

        let images = unsafe { sw_loader.get_swapchain_images(swapchain) }.map_err(|e| {
            unsafe { sw_loader.destroy_swapchain(swapchain, None) };
            GpuError::Backend(format!("vkGetSwapchainImagesKHR failed: {e}"))
        })?;

        let mut views = Vec::with_capacity(images.len());
        for &img in &images {
            let vinfo = vk::ImageViewCreateInfo::default()
                .image(img)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(surf.vk_format)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                });
            match unsafe { self.core.device.create_image_view(&vinfo, None) } {
                Ok(v) => views.push(v),
                Err(e) => {
                    unsafe {
                        for created in views {
                            self.core.device.destroy_image_view(created, None);
                        }
                        sw_loader.destroy_swapchain(swapchain, None);
                    }
                    return Err(GpuError::Backend(format!(
                        "vkCreateImageView(swapchain) failed: {e}"
                    )));
                }
            }
        }

        let sem_info = vk::SemaphoreCreateInfo::default();
        let acquire_count = images.len() + 1;
        let mut acquire_semaphores = Vec::with_capacity(acquire_count);
        let mut render_finished_semaphores = Vec::with_capacity(images.len());
        for _ in 0..acquire_count {
            let sem = unsafe { self.core.device.create_semaphore(&sem_info, None) }
                .map_err(|e| GpuError::Backend(format!("vkCreateSemaphore failed: {e}")))?;
            acquire_semaphores.push(sem);
        }
        for _ in 0..images.len() {
            let sem = unsafe { self.core.device.create_semaphore(&sem_info, None) }
                .map_err(|e| GpuError::Backend(format!("vkCreateSemaphore failed: {e}")))?;
            render_finished_semaphores.push(sem);
        }

        let old_bundle = surf.bundle.replace(VulkanSwapchainBundle {
            swapchain,
            extent_px,
            vk_format: surf.vk_format,
            images,
            views,
            acquire_semaphores,
            next_acquire_idx: 0,
            render_finished_semaphores,
        });
        surf.state.needs_reconfigure = false;

        if let Some(old) = old_bundle {
            // Drain any in-flight vkQueuePresentKHR on graphics_queue before destroying
            // the retired swapchain and its present-wait semaphores (VUID-01282, VUID-05149).
            unsafe {
                let _ = self.core.device.queue_wait_idle(self.core.graphics_queue);
            }
            let ticket = self.ring.current_retire_ticket();
            let core = Arc::clone(&self.core);
            self.ring.defer_retire_ticket(ticket, move || {
                old.destroy_all(&core);
            });
        }
        Ok(())
    }
}

enum AcquireOutcome {
    OutOfDate,
    Error(GpuError),
}

fn choose_surface_format(
    formats: &[vk::SurfaceFormatKHR],
) -> (vk::Format, vk::ColorSpaceKHR, TextureFormat) {
    let candidates = [
        (
            vk::Format::B8G8R8A8_SRGB,
            vk::ColorSpaceKHR::SRGB_NONLINEAR,
            TextureFormat::Bgra8UnormSrgb,
        ),
        (
            vk::Format::R8G8B8A8_SRGB,
            vk::ColorSpaceKHR::SRGB_NONLINEAR,
            TextureFormat::Rgba8UnormSrgb,
        ),
        (
            vk::Format::B8G8R8A8_UNORM,
            vk::ColorSpaceKHR::SRGB_NONLINEAR,
            TextureFormat::Bgra8Unorm,
        ),
        (
            vk::Format::R8G8B8A8_UNORM,
            vk::ColorSpaceKHR::SRGB_NONLINEAR,
            TextureFormat::Rgba8Unorm,
        ),
    ];
    for (vk_fmt, cs, tfmt) in candidates {
        if formats
            .iter()
            .any(|f| f.format == vk_fmt && f.color_space == cs)
        {
            return (vk_fmt, cs, tfmt);
        }
    }
    if let Some(first) = formats.first() {
        let tfmt = match first.format {
            vk::Format::R8G8B8A8_SRGB => TextureFormat::Rgba8UnormSrgb,
            vk::Format::B8G8R8A8_UNORM => TextureFormat::Bgra8Unorm,
            vk::Format::R8G8B8A8_UNORM => TextureFormat::Rgba8Unorm,
            _ => TextureFormat::Bgra8UnormSrgb,
        };
        return (first.format, first.color_space, tfmt);
    }
    (
        vk::Format::B8G8R8A8_SRGB,
        vk::ColorSpaceKHR::SRGB_NONLINEAR,
        TextureFormat::Bgra8UnormSrgb,
    )
}

fn choose_present_mode(modes: &[vk::PresentModeKHR], vsync: bool) -> vk::PresentModeKHR {
    if vsync {
        return vk::PresentModeKHR::FIFO;
    }
    if modes.contains(&vk::PresentModeKHR::MAILBOX) {
        vk::PresentModeKHR::MAILBOX
    } else if modes.contains(&vk::PresentModeKHR::IMMEDIATE) {
        vk::PresentModeKHR::IMMEDIATE
    } else {
        vk::PresentModeKHR::FIFO
    }
}

#[cfg(target_os = "macos")]
type PlatformMacosLayer = Option<objc2::rc::Retained<objc2_quartz_core::CAMetalLayer>>;
#[cfg(not(target_os = "macos"))]
type PlatformMacosLayer = ();

unsafe fn create_platform_vk_surface(
    core: &VulkanDeviceCore,
    display: RawDisplayHandle,
    window: RawWindowHandle,
    extent_px: Extent2D,
    scale_factor: f64,
) -> Result<(vk::SurfaceKHR, PlatformMacosLayer), GpuError> {
    #[cfg(target_os = "macos")]
    {
        use objc2::ClassType;
        use objc2::rc::Retained;
        use objc2::runtime::NSObjectProtocol;
        use objc2_app_kit::NSView;
        use objc2_core_foundation::CGSize;
        use objc2_quartz_core::{CALayer, CAMetalLayer};

        let _ = display;
        let RawWindowHandle::AppKit(handle) = window else {
            return Err(GpuError::UnsupportedBackend(
                "Vulkan on macOS requires an AppKit RawWindowHandle".into(),
            ));
        };
        let ns_view = unsafe { &*(handle.ns_view.as_ptr() as *const NSView) };
        ns_view.setWantsLayer(true);

        let existing_metal = ns_view
            .layer()
            .filter(|l| l.isKindOfClass(CAMetalLayer::class()))
            .map(|l| unsafe { Retained::cast_unchecked::<CAMetalLayer>(l) });

        let metal_layer = if let Some(ml) = existing_metal {
            ml.setContentsScale(scale_factor);
            ml.setDrawableSize(CGSize::new(extent_px.width as f64, extent_px.height as f64));
            ml
        } else {
            let ml = CAMetalLayer::new();
            ml.setContentsScale(scale_factor);
            ml.setDrawableSize(CGSize::new(extent_px.width as f64, extent_px.height as f64));
            ml.setOpaque(true);
            let ca_layer: &CALayer = ml.as_ref();
            ns_view.setLayer(Some(ca_layer));
            ml
        };

        let layer_ptr = Retained::as_ptr(&metal_layer) as *const vk::CAMetalLayer;
        let create_info = vk::MetalSurfaceCreateInfoEXT::default().layer(layer_ptr);
        let ext = ash::ext::metal_surface::Instance::new(&core.entry, &core.instance);
        let surface = unsafe { ext.create_metal_surface(&create_info, None) }
            .map_err(|e| GpuError::Backend(format!("vkCreateMetalSurfaceEXT failed: {e}")))?;
        Ok((surface, Some(metal_layer)))
    }

    #[cfg(target_os = "windows")]
    {
        let _ = (display, extent_px, scale_factor);
        let RawWindowHandle::Win32(handle) = window else {
            return Err(GpuError::UnsupportedBackend(
                "Vulkan on Windows requires a Win32 RawWindowHandle".into(),
            ));
        };
        let hinstance = handle.hinstance.map(|h| h.get()).unwrap_or(0);
        let hwnd = handle.hwnd.get();
        let create_info = vk::Win32SurfaceCreateInfoKHR::default()
            .hinstance(hinstance)
            .hwnd(hwnd);
        let ext = ash::khr::win32_surface::Instance::new(&core.entry, &core.instance);
        let surface = unsafe { ext.create_win32_surface(&create_info, None) }
            .map_err(|e| GpuError::Backend(format!("vkCreateWin32SurfaceKHR failed: {e}")))?;
        Ok((surface, ()))
    }

    #[cfg(all(unix, not(target_os = "macos")))]
    {
        let _ = (extent_px, scale_factor);
        match (display, window) {
            (RawDisplayHandle::Wayland(d), RawWindowHandle::Wayland(w)) => {
                let create_info = vk::WaylandSurfaceCreateInfoKHR::default()
                    .display(d.display.as_ptr())
                    .surface(w.surface.as_ptr());
                let ext = ash::khr::wayland_surface::Instance::new(&core.entry, &core.instance);
                let surface = unsafe { ext.create_wayland_surface(&create_info, None) }
                    .map_err(|e| {
                        GpuError::Backend(format!("vkCreateWaylandSurfaceKHR failed: {e}"))
                    })?;
                Ok((surface, ()))
            }
            (RawDisplayHandle::Xlib(d), RawWindowHandle::Xlib(w)) => {
                let dpy = d
                    .display
                    .map(|p| p.as_ptr())
                    .ok_or_else(|| GpuError::Backend("Xlib display pointer is null".into()))?;
                let create_info = vk::XlibSurfaceCreateInfoKHR::default()
                    .dpy(dpy)
                    .window(w.window);
                let ext = ash::khr::xlib_surface::Instance::new(&core.entry, &core.instance);
                let surface = unsafe { ext.create_xlib_surface(&create_info, None) }
                    .map_err(|e| GpuError::Backend(format!("vkCreateXlibSurfaceKHR failed: {e}")))?;
                Ok((surface, ()))
            }
            (RawDisplayHandle::Xcb(d), RawWindowHandle::Xcb(w)) => {
                let conn = d
                    .connection
                    .map(|p| p.as_ptr())
                    .ok_or_else(|| GpuError::Backend("Xcb connection pointer is null".into()))?;
                let create_info = vk::XcbSurfaceCreateInfoKHR::default()
                    .connection(conn)
                    .window(w.window.get());
                let ext = ash::khr::xcb_surface::Instance::new(&core.entry, &core.instance);
                let surface = unsafe { ext.create_xcb_surface(&create_info, None) }
                    .map_err(|e| GpuError::Backend(format!("vkCreateXcbSurfaceKHR failed: {e}")))?;
                Ok((surface, ()))
            }
            _ => Err(GpuError::UnsupportedBackend(
                "unsupported Unix display/window handle pair for Vulkan surface".into(),
            )),
        }
    }
}
