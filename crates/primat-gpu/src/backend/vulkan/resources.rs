use std::collections::HashMap;
use std::ptr::NonNull;
use std::sync::Arc;

use ash::vk;

use super::{VulkanGpu, to_vk_format};
use crate::registry::ResourceRegistry;
use crate::resource::{
    BufferId, BufferUsage, DeviceId, Extent2D, GpuError, SampleLeaseId, SubmissionSerial,
    TextureDesc, TextureDescEx, TextureFormat, TextureId, TextureUsage, TextureViewId,
    ViewportSource,
};

/// Native Vulkan image metadata & handles exposed to Wave 2 renderer crates (`primat-render2d`, `primat-render3d`).
#[derive(Debug, Clone, Copy)]
pub struct VkImageInfo {
    pub image: vk::Image,
    pub default_view: vk::ImageView,
    pub format: TextureFormat,
    pub vk_format: vk::Format,
    pub extent_px: Extent2D,
    pub samples: vk::SampleCountFlags,
    pub mip_levels: u32,
    pub array_layers: u32,
    pub is_cube: bool,
    pub aspect_mask: vk::ImageAspectFlags,
    pub current_layout: vk::ImageLayout,
}

/// Native Vulkan texture view metadata & handles exposed to Wave 2 renderer crates.
#[derive(Debug, Clone, Copy)]
pub struct VkViewInfo {
    pub texture_id: TextureId,
    pub image: vk::Image,
    pub view: vk::ImageView,
    pub format: TextureFormat,
    pub vk_format: vk::Format,
    pub extent_px: Extent2D,
    pub samples: vk::SampleCountFlags,
    pub mip_levels: u32,
    pub array_layers: u32,
    pub is_cube: bool,
    pub aspect_mask: vk::ImageAspectFlags,
    pub current_layout: vk::ImageLayout,
}

/// Native Vulkan buffer metadata & handles exposed to Wave 2 renderer crates.
#[derive(Debug, Clone, Copy)]
pub struct VkBufferInfo {
    pub buffer: vk::Buffer,
    pub size_bytes: usize,
    pub mapped_ptr: Option<NonNull<u8>>,
    pub is_private: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct SubViewKey {
    pub(super) mip_level: u32,
    pub(super) base_layer: u32,
    pub(super) layer_count: u32,
    pub(super) is_array: bool,
}

pub(super) struct VulkanTextureObject {
    pub(super) image: vk::Image,
    pub(super) default_view: vk::ImageView,
    pub(super) memory: vk::DeviceMemory,
    pub(super) alloc_bytes: u64,
    pub(super) format: TextureFormat,
    pub(super) vk_format: vk::Format,
    pub(super) extent_px: Extent2D,
    pub(super) samples: vk::SampleCountFlags,
    pub(super) mip_levels: u32,
    pub(super) total_layers: u32,
    pub(super) is_cube: bool,
    pub(super) aspect_mask: vk::ImageAspectFlags,
    pub(super) subresource_layouts: Vec<vk::ImageLayout>,
    pub(super) sub_views: HashMap<SubViewKey, vk::ImageView>,
    pub(super) owned: bool,
    pub(super) on_release: Option<Box<dyn FnOnce() + Send>>,
}

impl VulkanTextureObject {
    #[inline]
    pub(super) fn subresource_idx(&self, mip: u32, layer: u32) -> usize {
        (mip * self.total_layers + layer) as usize
    }

    #[inline]
    pub(super) fn layout_at(&self, mip: u32, layer: u32) -> vk::ImageLayout {
        self.subresource_layouts
            .get(self.subresource_idx(mip, layer))
            .copied()
            .unwrap_or(vk::ImageLayout::UNDEFINED)
    }

    pub(super) fn destroy_immediate(self, core: &super::loader::VulkanDeviceCore) {
        unsafe {
            for view in self.sub_views.into_values() {
                core.device.destroy_image_view(view, None);
            }
            if self.owned {
                core.device.destroy_image_view(self.default_view, None);
                core.device.destroy_image(self.image, None);
                if self.memory != vk::DeviceMemory::null() {
                    core.device.free_memory(self.memory, None);
                    core.track_free(self.alloc_bytes);
                }
            }
        }
        if let Some(cb) = self.on_release {
            cb();
        }
    }
}

pub(super) struct VulkanBufferObject {
    pub(super) buffer: vk::Buffer,
    pub(super) memory: vk::DeviceMemory,
    pub(super) alloc_bytes: u64,
    pub(super) logical_size_bytes: usize,
    pub(super) mapped_ptr: Option<NonNull<u8>>,
    pub(super) is_private: bool,
}

unsafe impl Send for VulkanBufferObject {}
unsafe impl Sync for VulkanBufferObject {}

impl VulkanBufferObject {
    pub(super) fn destroy_immediate(self, core: &super::loader::VulkanDeviceCore) {
        unsafe {
            if self.mapped_ptr.is_some() && self.memory != vk::DeviceMemory::null() {
                core.device.unmap_memory(self.memory);
            }
            core.device.destroy_buffer(self.buffer, None);
            if self.memory != vk::DeviceMemory::null() {
                core.device.free_memory(self.memory, None);
                core.track_free(self.alloc_bytes);
            }
        }
    }
}

impl VulkanGpu {
    /// Creates an owned GPU texture.
    pub fn create_texture(
        &mut self,
        desc: TextureDesc,
        cpu_readable: bool,
    ) -> Result<(TextureId, TextureViewId), GpuError> {
        self.create_texture_ex(TextureDescEx::from(desc), cpu_readable)
    }

    /// Creates an owned GPU texture supporting 2D, 4x MSAA, Cubemap (`CUBE_COMPATIBLE`), 2DArray,
    /// mip chains, `STORAGE_WRITE`, and transient/lazily-allocated memoryless targets (§4.1).
    pub fn create_texture_ex(
        &mut self,
        desc: TextureDescEx,
        cpu_readable: bool,
    ) -> Result<(TextureId, TextureViewId), GpuError> {
        self.check_operational()?;
        ResourceRegistry::validate_texture_desc_ex(desc)?;

        let vk_format = to_vk_format(desc.format);
        let vk_samples = match desc.samples {
            1 => vk::SampleCountFlags::TYPE_1,
            2 => vk::SampleCountFlags::TYPE_2,
            4 => vk::SampleCountFlags::TYPE_4,
            8 => vk::SampleCountFlags::TYPE_8,
            other => return Err(GpuError::InvalidSampleCount(other)),
        };

        let is_memoryless = desc.is_effectively_memoryless() && !cpu_readable;
        let fmt_props = unsafe {
            self.core
                .instance
                .get_physical_device_format_properties(self.core.physical_device, vk_format)
        };

        let mut vk_usage = vk::ImageUsageFlags::empty();
        if desc.usage.contains(TextureUsage::SAMPLED) {
            vk_usage |= vk::ImageUsageFlags::SAMPLED;
        }
        if desc.usage.contains(TextureUsage::RENDER_TARGET) {
            if desc.format.is_depth() {
                vk_usage |= vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
            } else {
                vk_usage |= vk::ImageUsageFlags::COLOR_ATTACHMENT;
            }
        }
        if desc.usage.contains(TextureUsage::STORAGE_WRITE) {
            vk_usage |= vk::ImageUsageFlags::STORAGE;
        }
        if desc.usage.contains(TextureUsage::TRANSFER_DST) {
            vk_usage |= vk::ImageUsageFlags::TRANSFER_DST;
        }
        if desc.usage.contains(TextureUsage::TRANSFER_SRC)
            || (!is_memoryless
                && desc.samples == 1
                && fmt_props
                    .optimal_tiling_features
                    .contains(vk::FormatFeatureFlags::TRANSFER_SRC))
        {
            vk_usage |= vk::ImageUsageFlags::TRANSFER_SRC;
        }

        let has_lazily_allocated = is_memoryless
            && self
                .core
                .find_memory_type(
                    u32::MAX,
                    vk::MemoryPropertyFlags::LAZILY_ALLOCATED,
                    vk::MemoryPropertyFlags::empty(),
                )
                .is_some();
        if has_lazily_allocated {
            vk_usage |= vk::ImageUsageFlags::TRANSIENT_ATTACHMENT;
        }

        let mut flags = vk::ImageCreateFlags::empty();
        let total_layers = if desc.is_cube {
            flags |= vk::ImageCreateFlags::CUBE_COMPATIBLE;
            6u32.saturating_mul(desc.array_layers.max(1))
        } else {
            desc.array_layers.max(1)
        };

        let img_fmt_props = unsafe {
            self.core
                .instance
                .get_physical_device_image_format_properties(
                    self.core.physical_device,
                    vk_format,
                    vk::ImageType::TYPE_2D,
                    vk::ImageTiling::OPTIMAL,
                    vk_usage,
                    flags,
                )
        }
        .map_err(|e| {
            GpuError::Backend(format!(
                "unsupported Vulkan image format/usage ({:?}, {:?}): {e}",
                desc.format, vk_usage
            ))
        })?;

        if !img_fmt_props.sample_counts.contains(vk_samples) {
            return Err(GpuError::InvalidSampleCount(desc.samples));
        }

        let (tex_id, view_id) = self.registry.allocate_texture_ex(desc)?;

        let mip_levels = desc.mip_levels.max(1);
        let create_info = vk::ImageCreateInfo::default()
            .flags(flags)
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk_format)
            .extent(vk::Extent3D {
                width: desc.extent_px.width,
                height: desc.extent_px.height,
                depth: 1,
            })
            .mip_levels(mip_levels)
            .array_layers(total_layers)
            .samples(vk_samples)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk_usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);

        let image = match unsafe { self.core.device.create_image(&create_info, None) } {
            Ok(img) => img,
            Err(e) => {
                let _ = self.registry.release_texture(tex_id);
                return Err(GpuError::Backend(format!("vkCreateImage failed: {e}")));
            }
        };

        let mem_reqs = unsafe { self.core.device.get_image_memory_requirements(image) };
        let mem_type_idx = if has_lazily_allocated {
            self.core
                .find_memory_type(
                    mem_reqs.memory_type_bits,
                    vk::MemoryPropertyFlags::LAZILY_ALLOCATED,
                    vk::MemoryPropertyFlags::DEVICE_LOCAL,
                )
                .or_else(|| {
                    self.core.find_memory_type(
                        mem_reqs.memory_type_bits,
                        vk::MemoryPropertyFlags::DEVICE_LOCAL,
                        vk::MemoryPropertyFlags::empty(),
                    )
                })
        } else {
            self.core
                .find_memory_type(
                    mem_reqs.memory_type_bits,
                    vk::MemoryPropertyFlags::DEVICE_LOCAL,
                    vk::MemoryPropertyFlags::empty(),
                )
                .or_else(|| {
                    self.core.find_memory_type(
                        mem_reqs.memory_type_bits,
                        vk::MemoryPropertyFlags::empty(),
                        vk::MemoryPropertyFlags::empty(),
                    )
                })
        };

        let Some(memory_type_index) = mem_type_idx else {
            unsafe { self.core.device.destroy_image(image, None) };
            let _ = self.registry.release_texture(tex_id);
            return Err(GpuError::Backend(
                "no compatible Vulkan memory type for image".into(),
            ));
        };

        let is_lazy_mem = self.core.mem_props.memory_types[memory_type_index as usize]
            .property_flags
            .contains(vk::MemoryPropertyFlags::LAZILY_ALLOCATED);
        let resident_alloc_bytes = if is_lazy_mem { 0 } else { mem_reqs.size };

        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(mem_reqs.size)
            .memory_type_index(memory_type_index);
        let memory = match unsafe { self.core.device.allocate_memory(&alloc_info, None) } {
            Ok(mem) => mem,
            Err(e) => {
                unsafe { self.core.device.destroy_image(image, None) };
                let _ = self.registry.release_texture(tex_id);
                return Err(GpuError::Backend(format!(
                    "vkAllocateMemory(image) failed: {e}"
                )));
            }
        };
        self.core.track_alloc(resident_alloc_bytes);

        if let Err(e) = unsafe { self.core.device.bind_image_memory(image, memory, 0) } {
            unsafe {
                self.core.device.destroy_image(image, None);
                self.core.device.free_memory(memory, None);
            }
            self.core.track_free(resident_alloc_bytes);
            let _ = self.registry.release_texture(tex_id);
            return Err(GpuError::Backend(format!("vkBindImageMemory failed: {e}")));
        }

        let aspect_mask = if desc.format.is_depth() {
            vk::ImageAspectFlags::DEPTH
        } else {
            vk::ImageAspectFlags::COLOR
        };
        let view_type = if desc.is_cube {
            vk::ImageViewType::CUBE
        } else if desc.array_layers > 1 {
            vk::ImageViewType::TYPE_2D_ARRAY
        } else {
            vk::ImageViewType::TYPE_2D
        };

        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(view_type)
            .format(vk_format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask,
                base_mip_level: 0,
                level_count: mip_levels,
                base_array_layer: 0,
                layer_count: total_layers,
            });
        let default_view = match unsafe { self.core.device.create_image_view(&view_info, None) } {
            Ok(v) => v,
            Err(e) => {
                unsafe {
                    self.core.device.destroy_image(image, None);
                    self.core.device.free_memory(memory, None);
                }
                self.core.track_free(resident_alloc_bytes);
                let _ = self.registry.release_texture(tex_id);
                return Err(GpuError::Backend(format!("vkCreateImageView failed: {e}")));
            }
        };

        let subresource_count = (mip_levels as usize).saturating_mul(total_layers as usize);
        self.textures.insert(
            tex_id.slot,
            VulkanTextureObject {
                image,
                default_view,
                memory,
                alloc_bytes: resident_alloc_bytes,
                format: desc.format,
                vk_format,
                extent_px: desc.extent_px,
                samples: vk_samples,
                mip_levels,
                total_layers,
                is_cube: desc.is_cube,
                aspect_mask,
                subresource_layouts: vec![vk::ImageLayout::UNDEFINED; subresource_count],
                sub_views: HashMap::new(),
                owned: true,
                on_release: None,
            },
        );
        Ok((tex_id, view_id))
    }

    /// Imports an externally owned `VkImage` + `VkImageView` under an explicit `SampleLeaseId`.
    ///
    /// External textures are NOT counted toward engine-owned `total_texture_bytes` and cannot be passed
    /// to `destroy_texture_deferred`; callers release their lease via `release_external_lease`.
    pub fn import_external_vk_image(
        &mut self,
        source_device: DeviceId,
        image: vk::Image,
        view: vk::ImageView,
        desc: TextureDesc,
        current_layout: vk::ImageLayout,
        on_release: Option<Box<dyn FnOnce() + Send>>,
    ) -> Result<(TextureViewId, SampleLeaseId), GpuError> {
        self.check_operational()?;
        if source_device != self.device_id {
            return Err(GpuError::DeviceMismatch {
                expected: self.device_id,
                got: source_device,
            });
        }
        if image == vk::Image::null() || view == vk::ImageView::null() {
            return Err(GpuError::Backend(
                "cannot import null VkImage or VkImageView".into(),
            ));
        }
        ResourceRegistry::validate_texture_desc(desc)?;
        let (view_id, lease_id) = self.registry.import_external_texture(source_device, desc)?;
        let vk_format = to_vk_format(desc.format);
        let aspect_mask = if desc.format.is_depth() {
            vk::ImageAspectFlags::DEPTH
        } else {
            vk::ImageAspectFlags::COLOR
        };
        let samples = match desc.samples {
            2 => vk::SampleCountFlags::TYPE_2,
            4 => vk::SampleCountFlags::TYPE_4,
            8 => vk::SampleCountFlags::TYPE_8,
            _ => vk::SampleCountFlags::TYPE_1,
        };
        self.textures.insert(
            view_id.slot,
            VulkanTextureObject {
                image,
                default_view: view,
                memory: vk::DeviceMemory::null(),
                alloc_bytes: 0,
                format: desc.format,
                vk_format,
                extent_px: desc.extent_px,
                samples,
                mip_levels: 1,
                total_layers: 1,
                is_cube: false,
                aspect_mask,
                subresource_layouts: vec![current_layout],
                sub_views: HashMap::new(),
                owned: false,
                on_release,
            },
        );
        Ok((view_id, lease_id))
    }

    pub fn release_external_lease(&mut self, lease: SampleLeaseId) -> Result<(), GpuError> {
        let (rec, tex_meta) = self.registry.release_external_lease(lease)?;
        let mut ticket = rec.retirement_ticket(&self.ring);
        if let Some(m) = tex_meta {
            let mt = m.retirement_ticket(&self.ring);
            ticket.committed_serial = ticket.committed_serial.max(mt.committed_serial);
            if ticket.pending_tx.is_none() {
                ticket.pending_tx = mt.pending_tx;
            }
        }
        if let Some(obj) = self.textures.remove(&rec.view.slot) {
            let core = Arc::clone(&self.core);
            self.ring.defer_retire_ticket(ticket, move || {
                obj.destroy_immediate(&core);
            });
        }
        Ok(())
    }

    /// Returns native Vulkan image metadata for `id` and marks `id` used in any active `FrameTransaction`.
    pub fn vk_image_info(&self, id: TextureId) -> Result<VkImageInfo, GpuError> {
        self.registry
            .validate_texture(id, TextureUsage::default(), None)?;
        self.registry.record_texture_access_in_ring(id, &self.ring);
        let obj = self.textures.get(&id.slot).ok_or(GpuError::InvalidHandle {
            kind: "VkImage",
            slot: id.slot,
        })?;
        Ok(VkImageInfo {
            image: obj.image,
            default_view: obj.default_view,
            format: obj.format,
            vk_format: obj.vk_format,
            extent_px: obj.extent_px,
            samples: obj.samples,
            mip_levels: obj.mip_levels,
            array_layers: obj.total_layers,
            is_cube: obj.is_cube,
            aspect_mask: obj.aspect_mask,
            current_layout: obj.layout_at(0, 0),
        })
    }

    /// Returns native Vulkan image view metadata for `view` (owned or imported) and marks it used in any active `FrameTransaction`.
    pub fn vk_view_info(
        &self,
        view: TextureViewId,
        required_usage: TextureUsage,
    ) -> Result<VkViewInfo, GpuError> {
        self.registry.validate_view(view, required_usage, None)?;
        self.registry.record_view_access_in_ring(view, &self.ring);
        let obj = self
            .textures
            .get(&view.slot)
            .ok_or(GpuError::InvalidHandle {
                kind: "VkImageView",
                slot: view.slot,
            })?;
        Ok(VkViewInfo {
            texture_id: TextureId {
                slot: view.slot,
                generation: view.generation,
            },
            image: obj.image,
            view: obj.default_view,
            format: obj.format,
            vk_format: obj.vk_format,
            extent_px: obj.extent_px,
            samples: obj.samples,
            mip_levels: obj.mip_levels,
            array_layers: obj.total_layers,
            is_cube: obj.is_cube,
            aspect_mask: obj.aspect_mask,
            current_layout: obj.layout_at(0, 0),
        })
    }

    /// Creates (or returns a cached) 2D `VkImageView` targeting a single mip level and slice (array layer or cube face).
    /// Cached sub-views are automatically destroyed when `id` retires.
    pub fn create_vk_mip_slice_view(
        &mut self,
        id: TextureId,
        mip_level: u32,
        slice: u32,
    ) -> Result<vk::ImageView, GpuError> {
        self.check_operational()?;
        self.registry
            .validate_texture(id, TextureUsage::default(), None)?;
        self.registry.record_texture_access_in_ring(id, &self.ring);
        let obj = self
            .textures
            .get_mut(&id.slot)
            .ok_or(GpuError::InvalidHandle {
                kind: "VkImage",
                slot: id.slot,
            })?;
        if mip_level >= obj.mip_levels {
            return Err(GpuError::Backend(format!(
                "mip_level {mip_level} out of range (mip_levels={})",
                obj.mip_levels
            )));
        }
        if slice >= obj.total_layers {
            return Err(GpuError::Backend(format!(
                "slice {slice} out of range (total_layers={})",
                obj.total_layers
            )));
        }
        let key = SubViewKey {
            mip_level,
            base_layer: slice,
            layer_count: 1,
            is_array: false,
        };
        if let Some(&existing) = obj.sub_views.get(&key) {
            return Ok(existing);
        }
        let view_info = vk::ImageViewCreateInfo::default()
            .image(obj.image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(obj.vk_format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: obj.aspect_mask,
                base_mip_level: mip_level,
                level_count: 1,
                base_array_layer: slice,
                layer_count: 1,
            });
        let view = unsafe { self.core.device.create_image_view(&view_info, None) }
            .map_err(|e| GpuError::Backend(format!("vkCreateImageView(mip_slice) failed: {e}")))?;
        obj.sub_views.insert(key, view);
        Ok(view)
    }

    /// Unified alias for `create_vk_mip_slice_view` matching `MetalGpu::create_texture_mip_view`.
    #[inline]
    pub fn create_texture_mip_view(
        &mut self,
        id: TextureId,
        mip_level: u32,
        slice: u32,
    ) -> Result<vk::ImageView, GpuError> {
        self.create_vk_mip_slice_view(id, mip_level, slice)
    }

    /// Creates (or returns a cached) `VK_IMAGE_VIEW_TYPE_2D_ARRAY` view across all 6 faces of a cubemap at `mip_level`
    /// for compute IBL shader writes (`image2DArray`). Automatically destroyed when `id` retires.
    pub fn create_vk_cube_mip_array_view(
        &mut self,
        id: TextureId,
        mip_level: u32,
    ) -> Result<vk::ImageView, GpuError> {
        self.check_operational()?;
        self.registry
            .validate_texture(id, TextureUsage::default(), None)?;
        self.registry.record_texture_access_in_ring(id, &self.ring);
        let obj = self
            .textures
            .get_mut(&id.slot)
            .ok_or(GpuError::InvalidHandle {
                kind: "VkImage",
                slot: id.slot,
            })?;
        if !obj.is_cube {
            return Err(GpuError::Backend(
                "create_vk_cube_mip_array_view requires a cubemap texture".into(),
            ));
        }
        if mip_level >= obj.mip_levels {
            return Err(GpuError::Backend(format!(
                "mip_level {mip_level} out of range (mip_levels={})",
                obj.mip_levels
            )));
        }
        let key = SubViewKey {
            mip_level,
            base_layer: 0,
            layer_count: obj.total_layers,
            is_array: true,
        };
        if let Some(&existing) = obj.sub_views.get(&key) {
            return Ok(existing);
        }
        let view_info = vk::ImageViewCreateInfo::default()
            .image(obj.image)
            .view_type(vk::ImageViewType::TYPE_2D_ARRAY)
            .format(obj.vk_format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: obj.aspect_mask,
                base_mip_level: mip_level,
                level_count: 1,
                base_array_layer: 0,
                layer_count: obj.total_layers,
            });
        let view = unsafe { self.core.device.create_image_view(&view_info, None) }.map_err(|e| {
            GpuError::Backend(format!("vkCreateImageView(cube_mip_array) failed: {e}"))
        })?;
        obj.sub_views.insert(key, view);
        Ok(view)
    }

    /// Queries the currently tracked `VkImageLayout` of `(mip_level, layer)` for `id`.
    pub fn tracked_image_layout(
        &self,
        id: TextureId,
        mip_level: u32,
        layer: u32,
    ) -> Option<vk::ImageLayout> {
        let _ = self
            .registry
            .validate_texture(id, TextureUsage::default(), None)
            .ok()?;
        let obj = self.textures.get(&id.slot)?;
        (mip_level < obj.mip_levels && layer < obj.total_layers)
            .then(|| obj.layout_at(mip_level, layer))
    }

    /// Updates the tracked layout of all subresources of `id` when an external render pass performs an implicit transition.
    pub fn set_tracked_image_layout(&mut self, id: TextureId, layout: vk::ImageLayout) {
        if let Some(obj) = self.textures.get_mut(&id.slot) {
            obj.subresource_layouts.fill(layout);
        }
    }

    /// Transitions ALL mip levels and array/cube layers of `tex_id` to `new_layout` via `vkCmdPipelineBarrier2`.
    pub fn transition_image(
        &mut self,
        cmd_buf: vk::CommandBuffer,
        tex_id: TextureId,
        new_layout: vk::ImageLayout,
    ) -> Result<(), GpuError> {
        let (mips, layers) = {
            self.registry
                .validate_texture(tex_id, TextureUsage::default(), None)?;
            let obj = self
                .textures
                .get(&tex_id.slot)
                .ok_or(GpuError::InvalidHandle {
                    kind: "VkImage",
                    slot: tex_id.slot,
                })?;
            (obj.mip_levels, obj.total_layers)
        };
        self.transition_image_subresource(cmd_buf, tex_id, 0, mips, 0, layers, new_layout)
    }

    /// Transitions a specific mip/layer sub-range of `tex_id` to `new_layout` via `vkCmdPipelineBarrier2`,
    /// coalescing uniform subresources into a single barrier and emitting per-subresource barriers when mixed.
    #[allow(clippy::too_many_arguments)]
    pub fn transition_image_subresource(
        &mut self,
        cmd_buf: vk::CommandBuffer,
        tex_id: TextureId,
        base_mip: u32,
        mip_count: u32,
        base_layer: u32,
        layer_count: u32,
        new_layout: vk::ImageLayout,
    ) -> Result<(), GpuError> {
        self.registry
            .validate_texture(tex_id, TextureUsage::default(), None)?;
        self.registry
            .record_texture_access_in_ring(tex_id, &self.ring);
        let obj = self
            .textures
            .get_mut(&tex_id.slot)
            .ok_or(GpuError::InvalidHandle {
                kind: "VkImage",
                slot: tex_id.slot,
            })?;

        let end_mip = base_mip.saturating_add(mip_count).min(obj.mip_levels);
        let end_layer = base_layer.saturating_add(layer_count).min(obj.total_layers);
        if base_mip >= end_mip || base_layer >= end_layer {
            return Ok(());
        }

        let is_depth = obj.format.is_depth();
        let first_layout = obj.layout_at(base_mip, base_layer);
        let mut all_same = true;
        'outer: for m in base_mip..end_mip {
            for l in base_layer..end_layer {
                if obj.layout_at(m, l) != first_layout {
                    all_same = false;
                    break 'outer;
                }
            }
        }

        let needs_same_layout_sync = matches!(
            new_layout,
            vk::ImageLayout::GENERAL
                | vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
                | vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
                | vk::ImageLayout::TRANSFER_DST_OPTIMAL
        );

        let mut barriers: Vec<vk::ImageMemoryBarrier2<'_>> = Vec::new();
        if all_same {
            if first_layout != new_layout || needs_same_layout_sync {
                barriers.push(make_image_barrier2(
                    obj.image,
                    obj.aspect_mask,
                    is_depth,
                    first_layout,
                    new_layout,
                    base_mip,
                    end_mip - base_mip,
                    base_layer,
                    end_layer - base_layer,
                ));
            }
        } else {
            for m in base_mip..end_mip {
                for l in base_layer..end_layer {
                    let old_l = obj.layout_at(m, l);
                    if old_l != new_layout || needs_same_layout_sync {
                        barriers.push(make_image_barrier2(
                            obj.image,
                            obj.aspect_mask,
                            is_depth,
                            old_l,
                            new_layout,
                            m,
                            1,
                            l,
                            1,
                        ));
                    }
                }
            }
        }

        for m in base_mip..end_mip {
            for l in base_layer..end_layer {
                let idx = obj.subresource_idx(m, l);
                obj.subresource_layouts[idx] = new_layout;
            }
        }

        if !barriers.is_empty() {
            let dep = vk::DependencyInfo::default().image_memory_barriers(&barriers);
            unsafe {
                self.core.device.cmd_pipeline_barrier2(cmd_buf, &dep);
            }
        }
        Ok(())
    }

    /// Emits a `vkCmdPipelineBarrier2` transition for a raw `vk::Image` (e.g. a swapchain `SurfaceFrame` image).
    #[allow(clippy::too_many_arguments)]
    pub fn cmd_transition_vk_image(
        &self,
        cmd_buf: vk::CommandBuffer,
        image: vk::Image,
        aspect_mask: vk::ImageAspectFlags,
        old_layout: vk::ImageLayout,
        new_layout: vk::ImageLayout,
        base_mip: u32,
        mip_count: u32,
        base_layer: u32,
        layer_count: u32,
    ) {
        let is_depth = aspect_mask.contains(vk::ImageAspectFlags::DEPTH);
        let barrier = [make_image_barrier2(
            image,
            aspect_mask,
            is_depth,
            old_layout,
            new_layout,
            base_mip,
            mip_count,
            base_layer,
            layer_count,
        )];
        let dep = vk::DependencyInfo::default().image_memory_barriers(&barrier);
        unsafe {
            self.core.device.cmd_pipeline_barrier2(cmd_buf, &dep);
        }
    }

    pub fn destroy_texture_deferred(&mut self, id: TextureId) -> Result<(), GpuError> {
        let meta = self.registry.release_texture(id)?;
        let ticket = meta.retirement_ticket(&self.ring);
        if let Some(obj) = self.textures.remove(&id.slot) {
            let core = Arc::clone(&self.core);
            self.ring.defer_retire_ticket(ticket, move || {
                obj.destroy_immediate(&core);
            });
        }
        Ok(())
    }

    /// Creates a CPU-visible (`HOST_VISIBLE | HOST_COHERENT`) persistently mapped GPU buffer.
    pub fn create_buffer(
        &mut self,
        size_bytes: usize,
        usage: BufferUsage,
    ) -> Result<BufferId, GpuError> {
        self.create_buffer_impl(size_bytes, usage, false)
    }

    /// Creates a GPU-private (`DEVICE_LOCAL`) buffer for static/dynamic 3D mesh streams & indices (§4.1).
    pub fn create_buffer_private(
        &mut self,
        size_bytes: usize,
        usage: BufferUsage,
    ) -> Result<BufferId, GpuError> {
        self.create_buffer_impl(size_bytes, usage, true)
    }

    fn create_buffer_impl(
        &mut self,
        size_bytes: usize,
        usage: BufferUsage,
        is_private: bool,
    ) -> Result<BufferId, GpuError> {
        self.check_operational()?;
        let id = self.registry.allocate_buffer(size_bytes, usage)?;
        let aligned = size_bytes.max(16) as u64;

        let mut vk_usage = to_vk_buffer_usage(usage);
        if vk_usage.is_empty() {
            vk_usage = vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
        }

        let buf_info = vk::BufferCreateInfo::default()
            .size(aligned)
            .usage(vk_usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = match unsafe { self.core.device.create_buffer(&buf_info, None) } {
            Ok(b) => b,
            Err(e) => {
                let _ = self.registry.release_buffer(id);
                return Err(GpuError::Backend(format!("vkCreateBuffer failed: {e}")));
            }
        };

        let mem_reqs = unsafe { self.core.device.get_buffer_memory_requirements(buffer) };
        let mem_type_idx = if is_private {
            self.core
                .find_memory_type(
                    mem_reqs.memory_type_bits,
                    vk::MemoryPropertyFlags::DEVICE_LOCAL,
                    vk::MemoryPropertyFlags::empty(),
                )
                .or_else(|| {
                    self.core.find_memory_type(
                        mem_reqs.memory_type_bits,
                        vk::MemoryPropertyFlags::empty(),
                        vk::MemoryPropertyFlags::empty(),
                    )
                })
        } else {
            self.core.find_memory_type(
                mem_reqs.memory_type_bits,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )
        };

        let Some(memory_type_index) = mem_type_idx else {
            unsafe { self.core.device.destroy_buffer(buffer, None) };
            let _ = self.registry.release_buffer(id);
            return Err(GpuError::Backend(
                "no compatible Vulkan memory type for buffer".into(),
            ));
        };

        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(mem_reqs.size)
            .memory_type_index(memory_type_index);
        let memory = match unsafe { self.core.device.allocate_memory(&alloc_info, None) } {
            Ok(m) => m,
            Err(e) => {
                unsafe { self.core.device.destroy_buffer(buffer, None) };
                let _ = self.registry.release_buffer(id);
                return Err(GpuError::Backend(format!(
                    "vkAllocateMemory(buffer) failed: {e}"
                )));
            }
        };
        self.core.track_alloc(mem_reqs.size);

        if let Err(e) = unsafe { self.core.device.bind_buffer_memory(buffer, memory, 0) } {
            unsafe {
                self.core.device.destroy_buffer(buffer, None);
                self.core.device.free_memory(memory, None);
            }
            self.core.track_free(mem_reqs.size);
            let _ = self.registry.release_buffer(id);
            return Err(GpuError::Backend(format!("vkBindBufferMemory failed: {e}")));
        }

        let mapped_ptr = if !is_private {
            match unsafe {
                self.core
                    .device
                    .map_memory(memory, 0, aligned, vk::MemoryMapFlags::empty())
            } {
                Ok(ptr) => {
                    unsafe {
                        std::ptr::write_bytes(ptr as *mut u8, 0, aligned as usize);
                    }
                    NonNull::new(ptr as *mut u8)
                }
                Err(e) => {
                    unsafe {
                        self.core.device.destroy_buffer(buffer, None);
                        self.core.device.free_memory(memory, None);
                    }
                    self.core.track_free(mem_reqs.size);
                    let _ = self.registry.release_buffer(id);
                    return Err(GpuError::Backend(format!("vkMapMemory failed: {e}")));
                }
            }
        } else {
            None
        };

        self.buffers.insert(
            id.slot,
            VulkanBufferObject {
                buffer,
                memory,
                alloc_bytes: mem_reqs.size,
                logical_size_bytes: size_bytes,
                mapped_ptr,
                is_private,
            },
        );
        Ok(id)
    }

    /// Performs a direct CPU write to an idle host-visible buffer, rejecting writes
    /// when the buffer is private, referenced by an active encoded transaction, or in-flight on GPU.
    pub fn write_buffer(
        &mut self,
        id: BufferId,
        offset: usize,
        bytes: &[u8],
    ) -> Result<(), GpuError> {
        self.check_operational()?;
        self.registry.validate_buffer(id, BufferUsage::default())?;
        let obj = self.buffers.get(&id.slot).ok_or(GpuError::InvalidHandle {
            kind: "VkBuffer",
            slot: id.slot,
        })?;
        if obj.is_private {
            return Err(GpuError::Backend(
                "cannot CPU-write a DEVICE_LOCAL private buffer; use encode_buffer_upload".into(),
            ));
        }
        if !self.registry.is_buffer_idle(id, &self.ring) {
            return Err(GpuError::ResourceInUse {
                kind: "BufferId",
                slot: id.slot,
            });
        }
        let end = offset
            .checked_add(bytes.len())
            .ok_or_else(|| GpuError::Backend("write_buffer offset + len overflow".into()))?;
        if end > obj.logical_size_bytes {
            return Err(GpuError::Backend(format!(
                "write_buffer overflow: {} + {} > {}",
                offset,
                bytes.len(),
                obj.logical_size_bytes
            )));
        }
        if !bytes.is_empty() {
            let dst = obj
                .mapped_ptr
                .ok_or_else(|| GpuError::Backend("host-visible buffer lacks mapped pointer".into()))?
                .as_ptr();
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst.add(offset), bytes.len());
            }
        }
        Ok(())
    }

    /// Returns native Vulkan buffer metadata for `id` and marks `id` used in any active `FrameTransaction`.
    pub fn vk_buffer_info(&self, id: BufferId) -> Result<VkBufferInfo, GpuError> {
        self.registry.validate_buffer(id, BufferUsage::default())?;
        self.registry.record_buffer_access_in_ring(id, &self.ring);
        let obj = self.buffers.get(&id.slot).ok_or(GpuError::InvalidHandle {
            kind: "VkBuffer",
            slot: id.slot,
        })?;
        Ok(VkBufferInfo {
            buffer: obj.buffer,
            size_bytes: obj.logical_size_bytes,
            mapped_ptr: obj.mapped_ptr,
            is_private: obj.is_private,
        })
    }

    #[inline]
    pub fn vk_buffer(&self, id: BufferId) -> Result<vk::Buffer, GpuError> {
        Ok(self.vk_buffer_info(id)?.buffer)
    }

    pub fn destroy_buffer_deferred(&mut self, id: BufferId) -> Result<(), GpuError> {
        let meta = self.registry.release_buffer(id)?;
        let ticket = meta.retirement_ticket(&self.ring);
        if let Some(obj) = self.buffers.remove(&id.slot) {
            let core = Arc::clone(&self.core);
            self.ring.defer_retire_ticket(ticket, move || {
                obj.destroy_immediate(&core);
            });
        }
        Ok(())
    }

    /// Validates a slice of `ViewportSource` entries before composition against queue, ring, and external leases.
    pub fn validate_viewports(
        &mut self,
        viewports: &[ViewportSource],
        serial: SubmissionSerial,
    ) -> Result<(), GpuError> {
        for vp in viewports {
            self.registry.validate_viewport_source_in_ring(
                vp,
                self.queue_id,
                serial,
                &self.ring,
            )?;
        }
        Ok(())
    }
}

pub(super) fn to_vk_buffer_usage(usage: BufferUsage) -> vk::BufferUsageFlags {
    let mut flags = vk::BufferUsageFlags::empty();
    if usage.contains(BufferUsage::VERTEX) {
        flags |= vk::BufferUsageFlags::VERTEX_BUFFER;
    }
    if usage.contains(BufferUsage::INDEX) {
        flags |= vk::BufferUsageFlags::INDEX_BUFFER;
    }
    if usage.contains(BufferUsage::UNIFORM) {
        flags |= vk::BufferUsageFlags::UNIFORM_BUFFER;
    }
    if usage.contains(BufferUsage::STORAGE) {
        flags |= vk::BufferUsageFlags::STORAGE_BUFFER;
    }
    if usage.contains(BufferUsage::TRANSFER_SRC) || usage.contains(BufferUsage::STAGING) {
        flags |= vk::BufferUsageFlags::TRANSFER_SRC;
    }
    if usage.contains(BufferUsage::TRANSFER_DST) {
        flags |= vk::BufferUsageFlags::TRANSFER_DST;
    }
    flags
}

#[allow(clippy::too_many_arguments)]
pub(super) fn make_image_barrier2<'a>(
    image: vk::Image,
    aspect_mask: vk::ImageAspectFlags,
    is_depth: bool,
    old_layout: vk::ImageLayout,
    new_layout: vk::ImageLayout,
    base_mip: u32,
    level_count: u32,
    base_layer: u32,
    layer_count: u32,
) -> vk::ImageMemoryBarrier2<'a> {
    let (src_stage, src_access) = stage_and_access_for_layout(old_layout, is_depth, true);
    let (dst_stage, dst_access) = stage_and_access_for_layout(new_layout, is_depth, false);
    vk::ImageMemoryBarrier2::default()
        .src_stage_mask(src_stage)
        .src_access_mask(src_access)
        .dst_stage_mask(dst_stage)
        .dst_access_mask(dst_access)
        .old_layout(old_layout)
        .new_layout(new_layout)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask,
            base_mip_level: base_mip,
            level_count,
            base_array_layer: base_layer,
            layer_count,
        })
}

fn stage_and_access_for_layout(
    layout: vk::ImageLayout,
    is_depth: bool,
    is_src: bool,
) -> (vk::PipelineStageFlags2, vk::AccessFlags2) {
    match layout {
        vk::ImageLayout::UNDEFINED => (
            vk::PipelineStageFlags2::TOP_OF_PIPE,
            vk::AccessFlags2::NONE,
        ),
        vk::ImageLayout::TRANSFER_DST_OPTIMAL => (
            vk::PipelineStageFlags2::ALL_TRANSFER,
            vk::AccessFlags2::TRANSFER_WRITE,
        ),
        vk::ImageLayout::TRANSFER_SRC_OPTIMAL => (
            vk::PipelineStageFlags2::ALL_TRANSFER,
            vk::AccessFlags2::TRANSFER_READ,
        ),
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL => (
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            if is_src {
                vk::AccessFlags2::COLOR_ATTACHMENT_WRITE | vk::AccessFlags2::COLOR_ATTACHMENT_READ
            } else {
                vk::AccessFlags2::COLOR_ATTACHMENT_READ | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE
            },
        ),
        vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL => (
            vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
            vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ
                | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
        ),
        vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL => (
            vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS
                | vk::PipelineStageFlags2::FRAGMENT_SHADER
                | vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ | vk::AccessFlags2::SHADER_READ,
        ),
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL => {
            let mut stages = vk::PipelineStageFlags2::VERTEX_SHADER
                | vk::PipelineStageFlags2::FRAGMENT_SHADER
                | vk::PipelineStageFlags2::COMPUTE_SHADER;
            let mut access = vk::AccessFlags2::SHADER_SAMPLED_READ | vk::AccessFlags2::SHADER_READ;
            if is_depth {
                stages |= vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                    | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS;
                access |= vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ;
            }
            (stages, access)
        }
        vk::ImageLayout::GENERAL => (
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
        ),
        vk::ImageLayout::PRESENT_SRC_KHR => (
            vk::PipelineStageFlags2::BOTTOM_OF_PIPE,
            vk::AccessFlags2::NONE,
        ),
        _ => (
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
        ),
    }
}
