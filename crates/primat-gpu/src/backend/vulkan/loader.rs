use std::ffi::{CStr, c_char};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use ash::vk;

use crate::resource::{DeviceId, GpuError};

const PORTABILITY_SUBSET_EXT: &CStr = c"VK_KHR_portability_subset";
const VK_API_VERSION_1_4: u32 = vk::make_api_version(0, 1, 4, 0);

/// Shared reference-counted Vulkan core handles (`Entry`, `Instance`, `Device`, and dynamic library)
/// kept alive until all deferred resource retirements and worker threads have finished.
pub(crate) struct VulkanDeviceCore {
    pub(crate) _lib: Option<Arc<libloading::Library>>,
    pub(crate) entry: ash::Entry,
    pub(crate) instance: ash::Instance,
    pub(crate) physical_device: vk::PhysicalDevice,
    pub(crate) device: ash::Device,
    pub(crate) surface_loader: ash::khr::surface::Instance,
    pub(crate) swapchain_loader: Option<ash::khr::swapchain::Device>,
    pub(crate) graphics_queue: vk::Queue,
    pub(crate) graphics_queue_family: u32,
    pub(crate) device_id: DeviceId,
    pub(crate) device_name: String,
    pub(crate) unified_memory: bool,
    pub(crate) max_texture_dim: u32,
    pub(crate) supports_msaa_4x: bool,
    pub(crate) supports_anisotropy: bool,
    pub(crate) max_sampler_anisotropy: f32,
    pub(crate) min_ubo_alignment: usize,
    pub(crate) max_push_constants_size: u32,
    pub(crate) timestamp_period_ns: f32,
    pub(crate) timestamp_valid_bits: u32,
    pub(crate) timestamp_compute_and_graphics: bool,
    pub(crate) mem_props: vk::PhysicalDeviceMemoryProperties,
    pub(crate) device_local_heap_bytes: u64,
    pub(crate) allocated_bytes: AtomicU64,
}

impl Drop for VulkanDeviceCore {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

impl VulkanDeviceCore {
    pub(crate) fn load_system_default() -> Result<Arc<Self>, GpuError> {
        ensure_macos_kosmickrisp_env();

        let (lib, entry) = load_vulkan_entry()?;
        let instance_version = unsafe { entry.try_enumerate_instance_version() }
            .map_err(|e| GpuError::Backend(format!("vkEnumerateInstanceVersion failed: {e}")))?
            .unwrap_or(vk::API_VERSION_1_0);
        if instance_version < vk::API_VERSION_1_3 {
            return Err(GpuError::UnsupportedBackend(format!(
                "Vulkan 1.3+ loader required, found {}.{}.{}",
                vk::api_version_major(instance_version),
                vk::api_version_minor(instance_version),
                vk::api_version_patch(instance_version)
            )));
        }
        let target_api_version = if instance_version >= VK_API_VERSION_1_4 {
            VK_API_VERSION_1_4
        } else {
            vk::API_VERSION_1_3
        };

        let instance = create_vulkan_instance(&entry, target_api_version)?;
        let surface_loader = ash::khr::surface::Instance::new(&entry, &instance);

        let (physical_device, queue_family, has_swapchain, has_portability_subset) =
            match select_physical_device(&instance) {
                Ok(sel) => sel,
                Err(err) => {
                    unsafe { instance.destroy_instance(None) };
                    return Err(err);
                }
            };

        let props = unsafe { instance.get_physical_device_properties(physical_device) };
        let mem_props = unsafe { instance.get_physical_device_memory_properties(physical_device) };
        let queue_props =
            unsafe { instance.get_physical_device_queue_family_properties(physical_device) };
        let timestamp_valid_bits = queue_props
            .get(queue_family as usize)
            .map(|q| q.timestamp_valid_bits)
            .unwrap_or(0);

        let mut supported_v13 = vk::PhysicalDeviceVulkan13Features::default();
        let sup10 = {
            let mut supported_features2 =
                vk::PhysicalDeviceFeatures2::default().push_next(&mut supported_v13);
            unsafe {
                instance.get_physical_device_features2(physical_device, &mut supported_features2);
            }
            supported_features2.features
        };
        if supported_v13.dynamic_rendering != vk::TRUE || supported_v13.synchronization2 != vk::TRUE
        {
            unsafe { instance.destroy_instance(None) };
            return Err(GpuError::UnsupportedBackend(
                "selected Vulkan device lacks required Vulkan 1.3 dynamicRendering or synchronization2"
                    .into(),
            ));
        }
        let enabled_10 = vk::PhysicalDeviceFeatures::default()
            .independent_blend(sup10.independent_blend == vk::TRUE)
            .sample_rate_shading(sup10.sample_rate_shading == vk::TRUE)
            .sampler_anisotropy(sup10.sampler_anisotropy == vk::TRUE)
            .image_cube_array(sup10.image_cube_array == vk::TRUE)
            .fill_mode_non_solid(sup10.fill_mode_non_solid == vk::TRUE)
            .large_points(sup10.large_points == vk::TRUE);

        let mut enabled_v13 = vk::PhysicalDeviceVulkan13Features::default()
            .dynamic_rendering(true)
            .synchronization2(true);

        let mut device_exts: Vec<*const c_char> = Vec::new();
        if has_swapchain {
            device_exts.push(ash::khr::swapchain::NAME.as_ptr());
        }
        if has_portability_subset {
            device_exts.push(PORTABILITY_SUBSET_EXT.as_ptr());
        }

        let priorities = [1.0f32];
        let queue_infos = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family)
            .queue_priorities(&priorities)];

        let device_create_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_infos)
            .enabled_extension_names(&device_exts)
            .enabled_features(&enabled_10)
            .push_next(&mut enabled_v13);

        let device = match unsafe {
            instance.create_device(physical_device, &device_create_info, None)
        } {
            Ok(d) => d,
            Err(e) => {
                unsafe { instance.destroy_instance(None) };
                return Err(GpuError::Backend(format!("vkCreateDevice failed: {e}")));
            }
        };

        let graphics_queue = unsafe { device.get_device_queue(queue_family, 0) };
        let swapchain_loader =
            has_swapchain.then(|| ash::khr::swapchain::Device::new(&instance, &device));

        let device_name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        let device_id = derive_device_id(&props);

        let mut device_local_heap_bytes = 0u64;
        for heap in &mem_props.memory_heaps[..mem_props.memory_heap_count as usize] {
            if heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) {
                device_local_heap_bytes = device_local_heap_bytes.saturating_add(heap.size);
            }
        }
        let all_local_host_visible = (0..(mem_props.memory_type_count as usize))
            .filter(|&i| {
                mem_props.memory_types[i]
                    .property_flags
                    .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
            })
            .all(|i| {
                mem_props.memory_types[i]
                    .property_flags
                    .contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
            });
        let unified_memory =
            props.device_type == vk::PhysicalDeviceType::INTEGRATED_GPU || all_local_host_visible;

        let color_samples = props.limits.framebuffer_color_sample_counts;
        let depth_samples = props.limits.framebuffer_depth_sample_counts;
        let supports_msaa_4x = (color_samples & depth_samples).contains(vk::SampleCountFlags::TYPE_4);

        Ok(Arc::new(Self {
            _lib: lib,
            entry,
            instance,
            physical_device,
            device,
            surface_loader,
            swapchain_loader,
            graphics_queue,
            graphics_queue_family: queue_family,
            device_id,
            device_name,
            unified_memory,
            max_texture_dim: props.limits.max_image_dimension2_d,
            supports_msaa_4x,
            supports_anisotropy: sup10.sampler_anisotropy == vk::TRUE,
            max_sampler_anisotropy: props.limits.max_sampler_anisotropy,
            min_ubo_alignment: (props.limits.min_uniform_buffer_offset_alignment as usize).max(1),
            max_push_constants_size: props.limits.max_push_constants_size,
            timestamp_period_ns: props.limits.timestamp_period,
            timestamp_valid_bits,
            timestamp_compute_and_graphics: props.limits.timestamp_compute_and_graphics == vk::TRUE,
            mem_props,
            device_local_heap_bytes,
            allocated_bytes: AtomicU64::new(0),
        }))
    }

    pub(crate) fn find_memory_type(
        &self,
        type_bits: u32,
        required: vk::MemoryPropertyFlags,
        preferred: vk::MemoryPropertyFlags,
    ) -> Option<u32> {
        let count = self.mem_props.memory_type_count as usize;
        let memory_types = &self.mem_props.memory_types[..count];
        if !preferred.is_empty() {
            let full = required | preferred;
            for (idx, memory_type) in memory_types.iter().enumerate() {
                if (type_bits & (1u32 << idx)) != 0
                    && memory_type
                        .property_flags
                        .contains(full)
                {
                    return Some(idx as u32);
                }
            }
        }
        for (idx, memory_type) in memory_types.iter().enumerate() {
            if (type_bits & (1u32 << idx)) != 0
                && memory_type
                    .property_flags
                    .contains(required)
            {
                return Some(idx as u32);
            }
        }
        None
    }

    #[inline]
    pub(crate) fn track_alloc(&self, bytes: u64) {
        self.allocated_bytes.fetch_add(bytes, Ordering::Relaxed);
    }

    #[inline]
    pub(crate) fn track_free(&self, bytes: u64) {
        self.allocated_bytes.fetch_sub(bytes, Ordering::Relaxed);
    }

    #[inline]
    pub(crate) fn live_allocated_bytes(&self) -> u64 {
        self.allocated_bytes.load(Ordering::Relaxed)
    }
}

fn ensure_macos_kosmickrisp_env() {
    #[cfg(target_os = "macos")]
    {
        use std::{path::Path, sync::Once};
        static INIT_KOSMICKRISP: Once = Once::new();
        INIT_KOSMICKRISP.call_once(|| {
            if std::env::var_os("VK_DRIVER_FILES").is_none()
                && std::env::var_os("VK_ICD_FILENAMES").is_none()
            {
                let icd = Path::new("/usr/local/share/vulkan/icd.d/libkosmickrisp_icd.json");
                if icd.exists() {
                    // Safe inside one-time initialization before loading libvulkan when env vars are unset.
                    unsafe {
                        std::env::set_var("VK_DRIVER_FILES", icd);
                    }
                }
            }
        });
    }
}

fn load_vulkan_entry() -> Result<(Option<Arc<libloading::Library>>, ash::Entry), GpuError> {
    if let Ok(entry) = unsafe { ash::Entry::load() } {
        return Ok((None, entry));
    }

    let mut candidates: Vec<PathBuf> = Vec::new();
    #[cfg(target_os = "macos")]
    {
        candidates.push(PathBuf::from("/usr/local/lib/libvulkan.1.dylib"));
        candidates.push(PathBuf::from("/opt/homebrew/lib/libvulkan.1.dylib"));
        if let Some(sdk) = std::env::var_os("VULKAN_SDK") {
            let sdk_path = PathBuf::from(sdk);
            candidates.push(sdk_path.join("lib/libvulkan.1.dylib"));
            candidates.push(sdk_path.join("macOS/lib/libvulkan.1.dylib"));
        }
    }
    #[cfg(target_os = "windows")]
    {
        candidates.push(PathBuf::from("vulkan-1.dll"));
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        candidates.push(PathBuf::from("libvulkan.so.1"));
        candidates.push(PathBuf::from("libvulkan.so"));
        if let Some(sdk) = std::env::var_os("VULKAN_SDK") {
            candidates.push(PathBuf::from(sdk).join("lib/libvulkan.so.1"));
        }
    }

    let mut last_err = String::from("no candidate Vulkan loader paths succeeded");
    for path in candidates {
        match unsafe { libloading::Library::new(&path) } {
            Ok(lib) => {
                let sym_res: Result<libloading::Symbol<vk::PFN_vkGetInstanceProcAddr>, _> =
                    unsafe { lib.get(b"vkGetInstanceProcAddr\0") };
                match sym_res {
                    Ok(sym) => {
                        let static_fn = ash::StaticFn {
                            get_instance_proc_addr: *sym,
                        };
                        let entry = unsafe { ash::Entry::from_static_fn(static_fn) };
                        return Ok((Some(Arc::new(lib)), entry));
                    }
                    Err(e) => {
                        last_err = format!(
                            "missing vkGetInstanceProcAddr in {}: {e}",
                            path.display()
                        );
                    }
                }
            }
            Err(e) => {
                last_err = format!("{}: {e}", path.display());
            }
        }
    }

    Err(GpuError::UnsupportedBackend(format!(
        "failed dynamically loading Vulkan loader: {last_err}"
    )))
}

fn create_vulkan_instance(
    entry: &ash::Entry,
    api_version: u32,
) -> Result<ash::Instance, GpuError> {
    let available = unsafe { entry.enumerate_instance_extension_properties(None) }
        .map_err(|e| GpuError::Backend(format!("vkEnumerateInstanceExtensionProperties: {e}")))?;

    let has_ext = |target: &CStr| -> bool {
        available
            .iter()
            .any(|p| unsafe { CStr::from_ptr(p.extension_name.as_ptr()) } == target)
    };

    let mut enabled_exts: Vec<*const c_char> = Vec::new();
    let mut flags = vk::InstanceCreateFlags::empty();

    if has_ext(ash::khr::surface::NAME) {
        enabled_exts.push(ash::khr::surface::NAME.as_ptr());
    }
    if has_ext(ash::khr::portability_enumeration::NAME) {
        enabled_exts.push(ash::khr::portability_enumeration::NAME.as_ptr());
        flags |= vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR;
    }

    #[cfg(target_os = "macos")]
    if has_ext(ash::ext::metal_surface::NAME) {
        enabled_exts.push(ash::ext::metal_surface::NAME.as_ptr());
    }

    #[cfg(target_os = "windows")]
    if has_ext(ash::khr::win32_surface::NAME) {
        enabled_exts.push(ash::khr::win32_surface::NAME.as_ptr());
    }

    #[cfg(all(unix, not(target_os = "macos")))]
    {
        if has_ext(ash::khr::wayland_surface::NAME) {
            enabled_exts.push(ash::khr::wayland_surface::NAME.as_ptr());
        }
        if has_ext(ash::khr::xlib_surface::NAME) {
            enabled_exts.push(ash::khr::xlib_surface::NAME.as_ptr());
        }
        if has_ext(ash::khr::xcb_surface::NAME) {
            enabled_exts.push(ash::khr::xcb_surface::NAME.as_ptr());
        }
    }

    let app_info = vk::ApplicationInfo::default()
        .application_name(c"PRI'MAT Engine")
        .application_version(vk::make_api_version(0, 0, 1, 0))
        .engine_name(c"PRI'MAT")
        .engine_version(vk::make_api_version(0, 0, 1, 0))
        .api_version(api_version);

    let create_info = vk::InstanceCreateInfo::default()
        .flags(flags)
        .application_info(&app_info)
        .enabled_extension_names(&enabled_exts);

    unsafe { entry.create_instance(&create_info, None) }
        .map_err(|e| GpuError::Backend(format!("vkCreateInstance failed: {e}")))
}

fn select_physical_device(
    instance: &ash::Instance,
) -> Result<(vk::PhysicalDevice, u32, bool, bool), GpuError> {
    let devices = unsafe { instance.enumerate_physical_devices() }
        .map_err(|e| GpuError::Backend(format!("vkEnumeratePhysicalDevices failed: {e}")))?;
    if devices.is_empty() {
        return Err(GpuError::UnsupportedBackend(
            "no Vulkan physical devices found".into(),
        ));
    }

    let mut best: Option<(i32, vk::PhysicalDevice, u32, bool, bool)> = None;
    for pd in devices {
        let props = unsafe { instance.get_physical_device_properties(pd) };
        if props.api_version < vk::API_VERSION_1_3 {
            continue;
        }
        let mut v13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut feat2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut v13);
        unsafe { instance.get_physical_device_features2(pd, &mut feat2) };
        if v13.dynamic_rendering != vk::TRUE || v13.synchronization2 != vk::TRUE {
            continue;
        }

        let qfamilies = unsafe { instance.get_physical_device_queue_family_properties(pd) };
        let Some((qf_idx, _)) = qfamilies.iter().enumerate().find(|(_, q)| {
            q.queue_count > 0
                && q.queue_flags
                    .contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
        }) else {
            continue;
        };

        let dev_exts = unsafe { instance.enumerate_device_extension_properties(pd) }
            .unwrap_or_default();
        let has_dev_ext = |target: &CStr| -> bool {
            dev_exts
                .iter()
                .any(|p| unsafe { CStr::from_ptr(p.extension_name.as_ptr()) } == target)
        };
        let has_swapchain = has_dev_ext(ash::khr::swapchain::NAME);
        let has_portability = has_dev_ext(PORTABILITY_SUBSET_EXT);

        let mut score = match props.device_type {
            vk::PhysicalDeviceType::DISCRETE_GPU => 1000,
            vk::PhysicalDeviceType::INTEGRATED_GPU => 500,
            vk::PhysicalDeviceType::VIRTUAL_GPU => 200,
            vk::PhysicalDeviceType::CPU => 50,
            _ => 10,
        };
        if has_swapchain {
            score += 100;
        }
        if best.is_none_or(|(best_score, ..)| score > best_score) {
            best = Some((score, pd, qf_idx as u32, has_swapchain, has_portability));
        }
    }

    best.map(|(_, pd, qf, sw, port)| (pd, qf, sw, port))
        .ok_or_else(|| {
            GpuError::UnsupportedBackend(
                "no Vulkan 1.3+ graphics+compute physical device with dynamicRendering & synchronization2"
                    .into(),
            )
        })
}

fn derive_device_id(props: &vk::PhysicalDeviceProperties) -> DeviceId {
    let mut hash: u64 = 0xcbf29ce484222325;
    for b in props.vendor_id.to_le_bytes() {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    for b in props.device_id.to_le_bytes() {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    for &b in &props.pipeline_cache_uuid {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    DeviceId(hash.max(1))
}
