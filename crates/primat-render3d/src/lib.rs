//! PRI'MAT Cross-Backend 3D Renderer (`primat-render3d`: Native Metal 3.1 + Vulkan 1.4).
//!
//! General-purpose multi-scene, multi-view forward PBR + compositional biophysical 3D renderer
//! sharing `primat-gpu`'s single device, command queue, generational registry, and `FrameTransaction`.

pub mod abi;
pub mod environment;
pub mod lights;
pub mod materials;
pub mod mesh_cache;
pub mod plan;
pub mod quality;
pub mod scene_cache;
pub mod session;
pub mod targets;
pub mod view_cache;
pub mod view_state;

#[cfg(all(target_os = "macos", not(feature = "test-vulkan")))]
pub mod metal;

#[cfg(any(not(target_os = "macos"), feature = "test-vulkan"))]
pub mod vulkan;

pub use environment::{
    BakedEnvironmentRecord, DFG_LUT_SIZE, EnvironmentAssets, SKIN_SSS_LUT_SIZE,
    STUDIO_IBL_CUBE_SIZE, STUDIO_IBL_MIP_LEVELS, compute_ibl_checksum,
    compute_sh_from_cubemap_faces, compute_sh_from_equirectangular, compute_studio_sh_irradiance,
    eval_sh_irradiance_cpu, integrate_sh_irradiance, uniform_white_sh_irradiance,
};
pub use lights::{
    PackedSceneLights, ShadowMapJob, build_spot_shadow_matrix,
    build_stabilized_directional_shadow_matrix, cull_lights_for_part, orthographic_rh_reversed_z,
    pack_scene_lights, perspective_rh_reversed_z,
};
pub use materials::{MaterialSlot, MaterialTable};
pub use primat_view3d::MaterialSpecializationFlags;
pub use mesh_cache::{
    GpuMeshRecord, MeshCache, MeshIndexType, PackedMeshStreams, apply_mesh_update_in_place,
    pack_vertex_streams,
};
pub use plan::{
    FramePlan3d, FrustumPlanes, PlannedDrawItem, camera_reversed_z_view_proj,
    compute_normal_matrix, halton_23_ndc_jitter,
};
pub use primat_gpu::ProfilingLevel;
pub use quality::{
    AUX_TARGET_IDLE_RETIRE_FRAMES, DRS_ADAPTIVE_BUCKETS, TAA_CONVERGENCE_SAMPLES,
    effective_internal_extent, effective_msaa_samples, effective_shadow_map_size,
    gtao_slices_and_steps, requires_aux_prepass, requires_hiz_pyramid, requires_screen_ao_target,
    snap_drs_bucket,
};
pub use scene_cache::{CachedPart, SceneCache, SceneGpuBuffers, SceneShadowAtlas, SceneState};
pub use session::Renderer3dSession;
pub use targets::ViewGpuTargets;
pub use view_cache::{ViewCacheEntry, ViewCacheKey, ViewRenderDecision};

#[cfg(all(target_os = "macos", not(feature = "test-vulkan")))]
pub use metal::Renderer3d;

#[cfg(any(not(target_os = "macos"), feature = "test-vulkan"))]
pub use vulkan::Renderer3d;
