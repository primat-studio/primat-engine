//! Renderer-neutral 3D scene, material, quality, view, and renderer contract (`primat-view3d`, §1, §2).
//!
//! Contains zero graphics-backend APIs.

pub mod material;
pub mod producer;
pub mod quality;
pub mod scene;
pub mod view;

// ---------------------------------------------------------------------------
// Clean typed v2 exports (§1, §2)
// ---------------------------------------------------------------------------

pub use material::{
    AreaCatchlightDesc, ChromophoreLayerDesc, ComposableTissueMaterialDesc,
    DielectricShellMaterialDesc, FiberMaterialDesc, LayeredSurfaceMaterialDesc,
    LocalizedTissueSpotDesc, MAX_LOCALIZED_TISSUE_SPOTS, MAX_TUBULAR_SEGMENTS, MaterialAlphaMode,
    MaterialDesc, MaterialSpecializationFlags, MineralizedWetSurfaceMaterialDesc,
    OpticalIrisZoneDesc, ReferenceSpaceDesc, RefractiveChamberMaterialDesc, StandardMaterialDesc,
    TissueRegionHighlightDesc, TissueSurfaceFeaturesDesc, TubularReliefNetworkDesc,
    TubularSegmentDesc, TubularSegmentInvariants, TubularSegmentKind, UnlitMaterialDesc,
    WetSurfaceMaterialDesc,
};
pub use primat_gpu::ProfilingLevel;
pub use producer::{CompletionEvent, Renderer3dContract, ViewportRenderer3d};
pub use quality::{AaMode, AoQualityMode, ShadowQualityMode, TonemapMode, ViewQuality};
pub use scene::{
    Aabb3, EnvironmentCreate, EnvironmentDesc, EnvironmentId, EnvironmentImageSource,
    FiberAttributes, FiberLodProfile, IndexData, LightDesc3D, LightId, MaterialId, MeshCreate,
    MeshId, MeshUpdate, PartDesc, PartId, SceneDelta3D, SceneId, SkyboxMode, SurfaceAttributes,
    VertexStreams, decode_radiance_hdr_rgbe,
};
pub use view::{
    CameraDesc, DebugViewMode, MAX_SLOTS_PER_VIEWPORT, PresentedView, ProjectionDesc,
    RequestViewResult, SlotState, ViewId, ViewRequest3D, ViewTimings, ViewportSlotRing,
};
