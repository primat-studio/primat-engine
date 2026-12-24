//! Typed renderer-neutral 3D scene contracts (§1, §2, §3, §5.1).
//!
//! All geometry streams separate genuine geometric normals/tangents from optional domain
//! channels (`SurfaceAttributes`, `FiberAttributes`). No opaque byte blobs or backend GPU types.

pub mod aabb;
pub mod delta;
pub mod environment;
pub mod mesh;

pub use aabb::Aabb3;
pub use delta::{PartDesc, SceneDelta3D};
pub use environment::{
    EnvironmentCreate, EnvironmentDesc, EnvironmentImageSource, LightDesc3D, SkyboxMode,
    decode_radiance_hdr_rgbe,
};
pub use mesh::{
    FiberAttributes, FiberLodProfile, IndexData, MeshCreate, MeshUpdate, SurfaceAttributes,
    VertexStreams,
};

/// Identifier of an isolated 3D scene.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct SceneId(pub u64);

impl SceneId {
    pub const PRIMARY: Self = Self(1);
}

/// Identifier of a shared GPU mesh buffer set (reused across Gallery, Editor viewports, and Previews).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct MeshId(pub u64);

/// Identifier of a renderable scene part referencing a `MeshId`, transform, and material.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct PartId(pub u64);

/// Identifier of a scene light source.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct LightId(pub u64);

/// Identifier of a material instance within a 3D scene / renderer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct MaterialId(pub u64);

/// Identifier of an IBL / skybox environment asset (§2, §5.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct EnvironmentId(pub u64);

impl EnvironmentId {
    pub const DEFAULT: Self = Self(1);
}
