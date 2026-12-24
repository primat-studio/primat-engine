//! Renderable scene part instances (`PartDesc`) and incremental scene deltas (`SceneDelta3D`, §2, §3, §5.1).

use glam::Mat4;

use crate::material::MaterialDesc;

use super::{
    EnvironmentCreate, EnvironmentDesc, EnvironmentId, LightDesc3D, LightId, MaterialId,
    MeshCreate, MeshId, MeshUpdate, PartId, SceneId,
};

/// Renderable scene instance referencing a shared `MeshId` and `MaterialId` (§2, §5.1).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PartDesc {
    pub part_id: PartId,
    pub mesh_id: MeshId,
    pub material_id: MaterialId,
    pub world_transform: Mat4,
    /// Previous frame's world transform for TAA motion vectors (§2, §5.5).
    pub prev_world_transform: Option<Mat4>,
    pub visible: bool,
    pub cast_shadows: bool,
    pub receive_shadows: bool,
    pub double_sided: bool,
    pub layer_mask: u8,
    /// Explicit draw-order tie-breaker bias (e.g. eye tearline / cornea layering, §5.5).
    pub sort_bias: i8,
    /// Opaque caller-defined picking tag preserved without coupling renderer to Studio domain IDs.
    pub picking_tag: u64,
}

impl Default for PartDesc {
    fn default() -> Self {
        Self {
            part_id: PartId::default(),
            mesh_id: MeshId::default(),
            material_id: MaterialId::default(),
            world_transform: Mat4::IDENTITY,
            prev_world_transform: None,
            visible: true,
            cast_shadows: true,
            receive_shadows: true,
            double_sided: false,
            layer_mask: 0xFF,
            sort_bias: 0,
            picking_tag: 0,
        }
    }
}

/// Incremental strongly typed scene delta delivered to `Renderer3dContract` (§2, §3).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SceneDelta3D {
    pub scene_id: SceneId,
    pub scene_revision: u64,
    pub upsert_environments: Vec<EnvironmentCreate>,
    pub remove_environments: Vec<EnvironmentId>,
    pub environment: Option<EnvironmentDesc>,
    pub create_meshes: Vec<MeshCreate>,
    pub update_meshes: Vec<MeshUpdate>,
    pub remove_meshes: Vec<MeshId>,
    pub upsert_materials: Vec<(MaterialId, MaterialDesc)>,
    pub remove_materials: Vec<MaterialId>,
    pub upsert_parts: Vec<PartDesc>,
    pub remove_parts: Vec<PartId>,
    pub upsert_lights: Vec<(LightId, LightDesc3D)>,
    pub remove_lights: Vec<LightId>,
    pub clear_scene: bool,
}

impl SceneDelta3D {
    pub fn new(scene_id: SceneId, scene_revision: u64) -> Self {
        Self {
            scene_id,
            scene_revision,
            ..Default::default()
        }
    }

    pub fn is_empty(&self) -> bool {
        !self.clear_scene
            && self.upsert_environments.is_empty()
            && self.remove_environments.is_empty()
            && self.environment.is_none()
            && self.create_meshes.is_empty()
            && self.update_meshes.is_empty()
            && self.remove_meshes.is_empty()
            && self.upsert_materials.is_empty()
            && self.remove_materials.is_empty()
            && self.upsert_parts.is_empty()
            && self.remove_parts.is_empty()
            && self.upsert_lights.is_empty()
            && self.remove_lights.is_empty()
    }
}
