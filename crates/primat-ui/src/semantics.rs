use accesskit::{Action, Node, NodeId, Rect as AkRect, Role, TreeInfo, TreeUpdate};
use primat_gpu::Rect;

use crate::component::WidgetId;

/// Semantic node description exported into AccessKit (§6.2).
#[derive(Debug, Clone)]
pub struct SemanticNodeDesc {
    pub id: WidgetId,
    pub role: Role,
    pub label: String,
    pub bounds: Rect,
    pub value: Option<String>,
    pub numeric_value: Option<f64>,
    pub min_value: Option<f64>,
    pub max_value: Option<f64>,
    pub disabled: bool,
    pub actions: Vec<Action>,
}

/// Builds an incremental AccessKit `TreeUpdate` from stable `WidgetId`s (§6.2).
#[derive(Debug, Default)]
pub struct SemanticsTreeBuilder {
    pub window_title: String,
    pub window_bounds: Rect,
    pub nodes: Vec<SemanticNodeDesc>,
    pub focused: Option<WidgetId>,
}

impl SemanticsTreeBuilder {
    pub fn clear(&mut self, window_title: impl Into<String>, window_bounds: Rect) {
        self.window_title = window_title.into();
        self.window_bounds = window_bounds;
        self.nodes.clear();
    }

    pub fn push(&mut self, desc: SemanticNodeDesc) {
        self.nodes.push(desc);
    }

    pub fn build_tree_update(&self, scale_factor: f64) -> TreeUpdate {
        let root_id = WidgetId::ROOT.accesskit_id();
        let mut root = Node::new(Role::Window);
        root.set_label(self.window_title.clone());
        root.set_bounds(to_ak_rect(self.window_bounds, scale_factor));

        let mut child_ids = Vec::with_capacity(self.nodes.len());
        let mut out_nodes: Vec<(NodeId, Node)> = Vec::with_capacity(self.nodes.len() + 1);

        for desc in &self.nodes {
            let nid = desc.id.accesskit_id();
            child_ids.push(nid);
            let mut node = Node::new(desc.role);
            node.set_label(desc.label.clone());
            node.set_bounds(to_ak_rect(desc.bounds, scale_factor));
            if let Some(ref v) = desc.value {
                node.set_value(v.clone());
            }
            if let Some(nv) = desc.numeric_value {
                node.set_numeric_value(nv);
            }
            if let Some(min_v) = desc.min_value {
                node.set_min_numeric_value(min_v);
            }
            if let Some(max_v) = desc.max_value {
                node.set_max_numeric_value(max_v);
            }
            if desc.disabled {
                node.set_disabled();
            }
            for &act in &desc.actions {
                node.add_action(act);
            }
            out_nodes.push((nid, node));
        }

        root.set_children(child_ids);
        out_nodes.insert(0, (root_id, root));

        let focus = self
            .focused
            .map(|w| w.accesskit_id())
            .unwrap_or(root_id);

        TreeUpdate {
            nodes: out_nodes,
            tree: Some(TreeInfo::new(root_id)),
            tree_id: accesskit::TreeId::ROOT,
            focus,
        }
    }
}

fn to_ak_rect(r: Rect, scale: f64) -> AkRect {
    AkRect {
        x0: r.x as f64 * scale,
        y0: r.y as f64 * scale,
        x1: (r.x + r.width) as f64 * scale,
        y1: (r.y + r.height) as f64 * scale,
    }
}
