mod compile;

use primat_gpu::{
    Extent2D, FrameSlotRing, ResourceRegistry, SubmissionSerial, TextureViewId, TransactionId,
    ViewportSource, clamp_scale_factor_f32,
};

use crate::analytic::GradientLutCache;
use crate::assets::SpriteSheetId;
use crate::paint::{
    AnalyticInstance, PaintChunk, PathPaintUniforms, PathVertex, PhysicalScissor,
};
use crate::path::PathTessellationCache;
use crate::text::{AtlasDirtyUpload, PositionedGlyph, TextEngine};

/// Source texture binding for a batched draw call.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TextureSourceBinding {
    None,
    GlyphMaskAtlas,
    GlyphColorAtlas,
    SpriteSheet(SpriteSheetId),
    ExternalOrImage(TextureViewId),
    OffscreenLayer(usize),
}

/// Ordered GPU draw batch emitted by the 2D batch compiler (§5.1: adjacent ops merge into one draw call).
#[derive(Debug, Clone)]
pub enum Render2dBatch {
    Analytic {
        scissor: PhysicalScissor,
        source: TextureSourceBinding,
        instance_range: std::ops::Range<usize>,
    },
    PathTriangles {
        scissor: PhysicalScissor,
        clip_rect_px: [f32; 4],
        clip_radii_px: [f32; 4],
        paint_uniforms: PathPaintUniforms,
        vertex_range: std::ops::Range<usize>,
        index_range: std::ops::Range<usize>,
    },
}

/// Returns `true` if `batches` contain any non-empty tessellated path geometry or rounded path clips
/// requiring 4x MSAA rasterization + resolve.
#[inline]
pub(crate) fn pass_needs_msaa4(batches: &[Render2dBatch]) -> bool {
    batches.iter().any(|b| {
        matches!(
            b,
            Render2dBatch::PathTriangles { index_range, .. } if !index_range.is_empty()
        )
    })
}

/// Offscreen isolated (and optionally Gaussian-blurred) layer pass emitted in bottom-up dependency order.
#[derive(Debug, Clone)]
pub struct CompiledLayerPass {
    pub layer_index: usize,
    pub origin_px: [f32; 2],
    pub extent_px: Extent2D,
    pub blur_sigma_px: f32,
    pub batches: Vec<Render2dBatch>,
}

/// Complete compiled CPU draw list ready for Metal/Vulkan execution or RecordingBackend inspection.
#[derive(Debug, Default)]
pub struct CompiledRender2dFrame {
    pub extent_px: Extent2D,
    pub scale_factor: f32,
    pub analytic_instances: Vec<AnalyticInstance>,
    pub path_vertices: Vec<PathVertex>,
    pub path_indices: Vec<u32>,
    /// Packed pairs of `(clip_rect_px, clip_radii_px)` for nested rounded/fractional clip chains.
    pub clip_chain_data: Vec<[f32; 4]>,
    /// Isolated / blurred `PushLayer` passes ordered bottom-up before the root `batches`.
    pub offscreen_layers: Vec<CompiledLayerPass>,
    pub batches: Vec<Render2dBatch>,
    pub atlas_uploads: Vec<AtlasDirtyUpload>,
    pub gradient_lut_uploads: Vec<(u32, Vec<u8>)>,
    pub sampled_viewports: Vec<ViewportSource>,
}

impl CompiledRender2dFrame {
    pub fn clear(&mut self) {
        self.analytic_instances.clear();
        self.path_vertices.clear();
        self.path_indices.clear();
        self.clip_chain_data.clear();
        self.offscreen_layers.clear();
        self.batches.clear();
        self.atlas_uploads.clear();
        self.gradient_lut_uploads.clear();
        self.sampled_viewports.clear();
    }

    pub fn draw_call_count(&self) -> u32 {
        let mut total = self.batches.len() as u32;
        for layer in &self.offscreen_layers {
            total = total.saturating_add(layer.batches.len() as u32);
            if layer.blur_sigma_px > 0.0 {
                total = total.saturating_add(2);
            }
        }
        total
    }
}

#[derive(Debug, Clone)]
struct ClipFrame {
    scissor: PhysicalScissor,
    analytic_clips: Vec<([f32; 4], [f32; 4])>,
    chain_tail: (u32, u32),
}

impl ClipFrame {
    fn root(extent_px: Extent2D) -> Self {
        Self {
            scissor: PhysicalScissor::full(extent_px),
            analytic_clips: Vec::new(),
            chain_tail: (0, 0),
        }
    }

    #[inline]
    fn primary_and_chain(&self) -> (PhysicalScissor, [f32; 4], [f32; 4], u32, u32) {
        if let Some(&(cr, rad)) = self.analytic_clips.first() {
            (
                self.scissor,
                cr,
                rad,
                self.chain_tail.0,
                self.chain_tail.1,
            )
        } else {
            (self.scissor, [0.0; 4], [0.0; 4], 0, 0)
        }
    }
}

struct ActiveTargetState {
    origin_px: [f32; 2],
    extent_px: Extent2D,
    opacity: f32,
    blur_sigma_px: f32,
    culled: bool,
    clip_stack: Vec<ClipFrame>,
    batches: Vec<Render2dBatch>,
}

impl ActiveTargetState {
    fn root(extent_px: Extent2D) -> Self {
        Self {
            origin_px: [0.0, 0.0],
            extent_px,
            opacity: 1.0,
            blur_sigma_px: 0.0,
            culled: false,
            clip_stack: vec![ClipFrame::root(extent_px)],
            batches: Vec::with_capacity(16),
        }
    }
}

/// Graphics-API-agnostic 2D scene compiler owning text shaping/glyph atlases, path tessellation cache,
/// and gradient LUT cache (reusable across frames with zero heap churn on steady-state redraws!).
pub struct Render2dCompiler {
    pub text: TextEngine,
    pub paths: PathTessellationCache,
    pub gradients: GradientLutCache,
    target_stack: Vec<ActiveTargetState>,
    glyph_scratch: Vec<PositionedGlyph>,
}

impl Default for Render2dCompiler {
    fn default() -> Self {
        Self::new()
    }
}

impl Render2dCompiler {
    pub fn new() -> Self {
        Self {
            text: TextEngine::new(),
            paths: PathTessellationCache::default(),
            gradients: GradientLutCache::default(),
            target_stack: Vec::with_capacity(8),
            glyph_scratch: Vec::with_capacity(64),
        }
    }

    /// Reconciles pending glyph/gradient uploads against `ring`, compiles `chunks` into `out`
    /// with optional `ResourceRegistry` inspection for `CompositeViewport` `ColorEncoding`,
    /// and collects staged `Pending` uploads without consuming them.
    #[allow(clippy::too_many_arguments)]
    pub fn compile_chunks_with_device_ring(
        &mut self,
        chunks: &[PaintChunk],
        extent_px: Extent2D,
        scale_factor: f32,
        current_serial: SubmissionSerial,
        ring: &FrameSlotRing,
        registry: Option<&ResourceRegistry>,
        out: &mut CompiledRender2dFrame,
    ) {
        self.text.reconcile_with_ring(ring);
        self.gradients.reconcile_with_ring(ring);

        let active_tx = ring.active_reservation().map(|r| (r.tx_id, r.serial));
        let completed_serial = ring.completed_serial();
        self.compile_chunks_inner(
            chunks,
            extent_px,
            scale_factor,
            active_tx,
            current_serial,
            completed_serial,
            registry,
            out,
        );
        if !extent_px.is_empty() {
            out.atlas_uploads = self.text.collect_pending_uploads();
            out.gradient_lut_uploads = self.gradients.collect_pending_uploads();
        }
    }

    pub fn compile_chunks_with_ring(
        &mut self,
        chunks: &[PaintChunk],
        extent_px: Extent2D,
        scale_factor: f32,
        current_serial: SubmissionSerial,
        ring: &FrameSlotRing,
        out: &mut CompiledRender2dFrame,
    ) {
        self.compile_chunks_with_device_ring(
            chunks,
            extent_px,
            scale_factor,
            current_serial,
            ring,
            None,
            out,
        );
    }

    pub fn mark_uploads_encoded(&mut self, tx_id: TransactionId, serial: SubmissionSerial) {
        self.text.mark_uploads_encoded(tx_id, serial);
        self.gradients.mark_uploads_encoded(tx_id, serial);
    }

    pub fn reset_caches(&mut self) {
        self.text.reset();
        self.gradients.reset();
    }

    pub fn compile_chunks(
        &mut self,
        chunks: &[PaintChunk],
        extent_px: Extent2D,
        scale_factor: f32,
        current_serial: SubmissionSerial,
        completed_serial: SubmissionSerial,
        out: &mut CompiledRender2dFrame,
    ) {
        self.compile_chunks_inner(
            chunks,
            extent_px,
            scale_factor,
            None,
            current_serial,
            completed_serial,
            None,
            out,
        );
        if !extent_px.is_empty() {
            out.atlas_uploads = self.text.take_pending_uploads();
            out.gradient_lut_uploads = self.gradients.take_pending_uploads();
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn compile_chunks_inner(
        &mut self,
        chunks: &[PaintChunk],
        extent_px: Extent2D,
        scale_factor: f32,
        active_tx: Option<(TransactionId, SubmissionSerial)>,
        current_serial: SubmissionSerial,
        completed_serial: SubmissionSerial,
        registry: Option<&ResourceRegistry>,
        out: &mut CompiledRender2dFrame,
    ) {
        out.clear();
        out.extent_px = extent_px;
        out.scale_factor = clamp_scale_factor_f32(scale_factor);

        if extent_px.is_empty() {
            return;
        }

        // Stable sort chunk indices by z_layer without cloning chunks
        let mut order: Vec<usize> = (0..chunks.len()).collect();
        order.sort_by_key(|&i| chunks[i].z_layer);

        self.target_stack.clear();
        self.target_stack.push(ActiveTargetState::root(extent_px));

        for chunk_idx in order {
            let chunk = &chunks[chunk_idx];
            // Reset clip stack and close any unclosed layers at chunk boundaries
            while self.target_stack.len() > 1 {
                self.finish_layer(out);
            }
            if let Some(root) = self.target_stack.first_mut() {
                root.clip_stack.clear();
                root.clip_stack.push(ClipFrame::root(extent_px));
            }

            for op in &chunk.ops {
                self.compile_op(
                    op,
                    out.scale_factor,
                    active_tx,
                    current_serial,
                    completed_serial,
                    registry,
                    out,
                );
            }

            while self.target_stack.len() > 1 {
                self.finish_layer(out);
            }
        }

        if let Some(root) = self.target_stack.pop() {
            out.batches = root.batches;
        }
    }

    #[inline]
    fn current_target(&self) -> &ActiveTargetState {
        self.target_stack
            .last()
            .expect("target stack always has root")
    }

    #[inline]
    fn current_target_mut(&mut self) -> &mut ActiveTargetState {
        self.target_stack
            .last_mut()
            .expect("target stack always has root")
    }

    fn intern_clip_slice(
        out: &mut CompiledRender2dFrame,
        clips: &[([f32; 4], [f32; 4])],
    ) -> (u32, u32) {
        if clips.is_empty() {
            return (0, 0);
        }
        let count = clips.len().min(255);
        let start = (out.clip_chain_data.len() / 2) as u32;
        if start > 0xFFFF {
            return (0, 0);
        }
        for &(cr, rad) in clips.iter().take(count) {
            out.clip_chain_data.push(cr);
            out.clip_chain_data.push(rad);
        }
        (start, count as u32)
    }
}
