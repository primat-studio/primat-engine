use std::collections::HashMap;

use primat_gpu::{
    Extent2D, FrameSlotRing, Rect, SubmissionSerial, TransactionId, WorkLifecycle,
};

use crate::paint::{Color, CornerRadii, GradientStop, srgb_to_linear};

/// Exact CPU mirror of `sd_rounded_box` in `shaders/render2d.metal` (`d = 0` shared between render and hit test §5.1).
#[inline]
pub fn sd_rounded_box_cpu(px: f32, py: f32, rect: Rect, radii: CornerRadii) -> f32 {
    let cx = rect.x + rect.width * 0.5;
    let cy = rect.y + rect.height * 0.5;
    let hx = rect.width * 0.5;
    let hy = rect.height * 0.5;
    let lx = px - cx;
    let ly = py - cy;
    let mut r = if lx > 0.0 {
        if ly > 0.0 { radii.br } else { radii.tr }
    } else if ly > 0.0 {
        radii.bl
    } else {
        radii.tl
    };
    r = r.clamp(0.0, hx.min(hy));
    let qx = lx.abs() - hx + r;
    let qy = ly.abs() - hy + r;
    let mx = qx.max(0.0);
    let my = qy.max(0.0);
    qx.max(qy).min(0.0) + (mx * mx + my * my).sqrt() - r
}

/// Exact CPU mirror of `sd_ellipse_approx` in `shaders/render2d.metal` (`d = 0` shared contour §5.1).
#[inline]
pub fn sd_ellipse_cpu(px: f32, py: f32, rect: Rect) -> f32 {
    let cx = rect.x + rect.width * 0.5;
    let cy = rect.y + rect.height * 0.5;
    let a = (rect.width * 0.5).max(1e-4);
    let b = (rect.height * 0.5).max(1e-4);
    let lx = px - cx;
    let ly = py - cy;
    let qx = lx / a;
    let qy = ly / b;
    let m2 = qx * qx + qy * qy;
    if m2 < 1e-8 {
        return -a.min(b);
    }
    let f = m2 - 1.0;
    let gx = 2.0 * (lx / (a * a));
    let gy = 2.0 * (ly / (b * b));
    let glen = (gx * gx + gy * gy).sqrt();
    if glen < 1e-6 {
        return (lx * lx + ly * ly).sqrt() - a.min(b);
    }
    f / glen
}

/// Exact hit test for rounded rect with explicit interaction tolerance (§5.1).
#[inline]
pub fn hit_test_rounded_rect(px: f32, py: f32, rect: Rect, radii: CornerRadii, tolerance: f32) -> bool {
    sd_rounded_box_cpu(px, py, rect, radii) <= tolerance
}

/// Exact hit test for ellipse with explicit interaction tolerance (§5.1).
#[inline]
pub fn hit_test_ellipse(px: f32, py: f32, rect: Rect, tolerance: f32) -> bool {
    sd_ellipse_cpu(px, py, rect) <= tolerance
}

/// Exact point-in-convex-or-concave polygon hit test (even-odd ray crossing) + edge distance tolerance.
pub fn hit_test_polygon(px: f32, py: f32, poly: &[[f32; 2]], tolerance: f32) -> bool {
    let n = poly.len();
    if n < 3 {
        return false;
    }
    let mut inside = false;
    let mut min_dist_sq = f32::MAX;
    let mut j = n - 1;
    for i in 0..n {
        let [xi, yi] = poly[i];
        let [xj, yj] = poly[j];
        let intersect = ((yi > py) != (yj > py))
            && (px < (xj - xi) * (py - yi) / ((yj - yi).abs().max(1e-8) * (yj - yi).signum()) + xi);
        if intersect {
            inside = !inside;
        }
        let dx = xi - xj;
        let dy = yi - yj;
        let len_sq = dx * dx + dy * dy;
        let t = if len_sq > 1e-8 {
            (((px - xj) * dx + (py - yj) * dy) / len_sq).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let proj_x = xj + t * dx;
        let proj_y = yj + t * dy;
        let d_sq = (px - proj_x) * (px - proj_x) + (py - proj_y) * (py - proj_y);
        if d_sq < min_dist_sq {
            min_dist_sq = d_sq;
        }
        j = i;
    }
    inside || (tolerance > 0.0 && min_dist_sq <= tolerance * tolerance)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StagedGradientState {
    Pending,
    Encoded {
        tx_id: TransactionId,
        serial: SubmissionSerial,
    },
}

#[derive(Debug, Clone)]
struct StagedGradientUpload {
    row: u32,
    bytes: Vec<u8>,
    state: StagedGradientState,
}

#[derive(Debug, Clone, Copy)]
struct LutRowMeta {
    key: Option<u64>,
    last_used_serial: SubmissionSerial,
    pending_tx: Option<(TransactionId, SubmissionSerial)>,
}

/// Maximum number of rows a `GradientLutCache` will dynamically grow to before LRU fallback.
pub const MAX_GRADIENT_LUT_ROWS: u32 = 4096;

/// Multi-stop gradient LUT cache (`256 x N` RGBA8 linear-premultiplied texel rows) (§5.4).
///
/// Automatically grows `max_rows` (up to `MAX_GRADIENT_LUT_ROWS`) whenever all existing rows are
/// referenced by the current frame or in-flight GPU submissions so active gradients are never clobbered.
pub struct GradientLutCache {
    pub width: u32,
    pub max_rows: u32,
    initial_max_rows: u32,
    generation: u32,
    rows: HashMap<u64, u32>,
    row_meta: Vec<LutRowMeta>,
    row_texels: Vec<Vec<u8>>,
    next_row: u32,
    staged_uploads: Vec<StagedGradientUpload>,
}

impl Default for GradientLutCache {
    fn default() -> Self {
        Self::new(256, 64)
    }
}

impl GradientLutCache {
    pub fn new(width: u32, max_rows: u32) -> Self {
        let clamped_rows = max_rows.clamp(4, MAX_GRADIENT_LUT_ROWS);
        let w = width.max(16);
        Self {
            width: w,
            max_rows: clamped_rows,
            initial_max_rows: clamped_rows,
            generation: 1,
            rows: HashMap::new(),
            row_meta: vec![
                LutRowMeta {
                    key: None,
                    last_used_serial: SubmissionSerial(0),
                    pending_tx: None,
                };
                clamped_rows as usize
            ],
            row_texels: vec![Vec::new(); clamped_rows as usize],
            next_row: 0,
            staged_uploads: Vec::new(),
        }
    }

    #[inline]
    pub fn generation(&self) -> u32 {
        self.generation
    }

    pub fn extent(&self) -> Extent2D {
        Extent2D::new(self.width, self.max_rows)
    }

    /// Reconciles staged gradient LUT row uploads and per-row usage serials against `ring`:
    /// - Completed uploads drop CPU backup bytes.
    /// - Cancelled or failed GPU uploads revert to `Pending` so they are re-uploaded next frame.
    pub fn reconcile_with_ring(&mut self, ring: &FrameSlotRing) {
        for m in &mut self.row_meta {
            if let Some((tx_id, ser)) = m.pending_tx {
                match ring.work_state(tx_id, ser) {
                    WorkLifecycle::Cancelled => {
                        m.pending_tx = None;
                    }
                    WorkLifecycle::Completed | WorkLifecycle::Failed => {
                        m.last_used_serial = m.last_used_serial.max(ser);
                        m.pending_tx = None;
                    }
                    WorkLifecycle::Encoded | WorkLifecycle::Submitted => {}
                }
            }
        }
        self.staged_uploads.retain_mut(|item| match item.state {
            StagedGradientState::Pending => true,
            StagedGradientState::Encoded { tx_id, serial } => match ring.work_state(tx_id, serial) {
                WorkLifecycle::Completed => false,
                WorkLifecycle::Cancelled | WorkLifecycle::Failed => {
                    item.state = StagedGradientState::Pending;
                    true
                }
                WorkLifecycle::Encoded | WorkLifecycle::Submitted => true,
            },
        });
    }

    /// Evaluates or retrieves cached LUT row index for a multi-stop gradient (`> 2` stops),
    /// tracking row usage transactionally and avoiding overwriting in-flight rows on wrap-around.
    pub fn get_or_bake_transactional(
        &mut self,
        stops: &[GradientStop],
        active_tx: Option<(TransactionId, SubmissionSerial)>,
        current_serial: SubmissionSerial,
        completed_serial: SubmissionSerial,
    ) -> u32 {
        let key = hash_stops(stops);
        if let Some(&row) = self.rows.get(&key) {
            if let Some(m) = self.row_meta.get_mut(row as usize) {
                if let Some((tx_id, ser)) = active_tx {
                    if let Some((prev_tx, prev_ser)) = m.pending_tx
                        && prev_tx != tx_id
                    {
                        m.last_used_serial = m.last_used_serial.max(prev_ser);
                    }
                    m.pending_tx = Some((tx_id, ser));
                } else {
                    m.last_used_serial = m.last_used_serial.max(current_serial);
                }
            }
            return row;
        }

        let row = if self.next_row < self.max_rows {
            let r = self.next_row;
            self.next_row += 1;
            r
        } else {
            // Find an idle row not used by an active or in-flight GPU submission
            let mut chosen = None;
            for offset in 0..self.max_rows {
                let candidate = (self.next_row.wrapping_add(offset)) % self.max_rows;
                let m = self.row_meta[candidate as usize];
                let staged_busy = self.staged_uploads.iter().any(|u| u.row == candidate);
                if !staged_busy && m.pending_tx.is_none() && m.last_used_serial <= completed_serial
                {
                    chosen = Some(candidate);
                    break;
                }
            }
            if let Some(r) = chosen {
                self.next_row = r.wrapping_add(1);
                if let Some(old_key) = self.row_meta[r as usize].key.take() {
                    self.rows.remove(&old_key);
                }
                self.staged_uploads.retain(|u| u.row != r);
                r
            } else if self.max_rows < MAX_GRADIENT_LUT_ROWS {
                // Dynamically double LUT height so no active or in-flight row is overwritten!
                let old_max = self.max_rows;
                let new_max = (old_max.saturating_mul(2)).min(MAX_GRADIENT_LUT_ROWS);
                self.max_rows = new_max;
                self.generation = self.generation.wrapping_add(1).max(1);
                self.row_meta.resize(
                    new_max as usize,
                    LutRowMeta {
                        key: None,
                        last_used_serial: SubmissionSerial(0),
                        pending_tx: None,
                    },
                );
                self.row_texels.resize(new_max as usize, Vec::new());
                // Re-stage all previously populated rows so the newly allocated GPU LUT texture
                // receives every existing row alongside new rows!
                for existing_row in 0..old_max {
                    if self.row_meta[existing_row as usize].key.is_some()
                        && !self.row_texels[existing_row as usize].is_empty()
                    {
                        if let Some(existing_up) = self
                            .staged_uploads
                            .iter_mut()
                            .find(|u| u.row == existing_row)
                        {
                            existing_up.state = StagedGradientState::Pending;
                        } else {
                            self.staged_uploads.push(StagedGradientUpload {
                                row: existing_row,
                                bytes: self.row_texels[existing_row as usize].clone(),
                                state: StagedGradientState::Pending,
                            });
                        }
                    }
                }
                self.next_row = old_max + 1;
                old_max
            } else {
                // Hard cap (4096 unique simultaneous gradients in 2 frames) reached: pick oldest serial
                let r = (0..self.max_rows)
                    .min_by_key(|&idx| self.row_meta[idx as usize].last_used_serial)
                    .unwrap_or(0);
                self.next_row = r.wrapping_add(1);
                if let Some(old_key) = self.row_meta[r as usize].key.take() {
                    self.rows.remove(&old_key);
                }
                self.staged_uploads.retain(|u| u.row != r);
                r
            }
        };

        let bytes = bake_gradient_row_linear_premul(stops, self.width as usize);
        self.rows.insert(key, row);
        self.row_texels[row as usize] = bytes.clone();
        self.row_meta[row as usize] = LutRowMeta {
            key: Some(key),
            last_used_serial: if active_tx.is_some() {
                SubmissionSerial(0)
            } else {
                current_serial
            },
            pending_tx: active_tx,
        };
        self.staged_uploads.push(StagedGradientUpload {
            row,
            bytes,
            state: StagedGradientState::Pending,
        });
        row
    }

    pub fn get_or_bake(&mut self, stops: &[GradientStop]) -> u32 {
        self.get_or_bake_transactional(stops, None, SubmissionSerial(0), SubmissionSerial(0))
    }

    /// Returns all currently `Pending` LUT row uploads without destroying their CPU backup bytes.
    pub fn collect_pending_uploads(&self) -> Vec<(u32, Vec<u8>)> {
        self.staged_uploads
            .iter()
            .filter(|u| u.state == StagedGradientState::Pending)
            .map(|u| (u.row, u.bytes.clone()))
            .collect()
    }

    /// Marks all `Pending` LUT row uploads as encoded into `(tx_id, serial)`.
    pub fn mark_uploads_encoded(&mut self, tx_id: TransactionId, serial: SubmissionSerial) {
        for item in &mut self.staged_uploads {
            if item.state == StagedGradientState::Pending {
                item.state = StagedGradientState::Encoded { tx_id, serial };
            }
        }
    }

    /// Drains `Pending` uploads in standalone CPU-only tests where no `FrameSlotRing` is active.
    pub fn take_pending_uploads(&mut self) -> Vec<(u32, Vec<u8>)> {
        let mut out = Vec::new();
        self.staged_uploads.retain(|item| {
            if item.state == StagedGradientState::Pending {
                out.push((item.row, item.bytes.clone()));
                false
            } else {
                true
            }
        });
        out
    }

    pub fn reset(&mut self) {
        self.rows.clear();
        self.max_rows = self.initial_max_rows;
        self.generation = self.generation.wrapping_add(1).max(1);
        self.row_meta.clear();
        self.row_meta.resize(
            self.max_rows as usize,
            LutRowMeta {
                key: None,
                last_used_serial: SubmissionSerial(0),
                pending_tx: None,
            },
        );
        self.row_texels.clear();
        self.row_texels.resize(self.max_rows as usize, Vec::new());
        self.next_row = 0;
        self.staged_uploads.clear();
    }
}

fn hash_stops(stops: &[GradientStop]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for s in stops {
        for b in [
            s.offset.to_bits(),
            s.color.r.to_bits(),
            s.color.g.to_bits(),
            s.color.b.to_bits(),
            s.color.a.to_bits(),
        ] {
            for byte in b.to_le_bytes() {
                h ^= byte as u64;
                h = h.wrapping_mul(0x100000001b3);
            }
        }
    }
    h
}

/// Evaluates sorted stops in linear premultiplied space and packs into RGBA8 row bytes.
pub fn bake_gradient_row_linear_premul(stops: &[GradientStop], width: usize) -> Vec<u8> {
    let mut out = vec![0u8; width * 4];
    if stops.is_empty() {
        return out;
    }
    let mut sorted: Vec<GradientStop> = stops.to_vec();
    sorted.sort_by(|a, b| a.offset.total_cmp(&b.offset));

    for x in 0..width {
        let t = if width <= 1 {
            0.0
        } else {
            x as f32 / (width - 1) as f32
        };
        let color = sample_stops_linear_premul(&sorted, t);
        let base = x * 4;
        out[base] = (color[0].clamp(0.0, 1.0) * 255.0).round() as u8;
        out[base + 1] = (color[1].clamp(0.0, 1.0) * 255.0).round() as u8;
        out[base + 2] = (color[2].clamp(0.0, 1.0) * 255.0).round() as u8;
        out[base + 3] = (color[3].clamp(0.0, 1.0) * 255.0).round() as u8;
    }
    out
}

pub fn sample_stops_linear_premul(sorted: &[GradientStop], t: f32) -> [f32; 4] {
    let first = sorted[0];
    if t <= first.offset || sorted.len() == 1 {
        return first.color.to_linear_premultiplied();
    }
    let last = *sorted.last().unwrap();
    if t >= last.offset {
        return last.color.to_linear_premultiplied();
    }
    for w in sorted.windows(2) {
        let a = w[0];
        let b = w[1];
        if t >= a.offset && t <= b.offset {
            let span = (b.offset - a.offset).max(1e-6);
            let f = ((t - a.offset) / span).clamp(0.0, 1.0);
            let ca = a.color.to_linear_premultiplied();
            let cb = b.color.to_linear_premultiplied();
            return [
                ca[0] + (cb[0] - ca[0]) * f,
                ca[1] + (cb[1] - ca[1]) * f,
                ca[2] + (cb[2] - ca[2]) * f,
                ca[3] + (cb[3] - ca[3]) * f,
            ];
        }
    }
    let c = Color::WHITE;
    [
        srgb_to_linear(c.r),
        srgb_to_linear(c.g),
        srgb_to_linear(c.b),
        c.a,
    ]
}
