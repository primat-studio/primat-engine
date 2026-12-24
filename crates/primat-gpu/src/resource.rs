use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};

/// Unique identity of a GPU device instance (on Metal: `[MTLDevice registryID]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct DeviceId(pub u64);

/// Unique identity of an ordered GPU submission queue instance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct QueueId(pub u64);

impl QueueId {
    /// Allocates a process-unique non-zero `QueueId`.
    pub fn allocate() -> Self {
        static NEXT_QUEUE_ID: AtomicU64 = AtomicU64::new(1);
        Self(NEXT_QUEUE_ID.fetch_add(1, Ordering::Relaxed))
    }
}

/// Monotonically increasing submission serial valid within one device/queue instance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct SubmissionSerial(pub u64);

/// Strictly monotonic frame-transaction attempt identifier (never reused across cancellations).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct TransactionId(pub u64);

/// Generational handle to an owned GPU texture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TextureId {
    pub slot: u32,
    pub generation: u32,
}

/// Generational handle to a readable or renderable texture view (owned or imported).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TextureViewId {
    pub slot: u32,
    pub generation: u32,
}

/// Generational handle to an owned GPU buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BufferId {
    pub slot: u32,
    pub generation: u32,
}

/// Lease token keeping an imported external GPU texture alive across one or more compositions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct SampleLeaseId(pub u64);

/// Identifier for a logical viewport slot (0..4 in Studio).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct ViewportId(pub u32);

/// Identifier for a window presentation surface.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct SurfaceId(pub u32);

/// Integer pixel extent.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Extent2D {
    pub width: u32,
    pub height: u32,
}

impl Extent2D {
    pub const ZERO: Self = Self {
        width: 0,
        height: 0,
    };

    #[inline]
    pub const fn new(width: u32, height: u32) -> Self {
        Self { width, height }
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.width == 0 || self.height == 0
    }

    #[inline]
    pub const fn pixel_count(self) -> usize {
        (self.width as usize).saturating_mul(self.height as usize)
    }
}

/// Floating-point rectangle in logical or normalized coordinates (top-left origin).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Rect {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}

impl Rect {
    pub const ZERO: Self = Self {
        x: 0.0,
        y: 0.0,
        width: 0.0,
        height: 0.0,
    };

    pub const UNIT_UV: Self = Self {
        x: 0.0,
        y: 0.0,
        width: 1.0,
        height: 1.0,
    };

    #[inline]
    pub const fn new(x: f32, y: f32, width: f32, height: f32) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    #[inline]
    pub fn from_min_max(min_x: f32, min_y: f32, max_x: f32, max_y: f32) -> Self {
        Self {
            x: min_x,
            y: min_y,
            width: (max_x - min_x).max(0.0),
            height: (max_y - min_y).max(0.0),
        }
    }

    #[inline]
    pub fn max_x(self) -> f32 {
        self.x + self.width
    }

    #[inline]
    pub fn max_y(self) -> f32 {
        self.y + self.height
    }

    #[inline]
    pub fn is_empty(self) -> bool {
        self.width <= 0.0 || self.height <= 0.0
    }

    #[inline]
    pub fn contains(self, px: f32, py: f32) -> bool {
        px >= self.x && py >= self.y && px <= self.max_x() && py <= self.max_y()
    }

    #[inline]
    pub fn intersect(self, other: Self) -> Self {
        let min_x = self.x.max(other.x);
        let min_y = self.y.max(other.y);
        let max_x = self.max_x().min(other.max_x());
        let max_y = self.max_y().min(other.max_y());
        Self::from_min_max(min_x, min_y, max_x, max_y)
    }

    #[inline]
    pub fn expand(self, amount: f32) -> Self {
        Self::new(
            self.x - amount,
            self.y - amount,
            (self.width + amount * 2.0).max(0.0),
            (self.height + amount * 2.0).max(0.0),
        )
    }
}

/// Texture pixel format supported across shared GPU contracts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TextureFormat {
    R8Unorm,
    Rgba8Unorm,
    Rgba8UnormSrgb,
    Bgra8Unorm,
    Bgra8UnormSrgb,
    Depth32Float,
    Rgba16Float,
    Rg16Float,
    R32Float,
    R16Uint,
}

impl TextureFormat {
    #[inline]
    pub const fn bytes_per_pixel(self) -> usize {
        match self {
            Self::R8Unorm => 1,
            Self::R16Uint => 2,
            Self::Rgba8Unorm
            | Self::Rgba8UnormSrgb
            | Self::Bgra8Unorm
            | Self::Bgra8UnormSrgb
            | Self::Depth32Float
            | Self::Rg16Float
            | Self::R32Float => 4,
            Self::Rgba16Float => 8,
        }
    }

    #[inline]
    pub const fn is_srgb(self) -> bool {
        matches!(self, Self::Rgba8UnormSrgb | Self::Bgra8UnormSrgb)
    }

    #[inline]
    pub const fn is_depth(self) -> bool {
        matches!(self, Self::Depth32Float)
    }

    #[inline]
    pub const fn is_bgra(self) -> bool {
        matches!(self, Self::Bgra8Unorm | Self::Bgra8UnormSrgb)
    }
}

/// Bitmask describing permitted texture usages.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct TextureUsage(pub u32);

impl TextureUsage {
    pub const SAMPLED: Self = Self(1 << 0);
    pub const RENDER_TARGET: Self = Self(1 << 1);
    pub const TRANSFER_SRC: Self = Self(1 << 2);
    pub const TRANSFER_DST: Self = Self(1 << 3);
    pub const EXTERNAL_IMPORT: Self = Self(1 << 4);
    pub const STORAGE_WRITE: Self = Self(1 << 5);

    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline]
    pub const fn contains(self, required: Self) -> bool {
        (self.0 & required.0) == required.0
    }
}

impl std::ops::BitOr for TextureUsage {
    type Output = Self;
    #[inline]
    fn bitor(self, rhs: Self) -> Self::Output {
        self.union(rhs)
    }
}

/// Bitmask describing permitted buffer usages.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct BufferUsage(pub u32);

impl BufferUsage {
    pub const VERTEX: Self = Self(1 << 0);
    pub const INDEX: Self = Self(1 << 1);
    pub const UNIFORM: Self = Self(1 << 2);
    pub const STORAGE: Self = Self(1 << 3);
    pub const TRANSFER_SRC: Self = Self(1 << 4);
    pub const TRANSFER_DST: Self = Self(1 << 5);
    pub const STAGING: Self = Self(1 << 6);

    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline]
    pub const fn contains(self, required: Self) -> bool {
        (self.0 & required.0) == required.0
    }
}

impl std::ops::BitOr for BufferUsage {
    type Output = Self;
    #[inline]
    fn bitor(self, rhs: Self) -> Self::Output {
        self.union(rhs)
    }
}

/// Descriptor for creating an owned or imported GPU texture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TextureDesc {
    pub extent_px: Extent2D,
    pub format: TextureFormat,
    pub usage: TextureUsage,
    pub samples: u8,
}

impl TextureDesc {
    #[inline]
    pub fn estimated_bytes(self) -> usize {
        self.extent_px
            .pixel_count()
            .saturating_mul(self.format.bytes_per_pixel())
            .saturating_mul((self.samples.max(1)) as usize)
    }
}

/// Extended descriptor for creating 2D, multisample, mipmapped, array, cubemap, storage,
/// or memoryless GPU textures (§4.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TextureDescEx {
    pub extent_px: Extent2D,
    pub format: TextureFormat,
    pub usage: TextureUsage,
    pub samples: u8,
    pub mip_levels: u32,
    pub array_layers: u32,
    pub is_cube: bool,
    pub memoryless_allowed: bool,
}

impl TextureDescEx {
    #[inline]
    pub const fn to_basic(self) -> TextureDesc {
        TextureDesc {
            extent_px: self.extent_px,
            format: self.format,
            usage: self.usage,
            samples: self.samples,
        }
    }

    #[inline]
    pub const fn max_mip_levels_for(extent: Extent2D) -> u32 {
        let max_dim = if extent.width > extent.height {
            extent.width
        } else {
            extent.height
        };
        if max_dim == 0 {
            1
        } else {
            32 - max_dim.leading_zeros()
        }
    }

    /// Returns `true` when this descriptor qualifies for zero-resident-byte memoryless storage
    /// on Apple Silicon unified memory (`RENDER_TARGET`-only, no shader read/write or transfer).
    #[inline]
    pub const fn is_effectively_memoryless(&self) -> bool {
        self.memoryless_allowed && self.usage.0 == TextureUsage::RENDER_TARGET.0
    }

    /// Theoretical resident byte footprint across mip chain, cube faces (6), array layers, and MSAA samples.
    /// Returns `0` for eligible memoryless render targets.
    pub fn estimated_bytes(&self) -> usize {
        if self.is_effectively_memoryless() || self.extent_px.is_empty() {
            return 0;
        }
        let bpp = self.format.bytes_per_pixel();
        let samples = self.samples.max(1) as usize;
        let faces = if self.is_cube { 6usize } else { 1usize };
        let layers = self.array_layers.max(1) as usize;
        let mips = self.mip_levels.max(1);
        let mut w = self.extent_px.width as usize;
        let mut h = self.extent_px.height as usize;
        let mut per_slice = 0usize;
        for _ in 0..mips {
            per_slice = per_slice.saturating_add(
                w.saturating_mul(h)
                    .saturating_mul(bpp)
                    .saturating_mul(samples),
            );
            if w == 1 && h == 1 {
                break;
            }
            w = (w >> 1).max(1);
            h = (h >> 1).max(1);
        }
        per_slice.saturating_mul(faces).saturating_mul(layers)
    }
}

impl From<TextureDesc> for TextureDescEx {
    #[inline]
    fn from(desc: TextureDesc) -> Self {
        Self {
            extent_px: desc.extent_px,
            format: desc.format,
            usage: desc.usage,
            samples: desc.samples,
            mip_levels: 1,
            array_layers: 1,
            is_cube: false,
            memoryless_allowed: false,
        }
    }
}

/// Combined theoretical registry accounting and live hardware memory footprint (§4.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GpuMemoryStats {
    pub theoretical_texture_bytes: usize,
    pub theoretical_buffer_bytes: usize,
    pub metal_allocated_bytes: u64,
    pub recommended_working_set_bytes: u64,
    pub budget_3d_bytes: u64,
}

/// Diagnostic payload describing why a non-blocking frame-slot reservation returned `WouldBlock`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FrameBusy {
    pub reason: &'static str,
}

impl From<FrameBusy> for GpuError {
    #[inline]
    fn from(_: FrameBusy) -> Self {
        Self::WouldBlock
    }
}

/// Minimum supported DPI scale factor across all engine crates.
pub const MIN_SCALE_FACTOR: f64 = 0.5;
/// Maximum supported DPI scale factor across all engine crates.
pub const MAX_SCALE_FACTOR: f64 = 8.0;

/// Normalizes an arbitrary `f64` DPI scale factor into `[MIN_SCALE_FACTOR, MAX_SCALE_FACTOR]`,
/// falling back to `1.0` for non-finite values.
#[inline]
pub fn clamp_scale_factor_f64(scale_factor: f64) -> f64 {
    if scale_factor.is_finite() {
        scale_factor.clamp(MIN_SCALE_FACTOR, MAX_SCALE_FACTOR)
    } else {
        1.0
    }
}

/// Normalizes an arbitrary `f32` DPI scale factor into `[0.5, 8.0]`,
/// falling back to `1.0` for non-finite values.
#[inline]
pub fn clamp_scale_factor_f32(scale_factor: f32) -> f32 {
    if scale_factor.is_finite() {
        scale_factor.clamp(MIN_SCALE_FACTOR as f32, MAX_SCALE_FACTOR as f32)
    } else {
        1.0
    }
}

/// Runtime-configurable local CPU and GPU profiling verbosity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum ProfilingLevel {
    /// Default: zero active CPU timing or GPU timestamp collection overhead.
    #[default]
    Off = 0,
    /// Lightweight frame-level CPU encoding time and asynchronous command-buffer GPU execution duration.
    Basic = 1,
    /// Asynchronous per-pass hardware GPU stage-boundary timestamps (shadow, GTAO, forward, SSR, post-FX),
    /// degrading gracefully to `Basic` when hardware timestamp counters are unsupported.
    Detailed = 2,
}

impl ProfilingLevel {
    #[inline]
    pub const fn is_enabled(self) -> bool {
        !matches!(self, Self::Off)
    }

    #[inline]
    pub const fn is_detailed(self) -> bool {
        matches!(self, Self::Detailed)
    }
}

/// Surface geometry and active presentation format.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SurfaceInfo {
    pub extent_px: Extent2D,
    pub scale_factor: f64,
    pub generation: u32,
    pub format: TextureFormat,
}

/// Transfer function / color space encoding of a texture source.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ColorEncoding {
    Linear,
    Srgb,
}

/// Alpha representation of a texture source.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AlphaMode {
    Opaque,
    Premultiplied,
    Straight,
}

/// Texture coordinate vertical origin convention.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TextureOrigin {
    TopLeft,
    BottomLeft,
}

/// GPU synchronization contract between a producer pass/queue and consumer composition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum GpuDependency {
    /// No GPU producer synchronization required (static or already-settled resource).
    #[default]
    None,
    /// Produced earlier within the exact same GPU submission (`serial == consumer_serial`).
    SameSubmissionSerial(SubmissionSerial),
    /// Produced by an earlier committed submission (`0 < serial < consumer_serial`) on the same ordered GPU queue.
    OrderedQueueSubmission {
        queue_id: QueueId,
        serial: SubmissionSerial,
    },
    /// Produced by a GPU submission whose execution has already completed (`0 < serial <= completed_serial`).
    CompletedSubmission(SubmissionSerial),
    /// Produced by an external producer on `device_id` whose readiness was established prior to consumption.
    ExternalProducerReady {
        device_id: DeviceId,
        producer_serial: u64,
    },
}

/// Prepared GPU texture input for 3D -> 2D composition (§4.1 contract).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ViewportSource {
    pub slot: ViewportId,
    pub output: TextureViewId,
    pub extent_px: Extent2D,
    pub content_revision: u64,
    pub target_generation: u32,
    pub color: ColorEncoding,
    pub alpha: AlphaMode,
    pub origin: TextureOrigin,
    pub source_uv: Rect,
    pub ready: GpuDependency,
    pub lease: SampleLeaseId,
}

/// Typed GPU errors covering validation, lifecycle, and backend failures.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GpuError {
    DeviceMismatch {
        expected: DeviceId,
        got: DeviceId,
    },
    QueueMismatch {
        expected: QueueId,
        got: QueueId,
    },
    StaleGeneration {
        kind: &'static str,
        slot: u32,
        expected: u32,
        got: u32,
    },
    InvalidHandle {
        kind: &'static str,
        slot: u32,
    },
    FormatMismatch {
        expected: TextureFormat,
        got: TextureFormat,
    },
    MissingUsage {
        required: u32,
        actual: u32,
    },
    ResourceInUse {
        kind: &'static str,
        slot: u32,
    },
    InvalidSampleCount(u8),
    ZeroExtent,
    WouldBlock,
    DrawableUnavailable,
    DeviceLost(String),
    BudgetExceeded {
        requested_bytes: usize,
        limit_bytes: usize,
    },
    UnsupportedBackend(String),
    Backend(String),
}

impl fmt::Display for GpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DeviceMismatch { expected, got } => {
                write!(f, "GPU device mismatch: expected {:?}, got {:?}", expected, got)
            }
            Self::QueueMismatch { expected, got } => {
                write!(f, "GPU queue mismatch: expected {:?}, got {:?}", expected, got)
            }
            Self::StaleGeneration {
                kind,
                slot,
                expected,
                got,
            } => write!(
                f,
                "stale {kind} handle at slot {slot}: expected generation {expected}, got {got}"
            ),
            Self::InvalidHandle { kind, slot } => write!(f, "invalid {kind} handle at slot {slot}"),
            Self::FormatMismatch { expected, got } => {
                write!(f, "format mismatch: expected {expected:?}, got {got:?}")
            }
            Self::MissingUsage { required, actual } => {
                write!(f, "missing usage bits: required 0x{required:x}, actual 0x{actual:x}")
            }
            Self::ResourceInUse { kind, slot } => {
                write!(f, "{kind} at slot {slot} is still referenced by active or in-flight GPU work")
            }
            Self::InvalidSampleCount(s) => write!(f, "invalid sample count: {s}"),
            Self::ZeroExtent => write!(f, "zero-sized GPU extent"),
            Self::WouldBlock => write!(f, "GPU frame slot busy (would block)"),
            Self::DrawableUnavailable => write!(f, "surface drawable temporarily unavailable"),
            Self::DeviceLost(msg) => write!(f, "GPU device lost: {msg}"),
            Self::BudgetExceeded {
                requested_bytes,
                limit_bytes,
            } => write!(
                f,
                "GPU cache budget exceeded: requested {requested_bytes} B > limit {limit_bytes} B"
            ),
            Self::UnsupportedBackend(msg) => write!(f, "unsupported GPU backend: {msg}"),
            Self::Backend(msg) => write!(f, "GPU backend error: {msg}"),
        }
    }
}

impl std::error::Error for GpuError {}

/// Default shared 32 MiB cache budget for icons, glyph atlases, and coverage masks (§8).
pub const DEFAULT_RENDER2D_CACHE_BUDGET_BYTES: usize = 32 * 1024 * 1024;

/// Tracks bounded GPU cache allocations (icons, glyph atlases, coverage masks) separately from
/// viewport textures, upload rings, and in-flight frame generations.
#[derive(Debug)]
pub struct CacheBudgetTracker {
    limit_bytes: usize,
    used_bytes: usize,
    entries: Vec<CacheBudgetEntry>,
    access_clock: u64,
}

#[derive(Debug, Clone)]
pub struct CacheBudgetEntry {
    pub key: u64,
    pub bytes: usize,
    pub pinned: bool,
    pub last_used_serial: SubmissionSerial,
    pub pending_tx: Option<(TransactionId, SubmissionSerial)>,
    pub last_access_tick: u64,
}

impl Default for CacheBudgetTracker {
    fn default() -> Self {
        Self::new(DEFAULT_RENDER2D_CACHE_BUDGET_BYTES)
    }
}

impl CacheBudgetTracker {
    pub fn new(limit_bytes: usize) -> Self {
        Self {
            limit_bytes,
            used_bytes: 0,
            entries: Vec::new(),
            access_clock: 0,
        }
    }

    #[inline]
    pub fn limit_bytes(&self) -> usize {
        self.limit_bytes
    }

    #[inline]
    pub fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    pub fn set_limit_bytes(&mut self, limit_bytes: usize) {
        self.limit_bytes = limit_bytes;
    }

    pub fn clear(&mut self) {
        self.used_bytes = 0;
        self.entries.clear();
    }

    pub fn has_key(&self, key: u64) -> bool {
        self.entries.iter().any(|e| e.key == key)
    }

    pub fn entry_count(&self) -> usize {
        self.entries.len()
    }

    pub fn touch(&mut self, key: u64, serial: SubmissionSerial) {
        self.access_clock = self.access_clock.wrapping_add(1);
        if let Some(entry) = self.entries.iter_mut().find(|e| e.key == key) {
            entry.last_used_serial = entry.last_used_serial.max(serial);
            entry.last_access_tick = self.access_clock;
        }
    }

    /// Associates a cache entry access with an active transaction `(tx_id, serial)` so cancelled
    /// transactions do not permanently advance `last_used_serial`.
    pub fn touch_in_transaction(
        &mut self,
        key: u64,
        tx_id: TransactionId,
        serial: SubmissionSerial,
        ring: &crate::frame::FrameSlotRing,
    ) {
        self.access_clock = self.access_clock.wrapping_add(1);
        if let Some(entry) = self.entries.iter_mut().find(|e| e.key == key) {
            if let Some((prev_tx, prev_ser)) = entry.pending_tx
                && prev_tx != tx_id
                && matches!(
                    ring.work_state(prev_tx, prev_ser),
                    crate::frame::WorkLifecycle::Submitted
                        | crate::frame::WorkLifecycle::Completed
                        | crate::frame::WorkLifecycle::Failed
                )
            {
                entry.last_used_serial = entry.last_used_serial.max(prev_ser);
            }
            entry.pending_tx = Some((tx_id, serial));
            entry.last_access_tick = self.access_clock;
        }
    }

    pub fn set_pinned(&mut self, key: u64, pinned: bool) {
        if let Some(entry) = self.entries.iter_mut().find(|e| e.key == key) {
            entry.pinned = pinned;
        }
    }

    pub fn record_allocation(
        &mut self,
        key: u64,
        bytes: usize,
        pinned: bool,
        serial: SubmissionSerial,
    ) {
        self.access_clock = self.access_clock.wrapping_add(1);
        if let Some(entry) = self.entries.iter_mut().find(|e| e.key == key) {
            self.used_bytes = self.used_bytes.saturating_sub(entry.bytes).saturating_add(bytes);
            entry.bytes = bytes;
            entry.pinned = pinned;
            entry.last_used_serial = entry.last_used_serial.max(serial);
            entry.last_access_tick = self.access_clock;
        } else {
            self.used_bytes = self.used_bytes.saturating_add(bytes);
            self.entries.push(CacheBudgetEntry {
                key,
                bytes,
                pinned,
                last_used_serial: serial,
                pending_tx: None,
                last_access_tick: self.access_clock,
            });
        }
    }

    pub fn remove(&mut self, key: u64) -> usize {
        if let Some(pos) = self.entries.iter().position(|e| e.key == key) {
            let removed = self.entries.swap_remove(pos);
            self.used_bytes = self.used_bytes.saturating_sub(removed.bytes);
            removed.bytes
        } else {
            0
        }
    }

    /// Returns LRU eviction keys whose GPU usage has completed (`last_used_serial <= completed_serial`)
    /// and are not pinned, until `used_bytes + incoming_bytes <= limit_bytes`.
    pub fn collect_evictions(
        &mut self,
        incoming_bytes: usize,
        completed_serial: SubmissionSerial,
    ) -> Vec<u64> {
        let mut evicted = Vec::new();
        if self.used_bytes.saturating_add(incoming_bytes) <= self.limit_bytes {
            return evicted;
        }
        let mut candidates: Vec<(u64, u64, usize)> = self
            .entries
            .iter()
            .filter(|e| !e.pinned && e.last_used_serial <= completed_serial)
            .map(|e| (e.key, e.last_access_tick, e.bytes))
            .collect();
        candidates.sort_by_key(|(_, tick, _)| *tick);

        for (key, _, _bytes) in candidates {
            if self.used_bytes.saturating_add(incoming_bytes) <= self.limit_bytes {
                break;
            }
            self.remove(key);
            evicted.push(key);
        }
        evicted
    }

    /// Transaction-aware eviction collector honoring active `Encoded` and `Submitted` transactions
    /// while ignoring cancelled transactions.
    pub fn collect_evictions_with_ring(
        &mut self,
        incoming_bytes: usize,
        ring: &crate::frame::FrameSlotRing,
    ) -> Vec<u64> {
        let completed_serial = ring.completed_serial();
        for e in &mut self.entries {
            if let Some((tx_id, tx_ser)) = e.pending_tx {
                match ring.work_state(tx_id, tx_ser) {
                    crate::frame::WorkLifecycle::Cancelled => {
                        e.pending_tx = None;
                    }
                    crate::frame::WorkLifecycle::Completed
                    | crate::frame::WorkLifecycle::Failed => {
                        e.last_used_serial = e.last_used_serial.max(tx_ser);
                        e.pending_tx = None;
                    }
                    crate::frame::WorkLifecycle::Encoded
                    | crate::frame::WorkLifecycle::Submitted => {}
                }
            }
        }
        let mut evicted = Vec::new();
        if self.used_bytes.saturating_add(incoming_bytes) <= self.limit_bytes {
            return evicted;
        }
        let mut candidates: Vec<(u64, u64, usize)> = self
            .entries
            .iter()
            .filter(|e| {
                !e.pinned && e.last_used_serial <= completed_serial && e.pending_tx.is_none()
            })
            .map(|e| (e.key, e.last_access_tick, e.bytes))
            .collect();
        candidates.sort_by_key(|(_, tick, _)| *tick);

        for (key, _, _bytes) in candidates {
            if self.used_bytes.saturating_add(incoming_bytes) <= self.limit_bytes {
                break;
            }
            self.remove(key);
            evicted.push(key);
        }
        evicted
    }
}
