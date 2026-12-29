//! e-means clustering: mini-batch EMA centroids.
//!
//! This follows Bessa, Mazaré, Szilvasy, Touvron, Picard, Douze and Jégou,
//! *e-means: outperforming k-means (in one-tenth the epochs)*, arXiv:2611.09501,
//! and the reference implementation in Faiss `contrib/e_means`.

pub(crate) mod assignment;
mod laws;
pub(crate) mod update;
mod util;

use assignment::{
    nearest_2x_f32_3_dot, nearest_2x_f32_4_dot, nearest_4x4_f64_l2, nearest_4x8_f32_dot,
    nearest_4x8_f32_l2, nearest_f32_3_dot, nearest_f32_4_dot, nearest_f32_8_dot, nearest_f32_8_l2,
};
use laws::{resolve_alpha0, resolve_batch_size, scheduled_alpha};
use update::{
    apply_batch, centroids_dot_safe, pack_centroids_f32_dot_panels, pack_superpanels_f32_dot,
    pack_superpanels_f32_l2, pack_superpanels_f64_l2, revive_unused,
};
use util::{Scramble, shuffle};

use fearless_simd::{Level, Simd, SimdBase, dispatch, f64x2};

use crate::kmeans_triangle::{Random, get_centroids_with_random};

/// Passes over the data when the caller does not choose.
pub const DEFAULT_EPOCHS: usize = 5;

/// Revive under-used clusters, measured in batch updates.
const CHECK_REVIVAL_EVERY: usize = 5;

/// Initial mass.
const INIT_USAGE: f64 = 1e-10;

/// A cluster below this fraction of the mean mass is revived.
const REVIVAL_THRESHOLD: f64 = 0.1;

/// Revival hurt held-out error at two dimensions in the reference implementation.
const NO_REVIVAL_MAX_DIMENSIONS: usize = 2;

/// Split a heavy row so no chunk is larger than this fraction of a batch.
const CHUNKS_PER_BATCH: f64 = 16.0;

/// Maximum exact `f32` chunk weight for zero-gather inline chunks.
const MAX_INLINE_CHUNK_WEIGHT: f64 = 1_000_000.0;

/// Optional inputs to the core.
#[derive(Clone, Copy, Default)]
pub struct EmeansOptions<'a> {
    /// A weight per row, for input where many points are exactly equal.
    pub weights: Option<&'a [f64]>,
    /// Replaces the random draw, for comparing runs from one start.
    pub initial_centroids: Option<&'a [f64]>,
    /// Overrides the scaling law. Clamped to the number of points.
    pub batch_size: Option<usize>,
    /// Overrides the dimension-dependent revival threshold. Zero disables revival.
    pub revival_threshold: Option<f64>,
    /// Records the last-epoch assignment of every row.
    pub capture_assignments: bool,
    /// Explicit deterministic seed for initialization and epoch shuffling.
    pub seed: Option<u32>,
    /// Uses 4-lane `f32x4` centroid assignment while keeping EMA state in `f64`.
    pub use_f32_assignment: bool,
    /// Uses `0.5 * ||c||^2 - <p, c>` algebraic scoring and zero-gather inline
    /// chunks for bounded packed inputs (`0..=255`).
    pub use_dot_product: bool,
    /// Optional pre-converted `f32` points buffer to avoid widening-then-narrowing copies.
    pub points_f32: Option<&'a [f32]>,
}

/// The outcome of one e-means run.
pub struct EmeansResult {
    pub centroids: Vec<f64>,
    pub dimensions: usize,
    pub epochs: usize,
    pub updates: usize,
    pub batch_size: usize,
    pub alpha0: f64,
    pub assignments: Option<Vec<u32>>,
}

impl EmeansResult {
    pub fn centroid_rows(&self) -> Vec<Vec<f64>> {
        if self.dimensions == 0 {
            return Vec::new();
        }
        self.centroids
            .chunks_exact(self.dimensions)
            .map(<[f64]>::to_vec)
            .collect()
    }

    pub fn assignments(&self) -> &[u32] {
        self.assignments.as_deref().unwrap_or(&[])
    }
}

/// Performs a single pure-functional online/streaming EMA mini-batch update on `f32` vectors.
///
/// Assigns every row in `data` to its nearest centroid, decays `counts` by `1 - alpha`,
/// folds in the batch mean for touched clusters, and returns `(updated_centroids, updated_counts, idxs)`.
pub fn emeans_step_f32(
    data: &[f32],
    centroids: &[f32],
    counts: &[f64],
    dimensions: usize,
    alpha: f64,
) -> (Vec<f32>, Vec<f64>, Vec<u32>) {
    let n = data.len().checked_div(dimensions).unwrap_or(0);
    let k = centroids.len().checked_div(dimensions).unwrap_or(0);
    if n == 0 || k == 0 || dimensions == 0 {
        return (centroids.to_vec(), counts.to_vec(), Vec::new());
    }
    let idxs = crate::tensor::assign_f32(data, centroids, dimensions);
    let mut batch_counts = vec![0.0f64; k];
    let mut batch_sums = vec![0.0f64; k * dimensions];
    for (row, &cluster) in data.chunks_exact(dimensions).zip(&idxs) {
        let c = cluster as usize;
        batch_counts[c] += 1.0;
        let off = c * dimensions;
        for (dst, &src) in batch_sums[off..off + dimensions].iter_mut().zip(row) {
            *dst += f64::from(src);
        }
    }
    let mut updated_centroids = centroids.to_vec();
    let mut updated_counts = counts.to_vec();
    let decay = 1.0 - alpha;
    for c in 0..k {
        let old_mass = updated_counts[c] * decay;
        let bc = batch_counts[c];
        if bc <= 0.0 {
            updated_counts[c] = old_mass;
            continue;
        }
        let new_mass = old_mass + alpha * bc;
        updated_counts[c] = new_mass;
        if new_mass <= 0.0 {
            continue;
        }
        let move_frac = alpha * bc / new_mass;
        let off = c * dimensions;
        for j in 0..dimensions {
            let cur = f64::from(updated_centroids[off + j]);
            let mean = batch_sums[off + j] / bc;
            updated_centroids[off + j] = (cur + move_frac * (mean - cur)) as f32;
        }
    }
    (updated_centroids, updated_counts, idxs)
}

/// Runs e-means once at the strongest SIMD level this build supports.
pub fn emeans_dispatched(
    k: usize,
    epochs: usize,
    points: &[f64],
    dimensions: usize,
    options: EmeansOptions<'_>,
) -> EmeansResult {
    dispatch!(Level::baseline(), simd => emeans(simd, k, epochs, points, dimensions, options))
}

fn get_centroids_from_f32(
    points: &[f32],
    dimensions: usize,
    point_count: usize,
    k: usize,
    weights: Option<&[f64]>,
    random: &mut Random,
) -> Vec<f64> {
    let distinct = k.min(point_count);
    let cumulative: Option<Vec<f64>> = weights.map(|all| {
        let mut running = Vec::with_capacity(point_count);
        let mut total = 0.0;
        for weight in all.iter().take(point_count) {
            total += *weight;
            running.push(total);
        }
        running
    });
    let mut chosen: Vec<usize> = Vec::with_capacity(distinct);

    for _ in 0..distinct {
        let mut candidate = 0;
        for _ in 0..64 {
            candidate = match cumulative {
                Some(ref running) => {
                    let total = *running.last().unwrap_or(&1.0);
                    let target = random.next() * total;
                    match running.binary_search_by(|value| value.total_cmp(&target)) {
                        Ok(index) | Err(index) => index.min(point_count - 1),
                    }
                }
                None => ((random.next() * (point_count as f64)) as usize).min(point_count - 1),
            };
            let value = &points[candidate * dimensions..(candidate + 1) * dimensions];
            if !chosen
                .iter()
                .any(|&idx| &points[idx * dimensions..(idx + 1) * dimensions] == value)
            {
                break;
            }
        }
        chosen.push(candidate);
    }

    chosen.resize(k, *chosen.last().expect("point_count is not zero"));
    let mut centroids = Vec::with_capacity(k * dimensions);
    for index in chosen {
        let start = index * dimensions;
        for &v in &points[start..start + dimensions] {
            centroids.push(f64::from(v));
        }
    }
    centroids
}

trait BatchBackend<S: Simd> {
    type Chunk: Copy;
    const USE_2X: bool = false;
    fn dims(&self) -> usize;
    fn weight(chunk: Self::Chunk) -> f64;
    fn row_id(_chunk: Self::Chunk) -> Option<usize> {
        None
    }
    fn assign_4(&self, simd: S, chunks: [Self::Chunk; 4]) -> [usize; 4];
    fn assign_2(&self, simd: S, chunks: [Self::Chunk; 2]) -> [usize; 2] {
        [
            self.assign_1(simd, chunks[0]),
            self.assign_1(simd, chunks[1]),
        ]
    }
    fn assign_1(&self, simd: S, chunk: Self::Chunk) -> usize;
    fn add_weighted(&self, simd: S, chunk: Self::Chunk, take: f64, dst: &mut [f64]);
    fn repack(&mut self, centroids: &[f64]);
}

struct InlineDot3 {
    panels: Vec<f32>,
    k_panels: usize,
}

impl<S: Simd> BatchBackend<S> for InlineDot3 {
    type Chunk = [f32; 4];
    const USE_2X: bool = true;
    #[inline(always)]
    fn dims(&self) -> usize {
        3
    }
    #[inline(always)]
    fn weight(chunk: Self::Chunk) -> f64 {
        f64::from(chunk[3])
    }
    #[inline(always)]
    fn assign_4(&self, simd: S, c: [Self::Chunk; 4]) -> [usize; 4] {
        let a = self.assign_2(simd, [c[0], c[1]]);
        let b = self.assign_2(simd, [c[2], c[3]]);
        [a[0], a[1], b[0], b[1]]
    }
    #[inline(always)]
    fn assign_2(&self, simd: S, c: [Self::Chunk; 2]) -> [usize; 2] {
        nearest_2x_f32_3_dot(
            simd,
            c.map(|x| [x[0], x[1], x[2]]),
            &self.panels,
            self.k_panels,
        )
    }
    #[inline(always)]
    fn assign_1(&self, simd: S, c: Self::Chunk) -> usize {
        nearest_f32_3_dot(simd, &c[..3], &self.panels, self.k_panels)
    }
    #[inline(always)]
    fn add_weighted(&self, _simd: S, c: Self::Chunk, take: f64, dst: &mut [f64]) {
        dst[0] += take * f64::from(c[0]);
        dst[1] += take * f64::from(c[1]);
        dst[2] += take * f64::from(c[2]);
    }
    fn repack(&mut self, centroids: &[f64]) {
        pack_centroids_f32_dot_panels(centroids, 3, &mut self.panels);
    }
}

struct InlineDot4 {
    panels: Vec<f32>,
    k_panels: usize,
}

impl<S: Simd> BatchBackend<S> for InlineDot4 {
    type Chunk = [f32; 5];
    const USE_2X: bool = true;
    #[inline(always)]
    fn dims(&self) -> usize {
        4
    }
    #[inline(always)]
    fn weight(chunk: Self::Chunk) -> f64 {
        f64::from(chunk[4])
    }
    #[inline(always)]
    fn assign_4(&self, simd: S, c: [Self::Chunk; 4]) -> [usize; 4] {
        let a = self.assign_2(simd, [c[0], c[1]]);
        let b = self.assign_2(simd, [c[2], c[3]]);
        [a[0], a[1], b[0], b[1]]
    }
    #[inline(always)]
    fn assign_2(&self, simd: S, c: [Self::Chunk; 2]) -> [usize; 2] {
        nearest_2x_f32_4_dot(
            simd,
            c.map(|x| [x[0], x[1], x[2], x[3]]),
            &self.panels,
            self.k_panels,
        )
    }
    #[inline(always)]
    fn assign_1(&self, simd: S, c: Self::Chunk) -> usize {
        nearest_f32_4_dot(simd, &c[..4], &self.panels, self.k_panels)
    }
    #[inline(always)]
    fn add_weighted(&self, _simd: S, c: Self::Chunk, take: f64, dst: &mut [f64]) {
        dst[0] += take * f64::from(c[0]);
        dst[1] += take * f64::from(c[1]);
        dst[2] += take * f64::from(c[2]);
        dst[3] += take * f64::from(c[3]);
    }
    fn repack(&mut self, centroids: &[f64]) {
        pack_centroids_f32_dot_panels(centroids, 4, &mut self.panels);
    }
}

struct IndexedF32Super<'a> {
    points: &'a [f32],
    panels: Vec<f32>,
    dims: usize,
    k_super: usize,
    want_dot: bool,
    use_dot: bool,
}

impl<S: Simd> BatchBackend<S> for IndexedF32Super<'_> {
    type Chunk = (u32, f64);
    #[inline(always)]
    fn dims(&self) -> usize {
        self.dims
    }
    #[inline(always)]
    fn weight(chunk: Self::Chunk) -> f64 {
        chunk.1
    }
    #[inline(always)]
    fn row_id(chunk: Self::Chunk) -> Option<usize> {
        Some(chunk.0 as usize)
    }
    #[inline(always)]
    fn assign_4(&self, simd: S, c: [Self::Chunk; 4]) -> [usize; 4] {
        let d = self.dims;
        let rows = c.map(|(r, _)| {
            let o = r as usize * d;
            &self.points[o..o + d]
        });
        if self.use_dot {
            nearest_4x8_f32_dot(simd, rows, &self.panels, d, self.k_super)
        } else {
            nearest_4x8_f32_l2(simd, rows, &self.panels, d, self.k_super)
        }
    }
    #[inline(always)]
    fn assign_1(&self, simd: S, c: Self::Chunk) -> usize {
        let o = c.0 as usize * self.dims;
        let row = &self.points[o..o + self.dims];
        if self.use_dot {
            nearest_f32_8_dot(simd, row, &self.panels, self.dims, self.k_super)
        } else {
            nearest_f32_8_l2(simd, row, &self.panels, self.dims, self.k_super)
        }
    }
    #[inline(always)]
    fn add_weighted(&self, simd: S, c: Self::Chunk, take: f64, dst: &mut [f64]) {
        let o = c.0 as usize * self.dims;
        let src = &self.points[o..o + self.dims];
        let (dc, dr) = dst.as_chunks_mut::<2>();
        let (sc, sr) = src.as_chunks::<2>();
        if take == 1.0 {
            for (d2, s2) in dc.iter_mut().zip(sc) {
                let out = f64x2::<S>::from_slice(simd, d2.as_slice())
                    + f64x2::<S>::from_slice(simd, &[f64::from(s2[0]), f64::from(s2[1])]);
                d2[0] = out[0];
                d2[1] = out[1];
            }
            for (d1, &s1) in dr.iter_mut().zip(sr) {
                *d1 += f64::from(s1);
            }
        } else {
            let take_v = f64x2::<S>::splat(simd, take);
            for (d2, s2) in dc.iter_mut().zip(sc) {
                let sv = f64x2::<S>::from_slice(simd, &[f64::from(s2[0]), f64::from(s2[1])]);
                let out = f64x2::<S>::from_slice(simd, d2.as_slice()) + take_v * sv;
                d2[0] = out[0];
                d2[1] = out[1];
            }
            for (d1, &s1) in dr.iter_mut().zip(sr) {
                *d1 += take * f64::from(s1);
            }
        }
    }
    fn repack(&mut self, centroids: &[f64]) {
        let next_dot = self.want_dot && centroids_dot_safe(centroids, self.dims);
        if next_dot != self.use_dot {
            self.panels.fill(f32::INFINITY);
            self.use_dot = next_dot;
        }
        if self.use_dot {
            pack_superpanels_f32_dot(centroids, self.dims, &mut self.panels);
        } else {
            pack_superpanels_f32_l2(centroids, self.dims, &mut self.panels);
        }
    }
}

struct IndexedF64Super<'a> {
    points: &'a [f64],
    panels: Vec<f64>,
    dims: usize,
    k_super: usize,
}

impl<S: Simd> BatchBackend<S> for IndexedF64Super<'_> {
    type Chunk = (u32, f64);
    #[inline(always)]
    fn dims(&self) -> usize {
        self.dims
    }
    #[inline(always)]
    fn weight(chunk: Self::Chunk) -> f64 {
        chunk.1
    }
    #[inline(always)]
    fn row_id(chunk: Self::Chunk) -> Option<usize> {
        Some(chunk.0 as usize)
    }
    #[inline(always)]
    fn assign_4(&self, simd: S, c: [Self::Chunk; 4]) -> [usize; 4] {
        let d = self.dims;
        let rows = c.map(|(r, _)| {
            let o = r as usize * d;
            &self.points[o..o + d]
        });
        nearest_4x4_f64_l2(simd, rows, &self.panels, d, self.k_super)
    }
    #[inline(always)]
    fn assign_1(&self, simd: S, c: Self::Chunk) -> usize {
        let o = c.0 as usize * self.dims;
        let row = &self.points[o..o + self.dims];
        nearest_4x4_f64_l2(
            simd,
            [row, row, row, row],
            &self.panels,
            self.dims,
            self.k_super,
        )[0]
    }
    #[inline(always)]
    fn add_weighted(&self, simd: S, c: Self::Chunk, take: f64, dst: &mut [f64]) {
        let o = c.0 as usize * self.dims;
        let src = &self.points[o..o + self.dims];
        let (dc, dr) = dst.as_chunks_mut::<2>();
        let (sc, sr) = src.as_chunks::<2>();
        if take == 1.0 {
            for (d2, s2) in dc.iter_mut().zip(sc) {
                let out = f64x2::<S>::from_slice(simd, d2.as_slice())
                    + f64x2::<S>::from_slice(simd, s2.as_slice());
                d2[0] = out[0];
                d2[1] = out[1];
            }
            for (d1, &s1) in dr.iter_mut().zip(sr) {
                *d1 += s1;
            }
        } else {
            let take_v = f64x2::<S>::splat(simd, take);
            for (d2, s2) in dc.iter_mut().zip(sc) {
                let out = f64x2::<S>::from_slice(simd, d2.as_slice())
                    + take_v * f64x2::<S>::from_slice(simd, s2.as_slice());
                d2[0] = out[0];
                d2[1] = out[1];
            }
            for (d1, &s1) in dr.iter_mut().zip(sr) {
                *d1 += take * s1;
            }
        }
    }
    fn repack(&mut self, centroids: &[f64]) {
        pack_superpanels_f64_l2(centroids, self.dims, &mut self.panels);
    }
}

struct EpochState<'a> {
    centroids: &'a mut [f64],
    usage: &'a mut [f64],
    batch_counts: &'a mut [f64],
    batch_sums: &'a mut [f64],
    pass_counts: &'a mut [f64],
    pass_sums: &'a mut [f64],
    touched: &'a mut Vec<usize>,
    assignments: Option<&'a mut [u32]>,
    epochs: usize,
    batch_capacity: f64,
    alpha0: f64,
    total_steps: usize,
    revival_threshold: f64,
    random: &'a mut Scramble,
}

fn split_chunks<T>(
    point_count: usize,
    weights: Option<&[f64]>,
    chunk_capacity: f64,
    make: impl Fn(usize, f64) -> T,
) -> Vec<T> {
    let mut chunks = Vec::with_capacity(point_count);
    for row in 0..point_count {
        let mut remaining = weights.map_or(1.0, |all| all[row]);
        while remaining > chunk_capacity {
            chunks.push(make(row, chunk_capacity));
            remaining -= chunk_capacity;
        }
        if remaining > 0.0 {
            chunks.push(make(row, remaining));
        }
    }
    chunks
}

fn split_inline_chunks<const D: usize, const W: usize>(
    point_count: usize,
    points_f64: &[f64],
    points_f32: Option<&[f32]>,
    weights: Option<&[f64]>,
    chunk_capacity: f64,
) -> Vec<[f32; W]> {
    let mut chunks = Vec::with_capacity(point_count);
    for row in 0..point_count {
        let o = row * D;
        let mut entry = [0.0f32; W];
        if let Some(p32) = points_f32 {
            entry[..D].copy_from_slice(&p32[o..o + D]);
        } else {
            for (dst, &src) in entry[..D].iter_mut().zip(&points_f64[o..o + D]) {
                *dst = src as f32;
            }
        }
        let mut remaining = weights.map_or(1.0, |all| all[row]);
        while remaining > chunk_capacity {
            entry[D] = chunk_capacity as f32;
            chunks.push(entry);
            remaining -= chunk_capacity;
        }
        if remaining > 0.0 {
            entry[D] = remaining as f32;
            chunks.push(entry);
        }
    }
    chunks
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn fill_batch<S: Simd, B: BatchBackend<S>, const TRACK_TOUCHED: bool>(
    simd: S,
    backend: &B,
    chunks: &[B::Chunk],
    batch_capacity: f64,
    cursor: &mut usize,
    remaining: &mut f64,
    batch_counts: &mut [f64],
    batch_sums: &mut [f64],
    touched: &mut Vec<usize>,
    mut assignments: Option<&mut [u32]>,
) {
    let dims = backend.dims();
    let mut batch_weight = 0.0f64;

    if B::USE_2X {
        while *cursor + 2 <= chunks.len() {
            let c0 = chunks[*cursor];
            let w0 = B::weight(c0);
            if *remaining != w0 {
                break;
            }
            let c = [c0, chunks[*cursor + 1]];
            let w = c.map(B::weight);
            let sum_w = w[0] + w[1];
            if batch_weight + sum_w > batch_capacity {
                break;
            }

            let assigned = backend.assign_2(simd, c);
            for m in 0..2 {
                let centroid = assigned[m];
                if TRACK_TOUCHED && batch_counts[centroid] == 0.0 {
                    touched.push(centroid);
                }
                batch_counts[centroid] += w[m];
                let sum_offset = centroid * dims;
                backend.add_weighted(
                    simd,
                    c[m],
                    w[m],
                    &mut batch_sums[sum_offset..sum_offset + dims],
                );
                if let (Some(labels), Some(row)) = (assignments.as_deref_mut(), B::row_id(c[m])) {
                    labels[row] = centroid as u32;
                }
            }

            batch_weight += sum_w;
            *cursor += 2;
            *remaining = if *cursor < chunks.len() {
                B::weight(chunks[*cursor])
            } else {
                0.0
            };
        }
    } else {
        while *cursor + 4 <= chunks.len() {
            let c0 = chunks[*cursor];
            let w0 = B::weight(c0);
            if *remaining != w0 {
                break;
            }
            let c = [
                c0,
                chunks[*cursor + 1],
                chunks[*cursor + 2],
                chunks[*cursor + 3],
            ];
            let w = c.map(B::weight);
            let sum_w = w[0] + w[1] + w[2] + w[3];
            if batch_weight + sum_w > batch_capacity {
                break;
            }

            let assigned = backend.assign_4(simd, c);
            for m in 0..4 {
                let centroid = assigned[m];
                if TRACK_TOUCHED && batch_counts[centroid] == 0.0 {
                    touched.push(centroid);
                }
                batch_counts[centroid] += w[m];
                let sum_offset = centroid * dims;
                backend.add_weighted(
                    simd,
                    c[m],
                    w[m],
                    &mut batch_sums[sum_offset..sum_offset + dims],
                );
                if let (Some(labels), Some(row)) = (assignments.as_deref_mut(), B::row_id(c[m])) {
                    labels[row] = centroid as u32;
                }
            }

            batch_weight += sum_w;
            *cursor += 4;
            *remaining = if *cursor < chunks.len() {
                B::weight(chunks[*cursor])
            } else {
                0.0
            };
        }
    }

    while *cursor < chunks.len() && batch_weight < batch_capacity {
        let chunk = chunks[*cursor];
        let take = (*remaining).min(batch_capacity - batch_weight);
        let centroid = backend.assign_1(simd, chunk);

        if TRACK_TOUCHED && batch_counts[centroid] == 0.0 {
            touched.push(centroid);
        }
        batch_counts[centroid] += take;
        let sum_offset = centroid * dims;
        backend.add_weighted(
            simd,
            chunk,
            take,
            &mut batch_sums[sum_offset..sum_offset + dims],
        );
        if let (Some(labels), Some(row)) = (assignments.as_deref_mut(), B::row_id(chunk)) {
            labels[row] = centroid as u32;
        }

        batch_weight += take;
        *remaining -= take;
        if *remaining <= 0.0 {
            *cursor += 1;
            if *cursor < chunks.len() {
                *remaining = B::weight(chunks[*cursor]);
            }
        }
    }
}

fn run_epochs<S: Simd, B: BatchBackend<S>>(
    simd: S,
    backend: &mut B,
    chunks: &mut [B::Chunk],
    state: &mut EpochState<'_>,
) -> usize {
    if chunks.is_empty() {
        return 0;
    }
    let dims = backend.dims();
    let k = state.usage.len();
    let track_touched = k > 256;
    if !track_touched {
        state.touched.clear();
        state.touched.extend(0..k);
    }
    let mut updates = 0usize;
    backend.repack(state.centroids);

    for epoch in 0..state.epochs {
        shuffle(chunks, state.random);
        let last_epoch = epoch + 1 == state.epochs;
        let mut cursor = 0usize;
        let mut remaining = B::weight(chunks[0]);

        while cursor < chunks.len() {
            if track_touched {
                fill_batch::<S, B, true>(
                    simd,
                    backend,
                    chunks,
                    state.batch_capacity,
                    &mut cursor,
                    &mut remaining,
                    state.batch_counts,
                    state.batch_sums,
                    state.touched,
                    if last_epoch {
                        state.assignments.as_deref_mut()
                    } else {
                        None
                    },
                );
            } else {
                fill_batch::<S, B, false>(
                    simd,
                    backend,
                    chunks,
                    state.batch_capacity,
                    &mut cursor,
                    &mut remaining,
                    state.batch_counts,
                    state.batch_sums,
                    state.touched,
                    if last_epoch {
                        state.assignments.as_deref_mut()
                    } else {
                        None
                    },
                );
            }

            let alpha = scheduled_alpha(state.alpha0, updates, state.total_steps);
            apply_batch(
                state.centroids,
                state.usage,
                dims,
                state.batch_counts,
                state.batch_sums,
                state.touched,
                alpha,
            );
            updates += 1;

            accumulate_and_clear_batch(
                last_epoch,
                track_touched,
                dims,
                state.touched,
                state.batch_counts,
                state.batch_sums,
                state.pass_counts,
                state.pass_sums,
            );

            if updates.is_multiple_of(CHECK_REVIVAL_EVERY) {
                let _ = revive_unused(
                    state.centroids,
                    state.usage,
                    dims,
                    state.revival_threshold,
                    state.random,
                );
            }
            if !(last_epoch && cursor >= chunks.len()) {
                backend.repack(state.centroids);
            }
        }
    }

    updates
}

/// e-means over a flat row-major buffer.
pub fn emeans<S: Simd>(
    simd: S,
    k: usize,
    epochs: usize,
    points: &[f64],
    dimensions: usize,
    options: EmeansOptions<'_>,
) -> EmeansResult {
    let point_count = if !points.is_empty() {
        points.len().checked_div(dimensions).unwrap_or(0)
    } else if let Some(p32) = options.points_f32 {
        p32.len().checked_div(dimensions).unwrap_or(0)
    } else {
        0
    };
    if point_count == 0 || dimensions == 0 || k == 0 || epochs == 0 {
        return EmeansResult {
            centroids: Vec::new(),
            dimensions,
            epochs: 0,
            updates: 0,
            batch_size: 0,
            alpha0: 0.0,
            assignments: options.capture_assignments.then(Vec::new),
        };
    }

    let weights = options.weights;
    debug_assert!(weights.is_none_or(|all| all.len() >= point_count));

    let total_weight: f64 = match weights {
        Some(all) => all.iter().take(point_count).sum(),
        None => point_count as f64,
    };
    let total_weight = total_weight.max(f64::MIN_POSITIVE);

    let batch_size = resolve_batch_size(total_weight, k, epochs, dimensions, options.batch_size);
    let alpha0 = resolve_alpha0(total_weight, k, epochs, batch_size);
    let revival_threshold = options.revival_threshold.unwrap_or(
        if dimensions <= NO_REVIVAL_MAX_DIMENSIONS || k > point_count {
            0.0
        } else {
            REVIVAL_THRESHOLD
        },
    );

    let mut entropy = options.seed.map_or_else(Random::new, Random::from_seed);
    let mut centroids = match options.initial_centroids {
        Some(given) => {
            debug_assert_eq!(given.len(), k * dimensions);
            given.to_vec()
        }
        None if points.is_empty() => {
            let p32 = options.points_f32.expect("checked non-empty above");
            get_centroids_from_f32(p32, dimensions, point_count, k, weights, &mut entropy)
        }
        None => {
            get_centroids_with_random(points, dimensions, point_count, k, weights, &mut entropy)
        }
    };
    let mut random = Scramble::from_random(&mut entropy);
    let mut usage = vec![INIT_USAGE; k];

    let batches_per_epoch = (total_weight / batch_size as f64).ceil().max(1.0) as usize;
    let total_steps = epochs.saturating_mul(batches_per_epoch);
    let batch_capacity = batch_size as f64;
    let chunk_capacity = (batch_capacity / CHUNKS_PER_BATCH).max(1.0);
    let mut assignments = options.capture_assignments.then(|| vec![0u32; point_count]);

    // Counts and sums for the batch and final pass share one allocation.
    let mut stats = vec![0.0f64; 2 * k + 2 * k * dimensions];
    let (batch_counts, rest) = stats.split_at_mut(k);
    let (batch_sums, rest) = rest.split_at_mut(k * dimensions);
    let (pass_counts, pass_sums) = rest.split_at_mut(k);
    let mut touched = Vec::with_capacity(k.min(point_count));

    let mut state = EpochState {
        centroids: &mut centroids,
        usage: &mut usage,
        batch_counts,
        batch_sums,
        pass_counts,
        pass_sums,
        touched: &mut touched,
        assignments: assignments.as_deref_mut(),
        epochs,
        batch_capacity,
        alpha0,
        total_steps,
        revival_threshold,
        random: &mut random,
    };

    let inline_eligible = options.use_f32_assignment
        && options.use_dot_product
        && !options.capture_assignments
        && chunk_capacity <= MAX_INLINE_CHUNK_WEIGHT
        && matches!(dimensions, 3 | 4);

    let updates = if inline_eligible && dimensions == 3 {
        let mut chunks = split_inline_chunks::<3, 4>(
            point_count,
            points,
            options.points_f32,
            weights,
            chunk_capacity,
        );
        let k_panels = k.div_ceil(4);
        let mut backend = InlineDot3 {
            panels: vec![f32::INFINITY; k_panels * 16],
            k_panels,
        };
        run_epochs(simd, &mut backend, &mut chunks, &mut state)
    } else if inline_eligible && dimensions == 4 {
        let mut chunks = split_inline_chunks::<4, 5>(
            point_count,
            points,
            options.points_f32,
            weights,
            chunk_capacity,
        );
        let k_panels = k.div_ceil(4);
        let mut backend = InlineDot4 {
            panels: vec![f32::INFINITY; k_panels * 20],
            k_panels,
        };
        run_epochs(simd, &mut backend, &mut chunks, &mut state)
    } else {
        debug_assert!(u32::try_from(point_count).is_ok());
        let mut chunks = split_chunks(point_count, weights, chunk_capacity, |row, w| {
            (row as u32, w)
        });
        if options.use_f32_assignment {
            let owned_f32: Vec<f32>;
            let points_f32: &[f32] = match options.points_f32 {
                Some(given) if given.len() >= point_count * dimensions => given,
                _ => {
                    owned_f32 = points.iter().map(|v| *v as f32).collect();
                    &owned_f32
                }
            };
            let k_super = k.div_ceil(8);
            let stride = if options.use_dot_product {
                (dimensions + 1) * 8
            } else {
                dimensions * 8
            };
            let mut backend = IndexedF32Super {
                points: points_f32,
                panels: vec![f32::INFINITY; k_super * stride],
                dims: dimensions,
                k_super,
                want_dot: options.use_dot_product,
                use_dot: false,
            };
            run_epochs(simd, &mut backend, &mut chunks, &mut state)
        } else {
            let k_super = k.div_ceil(4);
            let mut backend = IndexedF64Super {
                points,
                panels: vec![f64::INFINITY; k_super * dimensions * 4],
                dims: dimensions,
                k_super,
            };
            run_epochs(simd, &mut backend, &mut chunks, &mut state)
        }
    };

    finalize_centroids(pass_counts, pass_sums, &mut centroids, dimensions);

    EmeansResult {
        centroids,
        dimensions,
        epochs,
        updates,
        batch_size,
        alpha0,
        assignments,
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn accumulate_and_clear_batch(
    last_epoch: bool,
    track_touched: bool,
    dimensions: usize,
    touched: &mut Vec<usize>,
    batch_counts: &mut [f64],
    batch_sums: &mut [f64],
    pass_counts: &mut [f64],
    pass_sums: &mut [f64],
) {
    for &centroid in touched.iter() {
        let count = batch_counts[centroid];
        if count == 0.0 {
            continue;
        }
        let base = centroid * dimensions;
        if last_epoch {
            pass_counts[centroid] += count;
            for part in 0..dimensions {
                pass_sums[base + part] += batch_sums[base + part];
            }
        }
        batch_counts[centroid] = 0.0;
        batch_sums[base..base + dimensions].fill(0.0);
    }
    if track_touched {
        touched.clear();
    }
}

/// Replace each non-empty position with its mean over the final pass.
fn finalize_centroids(
    pass_counts: &[f64],
    pass_sums: &[f64],
    centroids: &mut [f64],
    dimensions: usize,
) {
    for (cluster, &count) in pass_counts.iter().enumerate() {
        if count > 0.0 {
            let base = cluster * dimensions;
            for part in 0..dimensions {
                centroids[base + part] = pass_sums[base + part] / count;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::laws::{resolve_alpha0, resolve_batch_size, round_to_power_of_two};
    use super::*;
    use crate::kmeans_triangle::get_distance_squared;

    #[test]
    fn scaling_laws_and_rounding() {
        let batch = resolve_batch_size(1_000_000.0, 32, 5, 3, None);
        assert!(batch.is_power_of_two() && batch <= 500_000);
        assert!((1..=8).contains(&resolve_batch_size(8.0, 4, 5, 3, None)));
        assert_eq!(resolve_batch_size(1_000.0, 4, 5, 3, Some(800)), 800);
        assert_eq!(resolve_batch_size(10.0, 4, 5, 3, Some(800)), 10);

        for (x, want) in [
            (0.5, 1),
            (1.0, 1),
            (2.0, 2),
            (3.0, 4),
            (4.0, 4),
            (5.0, 4),
            (6.0, 8),
            (1_000_000.0, 1_048_576),
            (f64::INFINITY, 1),
        ] {
            assert_eq!(round_to_power_of_two(x), want, "round_to_power_of_two({x})");
        }

        assert!((1e-4..=1.0).contains(&resolve_alpha0(1.0, 2, 1, 1)));
        assert!((1e-4..=1.0).contains(&resolve_alpha0(1e12, 1_000_000, 25, 1)));
        assert!((1e-4..=1.0).contains(&resolve_alpha0(1_000_000.0, 16, 5, 4_096)));
        assert!(resolve_alpha0(100_000.0, 16, 5, 4_096) > resolve_alpha0(100_000.0, 16, 5, 256));
    }

    #[test]
    fn revive_unused_preserves_donor_mass_and_avoids_collisions() {
        let mut centroids = vec![
            10.0, 10.0, 10.0, // dead
            20.0, 20.0, 20.0, // dead
            100.0, 100.0, 100.0, // healthy
            200.0, 200.0, 200.0, // healthy
        ];
        let mut usage = vec![1.0, 2.0, 500.0, 500.0];
        let mut random = Scramble::from_random(&mut Random::from_seed(42));
        assert_eq!(
            revive_unused(
                &mut centroids,
                &mut usage,
                3,
                REVIVAL_THRESHOLD,
                &mut random
            ),
            2
        );
        assert_eq!(usage, vec![250.0, 250.0, 250.0, 250.0]);
        let rows = centroids.as_chunks::<3>().0;
        for i in 0..rows.len() {
            for j in (i + 1)..rows.len() {
                assert_ne!(rows[i], rows[j], "clusters {i} and {j} collided");
            }
        }
    }

    #[test]
    fn paired_scans_match_linear_scan_with_tie_breaking() {
        use super::assignment::{
            nearest_2x_f32_3_dot, nearest_2x_f32_4_dot, nearest_4x4_f64_l2, nearest_4x8_f32_dot,
            nearest_4x8_f32_l2, nearest_f32_8_dot, nearest_f32_8_l2,
        };
        dispatch!(Level::baseline(), simd => {
            let mut state = 0x9e37_79b9_7f4a_7c15_u64;
            let mut next = || {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((state >> 33) % 256) as f64
            };

            for d in 1..=8 {
                for k in 2usize..=17 {
                    let centroids: Vec<f64> = (0..k * d).map(|_| next()).collect();
                    let c32: Vec<f32> = centroids.iter().map(|&v| v as f32).collect();
                    let k_super64 = k.div_ceil(4);
                    let mut sp64 = vec![f64::INFINITY; k_super64 * d * 4];
                    pack_superpanels_f64_l2(&centroids, d, &mut sp64);

                    let k_super32 = k.div_ceil(8);
                    let mut sp32_l2 = vec![f32::INFINITY; k_super32 * d * 8];
                    pack_superpanels_f32_l2(&c32, d, &mut sp32_l2);
                    let mut sp32_dot = vec![f32::INFINITY; k_super32 * (d + 1) * 8];
                    pack_superpanels_f32_dot(&c32, d, &mut sp32_dot);

                    let k_panels = k.div_ceil(4);
                    let mut dot = vec![f32::INFINITY; k_panels * (d + 1) * 4];
                    if d == 3 || d == 4 {
                        pack_centroids_f32_dot_panels(&centroids, d, &mut dot);
                    }

                    for _ in 0..16 {
                        let pts64: Vec<Vec<f64>> =
                            (0..4).map(|_| (0..d).map(|_| next()).collect()).collect();
                        let pts32: Vec<Vec<f32>> = pts64
                            .iter()
                            .map(|p| p.iter().map(|&v| v as f32).collect())
                            .collect();
                        let want = [0, 1, 2, 3].map(|m| {
                            (0..k)
                                .map(|c| (c, get_distance_squared(simd, &pts64[m], &centroids, d, c * d)))
                                .min_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)))
                                .unwrap()
                                .0
                        });

                        let r64 = [&pts64[0][..], &pts64[1][..], &pts64[2][..], &pts64[3][..]];
                        let r32 = [&pts32[0][..], &pts32[1][..], &pts32[2][..], &pts32[3][..]];
                        assert_eq!(nearest_4x4_f64_l2(simd, r64, &sp64, d, k_super64), want);
                        assert_eq!(nearest_4x8_f32_l2(simd, r32, &sp32_l2, d, k_super32), want);
                        assert_eq!(nearest_4x8_f32_dot(simd, r32, &sp32_dot, d, k_super32), want);
                        for m in 0..4 {
                            assert_eq!(nearest_f32_8_l2(simd, &pts32[m], &sp32_l2, d, k_super32), want[m]);
                            assert_eq!(nearest_f32_8_dot(simd, &pts32[m], &sp32_dot, d, k_super32), want[m]);
                            if d == 3 {
                                assert_eq!(nearest_f32_3_dot(simd, &pts32[m], &dot, k_panels), want[m]);
                            } else if d == 4 {
                                assert_eq!(nearest_f32_4_dot(simd, &pts32[m], &dot, k_panels), want[m]);
                            }
                        }
                        if d == 3 {
                            let pair0 = [[pts32[0][0], pts32[0][1], pts32[0][2]], [pts32[1][0], pts32[1][1], pts32[1][2]]];
                            let pair1 = [[pts32[2][0], pts32[2][1], pts32[2][2]], [pts32[3][0], pts32[3][1], pts32[3][2]]];
                            assert_eq!(nearest_2x_f32_3_dot(simd, pair0, &dot, k_panels), [want[0], want[1]]);
                            assert_eq!(nearest_2x_f32_3_dot(simd, pair1, &dot, k_panels), [want[2], want[3]]);
                        } else if d == 4 {
                            let pair0 = [[pts32[0][0], pts32[0][1], pts32[0][2], pts32[0][3]], [pts32[1][0], pts32[1][1], pts32[1][2], pts32[1][3]]];
                            let pair1 = [[pts32[2][0], pts32[2][1], pts32[2][2], pts32[2][3]], [pts32[3][0], pts32[3][1], pts32[3][2], pts32[3][3]]];
                            assert_eq!(nearest_2x_f32_4_dot(simd, pair0, &dot, k_panels), [want[0], want[1]]);
                            assert_eq!(nearest_2x_f32_4_dot(simd, pair1, &dot, k_panels), [want[2], want[3]]);
                        }
                    }
                }
            }
        });
    }
}
