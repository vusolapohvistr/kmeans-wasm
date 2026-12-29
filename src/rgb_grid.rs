//! Finite `{0..255}^3` exact Kanungo half-space cell contraction.
//!
//! Because packed 8-bit RGB lives inside a finite integer cube:
//! 1. [`RgbPaletteGrid`] is a 2-level lazy `16^3 -> 32^3` exact Voronoi cell LUT
//!    for `apply_palette`, `apply_palette_indices`, and sRGB `apply_palette_dithered`.
//!    Every cell dominance proof uses exact integer arithmetic and exact
//!    lowest-index tie-breaking (`diff <= 0` when `a < b`, else `diff < 0`).
//! 2. [`kmeans_rgb_collapsed`] and [`kmeans_rgb_raw`] partition active colours into
//!    `32^3` cells with tight integer AABBs and exact aggregate sums, skipping
//!    dominated cells in `O(1)` via Kanungo + Hamerly cell-level bounds and
//!    splitting 2-candidate boundary cells via a single exact affine half-space test.

use crate::kmeans_triangle::Random;

const G16: usize = 16 * 16 * 16;
const G32: usize = 32 * 32 * 32;
const UNVISITED: u16 = 0xFFFE;
const SPLIT: u16 = 0xFFFF;
const MAX_DRAWS_PER_PICK: usize = 64;
const MIN_POINTS_PER_CELL: usize = 6;

/// Returns `true` iff palette entry `a` strictly wins over `b` at every integer
/// RGB point inside `[lo[0]..=hi[0]] x [lo[1]..=hi[1]] x [lo[2]..=hi[2]]`,
/// preserving exact lowest-index tie-breaking.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn dominates_box_i32(
    a: [i32; 3],
    a_idx: usize,
    a_ns: i32,
    b: [i32; 3],
    b_idx: usize,
    b_ns: i32,
    lo: [i32; 3],
    hi: [i32; 3],
) -> bool {
    let dr = b[0] - a[0];
    let dg = b[1] - a[1];
    let db = b[2] - a[2];
    let xr = if dr > 0 { hi[0] } else { lo[0] };
    let xg = if dg > 0 { hi[1] } else { lo[1] };
    let xb = if db > 0 { hi[2] } else { lo[2] };
    let diff = (a_ns - b_ns) + 2 * (xr * dr + xg * dg + xb * db);
    if a_idx < b_idx { diff <= 0 } else { diff < 0 }
}

/// 2-level lazy `16^3 -> 32^3` exact Voronoi cell lookup table for `1 <= k <= 256` RGB palettes.
pub(crate) struct RgbPaletteGrid {
    pal: Vec<[i32; 3]>,
    pal_ns: Vec<i32>,
    grid16: Vec<u16>,
    parent_off: Vec<u32>,
    parent_len: Vec<u16>,
    parent_pool: Vec<u8>,
    grid32: Vec<u16>,
    child_off: Vec<u32>,
    child_len: Vec<u16>,
    child_pool: Vec<u8>,
    scratch: Vec<u8>,
}

impl RgbPaletteGrid {
    pub(crate) fn new(palette: &[u8]) -> Self {
        let k = palette.len() / 3;
        let mut pal = Vec::with_capacity(k);
        let mut pal_ns = Vec::with_capacity(k);
        for rgb in palette.as_chunks::<3>().0 {
            let r = i32::from(rgb[0]);
            let g = i32::from(rgb[1]);
            let b = i32::from(rgb[2]);
            pal.push([r, g, b]);
            pal_ns.push(r * r + g * g + b * b);
        }
        Self {
            pal,
            pal_ns,
            grid16: vec![UNVISITED; G16],
            parent_off: Vec::new(),
            parent_len: Vec::new(),
            parent_pool: Vec::new(),
            grid32: Vec::new(),
            child_off: Vec::new(),
            child_len: Vec::new(),
            child_pool: Vec::new(),
            scratch: Vec::with_capacity(k),
        }
    }

    #[inline(always)]
    pub(crate) fn lookup(&mut self, r: u8, g: u8, b: u8) -> usize {
        let k = self.pal.len();
        if k <= 1 {
            return 0;
        }
        let c16 =
            ((usize::from(r) >> 4) << 8) | ((usize::from(g) >> 4) << 4) | (usize::from(b) >> 4);
        let mut o16 = self.grid16[c16];
        if o16 < UNVISITED {
            return usize::from(o16);
        }
        if o16 == UNVISITED {
            o16 = self.resolve_cell16(c16, r, g, b);
            if o16 < UNVISITED {
                return usize::from(o16);
            }
        }
        let c32 =
            ((usize::from(r) >> 3) << 10) | ((usize::from(g) >> 3) << 5) | (usize::from(b) >> 3);
        let mut o32 = self.grid32[c32];
        if o32 < UNVISITED {
            return usize::from(o32);
        }
        if o32 == UNVISITED {
            o32 = self.resolve_cell32(c16, c32, r, g, b);
            if o32 < UNVISITED {
                return usize::from(o32);
            }
        }
        let off = self.child_off[c32] as usize;
        let len = usize::from(self.child_len[c32]);
        let ri = i32::from(r);
        let gi = i32::from(g);
        let bi = i32::from(b);
        let mut bc = usize::from(self.child_pool[off]);
        let mut bd2 = i32::MAX;
        for &cand in &self.child_pool[off..off + len] {
            let ci = usize::from(cand);
            let p = self.pal[ci];
            let dr = ri - p[0];
            let dg = gi - p[1];
            let db = bi - p[2];
            let d2 = dr * dr + dg * dg + db * db;
            if d2 < bd2 || (d2 == bd2 && ci < bc) {
                bd2 = d2;
                bc = ci;
            }
        }
        bc
    }

    #[cold]
    fn resolve_cell16(&mut self, c16: usize, r: u8, g: u8, b: u8) -> u16 {
        let k = self.pal.len();
        let lr = i32::from(r & !15);
        let lg = i32::from(g & !15);
        let lb = i32::from(b & !15);
        let lo = [lr, lg, lb];
        let hi = [lr + 15, lg + 15, lb + 15];
        let mid = [lr + 8, lg + 8, lb + 8];
        let mut best = 0usize;
        let mut best_d2 = i32::MAX;
        for c in 0..k {
            let p = self.pal[c];
            let dr = mid[0] - p[0];
            let dg = mid[1] - p[1];
            let db = mid[2] - p[2];
            let d2 = dr * dr + dg * dg + db * db;
            if d2 < best_d2 {
                best_d2 = d2;
                best = c;
            }
        }
        let a = self.pal[best];
        let a_ns = self.pal_ns[best];
        self.scratch.clear();
        self.scratch.push(best as u8);
        for c in 0..k {
            if c == best {
                continue;
            }
            if !dominates_box_i32(a, best, a_ns, self.pal[c], c, self.pal_ns[c], lo, hi) {
                self.scratch.push(c as u8);
            }
        }
        if self.scratch.len() == 1 {
            let owner = best as u16;
            self.grid16[c16] = owner;
            return owner;
        }
        if self.grid32.is_empty() {
            self.parent_off = vec![0u32; G16];
            self.parent_len = vec![0u16; G16];
            self.grid32 = vec![UNVISITED; G32];
            self.child_off = vec![0u32; G32];
            self.child_len = vec![0u16; G32];
        }
        let off = self.parent_pool.len() as u32;
        self.parent_pool.extend_from_slice(&self.scratch);
        self.parent_off[c16] = off;
        self.parent_len[c16] = self.scratch.len() as u16;
        self.grid16[c16] = SPLIT;
        SPLIT
    }

    #[cold]
    fn resolve_cell32(&mut self, c16: usize, c32: usize, r: u8, g: u8, b: u8) -> u16 {
        let lr = i32::from(r & !7);
        let lg = i32::from(g & !7);
        let lb = i32::from(b & !7);
        let lo = [lr, lg, lb];
        let hi = [lr + 7, lg + 7, lb + 7];
        let mid = [lr + 4, lg + 4, lb + 4];
        let p_off = self.parent_off[c16] as usize;
        let p_len = usize::from(self.parent_len[c16]);
        let mut best = usize::from(self.parent_pool[p_off]);
        let mut best_d2 = i32::MAX;
        for &cand in &self.parent_pool[p_off..p_off + p_len] {
            let c = usize::from(cand);
            let p = self.pal[c];
            let dr = mid[0] - p[0];
            let dg = mid[1] - p[1];
            let db = mid[2] - p[2];
            let d2 = dr * dr + dg * dg + db * db;
            if d2 < best_d2 || (d2 == best_d2 && c < best) {
                best_d2 = d2;
                best = c;
            }
        }
        let a = self.pal[best];
        let a_ns = self.pal_ns[best];
        self.scratch.clear();
        self.scratch.push(best as u8);
        for &cand in &self.parent_pool[p_off..p_off + p_len] {
            let c = usize::from(cand);
            if c == best {
                continue;
            }
            if !dominates_box_i32(a, best, a_ns, self.pal[c], c, self.pal_ns[c], lo, hi) {
                self.scratch.push(c as u8);
            }
        }
        if self.scratch.len() == 1 {
            let owner = best as u16;
            self.grid32[c32] = owner;
            return owner;
        }
        let off = self.child_pool.len() as u32;
        self.child_pool.extend_from_slice(&self.scratch);
        self.child_off[c32] = off;
        self.child_len[c32] = self.scratch.len() as u16;
        self.grid32[c32] = SPLIT;
        SPLIT
    }
}

#[derive(Clone, Copy)]
struct CellMeta {
    bx: [u8; 6],
    sum: [f64; 3],
    weight: f64,
    start: u32,
    len: u32,
    prev_owner: u32,
    prev_max_d: f64,
}

impl CellMeta {
    fn new(r: u8, g: u8, b: u8, w: f64) -> Self {
        Self {
            bx: [r, r, g, g, b, b],
            sum: [f64::from(r) * w, f64::from(g) * w, f64::from(b) * w],
            weight: w,
            start: 0,
            len: 1,
            prev_owner: u32::MAX,
            prev_max_d: f64::INFINITY,
        }
    }

    #[inline(always)]
    fn push(&mut self, r: u8, g: u8, b: u8, w: f64) {
        self.sum[0] += f64::from(r) * w;
        self.sum[1] += f64::from(g) * w;
        self.sum[2] += f64::from(b) * w;
        self.weight += w;
        self.len += 1;
        if r < self.bx[0] {
            self.bx[0] = r;
        }
        if r > self.bx[1] {
            self.bx[1] = r;
        }
        if g < self.bx[2] {
            self.bx[2] = g;
        }
        if g > self.bx[3] {
            self.bx[3] = g;
        }
        if b < self.bx[4] {
            self.bx[4] = b;
        }
        if b > self.bx[5] {
            self.bx[5] = b;
        }
    }
}

#[inline(always)]
fn dominates_box_f64(
    a: [f64; 3],
    a_ns: f64,
    b: [f64; 3],
    b_ns: f64,
    lo: [f64; 3],
    hi: [f64; 3],
) -> bool {
    let dr = b[0] - a[0];
    let dg = b[1] - a[1];
    let db = b[2] - a[2];
    let xr = if dr > 0.0 { hi[0] } else { lo[0] };
    let xg = if dg > 0.0 { hi[1] } else { lo[1] };
    let xb = if db > 0.0 { hi[2] } else { lo[2] };
    let diff = (a_ns - b_ns) + 2.0 * (xr * dr + xg * dg + xb * db);
    // Conservative guard ensures ties and near-ties go through exact `f64` boundary checks.
    diff < -1e-9
}

#[inline(always)]
fn cell_max_dist(bx: [u8; 6], c: [f64; 3]) -> f64 {
    let dx = (f64::from(bx[0]) - c[0])
        .abs()
        .max((f64::from(bx[1]) - c[0]).abs());
    let dy = (f64::from(bx[2]) - c[1])
        .abs()
        .max((f64::from(bx[3]) - c[1]).abs());
    let dz = (f64::from(bx[4]) - c[2])
        .abs()
        .max((f64::from(bx[5]) - c[2]).abs());
    (dx * dx + dy * dy + dz * dz).sqrt()
}

fn get_centroids_raw_rgb(
    slice: &[u8],
    point_count: usize,
    k: usize,
    seed: Option<u32>,
) -> Vec<f64> {
    let distinct = k.min(point_count);
    let mut random = match seed {
        Some(s) => Random::from_seed(s),
        None => Random::new(),
    };
    let mut chosen: Vec<usize> = Vec::with_capacity(distinct);
    let mut values: Vec<[u8; 3]> = Vec::with_capacity(distinct);
    for _ in 0..distinct {
        let mut candidate = 0usize;
        for _ in 0..MAX_DRAWS_PER_PICK {
            candidate = ((random.next() * (point_count as f64)) as usize).min(point_count - 1);
            let o = candidate * 3;
            let rgb = [slice[o], slice[o + 1], slice[o + 2]];
            if !values.contains(&rgb) {
                break;
            }
        }
        let o = candidate * 3;
        values.push([slice[o], slice[o + 1], slice[o + 2]]);
        chosen.push(candidate);
    }
    chosen.resize(k, *chosen.last().expect("point_count is not zero"));
    let mut centroids = Vec::with_capacity(k * 3);
    for idx in chosen {
        let o = idx * 3;
        centroids.push(f64::from(slice[o]));
        centroids.push(f64::from(slice[o + 1]));
        centroids.push(f64::from(slice[o + 2]));
    }
    centroids
}

#[allow(clippy::too_many_arguments)]
fn run_grid_lloyd(
    cells: &mut [CellMeta],
    bucket_px: &[u32],
    bucket_w: Option<&[f64]>,
    centroids_flat: &mut [f64],
    k: usize,
    max_iter: usize,
    threshold: f64,
) -> usize {
    let mut cents: Vec<[f64; 3]> = centroids_flat.as_chunks::<3>().0.to_vec();
    let mut c_ns = vec![0.0f64; k];
    let mut moves = vec![0.0f64; k];
    let mut half_min = vec![f64::MAX; k];
    let mut sums = vec![[0.0f64; 3]; k];
    let mut cnts = vec![0.0f64; k];
    let mut cands = Vec::with_capacity(k);
    let mut it = 0usize;

    while it < max_iter {
        for c in 0..k {
            let p = cents[c];
            c_ns[c] = p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
        }
        if it > 0 {
            half_min.fill(f64::MAX);
            for a in 0..k {
                let pa = cents[a];
                for b in (a + 1)..k {
                    let pb = cents[b];
                    let dr = pa[0] - pb[0];
                    let dg = pa[1] - pb[1];
                    let db = pa[2] - pb[2];
                    let h = 0.5 * (dr * dr + dg * dg + db * db).sqrt();
                    if h < half_min[a] {
                        half_min[a] = h;
                    }
                    if h < half_min[b] {
                        half_min[b] = h;
                    }
                }
            }
        }
        sums.fill([0.0; 3]);
        cnts.fill(0.0);

        for cell in cells.iter_mut() {
            if it > 0 && (cell.prev_owner as usize) < k {
                let ow = cell.prev_owner as usize;
                let updated_max = cell.prev_max_d + moves[ow];
                if k == 1 || updated_max < half_min[ow] {
                    cell.prev_max_d = updated_max;
                    sums[ow][0] += cell.sum[0];
                    sums[ow][1] += cell.sum[1];
                    sums[ow][2] += cell.sum[2];
                    cnts[ow] += cell.weight;
                    continue;
                }
            }

            let bx = cell.bx;
            let lo = [f64::from(bx[0]), f64::from(bx[2]), f64::from(bx[4])];
            let hi = [f64::from(bx[1]), f64::from(bx[3]), f64::from(bx[5])];
            let mid = [
                0.5 * (lo[0] + hi[0]),
                0.5 * (lo[1] + hi[1]),
                0.5 * (lo[2] + hi[2]),
            ];
            let mut best = 0usize;
            let mut best_d2 = f64::INFINITY;
            for (c, &p) in cents.iter().enumerate() {
                let dr = mid[0] - p[0];
                let dg = mid[1] - p[1];
                let db = mid[2] - p[2];
                let d2 = dr * dr + dg * dg + db * db;
                if d2 < best_d2 {
                    best_d2 = d2;
                    best = c;
                }
            }
            let a = cents[best];
            let a_ns = c_ns[best];
            cands.clear();
            cands.push(best);
            if bx[0] != bx[1] || bx[2] != bx[3] || bx[4] != bx[5] {
                for (c, &p) in cents.iter().enumerate() {
                    if c == best {
                        continue;
                    }
                    if !dominates_box_f64(a, a_ns, p, c_ns[c], lo, hi) {
                        cands.push(c);
                    }
                }
            }

            if cands.len() == 1 {
                cell.prev_owner = best as u32;
                cell.prev_max_d = cell_max_dist(bx, a);
                sums[best][0] += cell.sum[0];
                sums[best][1] += cell.sum[1];
                sums[best][2] += cell.sum[2];
                cnts[best] += cell.weight;
            } else {
                cell.prev_owner = u32::MAX;
                cell.prev_max_d = f64::INFINITY;
                let start = cell.start as usize;
                let end = start + cell.len as usize;
                if cands.len() == 2 {
                    let (lo_c, hi_c) = if cands[0] < cands[1] {
                        (cands[0], cands[1])
                    } else {
                        (cands[1], cands[0])
                    };
                    let plo = cents[lo_c];
                    let phi = cents[hi_c];
                    let dr = phi[0] - plo[0];
                    let dg = phi[1] - plo[1];
                    let db = phi[2] - plo[2];
                    let rhs = 0.5 * (c_ns[hi_c] - c_ns[lo_c]);
                    let mut s0 = [0.0f64; 3];
                    let mut w0 = 0.0f64;
                    if let Some(ws) = bucket_w {
                        for (&pk, &w) in bucket_px[start..end].iter().zip(&ws[start..end]) {
                            let r = f64::from(pk >> 16);
                            let g = f64::from((pk >> 8) & 255);
                            let b = f64::from(pk & 255);
                            let lhs = r * dr + g * dg + b * db;
                            let go_lo = if (lhs - rhs).abs() <= 1e-9 {
                                let d0 = (r - plo[0]) * (r - plo[0])
                                    + (g - plo[1]) * (g - plo[1])
                                    + (b - plo[2]) * (b - plo[2]);
                                let d1 = (r - phi[0]) * (r - phi[0])
                                    + (g - phi[1]) * (g - phi[1])
                                    + (b - phi[2]) * (b - phi[2]);
                                d0 <= d1
                            } else {
                                lhs <= rhs
                            };
                            if go_lo {
                                s0[0] += r * w;
                                s0[1] += g * w;
                                s0[2] += b * w;
                                w0 += w;
                            }
                        }
                    } else {
                        for &pk in &bucket_px[start..end] {
                            let r = f64::from(pk >> 16);
                            let g = f64::from((pk >> 8) & 255);
                            let b = f64::from(pk & 255);
                            let lhs = r * dr + g * dg + b * db;
                            let go_lo = if (lhs - rhs).abs() <= 1e-9 {
                                let d0 = (r - plo[0]) * (r - plo[0])
                                    + (g - plo[1]) * (g - plo[1])
                                    + (b - plo[2]) * (b - plo[2]);
                                let d1 = (r - phi[0]) * (r - phi[0])
                                    + (g - phi[1]) * (g - phi[1])
                                    + (b - phi[2]) * (b - phi[2]);
                                d0 <= d1
                            } else {
                                lhs <= rhs
                            };
                            if go_lo {
                                s0[0] += r;
                                s0[1] += g;
                                s0[2] += b;
                                w0 += 1.0;
                            }
                        }
                    }
                    sums[lo_c][0] += s0[0];
                    sums[lo_c][1] += s0[1];
                    sums[lo_c][2] += s0[2];
                    cnts[lo_c] += w0;
                    sums[hi_c][0] += cell.sum[0] - s0[0];
                    sums[hi_c][1] += cell.sum[1] - s0[1];
                    sums[hi_c][2] += cell.sum[2] - s0[2];
                    cnts[hi_c] += cell.weight - w0;
                } else if let Some(ws) = bucket_w {
                    cands.sort_unstable();
                    for (&pk, &w) in bucket_px[start..end].iter().zip(&ws[start..end]) {
                        let r = f64::from(pk >> 16);
                        let g = f64::from((pk >> 8) & 255);
                        let b = f64::from(pk & 255);
                        let mut bc = cands[0];
                        let mut bd2 = f64::INFINITY;
                        for &ci in &cands {
                            let p = cents[ci];
                            let dr = r - p[0];
                            let dg = g - p[1];
                            let db = b - p[2];
                            let d2 = dr * dr + dg * dg + db * db;
                            if d2 < bd2 {
                                bd2 = d2;
                                bc = ci;
                            }
                        }
                        sums[bc][0] += r * w;
                        sums[bc][1] += g * w;
                        sums[bc][2] += b * w;
                        cnts[bc] += w;
                    }
                } else {
                    cands.sort_unstable();
                    for &pk in &bucket_px[start..end] {
                        let r = f64::from(pk >> 16);
                        let g = f64::from((pk >> 8) & 255);
                        let b = f64::from(pk & 255);
                        let mut bc = cands[0];
                        let mut bd2 = f64::INFINITY;
                        for &ci in &cands {
                            let p = cents[ci];
                            let dr = r - p[0];
                            let dg = g - p[1];
                            let db = b - p[2];
                            let d2 = dr * dr + dg * dg + db * db;
                            if d2 < bd2 {
                                bd2 = d2;
                                bc = ci;
                            }
                        }
                        sums[bc][0] += r;
                        sums[bc][1] += g;
                        sums[bc][2] += b;
                        cnts[bc] += 1.0;
                    }
                }
            }
        }

        let mut total_sq = 0.0f64;
        let mut any_changed = false;
        for c in 0..k {
            let cnt = cnts[c];
            if cnt == 0.0 {
                moves[c] = 0.0;
                continue;
            }
            let nr = sums[c][0] / cnt;
            let ng = sums[c][1] / cnt;
            let nb = sums[c][2] / cnt;
            let old = cents[c];
            if nr != old[0] || ng != old[1] || nb != old[2] {
                any_changed = true;
            }
            let dr = nr - old[0];
            let dg = ng - old[1];
            let db = nb - old[2];
            let sq = dr * dr + dg * dg + db * db;
            moves[c] = sq.sqrt();
            total_sq += sq;
            cents[c] = [nr, ng, nb];
        }
        if total_sq < threshold {
            break;
        }
        if !any_changed {
            it = max_iter;
            break;
        }
        it += 1;
    }

    for (c, &p) in cents.iter().enumerate() {
        centroids_flat[c * 3] = p[0];
        centroids_flat[c * 3 + 1] = p[1];
        centroids_flat[c * 3 + 2] = p[2];
    }
    it
}

fn build_collapsed_cells(points: &[f64], weights: &[f64]) -> (Vec<u32>, Vec<CellMeta>) {
    let mut cell_map = vec![u32::MAX; G32];
    let mut cells: Vec<CellMeta> = Vec::new();
    for (rgb, &w) in points.as_chunks::<3>().0.iter().zip(weights) {
        let r = rgb[0] as u8;
        let g = rgb[1] as u8;
        let b = rgb[2] as u8;
        let cid =
            ((usize::from(r) >> 3) << 10) | ((usize::from(g) >> 3) << 5) | (usize::from(b) >> 3);
        let idx = cell_map[cid];
        if idx == u32::MAX {
            cell_map[cid] = cells.len() as u32;
            cells.push(CellMeta::new(r, g, b, w));
        } else {
            cells[idx as usize].push(r, g, b, w);
        }
    }
    (cell_map, cells)
}

#[allow(clippy::too_many_arguments)]
fn finish_collapsed_grid(
    points: &[f64],
    weights: &[f64],
    cell_map: &[u32],
    cells: &mut [CellMeta],
    centroids: &mut [f64],
    k: usize,
    max_iter: usize,
    threshold: f64,
) -> usize {
    let n = weights.len();
    let mut off = 0u32;
    let mut cursors = vec![0usize; cells.len()];
    for (i, cell) in cells.iter_mut().enumerate() {
        cell.start = off;
        cursors[i] = off as usize;
        off += cell.len;
    }
    let mut bucket_px = vec![0u32; n];
    let mut bucket_w = vec![0.0f64; n];
    for (rgb, &w) in points.as_chunks::<3>().0.iter().zip(weights) {
        let r = rgb[0] as u8;
        let g = rgb[1] as u8;
        let b = rgb[2] as u8;
        let cid =
            ((usize::from(r) >> 3) << 10) | ((usize::from(g) >> 3) << 5) | (usize::from(b) >> 3);
        let ci = cell_map[cid] as usize;
        let pos = cursors[ci];
        cursors[ci] = pos + 1;
        bucket_px[pos] = (u32::from(r) << 16) | (u32::from(g) << 8) | u32::from(b);
        bucket_w[pos] = w;
    }
    run_grid_lloyd(
        cells,
        &bucket_px,
        Some(&bucket_w),
        centroids,
        k,
        max_iter,
        threshold,
    )
}

/// Exact `32^3` Kanungo cell-contraction Lloyd for collapsed weighted RGB rows.
/// Returns `None` when points per active cell fall below [`MIN_POINTS_PER_CELL`],
/// without consuming any draws from `seed` / `Random`.
pub(crate) fn kmeans_rgb_collapsed(
    points: &[f64],
    weights: &[f64],
    k: usize,
    max_iter: usize,
    threshold: f64,
    seed: Option<u32>,
) -> Option<(Vec<f64>, usize)> {
    let n = weights.len();
    if n == 0 || k == 0 {
        return Some((Vec::new(), 0));
    }
    let (cell_map, mut cells) = build_collapsed_cells(points, weights);
    if n < cells.len().saturating_mul(MIN_POINTS_PER_CELL) {
        return None;
    }
    let mut centroids = crate::kmeans_triangle::get_centroids(points, 3, n, k, Some(weights), seed);
    let k = k.min(centroids.len() / 3).max(1);
    let it = finish_collapsed_grid(
        points,
        weights,
        &cell_map,
        &mut cells,
        &mut centroids,
        k,
        max_iter,
        threshold,
    );
    Some((centroids, it))
}

/// Exact `32^3` Kanungo cell-contraction Lloyd for collapsed weighted RGB rows with explicit init.
#[cfg(test)]
pub(crate) fn kmeans_rgb_collapsed_with_init(
    points: &[f64],
    weights: &[f64],
    centroids: &mut [f64],
    k: usize,
    max_iter: usize,
    threshold: f64,
) -> usize {
    let n = weights.len();
    if n == 0 || k == 0 {
        return 0;
    }
    let (cell_map, mut cells) = build_collapsed_cells(points, weights);
    finish_collapsed_grid(
        points, weights, &cell_map, &mut cells, centroids, k, max_iter, threshold,
    )
}

fn build_raw_cells(slice: &[u8]) -> (Vec<u32>, Vec<CellMeta>) {
    let mut cell_map = vec![u32::MAX; G32];
    let mut cells: Vec<CellMeta> = Vec::new();
    for rgb in slice.as_chunks::<3>().0 {
        let r = rgb[0];
        let g = rgb[1];
        let b = rgb[2];
        let cid =
            ((usize::from(r) >> 3) << 10) | ((usize::from(g) >> 3) << 5) | (usize::from(b) >> 3);
        let idx = cell_map[cid];
        if idx == u32::MAX {
            cell_map[cid] = cells.len() as u32;
            cells.push(CellMeta::new(r, g, b, 1.0));
        } else {
            cells[idx as usize].push(r, g, b, 1.0);
        }
    }
    (cell_map, cells)
}

fn finish_raw_grid(
    slice: &[u8],
    cell_map: &[u32],
    cells: &mut [CellMeta],
    centroids: &mut [f64],
    k: usize,
    max_iter: usize,
    threshold: f64,
) -> usize {
    let n = slice.len() / 3;
    let mut off = 0u32;
    let mut cursors = vec![0usize; cells.len()];
    for (i, cell) in cells.iter_mut().enumerate() {
        cell.start = off;
        cursors[i] = off as usize;
        off += cell.len;
    }
    let mut bucket_px = vec![0u32; n];
    for rgb in slice.as_chunks::<3>().0 {
        let r = rgb[0];
        let g = rgb[1];
        let b = rgb[2];
        let cid =
            ((usize::from(r) >> 3) << 10) | ((usize::from(g) >> 3) << 5) | (usize::from(b) >> 3);
        let ci = cell_map[cid] as usize;
        let pos = cursors[ci];
        cursors[ci] = pos + 1;
        bucket_px[pos] = (u32::from(r) << 16) | (u32::from(g) << 8) | u32::from(b);
    }
    run_grid_lloyd(cells, &bucket_px, None, centroids, k, max_iter, threshold)
}

/// Exact `32^3` Kanungo cell-contraction Lloyd directly over a raw `u8` RGB slice
/// (no `3 * N` `f64` expansion allocation). Returns `None` when points per active
/// cell fall below [`MIN_POINTS_PER_CELL`], without consuming any draws from `seed` / `Random`.
pub(crate) fn kmeans_rgb_raw(
    slice: &[u8],
    k: usize,
    max_iter: usize,
    threshold: f64,
    seed: Option<u32>,
) -> Option<(Vec<f64>, usize)> {
    let n = slice.len() / 3;
    if n == 0 || k == 0 {
        return Some((Vec::new(), 0));
    }
    let (cell_map, mut cells) = build_raw_cells(slice);
    if n < cells.len().saturating_mul(MIN_POINTS_PER_CELL) {
        return None;
    }
    let mut centroids = get_centroids_raw_rgb(slice, n, k, seed);
    let k = k.min(centroids.len() / 3).max(1);
    let it = finish_raw_grid(
        slice,
        &cell_map,
        &mut cells,
        &mut centroids,
        k,
        max_iter,
        threshold,
    );
    Some((centroids, it))
}

/// Exact `32^3` Kanungo cell-contraction Lloyd over a raw `u8` RGB slice with explicit init.
#[cfg(test)]
pub(crate) fn kmeans_rgb_raw_with_init(
    slice: &[u8],
    centroids: &mut [f64],
    k: usize,
    max_iter: usize,
    threshold: f64,
) -> usize {
    let n = slice.len() / 3;
    if n == 0 || k == 0 {
        return 0;
    }
    let (cell_map, mut cells) = build_raw_cells(slice);
    finish_raw_grid(
        slice, &cell_map, &mut cells, centroids, k, max_iter, threshold,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ref_lloyd_rgb(
        points: &[f64],
        weights: &[f64],
        init: &[f64],
        k: usize,
        max_iter: usize,
        threshold: f64,
    ) -> (Vec<f64>, usize) {
        let mut c = init.to_vec();
        let mut it = 0usize;
        while it < max_iter {
            let mut sums = vec![0.0f64; k * 3];
            let mut cnts = vec![0.0f64; k];
            for (p, &w) in points.as_chunks::<3>().0.iter().zip(weights) {
                let mut bc = 0usize;
                let mut bd2 = f64::INFINITY;
                for ci in 0..k {
                    let dr = p[0] - c[ci * 3];
                    let dg = p[1] - c[ci * 3 + 1];
                    let db = p[2] - c[ci * 3 + 2];
                    let d2 = dr * dr + dg * dg + db * db;
                    if d2 < bd2 {
                        bd2 = d2;
                        bc = ci;
                    }
                }
                sums[bc * 3] += p[0] * w;
                sums[bc * 3 + 1] += p[1] * w;
                sums[bc * 3 + 2] += p[2] * w;
                cnts[bc] += w;
            }
            let mut total_sq = 0.0f64;
            let mut any_changed = false;
            for (ci, &cnt) in cnts.iter().enumerate() {
                if cnt == 0.0 {
                    continue;
                }
                let mut sq = 0.0f64;
                for ch in 0..3 {
                    let idx = ci * 3 + ch;
                    let next = sums[idx] / cnt;
                    if next != c[idx] {
                        any_changed = true;
                    }
                    let d = next - c[idx];
                    sq += d * d;
                    c[idx] = next;
                }
                total_sq += sq;
            }
            if total_sq < threshold {
                break;
            }
            if !any_changed {
                it = max_iter;
                break;
            }
            it += 1;
        }
        (c, it)
    }

    #[test]
    fn grid_lloyd_matches_exact_f64_lloyd_bit_for_bit() {
        let n = 4096usize;
        let mut st = 0x1234_5678_9abc_def0_u64;
        let mut next_u8 = || -> u8 {
            st = st
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (st >> 56) as u8
        };
        let raw_uniform: Vec<u8> = (0..n * 3).map(|_| next_u8()).collect();
        let mut raw_photo = Vec::with_capacity(n * 3);
        for i in 0..n {
            let x = (i % 64) as i32;
            let y = (i / 64) as i32;
            raw_photo.push((x * 4 + (i32::from(next_u8() % 17) - 8)).clamp(0, 255) as u8);
            raw_photo.push((y * 4 + (i32::from(next_u8() % 17) - 8)).clamp(0, 255) as u8);
            raw_photo.push(((x + y) * 2 + (i32::from(next_u8() % 25) - 12)).clamp(0, 255) as u8);
        }
        let raw_solid = [42u8, 128, 200].repeat(256);

        for (name, raw) in [
            ("uniform", &raw_uniform),
            ("photo", &raw_photo),
            ("solid", &raw_solid),
        ] {
            let pts: Vec<f64> = raw.iter().copied().map(f64::from).collect();
            let ones = vec![1.0f64; raw.len() / 3];
            for k in [2usize, 8, 16, 32] {
                let init: Vec<f64> = (0..k)
                    .flat_map(|c| {
                        let o = ((c * 97) % (raw.len() / 3)) * 3;
                        [
                            f64::from(raw[o]),
                            f64::from(raw[o + 1]),
                            f64::from(raw[o + 2]),
                        ]
                    })
                    .collect();
                let (ref_c, ref_it) = ref_lloyd_rgb(&pts, &ones, &init, k, 20, 0.1);
                let mut got_raw = init.clone();
                let raw_it = kmeans_rgb_raw_with_init(raw, &mut got_raw, k, 20, 0.1);
                assert_eq!(raw_it, ref_it, "{name} raw it mismatch k={k}");
                assert_eq!(got_raw, ref_c, "{name} raw centroids mismatch k={k}");

                let mut got_col = init.clone();
                let col_it = kmeans_rgb_collapsed_with_init(&pts, &ones, &mut got_col, k, 20, 0.1);
                assert_eq!(col_it, ref_it, "{name} collapsed it mismatch k={k}");
                assert_eq!(got_col, ref_c, "{name} collapsed centroids mismatch k={k}");
            }
        }
    }

    #[test]
    fn palette_grid_matches_integer_brute_force_with_exact_ties() {
        // Construct exact equidistant ties in RGB integer space.
        let pal = vec![
            0u8, 0, 0, // 0
            20, 0, 0, // 1
            0, 20, 0, // 2
            20, 20, 0, // 3
            10, 10, 20, // 4
            128, 128, 128, // 5
            255, 255, 255, // 6
        ];
        let mut grid = RgbPaletteGrid::new(&pal);
        let k = pal.len() / 3;
        for r in (0..=255u8).step_by(5) {
            for g in (0..=255u8).step_by(5) {
                for b in (0..=255u8).step_by(5) {
                    let got = grid.lookup(r, g, b);
                    let mut bc = 0usize;
                    let mut bd2 = i32::MAX;
                    for c in 0..k {
                        let dr = i32::from(r) - i32::from(pal[c * 3]);
                        let dg = i32::from(g) - i32::from(pal[c * 3 + 1]);
                        let db = i32::from(b) - i32::from(pal[c * 3 + 2]);
                        let d2 = dr * dr + dg * dg + db * db;
                        if d2 < bd2 {
                            bd2 = d2;
                            bc = c;
                        }
                    }
                    assert_eq!(got, bc, "mismatch at ({r},{g},{b})");
                }
            }
        }
        // Verify exact tie midpoint (10, 10, 0) picks lowest index 0.
        assert_eq!(grid.lookup(10, 10, 0), 0);
        assert_eq!(grid.lookup(10, 0, 0), 0);
        assert_eq!(grid.lookup(0, 10, 0), 0);
    }
}
