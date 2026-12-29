//! Higher-order ND Hamerly tensor operator:
//! Exact Pythagorean orthogonal-subspace sandwich pruning combined with
//! composed tropical multi-move drift offsets and O(1) whole-cluster core skips.
//!
//! Works without spatial trees in arbitrary dimension `D`. When `D > rank`,
//! points are lifted into an orthonormal subspace `V ∈ R^{D×r}` plus their
//! exact cancellation-free orthogonal residual norm `e_i = ||x_c - V(V^T x_c)||`.
//! Every assignment, centroid update, and WCSS matches exact `O(NkD)` Lloyd.

use fearless_simd::{Level, Simd, SimdBase, dispatch, f64x2};

use crate::kmeans_triangle::{
    distances_2x4_f64, distances_4x_f64, get_centroids, get_distance_squared, move_centers,
    top_two_moves,
};

const NUM_SHELLS: usize = 8;
const SUBSPACE_ENERGY_THRESHOLD: f64 = 0.18;

const DEFAULT_SUBSPACE_RANK: usize = 8;
const POWER_ITERS: usize = 3;
const POWER_SAMPLE_CAP: usize = 512;
const LB_MARGIN: f64 = 1.0 - 1e-11;
const UB_MARGIN: f64 = 1.0 + 1e-11;
const UB_ABS_EPS: f64 = 1e-24;

pub struct HamerlyApplyResult {
    pub centroids: Vec<f64>,
    pub assignments: Vec<u32>,
    pub iterations: usize,
    pub dimensions: usize,
    pub full_dist_evals: u64,
    pub subspace_pruned_evals: u64,
    pub cluster_core_skips: u64,
}

pub struct HamerlyOperator {
    dims: usize,
    point_count: usize,
    rank: usize,
    use_subspace: bool,
    points: Vec<f64>,
    mean: Vec<f64>,
    /// Row-major orthonormal basis: `rank` rows of length `dims`.
    basis: Vec<f64>,
    /// Projected centered points: `point_count * rank`.
    proj_points: Vec<f64>,
    /// Exact orthogonal residual norms `||x_c - V y_i||`: length `point_count`.
    orth_norms: Vec<f64>,
    /// Pre-quantized mean-centered `i16x8` matrix for fast exact isotropic pruning.
    q_points: Option<crate::quant_dot::GlobalQuantized>,
}

#[inline(always)]
fn dot_f64<S: Simd>(simd: S, a: &[f64], b: &[f64]) -> f64 {
    let mut acc = f64x2::<S>::splat(simd, 0.0);
    let (ac, ar) = a.as_chunks::<2>();
    let (bc, br) = b.as_chunks::<2>();
    for (aa, bb) in ac.iter().zip(bc) {
        acc += f64x2::<S>::from_slice(simd, aa.as_slice())
            * f64x2::<S>::from_slice(simd, bb.as_slice());
    }
    let mut sum = acc[0] + acc[1];
    for (&x, &y) in ar.iter().zip(br) {
        sum += x * y;
    }
    sum
}

#[inline(never)]
fn sub_norm_f64<S: Simd>(
    simd: S,
    centered: &[f64],
    basis: &[f64],
    y: &[f64],
    dims: usize,
    recon: &mut [f64],
) -> f64 {
    recon.fill(0.0);
    for (a, &ya) in y.iter().enumerate() {
        let b_row = &basis[a * dims..(a + 1) * dims];
        let yv = f64x2::<S>::splat(simd, ya);
        let (rc, rr) = recon.as_chunks_mut::<2>();
        let (bc, br) = b_row.as_chunks::<2>();
        for (dst, bb) in rc.iter_mut().zip(bc) {
            let v = f64x2::<S>::from_slice(simd, dst.as_slice())
                + yv * f64x2::<S>::from_slice(simd, bb.as_slice());
            dst[0] = v[0];
            dst[1] = v[1];
        }
        for (dst, &bv) in rr.iter_mut().zip(br) {
            *dst += ya * bv;
        }
    }
    let mut acc = f64x2::<S>::splat(simd, 0.0);
    let (cc, cr) = centered.as_chunks::<2>();
    let (rc, rr) = recon.as_chunks::<2>();
    for (aa, bb) in cc.iter().zip(rc) {
        let d = f64x2::<S>::from_slice(simd, aa.as_slice())
            - f64x2::<S>::from_slice(simd, bb.as_slice());
        acc += d * d;
    }
    let mut sum = acc[0] + acc[1];
    for (&x, &r) in cr.iter().zip(rr) {
        let d = x - r;
        sum += d * d;
    }
    sum.sqrt()
}

fn orthonormalize_basis(basis: &mut [f64], rank: usize, dims: usize) {
    for a in 0..rank {
        // Two passes of Modified Gram-Schmidt for near-machine-precision orthogonality.
        for _ in 0..2 {
            for prev in 0..a {
                let mut dot = 0.0f64;
                for j in 0..dims {
                    dot += basis[a * dims + j] * basis[prev * dims + j];
                }
                for j in 0..dims {
                    basis[a * dims + j] -= dot * basis[prev * dims + j];
                }
            }
        }
        let mut ns = 0.0f64;
        for j in 0..dims {
            let v = basis[a * dims + j];
            ns += v * v;
        }
        if ns <= 1e-24 || !ns.is_finite() {
            // Canonical basis fallback with largest orthogonal residual.
            let mut best_j = a % dims;
            let mut best_res = -1.0f64;
            for cand in 0..dims {
                let mut proj_sq = 0.0f64;
                for prev in 0..a {
                    let vp = basis[prev * dims + cand];
                    proj_sq += vp * vp;
                }
                let res = 1.0 - proj_sq;
                if res > best_res {
                    best_res = res;
                    best_j = cand;
                }
            }
            let row = &mut basis[a * dims..(a + 1) * dims];
            row.fill(0.0);
            row[best_j] = 1.0;
            for prev in 0..a {
                let dot = basis[prev * dims + best_j];
                for j in 0..dims {
                    basis[a * dims + j] -= dot * basis[prev * dims + j];
                }
            }
            ns = basis[a * dims..(a + 1) * dims]
                .iter()
                .map(|v| v * v)
                .sum::<f64>();
        }
        let inv = 1.0 / ns.sqrt();
        for j in 0..dims {
            basis[a * dims + j] *= inv;
        }
    }
}

fn build_orthonormal_basis<S: Simd>(
    simd: S,
    points: &[f64],
    mean: &[f64],
    n: usize,
    dims: usize,
    rank: usize,
) -> Vec<f64> {
    let mut basis = vec![0.0f64; rank * dims];
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    for v in &mut basis {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *v = ((state >> 33) as f64 / (1u64 << 31) as f64) * 2.0 - 1.0;
    }
    orthonormalize_basis(&mut basis, rank, dims);

    let sample_count = n.min(POWER_SAMPLE_CAP);
    let step = (n / sample_count).max(1);
    let mut centered = vec![0.0f64; dims];
    let mut next = vec![0.0f64; rank * dims];
    let mut z = vec![0.0f64; rank];

    for _ in 0..POWER_ITERS {
        next.fill(0.0);
        let mut seen = 0usize;
        let mut i = 0usize;
        while i < n && seen < sample_count {
            let row = &points[i * dims..(i + 1) * dims];
            for (dst, (&x, &mu)) in centered.iter_mut().zip(row.iter().zip(mean)) {
                *dst = x - mu;
            }
            for (a, za) in z.iter_mut().enumerate() {
                *za = dot_f64(simd, &centered, &basis[a * dims..(a + 1) * dims]);
            }
            for (a, &za) in z.iter().enumerate() {
                let dst = &mut next[a * dims..(a + 1) * dims];
                for (d, &cv) in dst.iter_mut().zip(&centered) {
                    *d += za * cv;
                }
            }
            seen += 1;
            i += step;
        }
        basis.copy_from_slice(&next);
        orthonormalize_basis(&mut basis, rank, dims);
    }

    basis
}

#[inline(always)]
fn sandwich_bounds<S: Simd>(
    simd: S,
    yi: &[f64],
    e_i: f64,
    qc: &[f64],
    f_c: f64,
    rank: usize,
) -> (f64, f64) {
    let p_d2 = get_distance_squared(simd, yi, qc, rank, 0);
    let diff_e = e_i - f_c;
    let sum_e = e_i + f_c;
    let lb_sq = (p_d2 + diff_e * diff_e) * LB_MARGIN;
    let ub_sq = (p_d2 + sum_e * sum_e) * UB_MARGIN + UB_ABS_EPS;
    (lb_sq, ub_sq)
}

#[inline]
fn sandwich_bounds_4x<S: Simd>(
    simd: S,
    yi: &[f64],
    e_i: f64,
    c_proj: &[f64],
    c_orth: &[f64],
    base_c: usize,
    rank: usize,
) -> ([f64; 4], [f64; 4]) {
    let p_d2s = distances_4x_f64(
        simd,
        yi,
        c_proj,
        rank,
        [
            base_c * rank,
            (base_c + 1) * rank,
            (base_c + 2) * rank,
            (base_c + 3) * rank,
        ],
    );
    let mut lbs = [0.0f64; 4];
    let mut ubs = [0.0f64; 4];
    for m in 0..4 {
        let fc = c_orth[base_c + m];
        let diff_e = e_i - fc;
        let sum_e = e_i + fc;
        lbs[m] = (p_d2s[m] + diff_e * diff_e) * LB_MARGIN;
        ubs[m] = (p_d2s[m] + sum_e * sum_e) * UB_MARGIN + UB_ABS_EPS;
    }
    (lbs, ubs)
}

#[inline(always)]
fn add_row<S: Simd>(simd: S, dst: &mut [f64], src: &[f64], sign: f64) {
    let (dc, dr) = dst.as_chunks_mut::<2>();
    let (sc, sr) = src.as_chunks::<2>();
    if sign > 0.0 {
        for (dd, ss) in dc.iter_mut().zip(sc) {
            let v = f64x2::<S>::from_slice(simd, dd.as_slice())
                + f64x2::<S>::from_slice(simd, ss.as_slice());
            dd[0] = v[0];
            dd[1] = v[1];
        }
        for (d, &s) in dr.iter_mut().zip(sr) {
            *d += s;
        }
    } else {
        for (dd, ss) in dc.iter_mut().zip(sc) {
            let v = f64x2::<S>::from_slice(simd, dd.as_slice())
                - f64x2::<S>::from_slice(simd, ss.as_slice());
            dd[0] = v[0];
            dd[1] = v[1];
        }
        for (d, &s) in dr.iter_mut().zip(sr) {
            *d -= s;
        }
    }
}

#[inline(never)]
fn move_row<S: Simd>(simd: S, sums: &mut [f64], old_c: usize, new_c: usize, src: &[f64]) {
    let d = src.len();
    let po = old_c * d;
    let co = new_c * d;
    let (old_dst, new_dst) = if old_c < new_c {
        let (left, right) = sums.split_at_mut(co);
        (&mut left[po..po + d], &mut right[..d])
    } else {
        let (left, right) = sums.split_at_mut(po);
        (&mut right[..d], &mut left[co..co + d])
    };
    let (oc, or) = old_dst.as_chunks_mut::<2>();
    let (nc, nr) = new_dst.as_chunks_mut::<2>();
    let (sc, sr) = src.as_chunks::<2>();
    for ((oo, nn), ss) in oc.iter_mut().zip(nc.iter_mut()).zip(sc) {
        let v = f64x2::<S>::from_slice(simd, ss.as_slice());
        let o = f64x2::<S>::from_slice(simd, oo.as_slice()) - v;
        let n = f64x2::<S>::from_slice(simd, nn.as_slice()) + v;
        oo[0] = o[0];
        oo[1] = o[1];
        nn[0] = n[0];
        nn[1] = n[1];
    }
    for ((o, n), &s) in or.iter_mut().zip(nr.iter_mut()).zip(sr) {
        *o -= s;
        *n += s;
    }
}

impl HamerlyOperator {
    /// Compiles a flat row-major tensor into a Pythagorean-subspace Hamerly operator.
    pub fn build(points: &[f64], dims: usize, subspace_rank: Option<usize>) -> Self {
        let point_count = points.len().checked_div(dims).unwrap_or(0);
        if point_count == 0 || dims == 0 {
            return Self {
                dims,
                point_count: 0,
                rank: 0,
                use_subspace: false,
                points: Vec::new(),
                mean: Vec::new(),
                basis: Vec::new(),
                proj_points: Vec::new(),
                orth_norms: Vec::new(),
                q_points: None,
            };
        }

        let target_rank = subspace_rank.unwrap_or(DEFAULT_SUBSPACE_RANK).max(1);
        let rank = target_rank.min(dims);
        let use_subspace = dims > rank;
        let owned = points.to_vec();

        if !use_subspace {
            return Self {
                dims,
                point_count,
                rank: dims,
                use_subspace: false,
                points: owned,
                mean: Vec::new(),
                basis: Vec::new(),
                proj_points: Vec::new(),
                orth_norms: Vec::new(),
                q_points: None,
            };
        }

        let mut mean = vec![0.0f64; dims];
        for row in owned.chunks_exact(dims) {
            for (dst, &x) in mean.iter_mut().zip(row) {
                *dst += x;
            }
        }
        let inv_n = 1.0 / point_count as f64;
        for mu in &mut mean {
            *mu *= inv_n;
        }

        let mut basis = Vec::new();
        let mut proj_points = vec![0.0f64; point_count * rank];
        let mut orth_norms = vec![0.0f64; point_count];
        let mut total_var = 0.0f64;
        let mut orth_var = 0.0f64;
        dispatch!(Level::baseline(), simd => {
            basis = build_orthonormal_basis(simd, &owned, &mean, point_count, dims, rank);
            let mut centered = vec![0.0f64; dims];
            let mut recon = vec![0.0f64; dims];
            for (i, row) in owned.chunks_exact(dims).enumerate() {
                for (dst, (&x, &mu)) in centered.iter_mut().zip(row.iter().zip(&mean)) {
                    *dst = x - mu;
                }
                let y = &mut proj_points[i * rank..(i + 1) * rank];
                let mut proj_sq = 0.0f64;
                for (a, ya) in y.iter_mut().enumerate() {
                    let v = dot_f64(simd, &centered, &basis[a * dims..(a + 1) * dims]);
                    *ya = v;
                    proj_sq += v * v;
                }
                let e_i = sub_norm_f64(simd, &centered, &basis, y, dims, &mut recon);
                orth_norms[i] = e_i;
                let orth_sq = e_i * e_i;
                total_var += proj_sq + orth_sq;
                orth_var += orth_sq;
            }
        });

        let explained = if total_var > 0.0 {
            1.0 - orth_var / total_var
        } else {
            1.0
        };
        if explained < SUBSPACE_ENERGY_THRESHOLD {
            let q_points = if dims >= 16 {
                crate::quant_dot::GlobalQuantized::from_f64_centered(&owned, &mean, dims)
            } else {
                None
            };
            let keep_mean = if q_points.is_some() { mean } else { Vec::new() };
            return Self {
                dims,
                point_count,
                rank,
                use_subspace: false,
                points: owned,
                mean: keep_mean,
                basis: Vec::new(),
                proj_points: Vec::new(),
                orth_norms: Vec::new(),
                q_points,
            };
        }

        Self {
            dims,
            point_count,
            rank,
            use_subspace: true,
            points: owned,
            mean,
            basis,
            proj_points,
            orth_norms,
            q_points: None,
        }
    }

    pub fn point_count(&self) -> usize {
        self.point_count
    }

    pub fn dimensions(&self) -> usize {
        self.dims
    }

    pub fn subspace_rank(&self) -> usize {
        self.rank
    }

    #[allow(clippy::too_many_arguments)]
    fn project_centroids<S: Simd>(
        &self,
        simd: S,
        centroids: &[f64],
        k: usize,
        c_proj: &mut [f64],
        c_orth: &mut [f64],
        scratch: &mut [f64],
        recon: &mut [f64],
    ) {
        let d = self.dims;
        let r = self.rank;
        for c in 0..k {
            let row = &centroids[c * d..(c + 1) * d];
            for (dst, (&x, &mu)) in scratch.iter_mut().zip(row.iter().zip(&self.mean)) {
                *dst = x - mu;
            }
            let q = &mut c_proj[c * r..(c + 1) * r];
            for (a, qa) in q.iter_mut().enumerate() {
                *qa = dot_f64(simd, scratch, &self.basis[a * d..(a + 1) * d]);
            }
            c_orth[c] = sub_norm_f64(simd, scratch, &self.basis, q, d, recon);
        }
    }

    /// Runs exact Hamerly clustering using Pythagorean subspace pruning,
    /// composed tropical multi-move drift, and whole-cluster core skipping.
    pub fn apply(
        &self,
        k: usize,
        max_iter: usize,
        convergence_threshold: f64,
        seed: Option<u32>,
        initial_centroids: Option<&[f64]>,
    ) -> HamerlyApplyResult {
        let d = self.dims;
        let n = self.point_count;
        let r = self.rank;
        if n == 0 || d == 0 || k == 0 {
            return HamerlyApplyResult {
                centroids: Vec::new(),
                assignments: Vec::new(),
                iterations: 0,
                dimensions: d,
                full_dist_evals: 0,
                subspace_pruned_evals: 0,
                cluster_core_skips: 0,
            };
        }

        let mut centroids = match initial_centroids {
            Some(given) => given.to_vec(),
            None => get_centroids(&self.points, d, n, k, None, seed),
        };
        let k = k.min(centroids.len() / d).max(1);

        let mut assign = vec![0u32; n];
        let mut u_tilde = vec![0.0f64; n];
        let mut l_tilde = vec![0.0f64; n];
        let mut drift_u = vec![0.0f64; k];
        let mut drift_l = vec![0.0f64; k];
        let mut cluster_shells: Vec<[Vec<u32>; NUM_SHELLS]> = (0..k)
            .map(|_| std::array::from_fn(|_| Vec::new()))
            .collect();
        let mut shell_max_u: Vec<[f64; NUM_SHELLS]> = vec![[f64::NEG_INFINITY; NUM_SHELLS]; k];
        let mut cluster_max_u = vec![f64::NEG_INFINITY; k];
        let mut counts = vec![0.0f64; k];
        let mut sums = vec![0.0f64; k * d];
        let mut moves = vec![0.0f64; k];
        let mut half_min = vec![f64::MAX; k];
        let mut cc_half = vec![0.0f64; k * k];
        let mut neighbors: Vec<(usize, f64)> = Vec::with_capacity(k);
        let mut cand_buf: Vec<usize> = Vec::with_capacity(k);

        let mut c_proj = if self.use_subspace {
            vec![0.0f64; k * r]
        } else {
            Vec::new()
        };
        let mut c_orth = if self.use_subspace {
            vec![0.0f64; k]
        } else {
            Vec::new()
        };
        let mut lb_sq_buf = vec![0.0f64; k];
        let mut survivors = Vec::with_capacity(k);
        let mut scratch = if self.use_subspace {
            vec![0.0f64; d]
        } else {
            Vec::new()
        };
        let mut recon = if self.use_subspace {
            vec![0.0f64; d]
        } else {
            Vec::new()
        };
        let mut q_cents = if !self.use_subspace && self.q_points.is_some() {
            Some(crate::quant_dot::GlobalCentroids::empty_for(k, d))
        } else {
            None
        };
        let mut q_lo_buf = if let Some(ref qc) = q_cents {
            vec![0.0f32; 2 * qc.k_pad]
        } else {
            Vec::new()
        };
        let mut moved: Vec<(u32, usize, f64)> = Vec::new();

        let mut full_dist_evals = 0u64;
        let mut subspace_pruned_evals = 0u64;
        let mut cluster_core_skips = 0u64;
        let mut top_two = (0u32, 0.0f64, 0.0f64);
        let mut iterations = 0usize;

        dispatch!(Level::baseline(), simd => {
            if self.use_subspace {
                self.project_centroids(
                    simd,
                    &centroids,
                    k,
                    &mut c_proj,
                    &mut c_orth,
                    &mut scratch,
                    &mut recon,
                );
            }

            // Iteration 0: exact assignment via 4-way subspace sandwich (when D > r) or 2×4 full scan.
            if self.use_subspace {
                for i in 0..n {
                    let p = &self.points[i * d..(i + 1) * d];
                    let yi = &self.proj_points[i * r..(i + 1) * r];
                    let e_i = self.orth_norms[i];
                    let mut min_ub = f64::INFINITY;
                    let mut min_ub_c = 0usize;
                    let mut c = 0usize;
                    while c + 4 <= k {
                        let (lbs, ubs) =
                            sandwich_bounds_4x(simd, yi, e_i, &c_proj, &c_orth, c, r);
                        for m in 0..4 {
                            lb_sq_buf[c + m] = lbs[m];
                            if ubs[m] < min_ub {
                                min_ub = ubs[m];
                                min_ub_c = c + m;
                            }
                        }
                        c += 4;
                    }
                    while c < k {
                        let (lb, ub) = sandwich_bounds(
                            simd,
                            yi,
                            e_i,
                            &c_proj[c * r..(c + 1) * r],
                            c_orth[c],
                            r,
                        );
                        lb_sq_buf[c] = lb;
                        if ub < min_ub {
                            min_ub = ub;
                            min_ub_c = c;
                        }
                        c += 1;
                    }
                    survivors.clear();
                    let mut min_pruned_lb = f64::INFINITY;
                    for (c, &lb) in lb_sq_buf.iter().enumerate() {
                        if lb <= min_ub {
                            survivors.push(c);
                        } else if lb < min_pruned_lb {
                            min_pruned_lb = lb;
                        }
                    }
                    subspace_pruned_evals += (k - survivors.len()) as u64;
                    let (best_c, best_u, best_l) = if survivors.len() == 1 {
                        let winner = survivors[0];
                        debug_assert_eq!(winner, min_ub_c);
                        (winner, min_ub.sqrt(), min_pruned_lb.sqrt())
                    } else {
                        let mut bc = survivors[0];
                        let mut bd2 = f64::INFINITY;
                        let mut sd2 = f64::INFINITY;
                        let mut s_idx = 0usize;
                        while s_idx + 4 <= survivors.len() {
                            let cs = [
                                survivors[s_idx],
                                survivors[s_idx + 1],
                                survivors[s_idx + 2],
                                survivors[s_idx + 3],
                            ];
                            let d2s = distances_4x_f64(simd, p, &centroids, d, cs.map(|ci| ci * d));
                            for m in 0..4 {
                                let ci = cs[m];
                                let d2 = d2s[m];
                                if d2 < bd2 || (d2 == bd2 && ci < bc) {
                                    sd2 = bd2;
                                    bd2 = d2;
                                    bc = ci;
                                } else if d2 < sd2 {
                                    sd2 = d2;
                                }
                            }
                            s_idx += 4;
                        }
                        while s_idx < survivors.len() {
                            let ci = survivors[s_idx];
                            let d2 = get_distance_squared(simd, p, &centroids, d, ci * d);
                            if d2 < bd2 || (d2 == bd2 && ci < bc) {
                                sd2 = bd2;
                                bd2 = d2;
                                bc = ci;
                            } else if d2 < sd2 {
                                sd2 = d2;
                            }
                            s_idx += 1;
                        }
                        full_dist_evals += survivors.len() as u64;
                        let second_d = sd2.min(min_pruned_lb).sqrt();
                        (bc, bd2.sqrt(), second_d)
                    };

                    assign[i] = best_c as u32;
                    u_tilde[i] = best_u;
                    l_tilde[i] = best_l;
                    if best_u > cluster_max_u[best_c] {
                        cluster_max_u[best_c] = best_u;
                    }
                    counts[best_c] += 1.0;
                    add_row(simd, &mut sums[best_c * d..(best_c + 1) * d], p, 1.0);
                }
            } else if let (Some(q_pts), Some(qc)) = (&self.q_points, q_cents.as_mut())
                && qc.quantize_f64_into(q_pts, &centroids, Some(&self.mean))
            {
                // Exact global-scale i16x8 Cauchy–Schwarz Iter 0 (2×4 dot_i16x8 + f32x4 bounds).
                let mut i = 0usize;
                while i + 2 <= n {
                    let (bcs, us, ls, fe, pe) = crate::quant_dot::top2_exact_i16_2x_f64(
                        [i, i + 1],
                        &self.points,
                        &centroids,
                        d,
                        k,
                        q_pts,
                        qc,
                        &mut q_lo_buf,
                        &mut survivors,
                    );
                    full_dist_evals += fe;
                    subspace_pruned_evals += pe;
                    for r in 0..2 {
                        let p_idx = i + r;
                        let best_c = bcs[r];
                        let best_u = us[r];
                        assign[p_idx] = best_c as u32;
                        u_tilde[p_idx] = best_u;
                        l_tilde[p_idx] = ls[r];
                        if best_u > cluster_max_u[best_c] {
                            cluster_max_u[best_c] = best_u;
                        }
                        counts[best_c] += 1.0;
                        add_row(
                            simd,
                            &mut sums[best_c * d..(best_c + 1) * d],
                            &self.points[p_idx * d..(p_idx + 1) * d],
                            1.0,
                        );
                    }
                    i += 2;
                }
                if i < n {
                    let p = &self.points[i * d..(i + 1) * d];
                    let mut bc = 0usize;
                    let mut bd2 = f64::INFINITY;
                    let mut sd2 = f64::INFINITY;
                    for c in 0..k {
                        let d2 = get_distance_squared(simd, p, &centroids, d, c * d);
                        if d2 < bd2 {
                            sd2 = bd2;
                            bd2 = d2;
                            bc = c;
                        } else if d2 < sd2 {
                            sd2 = d2;
                        }
                    }
                    full_dist_evals += k as u64;
                    let best_u = bd2.sqrt();
                    assign[i] = bc as u32;
                    u_tilde[i] = best_u;
                    l_tilde[i] = sd2.sqrt();
                    if best_u > cluster_max_u[bc] {
                        cluster_max_u[bc] = best_u;
                    }
                    counts[bc] += 1.0;
                    add_row(simd, &mut sums[bc * d..(bc + 1) * d], p, 1.0);
                }
            } else {
                let mut i = 0usize;
                while i + 2 <= n {
                    let p0 = &self.points[i * d..(i + 1) * d];
                    let p1 = &self.points[(i + 1) * d..(i + 2) * d];
                    let mut bc = [0usize; 2];
                    let mut bd2 = [f64::INFINITY; 2];
                    let mut sd2 = [f64::INFINITY; 2];
                    let mut c = 0usize;
                    while c + 4 <= k {
                        let d2s = distances_2x4_f64(
                            simd,
                            p0,
                            p1,
                            &centroids,
                            d,
                            [c * d, (c + 1) * d, (c + 2) * d, (c + 3) * d],
                        );
                        for m in 0..4 {
                            let ci = c + m;
                            for (r, row_d2) in d2s.iter().enumerate() {
                                let d2 = row_d2[m];
                                if d2 < bd2[r] {
                                    sd2[r] = bd2[r];
                                    bd2[r] = d2;
                                    bc[r] = ci;
                                } else if d2 < sd2[r] {
                                    sd2[r] = d2;
                                }
                            }
                        }
                        c += 4;
                    }
                    while c < k {
                        let d2_0 = get_distance_squared(simd, p0, &centroids, d, c * d);
                        if d2_0 < bd2[0] {
                            sd2[0] = bd2[0];
                            bd2[0] = d2_0;
                            bc[0] = c;
                        } else if d2_0 < sd2[0] {
                            sd2[0] = d2_0;
                        }
                        let d2_1 = get_distance_squared(simd, p1, &centroids, d, c * d);
                        if d2_1 < bd2[1] {
                            sd2[1] = bd2[1];
                            bd2[1] = d2_1;
                            bc[1] = c;
                        } else if d2_1 < sd2[1] {
                            sd2[1] = d2_1;
                        }
                        c += 1;
                    }
                    full_dist_evals += (2 * k) as u64;
                    for r in 0..2 {
                        let idx_pt = i + r;
                        let best_c = bc[r];
                        let best_u = bd2[r].sqrt();
                        assign[idx_pt] = best_c as u32;
                        u_tilde[idx_pt] = best_u;
                        l_tilde[idx_pt] = sd2[r].sqrt();
                        if best_u > cluster_max_u[best_c] {
                            cluster_max_u[best_c] = best_u;
                        }
                        counts[best_c] += 1.0;
                        add_row(
                            simd,
                            &mut sums[best_c * d..(best_c + 1) * d],
                            if r == 0 { p0 } else { p1 },
                            1.0,
                        );
                    }
                    i += 2;
                }
                if i < n {
                    let p = &self.points[i * d..(i + 1) * d];
                    let mut bc = 0usize;
                    let mut bd2 = f64::INFINITY;
                    let mut sd2 = f64::INFINITY;
                    let mut c = 0usize;
                    while c + 4 <= k {
                        let d2s = distances_4x_f64(
                            simd,
                            p,
                            &centroids,
                            d,
                            [c * d, (c + 1) * d, (c + 2) * d, (c + 3) * d],
                        );
                        for (m, &d2) in d2s.iter().enumerate() {
                            let ci = c + m;
                            if d2 < bd2 {
                                sd2 = bd2;
                                bd2 = d2;
                                bc = ci;
                            } else if d2 < sd2 {
                                sd2 = d2;
                            }
                        }
                        c += 4;
                    }
                    while c < k {
                        let d2 = get_distance_squared(simd, p, &centroids, d, c * d);
                        if d2 < bd2 {
                            sd2 = bd2;
                            bd2 = d2;
                            bc = c;
                        } else if d2 < sd2 {
                            sd2 = d2;
                        }
                        c += 1;
                    }
                    full_dist_evals += k as u64;
                    let best_u = bd2.sqrt();
                    assign[i] = bc as u32;
                    u_tilde[i] = best_u;
                    l_tilde[i] = sd2.sqrt();
                    if best_u > cluster_max_u[bc] {
                        cluster_max_u[bc] = best_u;
                    }
                    counts[bc] += 1.0;
                    add_row(simd, &mut sums[bc * d..(bc + 1) * d], p, 1.0);
                }
            }

            // Partition each cluster into concentric annular radial shells.
            for (i, &ac) in assign.iter().enumerate() {
                let c = ac as usize;
                let r_max = cluster_max_u[c];
                let u = u_tilde[i];
                let s = if r_max > 0.0 && r_max.is_finite() {
                    ((u / r_max) * 7.999_999) as usize
                } else {
                    0
                }
                .min(NUM_SHELLS - 1);
                cluster_shells[c][s].push(i as u32);
                if u > shell_max_u[c][s] {
                    shell_max_u[c][s] = u;
                }
            }

            while iterations < max_iter {
                if iterations > 0 {
                    if self.use_subspace {
                        self.project_centroids(
                            simd,
                            &centroids,
                            k,
                            &mut c_proj,
                            &mut c_orth,
                            &mut scratch,
                            &mut recon,
                        );
                    }
                    let q_iter_ok = if let (Some(q_pts), Some(qc)) = (&self.q_points, q_cents.as_mut())
                    {
                        qc.quantize_f64_into(q_pts, &centroids, Some(&self.mean))
                    } else {
                        false
                    };
                    half_min.fill(f64::MAX);
                    if k >= 2 {
                        for i in 0..k {
                            let ci = &centroids[i * d..(i + 1) * d];
                            cc_half[i * k + i] = 0.0;
                            for j in (i + 1)..k {
                                let half = 0.5
                                    * get_distance_squared(simd, ci, &centroids, d, j * d).sqrt();
                                cc_half[i * k + j] = half;
                                cc_half[j * k + i] = half;
                                if half < half_min[i] {
                                    half_min[i] = half;
                                }
                                if half < half_min[j] {
                                    half_min[j] = half;
                                }
                            }
                        }
                    }

                    let (r1, m1, m2) = top_two;
                    for c in 0..k {
                        drift_u[c] += moves[c];
                        drift_l[c] += if c as u32 == r1 { m2 } else { m1 };
                    }
                    // Overflow safety for pathological scales.
                    if drift_u.iter().chain(&drift_l).any(|&v| v > 1e100 || !v.is_finite()) {
                        for i in 0..n {
                            u_tilde[i] = f64::INFINITY;
                            l_tilde[i] = 0.0;
                        }
                        for c in 0..k {
                            cluster_max_u[c] = f64::NEG_INFINITY;
                            for s in 0..NUM_SHELLS {
                                if !cluster_shells[c][s].is_empty() {
                                    shell_max_u[c][s] = f64::INFINITY;
                                    cluster_max_u[c] = f64::INFINITY;
                                } else {
                                    shell_max_u[c][s] = f64::NEG_INFINITY;
                                }
                            }
                        }
                        drift_u.fill(0.0);
                        drift_l.fill(0.0);
                    }

                    moved.clear();
                    for c in 0..k {
                        let du = drift_u[c];
                        let dl = drift_l[c];
                        let hm = half_min[c];
                        let r_c = (cluster_max_u[c] + du) * (1.0 + 1e-12) + 1e-24;
                        let mut neighbors_built = false;
                        let mut min_pruned_half = f64::INFINITY;
                        let core_thresh = hm - du;
                        let gap_thresh = -(du + dl);
                        let mut new_cluster_max_u = f64::NEG_INFINITY;

                        for s in 0..NUM_SHELLS {
                            if cluster_shells[c][s].is_empty() {
                                shell_max_u[c][s] = f64::NEG_INFINITY;
                                continue;
                            }
                            // O(1) whole-shell radial core skip (immune to outer-shell outliers).
                            if k == 1 || shell_max_u[c][s] + du < hm {
                                cluster_core_skips += 1;
                                if shell_max_u[c][s] > new_cluster_max_u {
                                    new_cluster_max_u = shell_max_u[c][s];
                                }
                                continue;
                            }

                            if !neighbors_built {
                                neighbors.clear();
                                min_pruned_half = f64::INFINITY;
                                let row = &cc_half[c * k..(c + 1) * k];
                                for (b, &h) in row.iter().enumerate() {
                                    if b == c {
                                        continue;
                                    }
                                    if h <= r_c {
                                        neighbors.push((b, h));
                                    } else if h < min_pruned_half {
                                        min_pruned_half = h;
                                    }
                                }
                                neighbors.sort_unstable_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
                                neighbors_built = true;
                            }

                            let mut new_shell_max_u = f64::NEG_INFINITY;
                            let mut pos = 0usize;

                            while pos < cluster_shells[c][s].len() {
                                let i = cluster_shells[c][s][pos] as usize;
                                let ut = u_tilde[i];
                                let lt = l_tilde[i];
                                if ut < core_thresh || (ut - lt) < gap_thresh {
                                    if ut > new_shell_max_u {
                                        new_shell_max_u = ut;
                                    }
                                    pos += 1;
                                    continue;
                                }

                                let bound = (lt - dl).max(hm);
                                let p = &self.points[i * d..(i + 1) * d];

                                // Subspace or i16x8 upper-bound tighten before paying a full-D distance.
                                if self.use_subspace {
                                    let yi = &self.proj_points[i * r..(i + 1) * r];
                                    let e_i = self.orth_norms[i];
                                    let (_, ub_c) = sandwich_bounds(
                                        simd,
                                        yi,
                                        e_i,
                                        &c_proj[c * r..(c + 1) * r],
                                        c_orth[c],
                                        r,
                                    );
                                    let ub_d = ub_c.sqrt();
                                    if ub_d < bound {
                                        let next_ut = ub_d - du;
                                        u_tilde[i] = next_ut;
                                        if next_ut > new_shell_max_u {
                                            new_shell_max_u = next_ut;
                                        }
                                        subspace_pruned_evals += 1;
                                        pos += 1;
                                        continue;
                                    }
                                } else if q_iter_ok
                                    && let (Some(q_pts), Some(qc)) = (&self.q_points, &q_cents)
                                {
                                    let ub_d =
                                        crate::quant_dot::tighten_upper_i16(q_pts, i, qc, c);
                                    if ub_d < bound {
                                        let next_ut = ub_d - du;
                                        u_tilde[i] = next_ut;
                                        if next_ut > new_shell_max_u {
                                            new_shell_max_u = next_ut;
                                        }
                                        subspace_pruned_evals += 1;
                                        pos += 1;
                                        continue;
                                    }
                                }

                                let cur_d2 = get_distance_squared(simd, p, &centroids, d, c * d);
                                full_dist_evals += 1;
                                let cur_d = cur_d2.sqrt();
                                let tightened_ut = cur_d - du;
                                u_tilde[i] = tightened_ut;
                                if cur_d < bound {
                                    if tightened_ut > new_shell_max_u {
                                        new_shell_max_u = tightened_ut;
                                    }
                                    pos += 1;
                                    continue;
                                }

                                // Sorted Voronoi neighbor filter.
                                cand_buf.clear();
                                let mut h_skip = min_pruned_half;
                                for &(b, h) in &neighbors {
                                    if h <= cur_d {
                                        cand_buf.push(b);
                                    } else {
                                        h_skip = h;
                                        break;
                                    }
                                }
                                let min_neighbor_lb = if h_skip.is_finite() {
                                    ((2.0 * h_skip - cur_d) * (1.0 - 1e-12)).max(0.0)
                                } else {
                                    f64::INFINITY
                                };

                                let mut min_subspace_lb = f64::INFINITY;
                                if self.use_subspace && !cand_buf.is_empty() {
                                    let yi = &self.proj_points[i * r..(i + 1) * r];
                                    let e_i = self.orth_norms[i];
                                    survivors.clear();
                                    for &cc in &cand_buf {
                                        let (lb, _) = sandwich_bounds(
                                            simd,
                                            yi,
                                            e_i,
                                            &c_proj[cc * r..(cc + 1) * r],
                                            c_orth[cc],
                                            r,
                                        );
                                        if lb <= cur_d2 {
                                            survivors.push(cc);
                                        } else if lb < min_subspace_lb {
                                            min_subspace_lb = lb;
                                        }
                                    }
                                    subspace_pruned_evals +=
                                        (cand_buf.len() - survivors.len()) as u64;
                                } else if q_iter_ok
                                    && !cand_buf.is_empty()
                                    && let (Some(q_pts), Some(qc)) = (&self.q_points, &q_cents)
                                {
                                    min_subspace_lb = crate::quant_dot::filter_candidates_i16(
                                        q_pts,
                                        i,
                                        qc,
                                        &cand_buf,
                                        cur_d2,
                                        &mut survivors,
                                    );
                                    subspace_pruned_evals +=
                                        (cand_buf.len() - survivors.len()) as u64;
                                } else {
                                    survivors.clear();
                                    survivors.extend_from_slice(&cand_buf);
                                }

                                let mut best_c = c;
                                let mut bd2 = cur_d2;
                                let mut sd2 = f64::INFINITY;
                                let mut s_idx = 0usize;
                                while s_idx + 4 <= survivors.len() {
                                    let cs = [
                                        survivors[s_idx],
                                        survivors[s_idx + 1],
                                        survivors[s_idx + 2],
                                        survivors[s_idx + 3],
                                    ];
                                    let d2s = distances_4x_f64(
                                        simd,
                                        p,
                                        &centroids,
                                        d,
                                        cs.map(|cc| cc * d),
                                    );
                                    for m in 0..4 {
                                        let cc = cs[m];
                                        let d2 = d2s[m];
                                        if d2 < bd2 || (d2 == bd2 && cc < best_c) {
                                            sd2 = bd2;
                                            bd2 = d2;
                                            best_c = cc;
                                        } else if d2 < sd2 {
                                            sd2 = d2;
                                        }
                                    }
                                    s_idx += 4;
                                }
                                while s_idx < survivors.len() {
                                    let cc = survivors[s_idx];
                                    let d2 = get_distance_squared(simd, p, &centroids, d, cc * d);
                                    if d2 < bd2 || (d2 == bd2 && cc < best_c) {
                                        sd2 = bd2;
                                        bd2 = d2;
                                        best_c = cc;
                                    } else if d2 < sd2 {
                                        sd2 = d2;
                                    }
                                    s_idx += 1;
                                }
                                full_dist_evals += survivors.len() as u64;
                                let new_u = bd2.sqrt();
                                let new_l = sd2.min(min_subspace_lb).sqrt().min(min_neighbor_lb);

                                if best_c != c {
                                    assign[i] = best_c as u32;
                                    counts[c] -= 1.0;
                                    counts[best_c] += 1.0;
                                    move_row(simd, &mut sums, c, best_c, p);
                                    l_tilde[i] = new_l + drift_l[best_c];
                                    cluster_shells[c][s].swap_remove(pos);
                                    moved.push((i as u32, best_c, new_u));
                                } else {
                                    let next_ut = new_u - du;
                                    u_tilde[i] = next_ut;
                                    l_tilde[i] = new_l + dl;
                                    if next_ut > new_shell_max_u {
                                        new_shell_max_u = next_ut;
                                    }
                                    pos += 1;
                                }
                            }
                            shell_max_u[c][s] = new_shell_max_u;
                            if new_shell_max_u > new_cluster_max_u {
                                new_cluster_max_u = new_shell_max_u;
                            }
                        }
                        cluster_max_u[c] = new_cluster_max_u;
                    }

                    for &(idx, dst, new_u) in &moved {
                        let du_dst = drift_u[dst];
                        let next_ut = new_u - du_dst;
                        u_tilde[idx as usize] = next_ut;
                        let actual_r_max = (cluster_max_u[dst] + du_dst).max(new_u);
                        let dst_s = if actual_r_max > 0.0 && actual_r_max.is_finite() {
                            ((new_u / actual_r_max) * 7.999_999) as usize
                        } else {
                            0
                        }
                        .min(NUM_SHELLS - 1);
                        cluster_shells[dst][dst_s].push(idx);
                        if next_ut > shell_max_u[dst][dst_s] {
                            shell_max_u[dst][dst_s] = next_ut;
                        }
                        if next_ut > cluster_max_u[dst] {
                            cluster_max_u[dst] = next_ut;
                        }
                    }
                }

                let (total_sq, any_changed) =
                    move_centers(&mut centroids, &sums, &counts, d, k, &mut moves);
                if total_sq < convergence_threshold {
                    break;
                }
                if !any_changed {
                    iterations = max_iter;
                    break;
                }
                top_two = top_two_moves(&moves).unwrap_or((0, 0.0, 0.0));
                iterations += 1;
            }
        });

        HamerlyApplyResult {
            centroids,
            assignments: assign,
            iterations,
            dimensions: d,
            full_dist_evals,
            subspace_pruned_evals,
            cluster_core_skips,
        }
    }

    /// Exact assignment using the Pythagorean orthogonal-subspace sandwich filter.
    pub fn assign(&self, centroids: &[f64]) -> Vec<u32> {
        let d = self.dims;
        let n = self.point_count;
        let r = self.rank;
        let k = centroids.len().checked_div(d).unwrap_or(0);
        if n == 0 || d == 0 || k == 0 {
            return Vec::new();
        }
        if k == 1 {
            return vec![0u32; n];
        }
        if !self.use_subspace {
            if k >= 4
                && let Some(ref q_pts) = self.q_points
                && let Some(out) = crate::quant_dot::assign_exact_i16_f64_prequant(
                    &self.points,
                    q_pts,
                    Some(&self.mean),
                    centroids,
                    d,
                )
            {
                return out;
            }
            return crate::tensor::assign_f64(&self.points, centroids, d);
        }

        let mut c_proj = vec![0.0f64; k * r];
        let mut c_orth = vec![0.0f64; k];
        let mut scratch = vec![0.0f64; d];
        let mut recon = vec![0.0f64; d];
        let mut lb_sq_buf = vec![0.0f64; k];
        let mut survivors = Vec::with_capacity(k);
        let mut out = vec![0u32; n];

        dispatch!(Level::baseline(), simd => {
            self.project_centroids(
                simd,
                centroids,
                k,
                &mut c_proj,
                &mut c_orth,
                &mut scratch,
                &mut recon,
            );
            for (i, slot) in out.iter_mut().enumerate().take(n) {
                let yi = &self.proj_points[i * r..(i + 1) * r];
                let e_i = self.orth_norms[i];
                let mut min_ub = f64::INFINITY;
                let mut c = 0usize;
                while c + 4 <= k {
                    let (lbs, ubs) = sandwich_bounds_4x(simd, yi, e_i, &c_proj, &c_orth, c, r);
                    for m in 0..4 {
                        lb_sq_buf[c + m] = lbs[m];
                        if ubs[m] < min_ub {
                            min_ub = ubs[m];
                        }
                    }
                    c += 4;
                }
                while c < k {
                    let (lb, ub) = sandwich_bounds(
                        simd,
                        yi,
                        e_i,
                        &c_proj[c * r..(c + 1) * r],
                        c_orth[c],
                        r,
                    );
                    lb_sq_buf[c] = lb;
                    if ub < min_ub {
                        min_ub = ub;
                    }
                    c += 1;
                }
                survivors.clear();
                for (c, &lb) in lb_sq_buf.iter().enumerate() {
                    if lb <= min_ub {
                        survivors.push(c);
                    }
                }
                if survivors.len() == 1 {
                    *slot = survivors[0] as u32;
                } else {
                    let p = &self.points[i * d..(i + 1) * d];
                    let mut bc = survivors[0];
                    let mut bd2 = f64::INFINITY;
                    let mut s_idx = 0usize;
                    while s_idx + 4 <= survivors.len() {
                        let cs = [
                            survivors[s_idx],
                            survivors[s_idx + 1],
                            survivors[s_idx + 2],
                            survivors[s_idx + 3],
                        ];
                        let d2s = distances_4x_f64(simd, p, centroids, d, cs.map(|ci| ci * d));
                        for m in 0..4 {
                            let ci = cs[m];
                            let d2 = d2s[m];
                            if d2 < bd2 || (d2 == bd2 && ci < bc) {
                                bd2 = d2;
                                bc = ci;
                            }
                        }
                        s_idx += 4;
                    }
                    while s_idx < survivors.len() {
                        let ci = survivors[s_idx];
                        let d2 = get_distance_squared(simd, p, centroids, d, ci * d);
                        if d2 < bd2 || (d2 == bd2 && ci < bc) {
                            bd2 = d2;
                            bc = ci;
                        }
                        s_idx += 1;
                    }
                    *slot = bc as u32;
                }
            }
        });
        out
    }

    /// Exact total WCSS / inertia via the Pythagorean subspace sandwich filter.
    pub fn inertia(&self, centroids: &[f64]) -> f64 {
        let d = self.dims;
        let n = self.point_count;
        let r = self.rank;
        let k = centroids.len().checked_div(d).unwrap_or(0);
        if n == 0 || d == 0 || k == 0 {
            return 0.0;
        }
        if !self.use_subspace {
            let idxs = crate::tensor::assign_f64(&self.points, centroids, d);
            return crate::tensor::inertia(&self.points, centroids, &idxs, d);
        }

        let mut c_proj = vec![0.0f64; k * r];
        let mut c_orth = vec![0.0f64; k];
        let mut scratch = vec![0.0f64; d];
        let mut recon = vec![0.0f64; d];
        let mut lb_sq_buf = vec![0.0f64; k];
        let mut survivors = Vec::with_capacity(k);
        let mut total = 0.0f64;

        dispatch!(Level::baseline(), simd => {
            self.project_centroids(
                simd,
                centroids,
                k,
                &mut c_proj,
                &mut c_orth,
                &mut scratch,
                &mut recon,
            );
            for i in 0..n {
                let p = &self.points[i * d..(i + 1) * d];
                let yi = &self.proj_points[i * r..(i + 1) * r];
                let e_i = self.orth_norms[i];
                let mut min_ub = f64::INFINITY;
                let mut c = 0usize;
                while c + 4 <= k {
                    let (lbs, ubs) = sandwich_bounds_4x(simd, yi, e_i, &c_proj, &c_orth, c, r);
                    for m in 0..4 {
                        lb_sq_buf[c + m] = lbs[m];
                        if ubs[m] < min_ub {
                            min_ub = ubs[m];
                        }
                    }
                    c += 4;
                }
                while c < k {
                    let (lb, ub) = sandwich_bounds(
                        simd,
                        yi,
                        e_i,
                        &c_proj[c * r..(c + 1) * r],
                        c_orth[c],
                        r,
                    );
                    lb_sq_buf[c] = lb;
                    if ub < min_ub {
                        min_ub = ub;
                    }
                    c += 1;
                }
                survivors.clear();
                for (c, &lb) in lb_sq_buf.iter().enumerate() {
                    if lb <= min_ub {
                        survivors.push(c);
                    }
                }
                let mut best_d2 = f64::INFINITY;
                let mut s_idx = 0usize;
                while s_idx + 4 <= survivors.len() {
                    let cs = [
                        survivors[s_idx],
                        survivors[s_idx + 1],
                        survivors[s_idx + 2],
                        survivors[s_idx + 3],
                    ];
                    let d2s = distances_4x_f64(simd, p, centroids, d, cs.map(|ci| ci * d));
                    for &d2 in &d2s {
                        if d2 < best_d2 {
                            best_d2 = d2;
                        }
                    }
                    s_idx += 4;
                }
                while s_idx < survivors.len() {
                    let d2 = get_distance_squared(simd, p, centroids, d, survivors[s_idx] * d);
                    if d2 < best_d2 {
                        best_d2 = d2;
                    }
                    s_idx += 1;
                }
                total += best_d2;
            }
        });
        total
    }
}
