//! Exact Centered Dual-Gram k-means core for wide tensors (`D >= 2N`).
//!
//! Because every centroid is a convex combination of assigned rows,
//! `C = D^{-1} Z^T X`, the entire inner loop operates purely on the symmetric
//! Gram tensor `K = X X^T ∈ R^{N×N}` in `O(N k)` per iteration — completely
//! independent of `D` — with exact incremental column updates when few points move.

use fearless_simd::{Level, Simd, SimdBase, dispatch, f32x4};

use crate::kmeans_triangle::KmeansF32Result;
use crate::tensor::gram_4x4_f32;

#[inline(always)]
fn dot_f32<S: Simd>(simd: S, a: &[f32], b: &[f32]) -> f32 {
    let mut acc = f32x4::<S>::splat(simd, 0.0);
    let (ac, ar) = a.as_chunks::<4>();
    let (bc, br) = b.as_chunks::<4>();
    for (aa, bb) in ac.iter().zip(bc) {
        acc += f32x4::<S>::from_slice(simd, aa.as_slice())
            * f32x4::<S>::from_slice(simd, bb.as_slice());
    }
    let mut sum = (acc[0] + acc[1]) + (acc[2] + acc[3]);
    for (&x, &y) in ar.iter().zip(br) {
        sum += x * y;
    }
    sum
}

#[inline(always)]
fn norm_sq_f32<S: Simd>(simd: S, row: &[f32]) -> f32 {
    dot_f32(simd, row, row)
}

#[inline(never)]
fn build_gram_matrix<S: Simd>(simd: S, x_c: &[f32], n: usize, d: usize) -> Vec<f32> {
    let mut gram = vec![0.0f32; n * n];
    let mut bi = 0usize;
    while bi + 4 <= n {
        let p_rows = [
            &x_c[bi * d..(bi + 1) * d],
            &x_c[(bi + 1) * d..(bi + 2) * d],
            &x_c[(bi + 2) * d..(bi + 3) * d],
            &x_c[(bi + 3) * d..(bi + 4) * d],
        ];
        let mut bj = bi;
        while bj + 4 <= n {
            let q_rows = [
                &x_c[bj * d..(bj + 1) * d],
                &x_c[(bj + 1) * d..(bj + 2) * d],
                &x_c[(bj + 2) * d..(bj + 3) * d],
                &x_c[(bj + 3) * d..(bj + 4) * d],
            ];
            let block = gram_4x4_f32(simd, p_rows, q_rows);
            for (r, brow) in block.iter().enumerate() {
                let row_i = bi + r;
                for (c, &v) in brow.iter().enumerate() {
                    let col_j = bj + c;
                    gram[row_i * n + col_j] = v;
                    gram[col_j * n + row_i] = v;
                }
            }
            bj += 4;
        }
        while bj < n {
            let q_row = &x_c[bj * d..(bj + 1) * d];
            for (r, p_row) in p_rows.iter().enumerate() {
                let row_i = bi + r;
                let v = dot_f32(simd, p_row, q_row);
                gram[row_i * n + bj] = v;
                gram[bj * n + row_i] = v;
            }
            bj += 1;
        }
        bi += 4;
    }
    while bi < n {
        let p_row = &x_c[bi * d..(bi + 1) * d];
        for bj in bi..n {
            let q_row = &x_c[bj * d..(bj + 1) * d];
            let v = dot_f32(simd, p_row, q_row);
            gram[bi * n + bj] = v;
            gram[bj * n + bi] = v;
        }
        bi += 1;
    }
    gram
}

fn rebuild_s_mat(gram: &[f32], assign: &[u32], n: usize, k: usize, s_mat: &mut [f64]) {
    s_mat.fill(0.0);
    for (j, &cj) in assign.iter().enumerate() {
        let c = cj as usize;
        let k_row = &gram[j * n..(j + 1) * n];
        for (i, &kv) in k_row.iter().enumerate() {
            s_mat[i * k + c] += f64::from(kv);
        }
    }
}

/// Runs exact centered Dual-Gram k-means on wide tensors (`D >= 2N`).
/// Returns `None` if centering encounters non-finite values or an unsafe scale,
/// allowing the caller to fall back cleanly to the primal path.
pub(crate) fn kmeans_dual_gram_f32(
    data: &[f32],
    init_centroids: &[f32],
    d: usize,
    n: usize,
    k: usize,
    max_iter: usize,
    threshold: f64,
) -> Option<KmeansF32Result> {
    if n == 0 || d == 0 || k == 0 {
        return Some(KmeansF32Result {
            centroids: Vec::new(),
            assignments: Vec::new(),
            iterations: 0,
        });
    }

    // 1. Global mean centering in f64 for E(D) translation-quotient stability.
    let mut mu = vec![0.0f64; d];
    for row in data.chunks_exact(d) {
        for (dst, &v) in mu.iter_mut().zip(row) {
            *dst += f64::from(v);
        }
    }
    let inv_n_all = 1.0 / n as f64;
    for m in &mut mu {
        if !m.is_finite() {
            return None;
        }
        *m *= inv_n_all;
    }

    let mut x_c = vec![0.0f32; n * d];
    for (i, row) in data.chunks_exact(d).enumerate() {
        let dst = &mut x_c[i * d..(i + 1) * d];
        for (out, (&v, &m)) in dst.iter_mut().zip(row.iter().zip(&mu)) {
            let cv = (f64::from(v) - m) as f32;
            if !cv.is_finite() {
                return None;
            }
            *out = cv;
        }
    }
    let mut c0_c = vec![0.0f32; k * d];
    for (c, row) in init_centroids.chunks_exact(d).enumerate() {
        let dst = &mut c0_c[c * d..(c + 1) * d];
        for (out, (&v, &m)) in dst.iter_mut().zip(row.iter().zip(&mu)) {
            let cv = (f64::from(v) - m) as f32;
            if !cv.is_finite() {
                return None;
            }
            *out = cv;
        }
    }

    let mut max_ns = 0.0f32;
    let mut gram = Vec::new();
    let mut half_c0_ns = vec![0.0f64; k];
    dispatch!(Level::baseline(), simd => {
        for row in x_c.chunks_exact(d) {
            let ns = norm_sq_f32(simd, row);
            if !ns.is_finite() {
                return;
            }
            if ns > max_ns {
                max_ns = ns;
            }
        }
        for (c, row) in c0_c.chunks_exact(d).enumerate() {
            let ns = norm_sq_f32(simd, row);
            if !ns.is_finite() {
                max_ns = f32::INFINITY;
                return;
            }
            if ns > max_ns {
                max_ns = ns;
            }
            half_c0_ns[c] = 0.5 * f64::from(ns);
        }
        if (1e-30..=1e30).contains(&max_ns) {
            gram = build_gram_matrix(simd, &x_c, n, d);
        }
    });
    if gram.is_empty() || !(1e-30..=1e30).contains(&max_ns) {
        return None;
    }

    // Track frozen centroids for any empty clusters so empty slots never vanish or drift.
    let mut centroids_f64: Vec<f64> = init_centroids.iter().map(|&v| f64::from(v)).collect();
    let mut empty_dots: Vec<Vec<f64>> = vec![Vec::new(); k];
    let mut empty_half_ns = vec![0.0f64; k];

    // 2. Iter 0 exact assignment against centered initial centroids.
    let mut assign = vec![0u32; n];
    let mut counts = vec![0usize; k];
    let mut c0_dot_assigned = vec![0.0f64; n];
    dispatch!(Level::baseline(), simd => {
        for i in 0..n {
            let x_row = &x_c[i * d..(i + 1) * d];
            let mut best_score = f64::INFINITY;
            let mut best_c = 0usize;
            let mut best_dot = 0.0f64;
            for c in 0..k {
                let c_row = &c0_c[c * d..(c + 1) * d];
                let dot = f64::from(dot_f32(simd, x_row, c_row));
                let score = half_c0_ns[c] - dot;
                if score < best_score {
                    best_score = score;
                    best_c = c;
                    best_dot = dot;
                }
            }
            assign[i] = best_c as u32;
            counts[best_c] += 1;
            c0_dot_assigned[i] = best_dot;
        }
    });

    // Save exact dot products for any cluster that starts empty.
    dispatch!(Level::baseline(), simd => {
        for c in 0..k {
            if counts[c] == 0 {
                let c_row = &c0_c[c * d..(c + 1) * d];
                let mut dots = Vec::with_capacity(n);
                for i in 0..n {
                    dots.push(f64::from(dot_f32(simd, &x_c[i * d..(i + 1) * d], c_row)));
                }
                empty_dots[c] = dots;
                empty_half_ns[c] = half_c0_ns[c];
            }
        }
    });

    let mut s_mat = vec![0.0f64; n * k];
    rebuild_s_mat(&gram, &assign, n, k, &mut s_mat);
    let mut q_vec = vec![0.0f64; k];
    let mut c0_dot_sum = vec![0.0f64; k];
    for i in 0..n {
        let c = assign[i] as usize;
        q_vec[c] += s_mat[i * k + c];
        c0_dot_sum[c] += c0_dot_assigned[i];
    }

    let mut total_sq = 0.0f64;
    for c in 0..k {
        if counts[c] > 0 {
            let inv = 1.0 / counts[c] as f64;
            let move_sq =
                (q_vec[c] * inv * inv + 2.0 * half_c0_ns[c] - 2.0 * inv * c0_dot_sum[c]).max(0.0);
            total_sq += move_sq;
        }
    }

    let mut iterations = 0usize;
    let mut new_assign = vec![0u32; n];
    let mut new_counts = vec![0usize; k];
    let mut inv_n = vec![0.0f64; k];
    let mut half_norm = vec![0.0f64; k];
    let mut cross_dot = vec![0.0f64; k];
    let mut q_new = vec![0.0f64; k];
    let mut moved: Vec<(usize, usize, usize)> = Vec::with_capacity(n);

    if total_sq >= threshold {
        iterations = 1;
        while iterations < max_iter {
            for c in 0..k {
                if counts[c] > 0 {
                    let inv = 1.0 / counts[c] as f64;
                    inv_n[c] = inv;
                    half_norm[c] = 0.5 * q_vec[c] * inv * inv;
                } else {
                    inv_n[c] = 0.0;
                    half_norm[c] = empty_half_ns[c];
                }
            }

            new_counts.fill(0);
            moved.clear();
            for i in 0..n {
                let s_row = &s_mat[i * k..(i + 1) * k];
                let mut best_score = f64::INFINITY;
                let mut best_c = 0usize;
                for c in 0..k {
                    let score = if counts[c] > 0 {
                        half_norm[c] - s_row[c] * inv_n[c]
                    } else {
                        empty_half_ns[c] - empty_dots[c][i]
                    };
                    if score < best_score {
                        best_score = score;
                        best_c = c;
                    }
                }
                let old_c = assign[i] as usize;
                new_assign[i] = best_c as u32;
                new_counts[best_c] += 1;
                if best_c != old_c {
                    moved.push((i, old_c, best_c));
                }
            }

            if moved.is_empty() {
                if threshold > 0.0 {
                    break;
                }
                iterations = max_iter;
                break;
            }

            // Compute cross-dot against old centroids and freeze any newly emptied clusters.
            cross_dot.fill(0.0);
            for i in 0..n {
                let nc = new_assign[i] as usize;
                if counts[nc] > 0 {
                    cross_dot[nc] += s_mat[i * k + nc];
                } else {
                    cross_dot[nc] += empty_dots[nc][i];
                }
            }
            for c in 0..k {
                if counts[c] > 0 && new_counts[c] == 0 {
                    let inv = inv_n[c];
                    let mut dots = Vec::with_capacity(n);
                    for i in 0..n {
                        dots.push(s_mat[i * k + c] * inv);
                    }
                    empty_dots[c] = dots;
                    empty_half_ns[c] = half_norm[c];
                    let dst = &mut centroids_f64[c * d..(c + 1) * d];
                    dst.fill(0.0);
                    for (j, &aj) in assign.iter().enumerate() {
                        if aj as usize == c {
                            let src = &data[j * d..(j + 1) * d];
                            for (o, &v) in dst.iter_mut().zip(src) {
                                *o += f64::from(v);
                            }
                        }
                    }
                    for o in dst.iter_mut() {
                        *o *= inv;
                    }
                }
            }

            // Update S = K Z either incrementally or by full rebuild.
            if moved.len() * 4 < n {
                for &(p, oc, nc) in &moved {
                    let k_row = &gram[p * n..(p + 1) * n];
                    for (i, &kv) in k_row.iter().enumerate() {
                        let kv64 = f64::from(kv);
                        s_mat[i * k + oc] -= kv64;
                        s_mat[i * k + nc] += kv64;
                    }
                }
            } else {
                rebuild_s_mat(&gram, &new_assign, n, k, &mut s_mat);
            }

            q_new.fill(0.0);
            for i in 0..n {
                let nc = new_assign[i] as usize;
                q_new[nc] += s_mat[i * k + nc];
            }

            let mut iter_sq = 0.0f64;
            for c in 0..k {
                if new_counts[c] > 0 {
                    let inv_new = 1.0 / new_counts[c] as f64;
                    let old_ns = if counts[c] > 0 {
                        q_vec[c] * inv_n[c] * inv_n[c]
                    } else {
                        2.0 * empty_half_ns[c]
                    };
                    let inv_old = if counts[c] > 0 { inv_n[c] } else { 1.0 };
                    let move_sq = (q_new[c] * inv_new * inv_new + old_ns
                        - 2.0 * cross_dot[c] * inv_new * inv_old)
                        .max(0.0);
                    iter_sq += move_sq;
                }
            }

            assign.copy_from_slice(&new_assign);
            counts.copy_from_slice(&new_counts);
            q_vec.copy_from_slice(&q_new);

            if iter_sq < threshold {
                break;
            }
            iterations += 1;
        }
    }

    // 3. Reconstruct final centroids in one O(ND) pass in f64.
    let mut out_centroids = vec![0.0f32; k * d];
    let mut sums = vec![0.0f64; k * d];
    for (i, &ac) in assign.iter().enumerate() {
        let c = ac as usize;
        let dst = &mut sums[c * d..(c + 1) * d];
        let src = &data[i * d..(i + 1) * d];
        for (o, &v) in dst.iter_mut().zip(src) {
            *o += f64::from(v);
        }
    }
    for c in 0..k {
        let out_row = &mut out_centroids[c * d..(c + 1) * d];
        if counts[c] > 0 {
            let inv = 1.0 / counts[c] as f64;
            let s_row = &sums[c * d..(c + 1) * d];
            for (o, &sv) in out_row.iter_mut().zip(s_row) {
                *o = (sv * inv) as f32;
            }
        } else {
            let f_row = &centroids_f64[c * d..(c + 1) * d];
            for (o, &fv) in out_row.iter_mut().zip(f_row) {
                *o = fv as f32;
            }
        }
    }

    Some(KmeansF32Result {
        centroids: out_centroids,
        assignments: assign,
        iterations,
    })
}
