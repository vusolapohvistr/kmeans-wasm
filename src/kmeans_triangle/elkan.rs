//! Bit-exact Drift-Offset Elkan for high-dimensional `f64` clustering (`D >= 16, k >= 16`).
//!
//! Lower bounds are stored conservatively in `f32` with cumulative drift offsets
//! (`lb_tilde = l + drift`), so pruned points perform zero memory writes.
//! Every actual distance evaluation and tie-break matches `get_distance_squared`
//! and strict `<` lowest-index order bit-for-bit.

use fearless_simd::{Simd, SimdBase, SimdFloat, f32x4, f64x2};

use super::update::move_centers;
use super::util::{distances_2x_f64, distances_2x4_f64, distances_4x_f64, get_distance_squared};

#[inline(always)]
fn add_weighted_f64<S: Simd>(simd: S, dst: &mut [f64], src: &[f64], w: f64) {
    let wv = f64x2::<S>::splat(simd, w);
    let (dc, dr) = dst.as_chunks_mut::<2>();
    let (sc, sr) = src.as_chunks::<2>();
    for (dd, ss) in dc.iter_mut().zip(sc) {
        let r = f64x2::<S>::from_slice(simd, dd.as_slice())
            + wv * f64x2::<S>::from_slice(simd, ss.as_slice());
        dd[0] = r[0];
        dd[1] = r[1];
    }
    for (d, &s) in dr.iter_mut().zip(sr) {
        *d += w * s;
    }
}

#[inline(always)]
fn move_weighted_f64<S: Simd>(
    simd: S,
    sums: &mut [f64],
    old_c: usize,
    new_c: usize,
    src: &[f64],
    w: f64,
) {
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
    let wv = f64x2::<S>::splat(simd, w);
    let (oc, or) = old_dst.as_chunks_mut::<2>();
    let (nc, nr) = new_dst.as_chunks_mut::<2>();
    let (sc, sr) = src.as_chunks::<2>();
    for ((oo, nn), ss) in oc.iter_mut().zip(nc.iter_mut()).zip(sc) {
        let val = wv * f64x2::<S>::from_slice(simd, ss.as_slice());
        let o = f64x2::<S>::from_slice(simd, oo.as_slice()) - val;
        let n = f64x2::<S>::from_slice(simd, nn.as_slice()) + val;
        oo[0] = o[0];
        oo[1] = o[1];
        nn[0] = n[0];
        nn[1] = n[1];
    }
    for ((o, n), &s) in or.iter_mut().zip(nr.iter_mut()).zip(sr) {
        let val = w * s;
        *o -= val;
        *n += val;
    }
}

#[derive(Clone, Copy)]
struct PointHot {
    upper_tilde: f32,
    centroid: u32,
}

#[inline(always)]
fn store_lb(exact_l: f64, drift_g: f64) -> f32 {
    if exact_l == 0.0 && drift_g == 0.0 {
        return 0.0;
    }
    let sum = exact_l + drift_g;
    if !sum.is_finite() || sum > 1e32 {
        return 0.0;
    }
    ((sum * (1.0 - 1e-6)) as f32).next_down().max(0.0)
}

#[inline(always)]
fn store_upper(exact_u: f64, drift_c: f64) -> f32 {
    let diff = exact_u - drift_c;
    if !diff.is_finite() || diff.abs() > 1e32 {
        return f32::INFINITY;
    }
    let padded = if diff >= 0.0 {
        diff * (1.0 + 1e-6)
    } else {
        diff * (1.0 - 1e-6)
    };
    (padded as f32).next_up()
}

#[inline(always)]
fn safe_drift(drift_g: f64) -> f32 {
    if drift_g == 0.0 {
        return 0.0;
    }
    if !drift_g.is_finite() || drift_g > 1e32 {
        return f32::INFINITY;
    }
    ((drift_g * (1.0 + 2e-7)) as f32).next_up()
}

#[inline(always)]
fn safe_upper_f32(u: f64) -> f32 {
    if u == 0.0 {
        return 0.0;
    }
    if !u.is_finite() || u > 1e32 {
        return f32::INFINITY;
    }
    ((u * (1.0 + 1e-6)) as f32).next_up()
}

/// Bit-exact Drift-Offset Elkan for high-dimensional `f64` clustering (`D >= 16, k >= 16`).
#[allow(clippy::too_many_arguments)]
pub(super) fn run_elkan<S: Simd>(
    simd: S,
    points: &[f64],
    centroids: &mut [f64],
    d: usize,
    k: usize,
    point_count: usize,
    max_iter: usize,
    convergence_threshold: f64,
    weights: Option<&[f64]>,
) -> (usize, Vec<u32>) {
    let mut hots = vec![
        PointHot {
            upper_tilde: 0.0,
            centroid: 0,
        };
        point_count
    ];
    let mut lb_tilde = vec![0.0f32; point_count * k];
    let mut counts = vec![0.0f64; k];
    let mut sums = vec![0.0f64; k * d];

    // Exact initialization populating per-centroid lower bounds via 2×4 blocked scans.
    let mut i = 0usize;
    while i + 2 <= point_count {
        let p0 = &points[i * d..(i + 1) * d];
        let p1 = &points[(i + 1) * d..(i + 2) * d];
        let (lb0, lb1) = lb_tilde[i * k..(i + 2) * k].split_at_mut(k);
        let mut min_d2 = [f64::INFINITY; 2];
        let mut min_idx = [0usize; 2];
        let mut c = 0usize;
        while c + 4 <= k {
            let d2s = distances_2x4_f64(
                simd,
                p0,
                p1,
                centroids,
                d,
                [c * d, (c + 1) * d, (c + 2) * d, (c + 3) * d],
            );
            let r0_01 = f64x2::<S>::from_slice(simd, &[d2s[0][0], d2s[0][1]]).sqrt();
            let r0_23 = f64x2::<S>::from_slice(simd, &[d2s[0][2], d2s[0][3]]).sqrt();
            let r1_01 = f64x2::<S>::from_slice(simd, &[d2s[1][0], d2s[1][1]]).sqrt();
            let r1_23 = f64x2::<S>::from_slice(simd, &[d2s[1][2], d2s[1][3]]).sqrt();
            let roots0 = [r0_01[0], r0_01[1], r0_23[0], r0_23[1]];
            let roots1 = [r1_01[0], r1_01[1], r1_23[0], r1_23[1]];
            for m in 0..4 {
                lb0[c + m] = store_lb(roots0[m], 0.0);
                if d2s[0][m] < min_d2[0] {
                    min_d2[0] = d2s[0][m];
                    min_idx[0] = c + m;
                }
                lb1[c + m] = store_lb(roots1[m], 0.0);
                if d2s[1][m] < min_d2[1] {
                    min_d2[1] = d2s[1][m];
                    min_idx[1] = c + m;
                }
            }
            c += 4;
        }
        while c < k {
            let d2_0 = get_distance_squared(simd, p0, centroids, d, c * d);
            lb0[c] = store_lb(d2_0.sqrt(), 0.0);
            if d2_0 < min_d2[0] {
                min_d2[0] = d2_0;
                min_idx[0] = c;
            }
            let d2_1 = get_distance_squared(simd, p1, centroids, d, c * d);
            lb1[c] = store_lb(d2_1.sqrt(), 0.0);
            if d2_1 < min_d2[1] {
                min_d2[1] = d2_1;
                min_idx[1] = c;
            }
            c += 1;
        }
        for r in 0..2 {
            let idx_pt = i + r;
            let mc = min_idx[r];
            hots[idx_pt].centroid = mc as u32;
            hots[idx_pt].upper_tilde = store_upper(min_d2[r].sqrt(), 0.0);
            let w = weights.map_or(1.0, |all| all[idx_pt]);
            counts[mc] += w;
            let so = mc * d;
            add_weighted_f64(simd, &mut sums[so..so + d], if r == 0 { p0 } else { p1 }, w);
        }
        i += 2;
    }
    if i < point_count {
        let p = &points[i * d..(i + 1) * d];
        let lb_row = &mut lb_tilde[i * k..(i + 1) * k];
        let mut min_d2 = f64::INFINITY;
        let mut min_idx = 0usize;
        let mut c = 0usize;
        while c + 4 <= k {
            let d2s = distances_4x_f64(
                simd,
                p,
                centroids,
                d,
                [c * d, (c + 1) * d, (c + 2) * d, (c + 3) * d],
            );
            let r01 = f64x2::<S>::from_slice(simd, &[d2s[0], d2s[1]]).sqrt();
            let r23 = f64x2::<S>::from_slice(simd, &[d2s[2], d2s[3]]).sqrt();
            let roots = [r01[0], r01[1], r23[0], r23[1]];
            for m in 0..4 {
                lb_row[c + m] = store_lb(roots[m], 0.0);
                if d2s[m] < min_d2 {
                    min_d2 = d2s[m];
                    min_idx = c + m;
                }
            }
            c += 4;
        }
        while c < k {
            let d2 = get_distance_squared(simd, p, centroids, d, c * d);
            lb_row[c] = store_lb(d2.sqrt(), 0.0);
            if d2 < min_d2 {
                min_d2 = d2;
                min_idx = c;
            }
            c += 1;
        }
        hots[i].centroid = min_idx as u32;
        hots[i].upper_tilde = store_upper(min_d2.sqrt(), 0.0);
        let w = weights.map_or(1.0, |all| all[i]);
        counts[min_idx] += w;
        let so = min_idx * d;
        add_weighted_f64(simd, &mut sums[so..so + d], p, w);
    }

    let mut moves = vec![0.0f64; k];
    let mut drift = vec![0.0f64; k];
    let mut safe_drift_vec = vec![0.0f32; k];
    let mut cc_dist = vec![0.0f32; k * k];
    let mut half_min = vec![f64::MAX; k];
    let mut cand = Vec::with_capacity(k);
    let mut iterations = 0usize;

    while iterations < max_iter {
        if iterations > 0 {
            half_min.fill(f64::MAX);
            for i in 0..k {
                let ci = &centroids[i * d..(i + 1) * d];
                cc_dist[i * k + i] = 0.0;
                for j in (i + 1)..k {
                    let dist = get_distance_squared(simd, ci, centroids, d, j * d).sqrt();
                    let half = 0.5 * dist;
                    let half_safe = ((half * (1.0 - 1e-6)) as f32).next_down().max(0.0);
                    cc_dist[i * k + j] = half_safe;
                    cc_dist[j * k + i] = half_safe;
                    if half < half_min[i] {
                        half_min[i] = half;
                    }
                    if half < half_min[j] {
                        half_min[j] = half;
                    }
                }
            }

            if drift.iter().any(|&v| v > 1e28 || !v.is_finite()) {
                drift.fill(0.0);
                safe_drift_vec.fill(0.0);
                lb_tilde.fill(0.0);
                for h in &mut hots {
                    h.upper_tilde = f32::INFINITY;
                }
            }

            for (i, hot) in hots.iter_mut().enumerate() {
                let old_c = hot.centroid as usize;
                let u_est = if hot.upper_tilde.is_finite() {
                    ((hot.upper_tilde + safe_drift_vec[old_c]).max(0.0) as f64) * (1.0 + 1e-6)
                } else {
                    f64::INFINITY
                };
                if u_est <= half_min[old_c] {
                    continue;
                }

                let p = &points[i * d..(i + 1) * d];
                let old_d2 = get_distance_squared(simd, p, centroids, d, old_c * d);
                let old_u = old_d2.sqrt();
                hot.upper_tilde = store_upper(old_u, drift[old_c]);
                let lb_row = &mut lb_tilde[i * k..(i + 1) * k];
                lb_row[old_c] = store_lb(old_u, drift[old_c]);
                if old_u <= half_min[old_c] {
                    continue;
                }

                let u_safe = safe_upper_f32(old_u);
                let u_vec = f32x4::<S>::splat(simd, u_safe);
                let zero = f32x4::<S>::splat(simd, 0.0);
                let cc_row = &cc_dist[old_c * k..(old_c + 1) * k];

                cand.clear();
                let mut j = 0usize;
                while j + 4 <= k {
                    let lb = f32x4::<S>::from_slice(simd, &lb_row[j..j + 4]);
                    let dr = f32x4::<S>::from_slice(simd, &safe_drift_vec[j..j + 4]);
                    let half = f32x4::<S>::from_slice(simd, &cc_row[j..j + 4]);
                    let lb_now = (lb - dr).max(zero);
                    let need = lb_now.max(half);
                    let mut any = false;
                    for m in 0..4 {
                        if j + m != old_c && need[m] <= u_vec[m] {
                            any = true;
                            break;
                        }
                    }
                    if any {
                        for m in 0..4 {
                            let c = j + m;
                            if c != old_c && need[m] <= u_safe {
                                cand.push(c);
                            }
                        }
                    }
                    j += 4;
                }
                while j < k {
                    if j != old_c {
                        let lb_now = (lb_row[j] - safe_drift_vec[j]).max(0.0);
                        if lb_now <= u_safe && cc_row[j] <= u_safe {
                            cand.push(j);
                        }
                    }
                    j += 1;
                }

                if cand.is_empty() {
                    continue;
                }

                let mut min_d2 = old_d2;
                let mut min_idx = old_c;
                let mut idx = 0usize;
                while idx + 4 <= cand.len() {
                    let cs = [cand[idx], cand[idx + 1], cand[idx + 2], cand[idx + 3]];
                    let d2s = distances_4x_f64(simd, p, centroids, d, cs.map(|c| c * d));
                    let r01 = f64x2::<S>::from_slice(simd, &[d2s[0], d2s[1]]).sqrt();
                    let r23 = f64x2::<S>::from_slice(simd, &[d2s[2], d2s[3]]).sqrt();
                    let roots = [r01[0], r01[1], r23[0], r23[1]];
                    for m in 0..4 {
                        let c = cs[m];
                        let d2 = d2s[m];
                        lb_row[c] = store_lb(roots[m], drift[c]);
                        if d2 < min_d2 || (d2 == min_d2 && c < min_idx) {
                            min_d2 = d2;
                            min_idx = c;
                        }
                    }
                    idx += 4;
                }
                if idx + 2 <= cand.len() {
                    let cs = [cand[idx], cand[idx + 1]];
                    let d2s = distances_2x_f64(simd, p, centroids, d, cs.map(|c| c * d));
                    for m in 0..2 {
                        let c = cs[m];
                        let d2 = d2s[m];
                        lb_row[c] = store_lb(d2.sqrt(), drift[c]);
                        if d2 < min_d2 || (d2 == min_d2 && c < min_idx) {
                            min_d2 = d2;
                            min_idx = c;
                        }
                    }
                    idx += 2;
                }
                if idx < cand.len() {
                    let c = cand[idx];
                    let d2 = get_distance_squared(simd, p, centroids, d, c * d);
                    lb_row[c] = store_lb(d2.sqrt(), drift[c]);
                    if d2 < min_d2 || (d2 == min_d2 && c < min_idx) {
                        min_d2 = d2;
                        min_idx = c;
                    }
                }

                if min_idx != old_c {
                    hot.centroid = min_idx as u32;
                    hot.upper_tilde = store_upper(min_d2.sqrt(), drift[min_idx]);
                    let w = weights.map_or(1.0, |all| all[i]);
                    counts[old_c] -= w;
                    counts[min_idx] += w;
                    move_weighted_f64(simd, &mut sums, old_c, min_idx, p, w);
                }
            }
        }

        let (total_sq, any_changed) = move_centers(centroids, &sums, &counts, d, k, &mut moves);
        if total_sq < convergence_threshold {
            break;
        }
        if !any_changed {
            iterations = max_iter;
            break;
        }
        for c in 0..k {
            drift[c] += moves[c];
            safe_drift_vec[c] = safe_drift(drift[c]);
        }
        iterations += 1;
    }

    (iterations, hots.into_iter().map(|h| h.centroid).collect())
}
