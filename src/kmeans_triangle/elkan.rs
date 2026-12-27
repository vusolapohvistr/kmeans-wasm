//! Bit-exact Drift-Offset Elkan for high-dimensional `f64` clustering (`D >= 16, k >= 16`).
//!
//! Lower bounds are stored conservatively in `f32` with cumulative drift offsets
//! (`lb_tilde = l + drift`), so pruned points perform zero memory writes.
//! Every actual distance evaluation and tie-break matches `get_distance_squared`
//! and strict `<` lowest-index order bit-for-bit.

use fearless_simd::{Simd, SimdBase, f32x4};

use super::update::move_centers;
use super::util::{distances_2x_f64, distances_4x_f64, get_distance_squared};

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

    // Exact initialization populating per-centroid lower bounds via distances_4x_f64.
    for (i, hot) in hots.iter_mut().enumerate() {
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
            for m in 0..4 {
                lb_row[c + m] = store_lb(d2s[m].sqrt(), 0.0);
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
        hot.centroid = min_idx as u32;
        hot.upper_tilde = store_upper(min_d2.sqrt(), 0.0);
        let w = weights.map_or(1.0, |all| all[i]);
        counts[min_idx] += w;
        let so = min_idx * d;
        for part in 0..d {
            sums[so + part] += w * p[part];
        }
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
                    for m in 0..4 {
                        let c = cs[m];
                        let d2 = d2s[m];
                        lb_row[c] = store_lb(d2.sqrt(), drift[c]);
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
                    let prev_off = old_c * d;
                    let curr_off = min_idx * d;
                    let w = weights.map_or(1.0, |all| all[i]);
                    counts[old_c] -= w;
                    counts[min_idx] += w;
                    for part in 0..d {
                        let val = w * p[part];
                        sums[prev_off + part] -= val;
                        sums[curr_off + part] += val;
                    }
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
