//! Dedicated `f32x4` SIMD exact-clustering core for `kmeans_f32` and `kmeans_cosine_f32`.
//!
//! Keeps cluster sums and counts in `f64` (zero incremental drift over many iterations)
//! while evaluating distances and conservative drift-offset Elkan/Hamerly bounds in `f32x4`.

use fearless_simd::{Level, Simd, SimdBase, dispatch, f32x4};

use super::util::Random;

pub struct KmeansF32Result {
    pub centroids: Vec<f32>,
    pub assignments: Vec<u32>,
    pub iterations: usize,
}

#[inline(always)]
fn dist_sq_f32<S: Simd>(simd: S, p: &[f32], c: &[f32]) -> f32 {
    let mut a0 = f32x4::<S>::splat(simd, 0.0);
    let mut a1 = f32x4::<S>::splat(simd, 0.0);
    let (pc, pr) = p.as_chunks::<8>();
    let (cc, cr) = c.as_chunks::<8>();
    for (pp, cp) in pc.iter().zip(cc) {
        let d0 = f32x4::<S>::from_slice(simd, &pp[0..4]) - f32x4::<S>::from_slice(simd, &cp[0..4]);
        let d1 = f32x4::<S>::from_slice(simd, &pp[4..8]) - f32x4::<S>::from_slice(simd, &cp[4..8]);
        a0 += d0 * d0;
        a1 += d1 * d1;
    }
    let (pc4, pr4) = pr.as_chunks::<4>();
    let (cc4, cr4) = cr.as_chunks::<4>();
    for (pp, cp) in pc4.iter().zip(cc4) {
        let d0 = f32x4::<S>::from_slice(simd, pp.as_slice())
            - f32x4::<S>::from_slice(simd, cp.as_slice());
        a0 += d0 * d0;
    }
    let sum_v = a0 + a1;
    let mut sum = (sum_v[0] + sum_v[1]) + (sum_v[2] + sum_v[3]);
    for (&pv, &cv) in pr4.iter().zip(cr4) {
        let diff = pv - cv;
        sum += diff * diff;
    }
    sum
}

/// Evaluates squared distances from `p` to 4 centroids in parallel using `f32x4` lanes.
#[inline(always)]
fn dist_4x_f32<S: Simd>(
    simd: S,
    p: &[f32],
    centroids: &[f32],
    d: usize,
    off: [usize; 4],
) -> [f32; 4] {
    let c0 = &centroids[off[0]..off[0] + d];
    let c1 = &centroids[off[1]..off[1] + d];
    let c2 = &centroids[off[2]..off[2] + d];
    let c3 = &centroids[off[3]..off[3] + d];
    let z = f32x4::<S>::splat(simd, 0.0);
    let (mut a0, mut a1, mut a2, mut a3) = (z, z, z, z);
    let (pc, pr) = p.as_chunks::<4>();
    for ((((pp, cp0), cp1), cp2), cp3) in pc
        .iter()
        .zip(c0.as_chunks::<4>().0)
        .zip(c1.as_chunks::<4>().0)
        .zip(c2.as_chunks::<4>().0)
        .zip(c3.as_chunks::<4>().0)
    {
        let pv = f32x4::<S>::from_slice(simd, pp.as_slice());
        let d0 = pv - f32x4::<S>::from_slice(simd, cp0.as_slice());
        let d1 = pv - f32x4::<S>::from_slice(simd, cp1.as_slice());
        let d2 = pv - f32x4::<S>::from_slice(simd, cp2.as_slice());
        let d3 = pv - f32x4::<S>::from_slice(simd, cp3.as_slice());
        a0 += d0 * d0;
        a1 += d1 * d1;
        a2 += d2 * d2;
        a3 += d3 * d3;
    }
    let mut s0 = (a0[0] + a0[1]) + (a0[2] + a0[3]);
    let mut s1 = (a1[0] + a1[1]) + (a1[2] + a1[3]);
    let mut s2 = (a2[0] + a2[1]) + (a2[2] + a2[3]);
    let mut s3 = (a3[0] + a3[1]) + (a3[2] + a3[3]);
    let tail = p.len() - pr.len();
    for i in tail..d {
        let pv = p[i];
        let d0 = pv - c0[i];
        let d1 = pv - c1[i];
        let d2 = pv - c2[i];
        let d3 = pv - c3[i];
        s0 += d0 * d0;
        s1 += d1 * d1;
        s2 += d2 * d2;
        s3 += d3 * d3;
    }
    [s0, s1, s2, s3]
}

fn init_centroids_f32(points: &[f32], d: usize, n: usize, k: usize, seed: Option<u32>) -> Vec<f32> {
    let mut random = seed.map_or_else(Random::new, Random::from_seed);
    let distinct = k.min(n);
    let mut chosen: Vec<usize> = Vec::with_capacity(distinct);
    for _ in 0..distinct {
        let mut candidate = 0;
        for _ in 0..64 {
            candidate = ((random.next() * n as f64) as usize).min(n - 1);
            let row = &points[candidate * d..(candidate + 1) * d];
            if !chosen
                .iter()
                .any(|&idx| &points[idx * d..(idx + 1) * d] == row)
            {
                break;
            }
        }
        chosen.push(candidate);
    }
    chosen.resize(k, *chosen.last().expect("n > 0"));
    let mut out = Vec::with_capacity(k * d);
    for idx in chosen {
        out.extend_from_slice(&points[idx * d..(idx + 1) * d]);
    }
    out
}

fn move_centers_f32(
    centroids_f64: &mut [f64],
    centroids_f32: &mut [f32],
    sums: &[f64],
    counts: &[f64],
    d: usize,
    k: usize,
    moves: &mut [f32],
) -> (f64, bool) {
    let mut total_sq = 0.0f64;
    let mut any_changed = false;
    for j in 0..k {
        let cnt = counts[j];
        if cnt == 0.0 {
            moves[j] = 0.0;
            continue;
        }
        let base = j * d;
        let mut sq = 0.0f64;
        for part in 0..d {
            let idx = base + part;
            let prev = centroids_f64[idx];
            let next = sums[idx] / cnt;
            if next != prev {
                any_changed = true;
            }
            centroids_f64[idx] = next;
            centroids_f32[idx] = next as f32;
            let diff = prev - next;
            sq += diff * diff;
        }
        moves[j] = sq.sqrt() as f32;
        total_sq += sq;
    }
    (total_sq, any_changed)
}

pub fn kmeans_f32_dispatched(
    data: &[f32],
    d: usize,
    k: usize,
    max_iter: usize,
    threshold: f64,
    seed: Option<u32>,
) -> KmeansF32Result {
    dispatch!(Level::baseline(), simd => run_f32(simd, data, d, k, max_iter, threshold, seed))
}

fn run_f32<S: Simd>(
    simd: S,
    data: &[f32],
    d: usize,
    k: usize,
    max_iter: usize,
    threshold: f64,
    seed: Option<u32>,
) -> KmeansF32Result {
    let n = data.len().checked_div(d).unwrap_or(0);
    if n == 0 || k == 0 {
        return KmeansF32Result {
            centroids: Vec::new(),
            assignments: Vec::new(),
            iterations: 0,
        };
    }

    let mut centroids_f32 = init_centroids_f32(data, d, n, k, seed);
    let mut centroids_f64: Vec<f64> = centroids_f32.iter().map(|&v| f64::from(v)).collect();
    let eps = 1e-5_f32 + (d as f32) * 2e-7_f32;
    let use_elkan = d >= 8 && k >= 8 && n.saturating_mul(k) <= 4_000_000;

    let mut assignments = vec![0u32; n];
    let mut counts = vec![0.0f64; k];
    let mut sums = vec![0.0f64; k * d];
    let mut upper = vec![0.0f32; n];
    let mut lower = if use_elkan {
        vec![0.0f32; n * k]
    } else {
        vec![0.0f32; n]
    };

    // Initial full assignment pass.
    for i in 0..n {
        let p = &data[i * d..(i + 1) * d];
        let mut best_d2 = f32::INFINITY;
        let mut second_d2 = f32::INFINITY;
        let mut best_c = 0usize;
        let mut c = 0usize;
        while c + 4 <= k {
            let d2s = dist_4x_f32(
                simd,
                p,
                &centroids_f32,
                d,
                [c * d, (c + 1) * d, (c + 2) * d, (c + 3) * d],
            );
            for m in 0..4 {
                let d2 = d2s[m];
                if use_elkan {
                    lower[i * k + c + m] = (d2.sqrt() * (1.0 - eps)).max(0.0);
                }
                if d2 < best_d2 {
                    second_d2 = best_d2;
                    best_d2 = d2;
                    best_c = c + m;
                } else if d2 < second_d2 {
                    second_d2 = d2;
                }
            }
            c += 4;
        }
        while c < k {
            let d2 = dist_sq_f32(simd, p, &centroids_f32[c * d..(c + 1) * d]);
            if use_elkan {
                lower[i * k + c] = (d2.sqrt() * (1.0 - eps)).max(0.0);
            }
            if d2 < best_d2 {
                second_d2 = best_d2;
                best_d2 = d2;
                best_c = c;
            } else if d2 < second_d2 {
                second_d2 = d2;
            }
            c += 1;
        }
        assignments[i] = best_c as u32;
        upper[i] = best_d2.sqrt() * (1.0 + eps);
        if !use_elkan {
            lower[i] = (second_d2.sqrt() * (1.0 - eps)).max(0.0);
        }
        counts[best_c] += 1.0;
        let so = best_c * d;
        for part in 0..d {
            sums[so + part] += f64::from(p[part]);
        }
    }

    let mut moves = vec![0.0f32; k];
    let mut drift = vec![0.0f32; k];
    let mut half_min = vec![f32::MAX; k];
    let mut cc_half = if use_elkan {
        vec![0.0f32; k * k]
    } else {
        Vec::new()
    };
    let mut cand = Vec::with_capacity(k);
    let mut iterations = 0usize;

    while iterations < max_iter {
        if iterations > 0 {
            half_min.fill(f32::MAX);
            for i in 0..k {
                let ci = &centroids_f32[i * d..(i + 1) * d];
                for j in (i + 1)..k {
                    let h = 0.5 * dist_sq_f32(simd, ci, &centroids_f32[j * d..(j + 1) * d]).sqrt();
                    let hs = (h * (1.0 - eps)).max(0.0);
                    if use_elkan {
                        cc_half[i * k + j] = hs;
                        cc_half[j * k + i] = hs;
                    }
                    if hs < half_min[i] {
                        half_min[i] = hs;
                    }
                    if hs < half_min[j] {
                        half_min[j] = hs;
                    }
                }
            }

            if use_elkan {
                for i in 0..n {
                    let old_c = assignments[i] as usize;
                    let u_est = (upper[i] + drift[old_c]) * (1.0 + eps);
                    if u_est <= half_min[old_c] {
                        continue;
                    }
                    let p = &data[i * d..(i + 1) * d];
                    let old_d2 = dist_sq_f32(simd, p, &centroids_f32[old_c * d..(old_c + 1) * d]);
                    let old_u = old_d2.sqrt();
                    let u_safe = old_u * (1.0 + eps);
                    upper[i] = u_safe - drift[old_c];
                    let lb_row = &mut lower[i * k..(i + 1) * k];
                    lb_row[old_c] = (old_u * (1.0 - eps)).max(0.0) + drift[old_c];
                    if u_safe <= half_min[old_c] {
                        continue;
                    }
                    let u_vec = f32x4::<S>::splat(simd, u_safe);
                    let zero = f32x4::<S>::splat(simd, 0.0);
                    let cc_row = &cc_half[old_c * k..(old_c + 1) * k];
                    cand.clear();
                    let mut j = 0usize;
                    while j + 4 <= k {
                        let lb = f32x4::<S>::from_slice(simd, &lb_row[j..j + 4]);
                        let dr = f32x4::<S>::from_slice(simd, &drift[j..j + 4]);
                        let hf = f32x4::<S>::from_slice(simd, &cc_row[j..j + 4]);
                        let need = (lb - dr).max(zero).max(hf);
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
                        if j != old_c
                            && (lb_row[j] - drift[j]).max(0.0) <= u_safe
                            && cc_row[j] <= u_safe
                        {
                            cand.push(j);
                        }
                        j += 1;
                    }

                    let mut best_d2 = old_d2;
                    let mut best_c = old_c;
                    let mut idx = 0usize;
                    while idx + 4 <= cand.len() {
                        let cs = [cand[idx], cand[idx + 1], cand[idx + 2], cand[idx + 3]];
                        let d2s = dist_4x_f32(simd, p, &centroids_f32, d, cs.map(|c| c * d));
                        for m in 0..4 {
                            let c = cs[m];
                            lb_row[c] = (d2s[m].sqrt() * (1.0 - eps)).max(0.0) + drift[c];
                            if d2s[m] < best_d2 || (d2s[m] == best_d2 && c < best_c) {
                                best_d2 = d2s[m];
                                best_c = c;
                            }
                        }
                        idx += 4;
                    }
                    while idx < cand.len() {
                        let c = cand[idx];
                        let d2 = dist_sq_f32(simd, p, &centroids_f32[c * d..(c + 1) * d]);
                        lb_row[c] = (d2.sqrt() * (1.0 - eps)).max(0.0) + drift[c];
                        if d2 < best_d2 || (d2 == best_d2 && c < best_c) {
                            best_d2 = d2;
                            best_c = c;
                        }
                        idx += 1;
                    }

                    if best_c != old_c {
                        assignments[i] = best_c as u32;
                        upper[i] = best_d2.sqrt() * (1.0 + eps) - drift[best_c];
                        counts[old_c] -= 1.0;
                        counts[best_c] += 1.0;
                        let po = old_c * d;
                        let co = best_c * d;
                        for part in 0..d {
                            let v = f64::from(p[part]);
                            sums[po + part] -= v;
                            sums[co + part] += v;
                        }
                    }
                }
            } else {
                // Hamerly f32 fallback for small D or small k.
                let mut r_idx = 0usize;
                let mut m1 = 0.0f32;
                let mut m2 = 0.0f32;
                for (c, &mv) in moves.iter().enumerate() {
                    if mv > m1 {
                        m2 = m1;
                        m1 = mv;
                        r_idx = c;
                    } else if mv > m2 {
                        m2 = mv;
                    }
                }
                for i in 0..n {
                    let old_c = assignments[i] as usize;
                    upper[i] += moves[old_c];
                    lower[i] -= if old_c == r_idx { m2 } else { m1 };
                    let bound = half_min[old_c].max(lower[i]);
                    if upper[i] <= bound {
                        continue;
                    }
                    let p = &data[i * d..(i + 1) * d];
                    let old_d2 = dist_sq_f32(simd, p, &centroids_f32[old_c * d..(old_c + 1) * d]);
                    let old_u = old_d2.sqrt() * (1.0 + eps);
                    upper[i] = old_u;
                    if old_u <= bound {
                        continue;
                    }
                    let mut best_d2 = f32::INFINITY;
                    let mut second_d2 = f32::INFINITY;
                    let mut best_c = 0usize;
                    let mut c = 0usize;
                    while c + 4 <= k {
                        let d2s = dist_4x_f32(
                            simd,
                            p,
                            &centroids_f32,
                            d,
                            [c * d, (c + 1) * d, (c + 2) * d, (c + 3) * d],
                        );
                        for (m, d2) in d2s.into_iter().enumerate() {
                            if d2 < best_d2 {
                                second_d2 = best_d2;
                                best_d2 = d2;
                                best_c = c + m;
                            } else if d2 < second_d2 {
                                second_d2 = d2;
                            }
                        }
                        c += 4;
                    }
                    while c < k {
                        let d2 = dist_sq_f32(simd, p, &centroids_f32[c * d..(c + 1) * d]);
                        if d2 < best_d2 {
                            second_d2 = best_d2;
                            best_d2 = d2;
                            best_c = c;
                        } else if d2 < second_d2 {
                            second_d2 = d2;
                        }
                        c += 1;
                    }
                    upper[i] = best_d2.sqrt() * (1.0 + eps);
                    lower[i] = (second_d2.sqrt() * (1.0 - eps)).max(0.0);
                    if best_c != old_c {
                        assignments[i] = best_c as u32;
                        counts[old_c] -= 1.0;
                        counts[best_c] += 1.0;
                        let po = old_c * d;
                        let co = best_c * d;
                        for part in 0..d {
                            let v = f64::from(p[part]);
                            sums[po + part] -= v;
                            sums[co + part] += v;
                        }
                    }
                }
            }
        }

        let (total_sq, any_changed) = move_centers_f32(
            &mut centroids_f64,
            &mut centroids_f32,
            &sums,
            &counts,
            d,
            k,
            &mut moves,
        );
        if total_sq < threshold {
            break;
        }
        if !any_changed {
            iterations = max_iter;
            break;
        }
        if use_elkan {
            for c in 0..k {
                drift[c] += moves[c];
            }
        }
        iterations += 1;
    }

    KmeansF32Result {
        centroids: centroids_f32,
        assignments,
        iterations,
    }
}
