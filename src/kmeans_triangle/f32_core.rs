//! Dedicated `f32x4` SIMD exact-clustering core for `kmeans_f32` and `kmeans_cosine_f32`.
//!
//! Keeps cluster sums and counts in `f64` (zero incremental drift over many iterations)
//! while evaluating distances and conservative drift-offset Elkan/Hamerly bounds in `f32x4`.

use fearless_simd::{Level, Simd, SimdBase, SimdFloat, dispatch, f32x4, f64x2};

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

/// Evaluates squared distances from `p` to 4 centroids via Veronese dot-product contraction
/// `(||p||^2 + ||c||^2 - 2 <p, c>).max(0.0)` using 8 vector ops instead of 12 per 4 dims.
#[inline(never)]
fn dist_4x_f32_dot<S: Simd>(
    simd: S,
    p: &[f32],
    p_ns: f32,
    centroids: &[f32],
    c_ns: [f32; 4],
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
        a0 += pv * f32x4::<S>::from_slice(simd, cp0.as_slice());
        a1 += pv * f32x4::<S>::from_slice(simd, cp1.as_slice());
        a2 += pv * f32x4::<S>::from_slice(simd, cp2.as_slice());
        a3 += pv * f32x4::<S>::from_slice(simd, cp3.as_slice());
    }
    let mut d0 = (a0[0] + a0[1]) + (a0[2] + a0[3]);
    let mut d1 = (a1[0] + a1[1]) + (a1[2] + a1[3]);
    let mut d2 = (a2[0] + a2[1]) + (a2[2] + a2[3]);
    let mut d3 = (a3[0] + a3[1]) + (a3[2] + a3[3]);
    let tail = p.len() - pr.len();
    for i in tail..d {
        let pv = p[i];
        d0 += pv * c0[i];
        d1 += pv * c1[i];
        d2 += pv * c2[i];
        d3 += pv * c3[i];
    }
    let p_v = f32x4::<S>::splat(simd, p_ns);
    let c_v = f32x4::<S>::from_slice(simd, &c_ns);
    let dot_v = f32x4::<S>::from_slice(simd, &[d0, d1, d2, d3]);
    let res = (p_v + c_v - f32x4::<S>::splat(simd, 2.0) * dot_v).max(z);
    [res[0], res[1], res[2], res[3]]
}

#[inline(always)]
fn norm_sq_f32<S: Simd>(simd: S, row: &[f32]) -> f32 {
    let mut acc = f32x4::<S>::splat(simd, 0.0);
    let (rc, rr) = row.as_chunks::<4>();
    for c in rc {
        let v = f32x4::<S>::from_slice(simd, c.as_slice());
        acc += v * v;
    }
    let mut ns = (acc[0] + acc[1]) + (acc[2] + acc[3]);
    for &x in rr {
        ns += x * x;
    }
    ns
}

/// Evaluates squared distances from `p` to 4 centroids in parallel using `f32x4` lanes.
#[inline(never)]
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

#[inline(always)]
fn add_f32_to_f64<S: Simd>(simd: S, dst: &mut [f64], src: &[f32]) {
    let (dc, dr) = dst.as_chunks_mut::<4>();
    let (sc, sr) = src.as_chunks::<4>();
    for (dd, ss) in dc.iter_mut().zip(sc) {
        let d0 = f64x2::<S>::from_slice(simd, &dd[0..2])
            + f64x2::<S>::from_slice(simd, &[f64::from(ss[0]), f64::from(ss[1])]);
        let d1 = f64x2::<S>::from_slice(simd, &dd[2..4])
            + f64x2::<S>::from_slice(simd, &[f64::from(ss[2]), f64::from(ss[3])]);
        dd[0] = d0[0];
        dd[1] = d0[1];
        dd[2] = d1[0];
        dd[3] = d1[1];
    }
    for (d, &s) in dr.iter_mut().zip(sr) {
        *d += f64::from(s);
    }
}

#[inline(never)]
fn move_f32_between_f64<S: Simd>(
    simd: S,
    sums: &mut [f64],
    old_c: usize,
    new_c: usize,
    src: &[f32],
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
    let (oc, or) = old_dst.as_chunks_mut::<4>();
    let (nc, nr) = new_dst.as_chunks_mut::<4>();
    let (sc, sr) = src.as_chunks::<4>();
    for ((oo, nn), ss) in oc.iter_mut().zip(nc.iter_mut()).zip(sc) {
        let v0 = f64x2::<S>::from_slice(simd, &[f64::from(ss[0]), f64::from(ss[1])]);
        let v1 = f64x2::<S>::from_slice(simd, &[f64::from(ss[2]), f64::from(ss[3])]);
        let o0 = f64x2::<S>::from_slice(simd, &oo[0..2]) - v0;
        let o1 = f64x2::<S>::from_slice(simd, &oo[2..4]) - v1;
        let n0 = f64x2::<S>::from_slice(simd, &nn[0..2]) + v0;
        let n1 = f64x2::<S>::from_slice(simd, &nn[2..4]) + v1;
        oo[0] = o0[0];
        oo[1] = o0[1];
        oo[2] = o1[0];
        oo[3] = o1[1];
        nn[0] = n0[0];
        nn[1] = n0[1];
        nn[2] = n1[0];
        nn[3] = n1[1];
    }
    for ((o, n), &s) in or.iter_mut().zip(nr.iter_mut()).zip(sr) {
        let v = f64::from(s);
        *o -= v;
        *n += v;
    }
}

fn pack_f32_panels_dot(centroids: &[f32], d: usize, k: usize, panels: &mut [f32]) {
    panels.fill(0.0);
    crate::emeans::update::pack_superpanels_f32_dot(centroids, d, panels);
    let k_super = k.div_ceil(8);
    if k < k_super * 8 {
        let stride = (d + 1) * 8;
        let h_base = (k_super - 1) * stride + d * 8;
        for lane in (k & 7)..8 {
            panels[h_base + lane] = f32::INFINITY;
        }
    }
}

fn pack_f32_panels_l2(centroids: &[f32], d: usize, k: usize, panels: &mut [f32]) {
    let k_super = k.div_ceil(8);
    let needed = k_super * d * 8;
    panels[..needed].fill(f32::INFINITY);
    crate::emeans::update::pack_superpanels_f32_l2(centroids, d, &mut panels[..needed]);
}

#[inline(always)]
fn update_top2(best: &mut f32, second: &mut f32, best_c: &mut usize, score: f32, c: usize) {
    if score < *best {
        *second = *best;
        *best = score;
        *best_c = c;
    } else if score < *second {
        *second = score;
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn top2_4x8_f32_dot<S: Simd>(
    simd: S,
    points: [&[f32]; 4],
    p_ns: [f32; 4],
    panels: &[f32],
    d: usize,
    k: usize,
) -> ([usize; 4], [f32; 4], [f32; 4]) {
    let k_super = k.div_ceil(8);
    let stride = (d + 1) * 8;
    let z = f32x4::<S>::splat(simd, 0.0);
    let p0 = &points[0][..d];
    let p1 = &points[1][..d];
    let p2 = &points[2][..d];
    let p3 = &points[3][..d];
    let mut best_s = [f32::INFINITY; 4];
    let mut second_s = [f32::INFINITY; 4];
    let mut best_c = [0usize; 4];

    for (sp_idx, sp) in panels[..k_super * stride].chunks_exact(stride).enumerate() {
        let (mut a00, mut a01, mut a10, mut a11) = (z, z, z, z);
        let (mut a20, mut a21, mut a30, mut a31) = (z, z, z, z);
        let mut dim = 0usize;
        while dim + 4 <= d {
            for off in 0..4 {
                let row = dim + off;
                let base = row * 8;
                let vp0 = f32x4::<S>::splat(simd, p0[row]);
                let vp1 = f32x4::<S>::splat(simd, p1[row]);
                let vp2 = f32x4::<S>::splat(simd, p2[row]);
                let vp3 = f32x4::<S>::splat(simd, p3[row]);
                let ca = f32x4::<S>::from_slice(simd, &sp[base..base + 4]);
                a00 += vp0 * ca;
                a10 += vp1 * ca;
                a20 += vp2 * ca;
                a30 += vp3 * ca;
                let cb = f32x4::<S>::from_slice(simd, &sp[base + 4..base + 8]);
                a01 += vp0 * cb;
                a11 += vp1 * cb;
                a21 += vp2 * cb;
                a31 += vp3 * cb;
            }
            dim += 4;
        }
        while dim < d {
            let base = dim * 8;
            let vp0 = f32x4::<S>::splat(simd, p0[dim]);
            let vp1 = f32x4::<S>::splat(simd, p1[dim]);
            let vp2 = f32x4::<S>::splat(simd, p2[dim]);
            let vp3 = f32x4::<S>::splat(simd, p3[dim]);
            let ca = f32x4::<S>::from_slice(simd, &sp[base..base + 4]);
            a00 += vp0 * ca;
            a10 += vp1 * ca;
            a20 += vp2 * ca;
            a30 += vp3 * ca;
            let cb = f32x4::<S>::from_slice(simd, &sp[base + 4..base + 8]);
            a01 += vp0 * cb;
            a11 += vp1 * cb;
            a21 += vp2 * cb;
            a31 += vp3 * cb;
            dim += 1;
        }
        let h_base = d * 8;
        let ha = f32x4::<S>::from_slice(simd, &sp[h_base..h_base + 4]);
        let hb = f32x4::<S>::from_slice(simd, &sp[h_base + 4..h_base + 8]);
        let sa = [ha - a00, ha - a10, ha - a20, ha - a30];
        let sb = [hb - a01, hb - a11, hb - a21, hb - a31];
        let base_c = sp_idx * 8;
        let valid = (k - base_c).min(8);
        let va = valid.min(4);
        for r in 0..4 {
            let sra = sa[r];
            let srb = sb[r];
            for lane in 0..va {
                update_top2(
                    &mut best_s[r],
                    &mut second_s[r],
                    &mut best_c[r],
                    sra[lane],
                    base_c + lane,
                );
            }
            for lane in 4..valid {
                update_top2(
                    &mut best_s[r],
                    &mut second_s[r],
                    &mut best_c[r],
                    srb[lane - 4],
                    base_c + lane,
                );
            }
        }
    }

    let best_d2 = [0, 1, 2, 3].map(|r| (p_ns[r] + 2.0 * best_s[r]).max(0.0));
    let second_d2 = [0, 1, 2, 3].map(|r| (p_ns[r] + 2.0 * second_s[r]).max(0.0));
    (best_c, best_d2, second_d2)
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn top2_4x8_f32_l2<S: Simd>(
    simd: S,
    points: [&[f32]; 4],
    panels: &[f32],
    d: usize,
    k: usize,
) -> ([usize; 4], [f32; 4], [f32; 4]) {
    let k_super = k.div_ceil(8);
    let stride = d * 8;
    let z = f32x4::<S>::splat(simd, 0.0);
    let p0 = &points[0][..d];
    let p1 = &points[1][..d];
    let p2 = &points[2][..d];
    let p3 = &points[3][..d];
    let mut best_d2 = [f32::INFINITY; 4];
    let mut second_d2 = [f32::INFINITY; 4];
    let mut best_c = [0usize; 4];

    for (sp_idx, sp) in panels[..k_super * stride].chunks_exact(stride).enumerate() {
        let (mut a00, mut a01, mut a10, mut a11) = (z, z, z, z);
        let (mut a20, mut a21, mut a30, mut a31) = (z, z, z, z);
        let mut dim = 0usize;
        while dim + 4 <= d {
            for off in 0..4 {
                let row = dim + off;
                let base = row * 8;
                let vp0 = f32x4::<S>::splat(simd, p0[row]);
                let vp1 = f32x4::<S>::splat(simd, p1[row]);
                let vp2 = f32x4::<S>::splat(simd, p2[row]);
                let vp3 = f32x4::<S>::splat(simd, p3[row]);
                let ca = f32x4::<S>::from_slice(simd, &sp[base..base + 4]);
                let (t0, t1, t2, t3) = (vp0 - ca, vp1 - ca, vp2 - ca, vp3 - ca);
                a00 += t0 * t0;
                a10 += t1 * t1;
                a20 += t2 * t2;
                a30 += t3 * t3;
                let cb = f32x4::<S>::from_slice(simd, &sp[base + 4..base + 8]);
                let (t0, t1, t2, t3) = (vp0 - cb, vp1 - cb, vp2 - cb, vp3 - cb);
                a01 += t0 * t0;
                a11 += t1 * t1;
                a21 += t2 * t2;
                a31 += t3 * t3;
            }
            dim += 4;
        }
        while dim < d {
            let base = dim * 8;
            let vp0 = f32x4::<S>::splat(simd, p0[dim]);
            let vp1 = f32x4::<S>::splat(simd, p1[dim]);
            let vp2 = f32x4::<S>::splat(simd, p2[dim]);
            let vp3 = f32x4::<S>::splat(simd, p3[dim]);
            let ca = f32x4::<S>::from_slice(simd, &sp[base..base + 4]);
            let (t0, t1, t2, t3) = (vp0 - ca, vp1 - ca, vp2 - ca, vp3 - ca);
            a00 += t0 * t0;
            a10 += t1 * t1;
            a20 += t2 * t2;
            a30 += t3 * t3;
            let cb = f32x4::<S>::from_slice(simd, &sp[base + 4..base + 8]);
            let (t0, t1, t2, t3) = (vp0 - cb, vp1 - cb, vp2 - cb, vp3 - cb);
            a01 += t0 * t0;
            a11 += t1 * t1;
            a21 += t2 * t2;
            a31 += t3 * t3;
            dim += 1;
        }
        let sa = [a00, a10, a20, a30];
        let sb = [a01, a11, a21, a31];
        let base_c = sp_idx * 8;
        let valid = (k - base_c).min(8);
        let va = valid.min(4);
        for r in 0..4 {
            let sra = sa[r];
            let srb = sb[r];
            for lane in 0..va {
                update_top2(
                    &mut best_d2[r],
                    &mut second_d2[r],
                    &mut best_c[r],
                    sra[lane],
                    base_c + lane,
                );
            }
            for lane in 4..valid {
                update_top2(
                    &mut best_d2[r],
                    &mut second_d2[r],
                    &mut best_c[r],
                    srb[lane - 4],
                    base_c + lane,
                );
            }
        }
    }

    (best_c, best_d2, second_d2)
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn elkan_4x8_f32_dot<S: Simd>(
    simd: S,
    points: [&[f32]; 4],
    p_ns: [f32; 4],
    panels: &[f32],
    d: usize,
    k: usize,
    lower: &mut [f32],
    row_idxs: [usize; 4],
    drift: &[f32],
    one_m_eps: f32x4<S>,
) -> ([usize; 4], [f32; 4]) {
    let k_super = k.div_ceil(8);
    let stride = (d + 1) * 8;
    let z = f32x4::<S>::splat(simd, 0.0);
    let two = f32x4::<S>::splat(simd, 2.0);
    let p0 = &points[0][..d];
    let p1 = &points[1][..d];
    let p2 = &points[2][..d];
    let p3 = &points[3][..d];
    let p_ns_v = p_ns.map(|v| f32x4::<S>::splat(simd, v));
    let mut best_d2 = [f32::INFINITY; 4];
    let mut best_c = [0usize; 4];

    for (sp_idx, sp) in panels[..k_super * stride].chunks_exact(stride).enumerate() {
        let (mut a00, mut a01, mut a10, mut a11) = (z, z, z, z);
        let (mut a20, mut a21, mut a30, mut a31) = (z, z, z, z);
        let mut dim = 0usize;
        while dim + 4 <= d {
            for off in 0..4 {
                let row = dim + off;
                let base = row * 8;
                let vp0 = f32x4::<S>::splat(simd, p0[row]);
                let vp1 = f32x4::<S>::splat(simd, p1[row]);
                let vp2 = f32x4::<S>::splat(simd, p2[row]);
                let vp3 = f32x4::<S>::splat(simd, p3[row]);
                let ca = f32x4::<S>::from_slice(simd, &sp[base..base + 4]);
                a00 += vp0 * ca;
                a10 += vp1 * ca;
                a20 += vp2 * ca;
                a30 += vp3 * ca;
                let cb = f32x4::<S>::from_slice(simd, &sp[base + 4..base + 8]);
                a01 += vp0 * cb;
                a11 += vp1 * cb;
                a21 += vp2 * cb;
                a31 += vp3 * cb;
            }
            dim += 4;
        }
        while dim < d {
            let base = dim * 8;
            let vp0 = f32x4::<S>::splat(simd, p0[dim]);
            let vp1 = f32x4::<S>::splat(simd, p1[dim]);
            let vp2 = f32x4::<S>::splat(simd, p2[dim]);
            let vp3 = f32x4::<S>::splat(simd, p3[dim]);
            let ca = f32x4::<S>::from_slice(simd, &sp[base..base + 4]);
            a00 += vp0 * ca;
            a10 += vp1 * ca;
            a20 += vp2 * ca;
            a30 += vp3 * ca;
            let cb = f32x4::<S>::from_slice(simd, &sp[base + 4..base + 8]);
            a01 += vp0 * cb;
            a11 += vp1 * cb;
            a21 += vp2 * cb;
            a31 += vp3 * cb;
            dim += 1;
        }
        let h_base = d * 8;
        let ha = f32x4::<S>::from_slice(simd, &sp[h_base..h_base + 4]);
        let hb = f32x4::<S>::from_slice(simd, &sp[h_base + 4..h_base + 8]);
        let base_c = sp_idx * 8;
        let valid = (k - base_c).min(8);
        let sa = [ha - a00, ha - a10, ha - a20, ha - a30];
        let sb = [hb - a01, hb - a11, hb - a21, hb - a31];
        if valid == 8 {
            let dr_a = f32x4::<S>::from_slice(simd, &drift[base_c..base_c + 4]);
            let dr_b = f32x4::<S>::from_slice(simd, &drift[base_c + 4..base_c + 8]);
            for r in 0..4 {
                let d2a = (p_ns_v[r] + two * sa[r]).max(z);
                let d2b = (p_ns_v[r] + two * sb[r]).max(z);
                let la = (d2a.sqrt() * one_m_eps).max(z) + dr_a;
                let lb = (d2b.sqrt() * one_m_eps).max(z) + dr_b;
                let lb_off = row_idxs[r] * k + base_c;
                lower[lb_off] = la[0];
                lower[lb_off + 1] = la[1];
                lower[lb_off + 2] = la[2];
                lower[lb_off + 3] = la[3];
                lower[lb_off + 4] = lb[0];
                lower[lb_off + 5] = lb[1];
                lower[lb_off + 6] = lb[2];
                lower[lb_off + 7] = lb[3];
                for m in 0..4 {
                    if d2a[m] < best_d2[r] {
                        best_d2[r] = d2a[m];
                        best_c[r] = base_c + m;
                    }
                }
                for m in 0..4 {
                    if d2b[m] < best_d2[r] {
                        best_d2[r] = d2b[m];
                        best_c[r] = base_c + 4 + m;
                    }
                }
            }
        } else {
            let va = valid.min(4);
            for r in 0..4 {
                let d2a = (p_ns_v[r] + two * sa[r]).max(z);
                let d2b = (p_ns_v[r] + two * sb[r]).max(z);
                let la = (d2a.sqrt() * one_m_eps).max(z);
                let lb = (d2b.sqrt() * one_m_eps).max(z);
                let lb_off = row_idxs[r] * k + base_c;
                for m in 0..va {
                    let c = base_c + m;
                    lower[lb_off + m] = la[m] + drift[c];
                    if d2a[m] < best_d2[r] {
                        best_d2[r] = d2a[m];
                        best_c[r] = c;
                    }
                }
                for m in 4..valid {
                    let c = base_c + m;
                    lower[lb_off + m] = lb[m - 4] + drift[c];
                    if d2b[m - 4] < best_d2[r] {
                        best_d2[r] = d2b[m - 4];
                        best_c[r] = c;
                    }
                }
            }
        }
    }

    (best_c, best_d2)
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn elkan_4x8_f32_l2<S: Simd>(
    simd: S,
    points: [&[f32]; 4],
    panels: &[f32],
    d: usize,
    k: usize,
    lower: &mut [f32],
    row_idxs: [usize; 4],
    drift: &[f32],
    one_m_eps: f32x4<S>,
) -> ([usize; 4], [f32; 4]) {
    let k_super = k.div_ceil(8);
    let stride = d * 8;
    let z = f32x4::<S>::splat(simd, 0.0);
    let p0 = &points[0][..d];
    let p1 = &points[1][..d];
    let p2 = &points[2][..d];
    let p3 = &points[3][..d];
    let mut best_d2 = [f32::INFINITY; 4];
    let mut best_c = [0usize; 4];

    for (sp_idx, sp) in panels[..k_super * stride].chunks_exact(stride).enumerate() {
        let (mut a00, mut a01, mut a10, mut a11) = (z, z, z, z);
        let (mut a20, mut a21, mut a30, mut a31) = (z, z, z, z);
        let mut dim = 0usize;
        while dim + 4 <= d {
            for off in 0..4 {
                let row = dim + off;
                let base = row * 8;
                let vp0 = f32x4::<S>::splat(simd, p0[row]);
                let vp1 = f32x4::<S>::splat(simd, p1[row]);
                let vp2 = f32x4::<S>::splat(simd, p2[row]);
                let vp3 = f32x4::<S>::splat(simd, p3[row]);
                let ca = f32x4::<S>::from_slice(simd, &sp[base..base + 4]);
                let (t0, t1, t2, t3) = (vp0 - ca, vp1 - ca, vp2 - ca, vp3 - ca);
                a00 += t0 * t0;
                a10 += t1 * t1;
                a20 += t2 * t2;
                a30 += t3 * t3;
                let cb = f32x4::<S>::from_slice(simd, &sp[base + 4..base + 8]);
                let (t0, t1, t2, t3) = (vp0 - cb, vp1 - cb, vp2 - cb, vp3 - cb);
                a01 += t0 * t0;
                a11 += t1 * t1;
                a21 += t2 * t2;
                a31 += t3 * t3;
            }
            dim += 4;
        }
        while dim < d {
            let base = dim * 8;
            let vp0 = f32x4::<S>::splat(simd, p0[dim]);
            let vp1 = f32x4::<S>::splat(simd, p1[dim]);
            let vp2 = f32x4::<S>::splat(simd, p2[dim]);
            let vp3 = f32x4::<S>::splat(simd, p3[dim]);
            let ca = f32x4::<S>::from_slice(simd, &sp[base..base + 4]);
            let (t0, t1, t2, t3) = (vp0 - ca, vp1 - ca, vp2 - ca, vp3 - ca);
            a00 += t0 * t0;
            a10 += t1 * t1;
            a20 += t2 * t2;
            a30 += t3 * t3;
            let cb = f32x4::<S>::from_slice(simd, &sp[base + 4..base + 8]);
            let (t0, t1, t2, t3) = (vp0 - cb, vp1 - cb, vp2 - cb, vp3 - cb);
            a01 += t0 * t0;
            a11 += t1 * t1;
            a21 += t2 * t2;
            a31 += t3 * t3;
            dim += 1;
        }
        let base_c = sp_idx * 8;
        let valid = (k - base_c).min(8);
        let sa = [a00, a10, a20, a30];
        let sb = [a01, a11, a21, a31];
        if valid == 8 {
            let dr_a = f32x4::<S>::from_slice(simd, &drift[base_c..base_c + 4]);
            let dr_b = f32x4::<S>::from_slice(simd, &drift[base_c + 4..base_c + 8]);
            for r in 0..4 {
                let d2a = sa[r];
                let d2b = sb[r];
                let la = (d2a.sqrt() * one_m_eps).max(z) + dr_a;
                let lb = (d2b.sqrt() * one_m_eps).max(z) + dr_b;
                let lb_off = row_idxs[r] * k + base_c;
                lower[lb_off] = la[0];
                lower[lb_off + 1] = la[1];
                lower[lb_off + 2] = la[2];
                lower[lb_off + 3] = la[3];
                lower[lb_off + 4] = lb[0];
                lower[lb_off + 5] = lb[1];
                lower[lb_off + 6] = lb[2];
                lower[lb_off + 7] = lb[3];
                for m in 0..4 {
                    if d2a[m] < best_d2[r] {
                        best_d2[r] = d2a[m];
                        best_c[r] = base_c + m;
                    }
                }
                for m in 0..4 {
                    if d2b[m] < best_d2[r] {
                        best_d2[r] = d2b[m];
                        best_c[r] = base_c + 4 + m;
                    }
                }
            }
        } else {
            let va = valid.min(4);
            for r in 0..4 {
                let d2a = sa[r];
                let d2b = sb[r];
                let la = (d2a.sqrt() * one_m_eps).max(z);
                let lb = (d2b.sqrt() * one_m_eps).max(z);
                let lb_off = row_idxs[r] * k + base_c;
                for m in 0..va {
                    let c = base_c + m;
                    lower[lb_off + m] = la[m] + drift[c];
                    if d2a[m] < best_d2[r] {
                        best_d2[r] = d2a[m];
                        best_c[r] = c;
                    }
                }
                for m in 4..valid {
                    let c = base_c + m;
                    lower[lb_off + m] = lb[m - 4] + drift[c];
                    if d2b[m - 4] < best_d2[r] {
                        best_d2[r] = d2b[m - 4];
                        best_c[r] = c;
                    }
                }
            }
        }
    }

    (best_c, best_d2)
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
    kmeans_f32_dispatched_with_init(data, d, k, max_iter, threshold, seed, None)
}

pub fn kmeans_f32_dispatched_with_init(
    data: &[f32],
    d: usize,
    k: usize,
    max_iter: usize,
    threshold: f64,
    seed: Option<u32>,
    initial_centroids: Option<&[f32]>,
) -> KmeansF32Result {
    dispatch!(Level::baseline(), simd => run_f32(simd, data, d, k, max_iter, threshold, seed, initial_centroids))
}

#[allow(clippy::too_many_arguments)]
fn run_f32<S: Simd>(
    simd: S,
    data: &[f32],
    d: usize,
    k: usize,
    max_iter: usize,
    threshold: f64,
    seed: Option<u32>,
    initial_centroids: Option<&[f32]>,
) -> KmeansF32Result {
    let n = data.len().checked_div(d).unwrap_or(0);
    if n == 0 || k == 0 {
        return KmeansF32Result {
            centroids: Vec::new(),
            assignments: Vec::new(),
            iterations: 0,
        };
    }

    let mut centroids_f32 = match initial_centroids {
        Some(given) => given.to_vec(),
        None => init_centroids_f32(data, d, n, k, seed),
    };
    let mut centroids_f64: Vec<f64> = centroids_f32.iter().map(|&v| f64::from(v)).collect();
    if d == 1 && n >= 16 {
        let pts64: Vec<f64> = data.iter().map(|&v| f64::from(v)).collect();
        if let Some((iterations, assignments)) = crate::mono::kmeans_1d_lloyd_f64(
            &pts64,
            &mut centroids_f64,
            None,
            max_iter,
            threshold,
            true,
        ) {
            for (dst, &src) in centroids_f32.iter_mut().zip(&centroids_f64) {
                *dst = src as f32;
            }
            return KmeansF32Result {
                centroids: centroids_f32,
                assignments,
                iterations,
            };
        }
    }
    if d >= 2 * n
        && (16..=1024).contains(&n)
        && k >= 4
        && max_iter >= 2
        && let Some(res) = crate::dual_gram::kmeans_dual_gram_f32(
            data,
            &centroids_f32,
            d,
            n,
            k,
            max_iter,
            threshold,
        )
    {
        return res;
    }

    let use_elkan = d >= 8 && k >= 8 && n.saturating_mul(k) <= 4_000_000;
    let raw_use_dot = d >= 8 && crate::emeans::update::centroids_dot_safe(&centroids_f32, d);
    let mut centered_data: Option<Vec<f32>> = None;
    let mut shift_mean: Option<Vec<f64>> = None;
    let use_dot = if !raw_use_dot && d >= 8 && n >= 64 {
        let mut mu = vec![0.0f64; d];
        for row in data.chunks_exact(d) {
            for (dst, &v) in mu.iter_mut().zip(row) {
                *dst += f64::from(v);
            }
        }
        let inv_n = 1.0 / n as f64;
        let mut ok = true;
        for m in &mut mu {
            if !m.is_finite() {
                ok = false;
                break;
            }
            *m *= inv_n;
        }
        if ok {
            let mut c_init = vec![0.0f32; k * d];
            for (c, row) in centroids_f64.chunks_exact(d).enumerate() {
                let dst = &mut c_init[c * d..(c + 1) * d];
                for (o, (&v, &m)) in dst.iter_mut().zip(row.iter().zip(&mu)) {
                    let cv = (v - m) as f32;
                    if !cv.is_finite() {
                        ok = false;
                        break;
                    }
                    *o = cv;
                }
                if !ok {
                    break;
                }
            }
            if ok && crate::emeans::update::centroids_dot_safe(&c_init, d) {
                let mut c_data = vec![0.0f32; n * d];
                for (i, row) in data.chunks_exact(d).enumerate() {
                    let dst = &mut c_data[i * d..(i + 1) * d];
                    for (o, (&v, &m)) in dst.iter_mut().zip(row.iter().zip(&mu)) {
                        let cv = (f64::from(v) - m) as f32;
                        if !cv.is_finite() {
                            ok = false;
                            break;
                        }
                        *o = cv;
                    }
                    if !ok {
                        break;
                    }
                }
                if ok {
                    for (dst, &src) in centroids_f32.iter_mut().zip(&c_init) {
                        *dst = src;
                    }
                    for (dst, &src) in centroids_f64.iter_mut().zip(&c_init) {
                        *dst = f64::from(src);
                    }
                    centered_data = Some(c_data);
                    shift_mean = Some(mu);
                    true
                } else {
                    false
                }
            } else {
                false
            }
        } else {
            false
        }
    } else {
        raw_use_dot
    };
    let data = centered_data.as_deref().unwrap_or(data);
    let eps = 1e-5_f32 + (d as f32) * 2e-7_f32;
    if d >= 32
        && k >= 16
        && n >= 256
        && max_iter >= 2
        && use_dot
        && let Some(q_pts) =
            crate::quant_dot::GlobalQuantized::from_f32_with_centroids(data, &centroids_f32, d)
    {
        let mut q_cents = crate::quant_dot::GlobalCentroids::empty_for(k, d);
        if q_cents.quantize_f32_into(&q_pts, &centroids_f32) {
            let mut assignments = vec![0u32; n];
            let mut counts = vec![0.0f64; k];
            let mut sums = vec![0.0f64; k * d];
            let mut upper = vec![0.0f32; n];
            let mut lower = vec![0.0f32; n];
            let mut moves = vec![0.0f32; k];
            let mut half_min = vec![f32::MAX; k];
            let mut lo_buf = vec![0.0f32; 2 * q_cents.k_pad];
            let mut survivors = Vec::with_capacity(if k <= 32 { 0 } else { k });

            let mut i = 0usize;
            while i + 2 <= n {
                let (bcs, us, ls) = crate::quant_dot::top2_exact_i16_2x_f32(
                    [i, i + 1],
                    data,
                    &centroids_f32,
                    d,
                    k,
                    &q_pts,
                    &q_cents,
                    &mut lo_buf,
                    &mut survivors,
                );
                for r in 0..2 {
                    let idx = i + r;
                    let bc = bcs[r];
                    assignments[idx] = bc as u32;
                    upper[idx] = us[r] * (1.0 + eps);
                    lower[idx] = (ls[r] * (1.0 - eps)).max(0.0);
                    counts[bc] += 1.0;
                    add_f32_to_f64(
                        simd,
                        &mut sums[bc * d..(bc + 1) * d],
                        &data[idx * d..(idx + 1) * d],
                    );
                }
                i += 2;
            }
            if i < n {
                let (bc, u_d, l_d) = crate::quant_dot::top2_exact_i16_1x_f32(
                    i,
                    data,
                    &centroids_f32,
                    d,
                    k,
                    &q_pts,
                    &q_cents,
                    &mut lo_buf,
                    &mut survivors,
                );
                assignments[i] = bc as u32;
                upper[i] = u_d * (1.0 + eps);
                lower[i] = (l_d * (1.0 - eps)).max(0.0);
                counts[bc] += 1.0;
                add_f32_to_f64(
                    simd,
                    &mut sums[bc * d..(bc + 1) * d],
                    &data[i * d..(i + 1) * d],
                );
            }

            let mut iterations = 0usize;
            let mut q_ok = true;
            while iterations < max_iter {
                if iterations > 0 {
                    q_ok = q_cents.quantize_f32_into(&q_pts, &centroids_f32);
                    if !q_ok {
                        break;
                    }
                    half_min.fill(f32::MAX);
                    for a in 0..k {
                        let ca = &centroids_f32[a * d..(a + 1) * d];
                        for b in (a + 1)..k {
                            let h = 0.5
                                * dist_sq_f32(simd, ca, &centroids_f32[b * d..(b + 1) * d]).sqrt();
                            let hs = (h * (1.0 - eps)).max(0.0);
                            if hs < half_min[a] {
                                half_min[a] = hs;
                            }
                            if hs < half_min[b] {
                                half_min[b] = hs;
                            }
                        }
                    }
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
                    let mut batch_idx = [0usize; 2];
                    let mut batch_oc = [0usize; 2];
                    let mut batch_len = 0usize;
                    for pt in 0..n {
                        let old_c = assignments[pt] as usize;
                        upper[pt] += moves[old_c];
                        lower[pt] -= if old_c == r_idx { m2 } else { m1 };
                        let bound = half_min[old_c].max(lower[pt]);
                        if upper[pt] <= bound {
                            continue;
                        }
                        let u_q = (crate::quant_dot::tighten_upper_i16(&q_pts, pt, &q_cents, old_c)
                            as f32)
                            * (1.0 + eps);
                        if u_q < upper[pt] {
                            upper[pt] = u_q;
                        }
                        if upper[pt] <= bound {
                            continue;
                        }
                        batch_idx[batch_len] = pt;
                        batch_oc[batch_len] = old_c;
                        batch_len += 1;
                        if batch_len == 2 {
                            let (bcs, us, ls) = crate::quant_dot::top2_exact_i16_2x_f32(
                                batch_idx,
                                data,
                                &centroids_f32,
                                d,
                                k,
                                &q_pts,
                                &q_cents,
                                &mut lo_buf,
                                &mut survivors,
                            );
                            for r in 0..2 {
                                let idx = batch_idx[r];
                                let oc = batch_oc[r];
                                let bc = bcs[r];
                                upper[idx] = us[r] * (1.0 + eps);
                                lower[idx] = (ls[r] * (1.0 - eps)).max(0.0);
                                if bc != oc {
                                    assignments[idx] = bc as u32;
                                    counts[oc] -= 1.0;
                                    counts[bc] += 1.0;
                                    move_f32_between_f64(
                                        simd,
                                        &mut sums,
                                        oc,
                                        bc,
                                        &data[idx * d..(idx + 1) * d],
                                    );
                                }
                            }
                            batch_len = 0;
                        }
                    }
                    if batch_len == 1 {
                        let idx = batch_idx[0];
                        let oc = batch_oc[0];
                        let (bc, u_d, l_d) = crate::quant_dot::top2_exact_i16_1x_f32(
                            idx,
                            data,
                            &centroids_f32,
                            d,
                            k,
                            &q_pts,
                            &q_cents,
                            &mut lo_buf,
                            &mut survivors,
                        );
                        upper[idx] = u_d * (1.0 + eps);
                        lower[idx] = (l_d * (1.0 - eps)).max(0.0);
                        if bc != oc {
                            assignments[idx] = bc as u32;
                            counts[oc] -= 1.0;
                            counts[bc] += 1.0;
                            move_f32_between_f64(
                                simd,
                                &mut sums,
                                oc,
                                bc,
                                &data[idx * d..(idx + 1) * d],
                            );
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
                iterations += 1;
            }
            if q_ok {
                if let Some(mu) = shift_mean {
                    for c in 0..k {
                        let base = c * d;
                        for part in 0..d {
                            let unshifted = centroids_f64[base + part] + mu[part];
                            centroids_f64[base + part] = unshifted;
                            centroids_f32[base + part] = unshifted as f32;
                        }
                    }
                }
                return KmeansF32Result {
                    centroids: centroids_f32,
                    assignments,
                    iterations,
                };
            }
        }
    }
    let mut p_norms_sq: Vec<f32> = if use_dot { vec![0.0; n] } else { Vec::new() };
    let mut c_norms_sq: Vec<f32> = if use_dot {
        centroids_f32
            .chunks_exact(d)
            .map(|row| norm_sq_f32(simd, row))
            .collect()
    } else {
        Vec::new()
    };

    let mut assignments = vec![0u32; n];
    let mut counts = vec![0.0f64; k];
    let mut sums = vec![0.0f64; k * d];
    let mut upper = vec![0.0f32; n];
    let mut lower = if use_elkan {
        vec![0.0f32; n * k]
    } else {
        vec![0.0f32; n]
    };
    let mut drift = vec![0.0f32; k];
    let k_super = k.div_ceil(8);
    let mut panels = vec![0.0f32; k_super * (d + 1) * 8];

    // Initial full assignment pass (4×8 transposed super-panel contraction + inline p_norms_sq).
    let zero_v = f32x4::<S>::splat(simd, 0.0);
    let one_m_eps = f32x4::<S>::splat(simd, 1.0 - eps);
    if n >= 4 {
        if use_dot {
            pack_f32_panels_dot(&centroids_f32, d, k, &mut panels);
        } else {
            pack_f32_panels_l2(&centroids_f32, d, k, &mut panels);
        }
    }
    let mut i = 0usize;
    while i + 4 <= n {
        let p_rows = [
            &data[i * d..(i + 1) * d],
            &data[(i + 1) * d..(i + 2) * d],
            &data[(i + 2) * d..(i + 3) * d],
            &data[(i + 3) * d..(i + 4) * d],
        ];
        let p_ns = if use_dot {
            let ns = p_rows.map(|row| norm_sq_f32(simd, row));
            p_norms_sq[i..i + 4].copy_from_slice(&ns);
            ns
        } else {
            [0.0; 4]
        };
        let (best_c, best_d2, second_d2) = if use_elkan {
            let idxs = [i, i + 1, i + 2, i + 3];
            let (bc, bd2) = if use_dot {
                elkan_4x8_f32_dot(
                    simd, p_rows, p_ns, &panels, d, k, &mut lower, idxs, &drift, one_m_eps,
                )
            } else {
                elkan_4x8_f32_l2(
                    simd, p_rows, &panels, d, k, &mut lower, idxs, &drift, one_m_eps,
                )
            };
            (bc, bd2, [0.0; 4])
        } else if use_dot {
            top2_4x8_f32_dot(simd, p_rows, p_ns, &panels, d, k)
        } else {
            top2_4x8_f32_l2(simd, p_rows, &panels, d, k)
        };
        let uv = f32x4::<S>::from_slice(simd, &best_d2).sqrt() * f32x4::<S>::splat(simd, 1.0 + eps);
        let lv = if !use_elkan {
            (f32x4::<S>::from_slice(simd, &second_d2).sqrt() * one_m_eps).max(zero_v)
        } else {
            zero_v
        };
        for r in 0..4 {
            let idx = i + r;
            let bc = best_c[r];
            assignments[idx] = bc as u32;
            upper[idx] = uv[r];
            if !use_elkan {
                lower[idx] = lv[r];
            }
            counts[bc] += 1.0;
            let so = bc * d;
            add_f32_to_f64(simd, &mut sums[so..so + d], p_rows[r]);
        }
        i += 4;
    }
    while i < n {
        let p = &data[i * d..(i + 1) * d];
        if use_dot {
            p_norms_sq[i] = norm_sq_f32(simd, p);
        }
        let mut best_d2 = f32::INFINITY;
        let mut second_d2 = f32::INFINITY;
        let mut best_c = 0usize;
        let mut c = 0usize;
        while c + 4 <= k {
            let d2s = if use_dot {
                dist_4x_f32_dot(
                    simd,
                    p,
                    p_norms_sq[i],
                    &centroids_f32,
                    [
                        c_norms_sq[c],
                        c_norms_sq[c + 1],
                        c_norms_sq[c + 2],
                        c_norms_sq[c + 3],
                    ],
                    d,
                    [c * d, (c + 1) * d, (c + 2) * d, (c + 3) * d],
                )
            } else {
                dist_4x_f32(
                    simd,
                    p,
                    &centroids_f32,
                    d,
                    [c * d, (c + 1) * d, (c + 2) * d, (c + 3) * d],
                )
            };
            if use_elkan {
                let lv = (f32x4::<S>::from_slice(simd, &d2s).sqrt() * one_m_eps).max(zero_v);
                let base = i * k + c;
                lower[base] = lv[0];
                lower[base + 1] = lv[1];
                lower[base + 2] = lv[2];
                lower[base + 3] = lv[3];
            }
            for (m, d2) in d2s.into_iter().enumerate() {
                update_top2(&mut best_d2, &mut second_d2, &mut best_c, d2, c + m);
            }
            c += 4;
        }
        while c < k {
            let d2 = dist_sq_f32(simd, p, &centroids_f32[c * d..(c + 1) * d]);
            if use_elkan {
                lower[i * k + c] = (d2.sqrt() * (1.0 - eps)).max(0.0);
            }
            update_top2(&mut best_d2, &mut second_d2, &mut best_c, d2, c);
            c += 1;
        }
        assignments[i] = best_c as u32;
        upper[i] = best_d2.sqrt() * (1.0 + eps);
        if !use_elkan {
            lower[i] = (second_d2.sqrt() * (1.0 - eps)).max(0.0);
        }
        counts[best_c] += 1.0;
        let so = best_c * d;
        add_f32_to_f64(simd, &mut sums[so..so + d], p);
        i += 1;
    }

    let mut moves = vec![0.0f32; k];
    let mut half_min = vec![f32::MAX; k];
    let mut cc_half = if use_elkan {
        vec![0.0f32; k * k]
    } else {
        Vec::new()
    };
    let mut cand = Vec::with_capacity(k);
    let mut iterations = 0usize;
    let mut iter_dot = use_dot;

    while iterations < max_iter {
        if iterations > 0 {
            if use_dot {
                iter_dot = crate::emeans::update::centroids_dot_safe(&centroids_f32, d);
                if iter_dot {
                    for (slot, row) in c_norms_sq.iter_mut().zip(centroids_f32.chunks_exact(d)) {
                        *slot = norm_sq_f32(simd, row);
                    }
                }
            }
            let mut panels_packed = false;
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
                let mut dense_idx = [0usize; 4];
                let mut dense_old_c = [0usize; 4];
                let mut dense_len = 0usize;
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

                    if cand.len() * 3 >= k {
                        dense_idx[dense_len] = i;
                        dense_old_c[dense_len] = old_c;
                        dense_len += 1;
                        if dense_len == 4 {
                            if !panels_packed {
                                if iter_dot {
                                    pack_f32_panels_dot(&centroids_f32, d, k, &mut panels);
                                } else {
                                    pack_f32_panels_l2(&centroids_f32, d, k, &mut panels);
                                }
                                panels_packed = true;
                            }
                            let p_rows = dense_idx.map(|idx| &data[idx * d..(idx + 1) * d]);
                            let (best_c, best_d2) = if iter_dot {
                                let p_ns = dense_idx.map(|idx| p_norms_sq[idx]);
                                elkan_4x8_f32_dot(
                                    simd, p_rows, p_ns, &panels, d, k, &mut lower, dense_idx,
                                    &drift, one_m_eps,
                                )
                            } else {
                                elkan_4x8_f32_l2(
                                    simd, p_rows, &panels, d, k, &mut lower, dense_idx, &drift,
                                    one_m_eps,
                                )
                            };
                            let uv = f32x4::<S>::from_slice(simd, &best_d2).sqrt()
                                * f32x4::<S>::splat(simd, 1.0 + eps);
                            for r in 0..4 {
                                let idx = dense_idx[r];
                                let oc = dense_old_c[r];
                                let bc = best_c[r];
                                upper[idx] = uv[r] - drift[bc];
                                if bc != oc {
                                    assignments[idx] = bc as u32;
                                    counts[oc] -= 1.0;
                                    counts[bc] += 1.0;
                                    move_f32_between_f64(simd, &mut sums, oc, bc, p_rows[r]);
                                }
                            }
                            dense_len = 0;
                        }
                        continue;
                    }

                    let mut best_d2 = old_d2;
                    let mut best_c = old_c;
                    let mut idx = 0usize;
                    while idx + 4 <= cand.len() {
                        let cs = [cand[idx], cand[idx + 1], cand[idx + 2], cand[idx + 3]];
                        let d2s = if iter_dot {
                            dist_4x_f32_dot(
                                simd,
                                p,
                                p_norms_sq[i],
                                &centroids_f32,
                                cs.map(|c| c_norms_sq[c]),
                                d,
                                cs.map(|c| c * d),
                            )
                        } else {
                            dist_4x_f32(simd, p, &centroids_f32, d, cs.map(|c| c * d))
                        };
                        let lv =
                            (f32x4::<S>::from_slice(simd, &d2s).sqrt() * one_m_eps).max(zero_v);
                        for m in 0..4 {
                            let c = cs[m];
                            lb_row[c] = lv[m] + drift[c];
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
                        move_f32_between_f64(simd, &mut sums, old_c, best_c, p);
                    }
                }
                // Flush remaining 1..3 dense Elkan active points.
                for r in 0..dense_len {
                    let idx_pt = dense_idx[r];
                    let old_c = dense_old_c[r];
                    let p = &data[idx_pt * d..(idx_pt + 1) * d];
                    let lb_row = &mut lower[idx_pt * k..(idx_pt + 1) * k];
                    let mut best_d2 = f32::INFINITY;
                    let mut best_c = old_c;
                    let mut c = 0usize;
                    while c + 4 <= k {
                        let cs = [c, c + 1, c + 2, c + 3];
                        let d2s = if iter_dot {
                            dist_4x_f32_dot(
                                simd,
                                p,
                                p_norms_sq[idx_pt],
                                &centroids_f32,
                                cs.map(|cc| c_norms_sq[cc]),
                                d,
                                cs.map(|cc| cc * d),
                            )
                        } else {
                            dist_4x_f32(simd, p, &centroids_f32, d, cs.map(|cc| cc * d))
                        };
                        let lv =
                            (f32x4::<S>::from_slice(simd, &d2s).sqrt() * one_m_eps).max(zero_v);
                        for m in 0..4 {
                            let cc = cs[m];
                            lb_row[cc] = lv[m] + drift[cc];
                            if d2s[m] < best_d2 || (d2s[m] == best_d2 && cc < best_c) {
                                best_d2 = d2s[m];
                                best_c = cc;
                            }
                        }
                        c += 4;
                    }
                    while c < k {
                        let d2 = dist_sq_f32(simd, p, &centroids_f32[c * d..(c + 1) * d]);
                        lb_row[c] = (d2.sqrt() * (1.0 - eps)).max(0.0) + drift[c];
                        if d2 < best_d2 || (d2 == best_d2 && c < best_c) {
                            best_d2 = d2;
                            best_c = c;
                        }
                        c += 1;
                    }
                    upper[idx_pt] = best_d2.sqrt() * (1.0 + eps) - drift[best_c];
                    if best_c != old_c {
                        assignments[idx_pt] = best_c as u32;
                        counts[old_c] -= 1.0;
                        counts[best_c] += 1.0;
                        move_f32_between_f64(simd, &mut sums, old_c, best_c, p);
                    }
                }
            } else {
                // Hamerly f32 with 4×8 active-set micro-batching.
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
                let mut active_idx = [0usize; 4];
                let mut active_old_c = [0usize; 4];
                let mut active_len = 0usize;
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
                    active_idx[active_len] = i;
                    active_old_c[active_len] = old_c;
                    active_len += 1;
                    if active_len == 4 {
                        if !panels_packed {
                            if iter_dot {
                                pack_f32_panels_dot(&centroids_f32, d, k, &mut panels);
                            } else {
                                pack_f32_panels_l2(&centroids_f32, d, k, &mut panels);
                            }
                            panels_packed = true;
                        }
                        let p_rows = active_idx.map(|idx| &data[idx * d..(idx + 1) * d]);
                        let (best_c, best_d2, second_d2) = if iter_dot {
                            let p_ns = active_idx.map(|idx| p_norms_sq[idx]);
                            top2_4x8_f32_dot(simd, p_rows, p_ns, &panels, d, k)
                        } else {
                            top2_4x8_f32_l2(simd, p_rows, &panels, d, k)
                        };
                        let uv = f32x4::<S>::from_slice(simd, &best_d2).sqrt()
                            * f32x4::<S>::splat(simd, 1.0 + eps);
                        let lv = (f32x4::<S>::from_slice(simd, &second_d2).sqrt() * one_m_eps)
                            .max(zero_v);
                        for r in 0..4 {
                            let idx = active_idx[r];
                            let oc = active_old_c[r];
                            let bc = best_c[r];
                            upper[idx] = uv[r];
                            lower[idx] = lv[r];
                            if bc != oc {
                                assignments[idx] = bc as u32;
                                counts[oc] -= 1.0;
                                counts[bc] += 1.0;
                                move_f32_between_f64(simd, &mut sums, oc, bc, p_rows[r]);
                            }
                        }
                        active_len = 0;
                    }
                }
                for r in 0..active_len {
                    let idx_pt = active_idx[r];
                    let old_c = active_old_c[r];
                    let p = &data[idx_pt * d..(idx_pt + 1) * d];
                    let mut best_d2 = f32::INFINITY;
                    let mut second_d2 = f32::INFINITY;
                    let mut best_c = 0usize;
                    let mut c = 0usize;
                    while c + 4 <= k {
                        let d2s = if iter_dot {
                            dist_4x_f32_dot(
                                simd,
                                p,
                                p_norms_sq[idx_pt],
                                &centroids_f32,
                                [
                                    c_norms_sq[c],
                                    c_norms_sq[c + 1],
                                    c_norms_sq[c + 2],
                                    c_norms_sq[c + 3],
                                ],
                                d,
                                [c * d, (c + 1) * d, (c + 2) * d, (c + 3) * d],
                            )
                        } else {
                            dist_4x_f32(
                                simd,
                                p,
                                &centroids_f32,
                                d,
                                [c * d, (c + 1) * d, (c + 2) * d, (c + 3) * d],
                            )
                        };
                        for (m, d2) in d2s.into_iter().enumerate() {
                            update_top2(&mut best_d2, &mut second_d2, &mut best_c, d2, c + m);
                        }
                        c += 4;
                    }
                    while c < k {
                        let d2 = dist_sq_f32(simd, p, &centroids_f32[c * d..(c + 1) * d]);
                        update_top2(&mut best_d2, &mut second_d2, &mut best_c, d2, c);
                        c += 1;
                    }
                    upper[idx_pt] = best_d2.sqrt() * (1.0 + eps);
                    lower[idx_pt] = (second_d2.sqrt() * (1.0 - eps)).max(0.0);
                    if best_c != old_c {
                        assignments[idx_pt] = best_c as u32;
                        counts[old_c] -= 1.0;
                        counts[best_c] += 1.0;
                        move_f32_between_f64(simd, &mut sums, old_c, best_c, p);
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

    if let Some(mu) = shift_mean {
        for c in 0..k {
            let base = c * d;
            for part in 0..d {
                let unshifted = centroids_f64[base + part] + mu[part];
                centroids_f64[base + part] = unshifted;
                centroids_f32[base + part] = unshifted as f32;
            }
        }
    }

    KmeansF32Result {
        centroids: centroids_f32,
        assignments,
        iterations,
    }
}
