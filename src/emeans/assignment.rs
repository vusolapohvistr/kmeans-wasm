//! Assignment phase: register-blocked SIMD nearest-centroid scans.
//!
//! All hot kernels are `#[inline(always)]` and use `as_chunks` slicing to avoid
//! per-panel/per-dimension bounds checks and out-of-line stack spills on WASM.

use fearless_simd::{Select, Simd, SimdBase, f32x4, f64x2, u32x4, u64x2};

#[inline(always)]
fn reduce_min_f64x2<S: Simd>(best_dist: f64x2<S>, best_idx: u64x2<S>) -> usize {
    if best_dist[1] < best_dist[0] || (best_dist[1] == best_dist[0] && best_idx[1] < best_idx[0]) {
        best_idx[1] as usize
    } else {
        best_idx[0] as usize
    }
}

#[inline(always)]
pub(crate) fn reduce_min_f32x4<S: Simd>(best_dist: f32x4<S>, best_idx: u32x4<S>) -> usize {
    let mut min_d = best_dist[0];
    let mut min_i = best_idx[0];
    for lane in 1..4 {
        let d = best_dist[lane];
        let i = best_idx[lane];
        if d < min_d || (d == min_d && i < min_i) {
            min_d = d;
            min_i = i;
        }
    }
    min_i as usize
}

#[inline]
pub(crate) fn nearest_4x4_f64_l2<S: Simd>(
    simd: S,
    points: [&[f64]; 4],
    panels: &[f64],
    dimensions: usize,
    k_super: usize,
) -> [usize; 4] {
    let inf = f64x2::<S>::splat(simd, f64::INFINITY);
    let zero_u = u64x2::<S>::splat(simd, 0);
    let (mut b0, mut b1, mut b2, mut b3) = (inf, inf, inf, inf);
    let (mut i0, mut i1, mut i2, mut i3) = (zero_u, zero_u, zero_u, zero_u);
    let mut idx_a = u64x2::<S>::from_slice(simd, &[0, 1]);
    let mut idx_b = u64x2::<S>::from_slice(simd, &[2, 3]);
    let step = u64x2::<S>::splat(simd, 4);

    let p0 = &points[0][..dimensions];
    let p1 = &points[1][..dimensions];
    let p2 = &points[2][..dimensions];
    let p3 = &points[3][..dimensions];
    let stride = dimensions * 4;
    let z = f64x2::<S>::splat(simd, 0.0);

    for sp in panels[..k_super * stride].chunks_exact(stride) {
        let (mut a00, mut a01, mut a10, mut a11) = (z, z, z, z);
        let (mut a20, mut a21, mut a30, mut a31) = (z, z, z, z);
        let mut d = 0usize;
        while d + 4 <= dimensions {
            for off in 0..4 {
                let row = d + off;
                let base = row * 4;
                let vp0 = f64x2::<S>::splat(simd, p0[row]);
                let vp1 = f64x2::<S>::splat(simd, p1[row]);
                let vp2 = f64x2::<S>::splat(simd, p2[row]);
                let vp3 = f64x2::<S>::splat(simd, p3[row]);
                let ca = f64x2::<S>::from_slice(simd, &sp[base..base + 2]);
                let t0 = vp0 - ca;
                let t1 = vp1 - ca;
                let t2 = vp2 - ca;
                let t3 = vp3 - ca;
                a00 += t0 * t0;
                a10 += t1 * t1;
                a20 += t2 * t2;
                a30 += t3 * t3;
                let cb = f64x2::<S>::from_slice(simd, &sp[base + 2..base + 4]);
                let t0 = vp0 - cb;
                let t1 = vp1 - cb;
                let t2 = vp2 - cb;
                let t3 = vp3 - cb;
                a01 += t0 * t0;
                a11 += t1 * t1;
                a21 += t2 * t2;
                a31 += t3 * t3;
            }
            d += 4;
        }
        while d < dimensions {
            let base = d * 4;
            let vp0 = f64x2::<S>::splat(simd, p0[d]);
            let vp1 = f64x2::<S>::splat(simd, p1[d]);
            let vp2 = f64x2::<S>::splat(simd, p2[d]);
            let vp3 = f64x2::<S>::splat(simd, p3[d]);
            let ca = f64x2::<S>::from_slice(simd, &sp[base..base + 2]);
            let t0 = vp0 - ca;
            let t1 = vp1 - ca;
            let t2 = vp2 - ca;
            let t3 = vp3 - ca;
            a00 += t0 * t0;
            a10 += t1 * t1;
            a20 += t2 * t2;
            a30 += t3 * t3;
            let cb = f64x2::<S>::from_slice(simd, &sp[base + 2..base + 4]);
            let t0 = vp0 - cb;
            let t1 = vp1 - cb;
            let t2 = vp2 - cb;
            let t3 = vp3 - cb;
            a01 += t0 * t0;
            a11 += t1 * t1;
            a21 += t2 * t2;
            a31 += t3 * t3;
            d += 1;
        }

        let m = a00.simd_lt(b0);
        b0 = m.select(a00, b0);
        i0 = m.select(idx_a, i0);
        let m = a01.simd_lt(b0);
        b0 = m.select(a01, b0);
        i0 = m.select(idx_b, i0);
        let m = a10.simd_lt(b1);
        b1 = m.select(a10, b1);
        i1 = m.select(idx_a, i1);
        let m = a11.simd_lt(b1);
        b1 = m.select(a11, b1);
        i1 = m.select(idx_b, i1);
        let m = a20.simd_lt(b2);
        b2 = m.select(a20, b2);
        i2 = m.select(idx_a, i2);
        let m = a21.simd_lt(b2);
        b2 = m.select(a21, b2);
        i2 = m.select(idx_b, i2);
        let m = a30.simd_lt(b3);
        b3 = m.select(a30, b3);
        i3 = m.select(idx_a, i3);
        let m = a31.simd_lt(b3);
        b3 = m.select(a31, b3);
        i3 = m.select(idx_b, i3);
        idx_a += step;
        idx_b += step;
    }

    [
        reduce_min_f64x2(b0, i0),
        reduce_min_f64x2(b1, i1),
        reduce_min_f64x2(b2, i2),
        reduce_min_f64x2(b3, i3),
    ]
}

/// Single-point algebraic `half_norm_sq - <p, c>` nearest centroid for 3D panels (`stride = 16`).
#[inline(always)]
pub(crate) fn nearest_f32_3_dot<S: Simd>(
    simd: S,
    point: &[f32],
    panels: &[f32],
    k_panels: usize,
) -> usize {
    let px = f32x4::<S>::splat(simd, point[0]);
    let py = f32x4::<S>::splat(simd, point[1]);
    let pz = f32x4::<S>::splat(simd, point[2]);
    let mut best_score = f32x4::<S>::splat(simd, f32::INFINITY);
    let mut best_idx = u32x4::<S>::splat(simd, 0);
    let mut cur_idx = u32x4::<S>::from_slice(simd, &[0, 1, 2, 3]);
    let step = u32x4::<S>::splat(simd, 4);

    for p in panels[..k_panels * 16].as_chunks::<16>().0 {
        let cx = f32x4::<S>::from_slice(simd, &p[0..4]);
        let cy = f32x4::<S>::from_slice(simd, &p[4..8]);
        let cz = f32x4::<S>::from_slice(simd, &p[8..12]);
        let hns = f32x4::<S>::from_slice(simd, &p[12..16]);
        let score = hns - (px * cx + py * cy + pz * cz);
        let mask = score.simd_lt(best_score);
        best_score = mask.select(score, best_score);
        best_idx = mask.select(cur_idx, best_idx);
        cur_idx += step;
    }
    reduce_min_f32x4(best_score, best_idx)
}

/// Single-point algebraic `half_norm_sq - <p, c>` nearest centroid for 4D panels (`stride = 20`).
#[inline(always)]
pub(crate) fn nearest_f32_4_dot<S: Simd>(
    simd: S,
    point: &[f32],
    panels: &[f32],
    k_panels: usize,
) -> usize {
    let px = f32x4::<S>::splat(simd, point[0]);
    let py = f32x4::<S>::splat(simd, point[1]);
    let pz = f32x4::<S>::splat(simd, point[2]);
    let pw = f32x4::<S>::splat(simd, point[3]);
    let mut best_score = f32x4::<S>::splat(simd, f32::INFINITY);
    let mut best_idx = u32x4::<S>::splat(simd, 0);
    let mut cur_idx = u32x4::<S>::from_slice(simd, &[0, 1, 2, 3]);
    let step = u32x4::<S>::splat(simd, 4);

    for p in panels[..k_panels * 20].as_chunks::<20>().0 {
        let cx = f32x4::<S>::from_slice(simd, &p[0..4]);
        let cy = f32x4::<S>::from_slice(simd, &p[4..8]);
        let cz = f32x4::<S>::from_slice(simd, &p[8..12]);
        let cw = f32x4::<S>::from_slice(simd, &p[12..16]);
        let hns = f32x4::<S>::from_slice(simd, &p[16..20]);
        let score = hns - (px * cx + py * cy + pz * cz + pw * cw);
        let mask = score.simd_lt(best_score);
        best_score = mask.select(score, best_score);
        best_idx = mask.select(cur_idx, best_idx);
        cur_idx += step;
    }
    reduce_min_f32x4(best_score, best_idx)
}

/// Zero-spill 2-point `half_norm_sq - <p, c>` nearest centroid for 3D panels (15 XMM <= 16).
#[inline(always)]
pub(crate) fn nearest_2x_f32_3_dot<S: Simd>(
    simd: S,
    p: [[f32; 3]; 2],
    panels: &[f32],
    k_panels: usize,
) -> [usize; 2] {
    let p0x = f32x4::<S>::splat(simd, p[0][0]);
    let p0y = f32x4::<S>::splat(simd, p[0][1]);
    let p0z = f32x4::<S>::splat(simd, p[0][2]);
    let p1x = f32x4::<S>::splat(simd, p[1][0]);
    let p1y = f32x4::<S>::splat(simd, p[1][1]);
    let p1z = f32x4::<S>::splat(simd, p[1][2]);
    let inf = f32x4::<S>::splat(simd, f32::INFINITY);
    let zero = u32x4::<S>::splat(simd, 0);
    let (mut b0, mut b1) = (inf, inf);
    let (mut i0, mut i1) = (zero, zero);
    let mut cur_idx = u32x4::<S>::from_slice(simd, &[0, 1, 2, 3]);
    let step = u32x4::<S>::splat(simd, 4);

    for pnl in panels[..k_panels * 16].as_chunks::<16>().0 {
        let cx = f32x4::<S>::from_slice(simd, &pnl[0..4]);
        let mut s0 = p0x * cx;
        let mut s1 = p1x * cx;
        let cy = f32x4::<S>::from_slice(simd, &pnl[4..8]);
        s0 += p0y * cy;
        s1 += p1y * cy;
        let cz = f32x4::<S>::from_slice(simd, &pnl[8..12]);
        s0 += p0z * cz;
        s1 += p1z * cz;
        let hns = f32x4::<S>::from_slice(simd, &pnl[12..16]);
        let d0 = hns - s0;
        let d1 = hns - s1;
        let m0 = d0.simd_lt(b0);
        b0 = m0.select(d0, b0);
        i0 = m0.select(cur_idx, i0);
        let m1 = d1.simd_lt(b1);
        b1 = m1.select(d1, b1);
        i1 = m1.select(cur_idx, i1);
        cur_idx += step;
    }
    [reduce_min_f32x4(b0, i0), reduce_min_f32x4(b1, i1)]
}

/// 2-point `half_norm_sq - <p, c>` nearest centroid for 4D panels (low register pressure).
#[inline(always)]
pub(crate) fn nearest_2x_f32_4_dot<S: Simd>(
    simd: S,
    p: [[f32; 4]; 2],
    panels: &[f32],
    k_panels: usize,
) -> [usize; 2] {
    let p0x = f32x4::<S>::splat(simd, p[0][0]);
    let p0y = f32x4::<S>::splat(simd, p[0][1]);
    let p0z = f32x4::<S>::splat(simd, p[0][2]);
    let p0w = f32x4::<S>::splat(simd, p[0][3]);
    let p1x = f32x4::<S>::splat(simd, p[1][0]);
    let p1y = f32x4::<S>::splat(simd, p[1][1]);
    let p1z = f32x4::<S>::splat(simd, p[1][2]);
    let p1w = f32x4::<S>::splat(simd, p[1][3]);
    let inf = f32x4::<S>::splat(simd, f32::INFINITY);
    let zero = u32x4::<S>::splat(simd, 0);
    let (mut b0, mut b1) = (inf, inf);
    let (mut i0, mut i1) = (zero, zero);
    let mut cur_idx = u32x4::<S>::from_slice(simd, &[0, 1, 2, 3]);
    let step = u32x4::<S>::splat(simd, 4);

    for pnl in panels[..k_panels * 20].as_chunks::<20>().0 {
        let cx = f32x4::<S>::from_slice(simd, &pnl[0..4]);
        let mut s0 = p0x * cx;
        let mut s1 = p1x * cx;
        let cy = f32x4::<S>::from_slice(simd, &pnl[4..8]);
        s0 += p0y * cy;
        s1 += p1y * cy;
        let cz = f32x4::<S>::from_slice(simd, &pnl[8..12]);
        s0 += p0z * cz;
        s1 += p1z * cz;
        let cw = f32x4::<S>::from_slice(simd, &pnl[12..16]);
        s0 += p0w * cw;
        s1 += p1w * cw;
        let hns = f32x4::<S>::from_slice(simd, &pnl[16..20]);
        let d0 = hns - s0;
        let d1 = hns - s1;
        let m0 = d0.simd_lt(b0);
        b0 = m0.select(d0, b0);
        i0 = m0.select(cur_idx, i0);
        let m1 = d1.simd_lt(b1);
        b1 = m1.select(d1, b1);
        i1 = m1.select(cur_idx, i1);
        cur_idx += step;
    }
    [reduce_min_f32x4(b0, i0), reduce_min_f32x4(b1, i1)]
}

/// 4-point register-blocked `half_norm_sq - <p, c>` nearest centroid for 3D panels (`stride = 16`).
#[inline(always)]
pub(crate) fn nearest_4x_f32_3_dot<S: Simd>(
    simd: S,
    p: [[f32; 3]; 4],
    panels: &[f32],
    k_panels: usize,
) -> [usize; 4] {
    let p0x = f32x4::<S>::splat(simd, p[0][0]);
    let p0y = f32x4::<S>::splat(simd, p[0][1]);
    let p0z = f32x4::<S>::splat(simd, p[0][2]);
    let p1x = f32x4::<S>::splat(simd, p[1][0]);
    let p1y = f32x4::<S>::splat(simd, p[1][1]);
    let p1z = f32x4::<S>::splat(simd, p[1][2]);
    let p2x = f32x4::<S>::splat(simd, p[2][0]);
    let p2y = f32x4::<S>::splat(simd, p[2][1]);
    let p2z = f32x4::<S>::splat(simd, p[2][2]);
    let p3x = f32x4::<S>::splat(simd, p[3][0]);
    let p3y = f32x4::<S>::splat(simd, p[3][1]);
    let p3z = f32x4::<S>::splat(simd, p[3][2]);
    let inf = f32x4::<S>::splat(simd, f32::INFINITY);
    let zero = u32x4::<S>::splat(simd, 0);
    let (mut b0, mut b1, mut b2, mut b3) = (inf, inf, inf, inf);
    let (mut i0, mut i1, mut i2, mut i3) = (zero, zero, zero, zero);
    let mut cur_idx = u32x4::<S>::from_slice(simd, &[0, 1, 2, 3]);
    let step = u32x4::<S>::splat(simd, 4);

    for pnl in panels[..k_panels * 16].as_chunks::<16>().0 {
        let cx = f32x4::<S>::from_slice(simd, &pnl[0..4]);
        let cy = f32x4::<S>::from_slice(simd, &pnl[4..8]);
        let cz = f32x4::<S>::from_slice(simd, &pnl[8..12]);
        let hns = f32x4::<S>::from_slice(simd, &pnl[12..16]);
        let s0 = hns - (p0x * cx + p0y * cy + p0z * cz);
        let m0 = s0.simd_lt(b0);
        b0 = m0.select(s0, b0);
        i0 = m0.select(cur_idx, i0);
        let s1 = hns - (p1x * cx + p1y * cy + p1z * cz);
        let m1 = s1.simd_lt(b1);
        b1 = m1.select(s1, b1);
        i1 = m1.select(cur_idx, i1);
        let s2 = hns - (p2x * cx + p2y * cy + p2z * cz);
        let m2 = s2.simd_lt(b2);
        b2 = m2.select(s2, b2);
        i2 = m2.select(cur_idx, i2);
        let s3 = hns - (p3x * cx + p3y * cy + p3z * cz);
        let m3 = s3.simd_lt(b3);
        b3 = m3.select(s3, b3);
        i3 = m3.select(cur_idx, i3);
        cur_idx += step;
    }
    [
        reduce_min_f32x4(b0, i0),
        reduce_min_f32x4(b1, i1),
        reduce_min_f32x4(b2, i2),
        reduce_min_f32x4(b3, i3),
    ]
}

/// 4-point register-blocked `half_norm_sq - <p, c>` nearest centroid for 4D panels (`stride = 20`).
#[inline(always)]
pub(crate) fn nearest_4x_f32_4_dot<S: Simd>(
    simd: S,
    p: [[f32; 4]; 4],
    panels: &[f32],
    k_panels: usize,
) -> [usize; 4] {
    let p0x = f32x4::<S>::splat(simd, p[0][0]);
    let p0y = f32x4::<S>::splat(simd, p[0][1]);
    let p0z = f32x4::<S>::splat(simd, p[0][2]);
    let p0w = f32x4::<S>::splat(simd, p[0][3]);
    let p1x = f32x4::<S>::splat(simd, p[1][0]);
    let p1y = f32x4::<S>::splat(simd, p[1][1]);
    let p1z = f32x4::<S>::splat(simd, p[1][2]);
    let p1w = f32x4::<S>::splat(simd, p[1][3]);
    let p2x = f32x4::<S>::splat(simd, p[2][0]);
    let p2y = f32x4::<S>::splat(simd, p[2][1]);
    let p2z = f32x4::<S>::splat(simd, p[2][2]);
    let p2w = f32x4::<S>::splat(simd, p[2][3]);
    let p3x = f32x4::<S>::splat(simd, p[3][0]);
    let p3y = f32x4::<S>::splat(simd, p[3][1]);
    let p3z = f32x4::<S>::splat(simd, p[3][2]);
    let p3w = f32x4::<S>::splat(simd, p[3][3]);
    let inf = f32x4::<S>::splat(simd, f32::INFINITY);
    let zero = u32x4::<S>::splat(simd, 0);
    let (mut b0, mut b1, mut b2, mut b3) = (inf, inf, inf, inf);
    let (mut i0, mut i1, mut i2, mut i3) = (zero, zero, zero, zero);
    let mut cur_idx = u32x4::<S>::from_slice(simd, &[0, 1, 2, 3]);
    let step = u32x4::<S>::splat(simd, 4);

    for pnl in panels[..k_panels * 20].as_chunks::<20>().0 {
        let cx = f32x4::<S>::from_slice(simd, &pnl[0..4]);
        let cy = f32x4::<S>::from_slice(simd, &pnl[4..8]);
        let cz = f32x4::<S>::from_slice(simd, &pnl[8..12]);
        let cw = f32x4::<S>::from_slice(simd, &pnl[12..16]);
        let hns = f32x4::<S>::from_slice(simd, &pnl[16..20]);
        let s0 = hns - (p0x * cx + p0y * cy + p0z * cz + p0w * cw);
        let m0 = s0.simd_lt(b0);
        b0 = m0.select(s0, b0);
        i0 = m0.select(cur_idx, i0);
        let s1 = hns - (p1x * cx + p1y * cy + p1z * cz + p1w * cw);
        let m1 = s1.simd_lt(b1);
        b1 = m1.select(s1, b1);
        i1 = m1.select(cur_idx, i1);
        let s2 = hns - (p2x * cx + p2y * cy + p2z * cz + p2w * cw);
        let m2 = s2.simd_lt(b2);
        b2 = m2.select(s2, b2);
        i2 = m2.select(cur_idx, i2);
        let s3 = hns - (p3x * cx + p3y * cy + p3z * cz + p3w * cw);
        let m3 = s3.simd_lt(b3);
        b3 = m3.select(s3, b3);
        i3 = m3.select(cur_idx, i3);
        cur_idx += step;
    }
    [
        reduce_min_f32x4(b0, i0),
        reduce_min_f32x4(b1, i1),
        reduce_min_f32x4(b2, i2),
        reduce_min_f32x4(b3, i3),
    ]
}

/// 4-point × 8-cluster (`4×2 f32x4` super-panel, 14 XMM) half-norm dot kernel with 4× dim unroll.
#[inline]
pub(crate) fn nearest_4x8_f32_dot<S: Simd>(
    simd: S,
    points: [&[f32]; 4],
    panels: &[f32],
    dimensions: usize,
    k_super: usize,
) -> [usize; 4] {
    let inf = f32x4::<S>::splat(simd, f32::INFINITY);
    let zero_u = u32x4::<S>::splat(simd, 0);
    let (mut b0, mut b1, mut b2, mut b3) = (inf, inf, inf, inf);
    let (mut i0, mut i1, mut i2, mut i3) = (zero_u, zero_u, zero_u, zero_u);
    let mut idx_a = u32x4::<S>::from_slice(simd, &[0, 1, 2, 3]);
    let mut idx_b = u32x4::<S>::from_slice(simd, &[4, 5, 6, 7]);
    let step = u32x4::<S>::splat(simd, 8);
    let p0 = &points[0][..dimensions];
    let p1 = &points[1][..dimensions];
    let p2 = &points[2][..dimensions];
    let p3 = &points[3][..dimensions];
    let stride = (dimensions + 1) * 8;
    let z = f32x4::<S>::splat(simd, 0.0);

    for sp in panels[..k_super * stride].chunks_exact(stride) {
        let (mut a00, mut a01, mut a10, mut a11) = (z, z, z, z);
        let (mut a20, mut a21, mut a30, mut a31) = (z, z, z, z);
        let mut d = 0usize;
        while d + 4 <= dimensions {
            for off in 0..4 {
                let row = d + off;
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
            d += 4;
        }
        while d < dimensions {
            let base = d * 8;
            let vp0 = f32x4::<S>::splat(simd, p0[d]);
            let vp1 = f32x4::<S>::splat(simd, p1[d]);
            let vp2 = f32x4::<S>::splat(simd, p2[d]);
            let vp3 = f32x4::<S>::splat(simd, p3[d]);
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
            d += 1;
        }
        let h_base = dimensions * 8;
        let ha = f32x4::<S>::from_slice(simd, &sp[h_base..h_base + 4]);
        let hb = f32x4::<S>::from_slice(simd, &sp[h_base + 4..h_base + 8]);
        let s = ha - a00;
        let m = s.simd_lt(b0);
        b0 = m.select(s, b0);
        i0 = m.select(idx_a, i0);
        let s = hb - a01;
        let m = s.simd_lt(b0);
        b0 = m.select(s, b0);
        i0 = m.select(idx_b, i0);
        let s = ha - a10;
        let m = s.simd_lt(b1);
        b1 = m.select(s, b1);
        i1 = m.select(idx_a, i1);
        let s = hb - a11;
        let m = s.simd_lt(b1);
        b1 = m.select(s, b1);
        i1 = m.select(idx_b, i1);
        let s = ha - a20;
        let m = s.simd_lt(b2);
        b2 = m.select(s, b2);
        i2 = m.select(idx_a, i2);
        let s = hb - a21;
        let m = s.simd_lt(b2);
        b2 = m.select(s, b2);
        i2 = m.select(idx_b, i2);
        let s = ha - a30;
        let m = s.simd_lt(b3);
        b3 = m.select(s, b3);
        i3 = m.select(idx_a, i3);
        let s = hb - a31;
        let m = s.simd_lt(b3);
        b3 = m.select(s, b3);
        i3 = m.select(idx_b, i3);
        idx_a += step;
        idx_b += step;
    }

    [
        reduce_min_f32x4(b0, i0),
        reduce_min_f32x4(b1, i1),
        reduce_min_f32x4(b2, i2),
        reduce_min_f32x4(b3, i3),
    ]
}

/// 4-point × 8-cluster (`4×2 f32x4` super-panel, 14 XMM) L2 kernel with 4× dim unroll.
#[inline]
pub(crate) fn nearest_4x8_f32_l2<S: Simd>(
    simd: S,
    points: [&[f32]; 4],
    panels: &[f32],
    dimensions: usize,
    k_super: usize,
) -> [usize; 4] {
    let inf = f32x4::<S>::splat(simd, f32::INFINITY);
    let zero_u = u32x4::<S>::splat(simd, 0);
    let (mut b0, mut b1, mut b2, mut b3) = (inf, inf, inf, inf);
    let (mut i0, mut i1, mut i2, mut i3) = (zero_u, zero_u, zero_u, zero_u);
    let mut idx_a = u32x4::<S>::from_slice(simd, &[0, 1, 2, 3]);
    let mut idx_b = u32x4::<S>::from_slice(simd, &[4, 5, 6, 7]);
    let step = u32x4::<S>::splat(simd, 8);
    let p0 = &points[0][..dimensions];
    let p1 = &points[1][..dimensions];
    let p2 = &points[2][..dimensions];
    let p3 = &points[3][..dimensions];
    let stride = dimensions * 8;
    let z = f32x4::<S>::splat(simd, 0.0);

    for sp in panels[..k_super * stride].chunks_exact(stride) {
        let (mut a00, mut a01, mut a10, mut a11) = (z, z, z, z);
        let (mut a20, mut a21, mut a30, mut a31) = (z, z, z, z);
        let mut d = 0usize;
        while d + 4 <= dimensions {
            for off in 0..4 {
                let row = d + off;
                let base = row * 8;
                let vp0 = f32x4::<S>::splat(simd, p0[row]);
                let vp1 = f32x4::<S>::splat(simd, p1[row]);
                let vp2 = f32x4::<S>::splat(simd, p2[row]);
                let vp3 = f32x4::<S>::splat(simd, p3[row]);
                let ca = f32x4::<S>::from_slice(simd, &sp[base..base + 4]);
                let t0 = vp0 - ca;
                let t1 = vp1 - ca;
                let t2 = vp2 - ca;
                let t3 = vp3 - ca;
                a00 += t0 * t0;
                a10 += t1 * t1;
                a20 += t2 * t2;
                a30 += t3 * t3;
                let cb = f32x4::<S>::from_slice(simd, &sp[base + 4..base + 8]);
                let t0 = vp0 - cb;
                let t1 = vp1 - cb;
                let t2 = vp2 - cb;
                let t3 = vp3 - cb;
                a01 += t0 * t0;
                a11 += t1 * t1;
                a21 += t2 * t2;
                a31 += t3 * t3;
            }
            d += 4;
        }
        while d < dimensions {
            let base = d * 8;
            let vp0 = f32x4::<S>::splat(simd, p0[d]);
            let vp1 = f32x4::<S>::splat(simd, p1[d]);
            let vp2 = f32x4::<S>::splat(simd, p2[d]);
            let vp3 = f32x4::<S>::splat(simd, p3[d]);
            let ca = f32x4::<S>::from_slice(simd, &sp[base..base + 4]);
            let t0 = vp0 - ca;
            let t1 = vp1 - ca;
            let t2 = vp2 - ca;
            let t3 = vp3 - ca;
            a00 += t0 * t0;
            a10 += t1 * t1;
            a20 += t2 * t2;
            a30 += t3 * t3;
            let cb = f32x4::<S>::from_slice(simd, &sp[base + 4..base + 8]);
            let t0 = vp0 - cb;
            let t1 = vp1 - cb;
            let t2 = vp2 - cb;
            let t3 = vp3 - cb;
            a01 += t0 * t0;
            a11 += t1 * t1;
            a21 += t2 * t2;
            a31 += t3 * t3;
            d += 1;
        }
        let m = a00.simd_lt(b0);
        b0 = m.select(a00, b0);
        i0 = m.select(idx_a, i0);
        let m = a01.simd_lt(b0);
        b0 = m.select(a01, b0);
        i0 = m.select(idx_b, i0);
        let m = a10.simd_lt(b1);
        b1 = m.select(a10, b1);
        i1 = m.select(idx_a, i1);
        let m = a11.simd_lt(b1);
        b1 = m.select(a11, b1);
        i1 = m.select(idx_b, i1);
        let m = a20.simd_lt(b2);
        b2 = m.select(a20, b2);
        i2 = m.select(idx_a, i2);
        let m = a21.simd_lt(b2);
        b2 = m.select(a21, b2);
        i2 = m.select(idx_b, i2);
        let m = a30.simd_lt(b3);
        b3 = m.select(a30, b3);
        i3 = m.select(idx_a, i3);
        let m = a31.simd_lt(b3);
        b3 = m.select(a31, b3);
        i3 = m.select(idx_b, i3);
        idx_a += step;
        idx_b += step;
    }

    [
        reduce_min_f32x4(b0, i0),
        reduce_min_f32x4(b1, i1),
        reduce_min_f32x4(b2, i2),
        reduce_min_f32x4(b3, i3),
    ]
}

/// Single-point half-norm dot scan over 8-cluster super-panels.
#[inline(always)]
pub(crate) fn nearest_f32_8_dot<S: Simd>(
    simd: S,
    point: &[f32],
    panels: &[f32],
    dimensions: usize,
    k_super: usize,
) -> usize {
    let mut best_s = f32x4::<S>::splat(simd, f32::INFINITY);
    let mut best_i = u32x4::<S>::splat(simd, 0);
    let mut idx_a = u32x4::<S>::from_slice(simd, &[0, 1, 2, 3]);
    let mut idx_b = u32x4::<S>::from_slice(simd, &[4, 5, 6, 7]);
    let step = u32x4::<S>::splat(simd, 8);
    let stride = (dimensions + 1) * 8;
    let point = &point[..dimensions];
    let z = f32x4::<S>::splat(simd, 0.0);

    for sp in panels[..k_super * stride].chunks_exact(stride) {
        let (mut aa, mut ab) = (z, z);
        for (d, &pv) in point.iter().enumerate() {
            let vp = f32x4::<S>::splat(simd, pv);
            let base = d * 8;
            aa += vp * f32x4::<S>::from_slice(simd, &sp[base..base + 4]);
            ab += vp * f32x4::<S>::from_slice(simd, &sp[base + 4..base + 8]);
        }
        let hb = dimensions * 8;
        let sa = f32x4::<S>::from_slice(simd, &sp[hb..hb + 4]) - aa;
        let sb = f32x4::<S>::from_slice(simd, &sp[hb + 4..hb + 8]) - ab;
        let m = sa.simd_lt(best_s);
        best_s = m.select(sa, best_s);
        best_i = m.select(idx_a, best_i);
        let m = sb.simd_lt(best_s);
        best_s = m.select(sb, best_s);
        best_i = m.select(idx_b, best_i);
        idx_a += step;
        idx_b += step;
    }
    reduce_min_f32x4(best_s, best_i)
}

/// Single-point L2 scan over 8-cluster super-panels.
#[inline(always)]
pub(crate) fn nearest_f32_8_l2<S: Simd>(
    simd: S,
    point: &[f32],
    panels: &[f32],
    dimensions: usize,
    k_super: usize,
) -> usize {
    let mut best_s = f32x4::<S>::splat(simd, f32::INFINITY);
    let mut best_i = u32x4::<S>::splat(simd, 0);
    let mut idx_a = u32x4::<S>::from_slice(simd, &[0, 1, 2, 3]);
    let mut idx_b = u32x4::<S>::from_slice(simd, &[4, 5, 6, 7]);
    let step = u32x4::<S>::splat(simd, 8);
    let stride = dimensions * 8;
    let point = &point[..dimensions];
    let z = f32x4::<S>::splat(simd, 0.0);

    for sp in panels[..k_super * stride].chunks_exact(stride) {
        let (mut aa, mut ab) = (z, z);
        for (d, &pv) in point.iter().enumerate() {
            let vp = f32x4::<S>::splat(simd, pv);
            let base = d * 8;
            let ta = vp - f32x4::<S>::from_slice(simd, &sp[base..base + 4]);
            let tb = vp - f32x4::<S>::from_slice(simd, &sp[base + 4..base + 8]);
            aa += ta * ta;
            ab += tb * tb;
        }
        let m = aa.simd_lt(best_s);
        best_s = m.select(aa, best_s);
        best_i = m.select(idx_a, best_i);
        let m = ab.simd_lt(best_s);
        best_s = m.select(ab, best_s);
        best_i = m.select(idx_b, best_i);
        idx_a += step;
        idx_b += step;
    }
    reduce_min_f32x4(best_s, best_i)
}
