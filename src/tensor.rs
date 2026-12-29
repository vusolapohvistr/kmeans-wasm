//! Composable row-major tensor primitives shared across clustering, mapping, and APIs.

use fearless_simd::{Level, Simd, SimdBase, SimdFloat, dispatch, f32x4, f64x2};

use crate::emeans::assignment::{
    nearest_2x_f32_3_dot, nearest_2x_f32_4_dot, nearest_4x4_f64_l2, nearest_4x8_f32_dot,
    nearest_4x8_f32_l2, nearest_f32_3_dot, nearest_f32_4_dot, nearest_f32_8_dot, nearest_f32_8_l2,
};
use crate::emeans::update::{
    centroids_dot_safe, pack_centroids_f32_dot_panels, pack_superpanels_f32_dot,
    pack_superpanels_f32_l2, pack_superpanels_f64_l2,
};
use crate::oklab::{oklab_to_srgb_u8, srgb_u8_to_oklab};
use crate::packed_histogram;

/// Scalar element supported by generic row-major tensor operations.
pub trait Float: Copy {
    fn to_f64(self) -> f64;
    fn to_f32(self) -> f32;
    fn from_f64(v: f64) -> Self;
    fn is_finite(self) -> bool;
}

impl Float for f32 {
    #[inline(always)]
    fn to_f64(self) -> f64 {
        f64::from(self)
    }
    #[inline(always)]
    fn to_f32(self) -> f32 {
        self
    }
    #[inline(always)]
    fn from_f64(v: f64) -> Self {
        v as f32
    }
    #[inline(always)]
    fn is_finite(self) -> bool {
        f32::is_finite(self)
    }
}

impl Float for f64 {
    #[inline(always)]
    fn to_f64(self) -> f64 {
        self
    }
    #[inline(always)]
    fn to_f32(self) -> f32 {
        self as f32
    }
    #[inline(always)]
    fn from_f64(v: f64) -> Self {
        v
    }
    #[inline(always)]
    fn is_finite(self) -> bool {
        f64::is_finite(self)
    }
}

/// L2-normalizes each row of length `dims` in place (zero vectors remain zero).
pub fn l2_normalize_rows<T: Float>(data: &mut [T], dims: usize) {
    if dims == 0 {
        return;
    }
    dispatch!(Level::baseline(), simd => {
        for row in data.chunks_exact_mut(dims) {
            let mut a0 = f64x2::splat(simd, 0.0);
            let mut a1 = f64x2::splat(simd, 0.0);
            let (chunks4, rem4) = row.as_chunks::<4>();
            for c in chunks4 {
                let v0 = f64x2::from_slice(simd, &[c[0].to_f64(), c[1].to_f64()]);
                let v1 = f64x2::from_slice(simd, &[c[2].to_f64(), c[3].to_f64()]);
                a0 += v0 * v0;
                a1 += v1 * v1;
            }
            let (chunks2, rem2) = rem4.as_chunks::<2>();
            for c in chunks2 {
                let v0 = f64x2::from_slice(simd, &[c[0].to_f64(), c[1].to_f64()]);
                a0 += v0 * v0;
            }
            let sum_v = a0 + a1;
            let mut norm_sq = sum_v[0] + sum_v[1];
            for &v in rem2 {
                let x = v.to_f64();
                norm_sq += x * x;
            }
            if norm_sq > 0.0 {
                let inv = 1.0 / norm_sq.sqrt();
                let inv_v = f64x2::splat(simd, inv);
                let (mchunks, mrem) = row.as_chunks_mut::<2>();
                for c in mchunks {
                    let s = f64x2::from_slice(simd, &[c[0].to_f64(), c[1].to_f64()]) * inv_v;
                    c[0] = T::from_f64(s[0]);
                    c[1] = T::from_f64(s[1]);
                }
                for v in mrem {
                    *v = T::from_f64(v.to_f64() * inv);
                }
            }
        }
    });
}

/// Computes exact total sum of squared Euclidean distances (WCSS / inertia) in `f64`.
pub fn inertia<T: Float>(data: &[T], centroids: &[T], idxs: &[u32], dims: usize) -> f64 {
    dispatch!(Level::baseline(), simd => {
        let mut a0 = f64x2::splat(simd, 0.0);
        let mut a1 = f64x2::splat(simd, 0.0);
        let mut tail_total = 0.0f64;
        for (i, &cluster) in idxs.iter().enumerate() {
            let po = i * dims;
            let co = cluster as usize * dims;
            let p_row = &data[po..po + dims];
            let c_row = &centroids[co..co + dims];
            let (pc4, pr4) = p_row.as_chunks::<4>();
            let (cc4, cr4) = c_row.as_chunks::<4>();
            for (pp, cc) in pc4.iter().zip(cc4) {
                let d0 = f64x2::from_slice(simd, &[pp[0].to_f64(), pp[1].to_f64()])
                    - f64x2::from_slice(simd, &[cc[0].to_f64(), cc[1].to_f64()]);
                let d1 = f64x2::from_slice(simd, &[pp[2].to_f64(), pp[3].to_f64()])
                    - f64x2::from_slice(simd, &[cc[2].to_f64(), cc[3].to_f64()]);
                a0 += d0 * d0;
                a1 += d1 * d1;
            }
            let (pc2, pr2) = pr4.as_chunks::<2>();
            let (cc2, cr2) = cr4.as_chunks::<2>();
            for (pp, cc) in pc2.iter().zip(cc2) {
                let d0 = f64x2::from_slice(simd, &[pp[0].to_f64(), pp[1].to_f64()])
                    - f64x2::from_slice(simd, &[cc[0].to_f64(), cc[1].to_f64()]);
                a0 += d0 * d0;
            }
            for (&pv, &cv) in pr2.iter().zip(cr2) {
                let diff = pv.to_f64() - cv.to_f64();
                tail_total += diff * diff;
            }
        }
        let sum_v = a0 + a1;
        sum_v[0] + sum_v[1] + tail_total
    })
}

/// Validates finiteness and checks `f32` squared-distance safety in one pass.
///
/// Returns `None` if any value is non-finite, `Some(true)` if all values are safe
/// for `f32` squared-distance arithmetic, and `Some(false)` if finite but out of range.
pub fn validate_and_classify_f32(data: &[f32]) -> Option<bool> {
    let mut f32_safe = true;
    for &v in data {
        if !v.is_finite() {
            return None;
        }
        let av = v.abs();
        if av != 0.0 && !(1e-18..1e15).contains(&av) {
            f32_safe = false;
        }
    }
    Some(f32_safe)
}

/// Returns `true` when all values fit safely inside the `f32` squared-distance range.
pub fn should_use_f32_assignment(data: &[f32]) -> bool {
    data.iter()
        .all(|&v| v == 0.0 || (v.abs() >= 1e-18 && v.abs() < 1e15))
}

/// Assigns each flat row-major `f32` vector to its nearest centroid index using SIMD super-panels.
pub fn assign_f32(data: &[f32], centroids: &[f32], dims: usize) -> Vec<u32> {
    let point_count = data.len() / dims;
    let k = centroids.len() / dims;
    if point_count == 0 || k == 0 {
        return Vec::new();
    }
    if dims == 1 {
        if k == 1 {
            return vec![0u32; point_count];
        }
        if k > 8 {
            return crate::mono::assign_1d_bisect(data, centroids);
        }
    }
    let dot_safe = k >= 4 && centroids_dot_safe(centroids, dims);
    if dims >= 64
        && point_count >= 1024
        && k >= 64
        && dot_safe
        && let Some(out) = crate::quant_dot::assign_exact_i16_f32(data, centroids, dims)
    {
        return out;
    }
    let mut out = vec![0u32; point_count];

    if dot_safe && dims == 3 {
        let k_panels = k.div_ceil(4);
        let mut panels = vec![f32::INFINITY; k_panels * 16];
        let c64: Vec<f64> = centroids.iter().map(|&v| f64::from(v)).collect();
        pack_centroids_f32_dot_panels(&c64, 3, &mut panels);
        dispatch!(Level::baseline(), simd => {
            let mut i = 0usize;
            while i + 2 <= point_count {
                let o0 = i * 3;
                let o1 = o0 + 3;
                let found = nearest_2x_f32_3_dot(
                    simd,
                    [
                        [data[o0], data[o0 + 1], data[o0 + 2]],
                        [data[o1], data[o1 + 1], data[o1 + 2]],
                    ],
                    &panels,
                    k_panels,
                );
                out[i] = found[0] as u32;
                out[i + 1] = found[1] as u32;
                i += 2;
            }
            if i < point_count {
                let o = i * 3;
                out[i] = nearest_f32_3_dot(simd, &data[o..o + 3], &panels, k_panels) as u32;
            }
        });
        return out;
    }

    if dot_safe && dims == 4 {
        let k_panels = k.div_ceil(4);
        let mut panels = vec![f32::INFINITY; k_panels * 20];
        let c64: Vec<f64> = centroids.iter().map(|&v| f64::from(v)).collect();
        pack_centroids_f32_dot_panels(&c64, 4, &mut panels);
        dispatch!(Level::baseline(), simd => {
            let mut i = 0usize;
            while i + 2 <= point_count {
                let o0 = i * 4;
                let o1 = o0 + 4;
                let found = nearest_2x_f32_4_dot(
                    simd,
                    [
                        [data[o0], data[o0 + 1], data[o0 + 2], data[o0 + 3]],
                        [data[o1], data[o1 + 1], data[o1 + 2], data[o1 + 3]],
                    ],
                    &panels,
                    k_panels,
                );
                out[i] = found[0] as u32;
                out[i + 1] = found[1] as u32;
                i += 2;
            }
            if i < point_count {
                let o = i * 4;
                out[i] = nearest_f32_4_dot(simd, &data[o..o + 4], &panels, k_panels) as u32;
            }
        });
        return out;
    }

    let k_super = k.div_ceil(8);
    if dot_safe {
        let mut panels = vec![f32::INFINITY; k_super * (dims + 1) * 8];
        pack_superpanels_f32_dot(centroids, dims, &mut panels);
        dispatch!(Level::baseline(), simd => {
            let mut i = 0usize;
            while i + 4 <= point_count {
                let rows = [0, 1, 2, 3].map(|m| &data[(i + m) * dims..(i + m + 1) * dims]);
                let found = nearest_4x8_f32_dot(simd, rows, &panels, dims, k_super);
                for m in 0..4 {
                    out[i + m] = found[m] as u32;
                }
                i += 4;
            }
            while i < point_count {
                let o = i * dims;
                out[i] = nearest_f32_8_dot(simd, &data[o..o + dims], &panels, dims, k_super) as u32;
                i += 1;
            }
        });
    } else {
        let mut panels = vec![f32::INFINITY; k_super * dims * 8];
        pack_superpanels_f32_l2(centroids, dims, &mut panels);
        dispatch!(Level::baseline(), simd => {
            let mut i = 0usize;
            while i + 4 <= point_count {
                let rows = [0, 1, 2, 3].map(|m| &data[(i + m) * dims..(i + m + 1) * dims]);
                let found = nearest_4x8_f32_l2(simd, rows, &panels, dims, k_super);
                for m in 0..4 {
                    out[i + m] = found[m] as u32;
                }
                i += 4;
            }
            while i < point_count {
                let o = i * dims;
                out[i] = nearest_f32_8_l2(simd, &data[o..o + dims], &panels, dims, k_super) as u32;
                i += 1;
            }
        });
    }
    out
}

/// Assigns each flat row-major `f64` vector to its nearest centroid index using 4-cluster super-panels.
pub fn assign_f64(data: &[f64], centroids: &[f64], dims: usize) -> Vec<u32> {
    let point_count = data.len() / dims;
    let k = centroids.len() / dims;
    if point_count == 0 || k == 0 {
        return Vec::new();
    }
    if dims == 1 {
        if k == 1 {
            return vec![0u32; point_count];
        }
        if k > 8 {
            return crate::mono::assign_1d_bisect(data, centroids);
        }
    }
    if dims >= 24
        && point_count >= 256
        && k >= 16
        && let Some(out) = crate::quant_dot::assign_exact_i16_f64(data, centroids, dims)
    {
        return out;
    }
    let k_super = k.div_ceil(4);
    let mut panels = vec![f64::INFINITY; k_super * dims * 4];
    pack_superpanels_f64_l2(centroids, dims, &mut panels);

    let mut out = vec![0u32; point_count];
    dispatch!(Level::baseline(), simd => {
        let mut i = 0usize;
        while i + 4 <= point_count {
            let rows = [0, 1, 2, 3].map(|m| &data[(i + m) * dims..(i + m + 1) * dims]);
            let found = nearest_4x4_f64_l2(simd, rows, &panels, dims, k_super);
            for m in 0..4 {
                out[i + m] = found[m] as u32;
            }
            i += 4;
        }
        while i < point_count {
            let o = i * dims;
            let row = &data[o..o + dims];
            out[i] = nearest_4x4_f64_l2(simd, [row, row, row, row], &panels, dims, k_super)[0] as u32;
            i += 1;
        }
    });
    out
}

/// Working color space for packed `u8` tensors.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ColorSpace {
    Srgb,
    Oklab,
}

fn collapse_cap(pixel_count: usize) -> usize {
    if pixel_count >= 1024 {
        pixel_count * 3 / 4
    } else {
        usize::MAX
    }
}

/// Collapses a packed `u8` buffer to weighted `f64` rows in the requested color space.
pub fn collapse_u8(
    slice: &[u8],
    components: usize,
    space: ColorSpace,
) -> (Vec<f64>, Option<Vec<f64>>) {
    let cap = collapse_cap(slice.len() / components);
    match (
        packed_histogram::collapse_with_cap(slice, components, cap),
        space,
    ) {
        (Some(found), ColorSpace::Srgb) => (found.points, Some(found.weights)),
        (None, ColorSpace::Srgb) => (slice.iter().copied().map(f64::from).collect(), None),
        (Some(found), ColorSpace::Oklab) => {
            let mut lab = Vec::with_capacity(found.points.len());
            for rgb in found.points.as_chunks::<3>().0 {
                lab.extend_from_slice(&srgb_u8_to_oklab(rgb[0] as u8, rgb[1] as u8, rgb[2] as u8));
            }
            (lab, Some(found.weights))
        }
        (None, ColorSpace::Oklab) => {
            let mut lab = Vec::with_capacity(slice.len());
            for rgb in slice.as_chunks::<3>().0 {
                lab.extend_from_slice(&srgb_u8_to_oklab(rgb[0], rgb[1], rgb[2]));
            }
            (lab, None)
        }
    }
}

/// Collapses a packed `u8` sRGB/sRGBA buffer directly into `f32` rows without an `f64` round-trip.
pub fn collapse_u8_f32(slice: &[u8], components: usize) -> (Vec<f32>, Option<Vec<f64>>) {
    let cap = collapse_cap(slice.len() / components);
    match packed_histogram::collapse_f32_with_cap(slice, components, cap) {
        Some((points, weights)) => (points, Some(weights)),
        None => (slice.iter().copied().map(f32::from).collect(), None),
    }
}

/// Encodes `f64` centroids from `space` back into packed sRGB/sRGBA bytes.
pub fn decode_u8(centroids: &[f64], space: ColorSpace) -> Vec<u8> {
    match space {
        ColorSpace::Srgb => centroids
            .iter()
            .map(|v| v.round().clamp(0.0, 255.0) as u8)
            .collect(),
        ColorSpace::Oklab => {
            let mut out = Vec::with_capacity(centroids.len());
            for lab in centroids.as_chunks::<3>().0 {
                out.extend_from_slice(&oklab_to_srgb_u8(lab[0], lab[1], lab[2]));
            }
            out
        }
    }
}

#[inline(always)]
fn row_dist_sq_f64_simd<S: fearless_simd::Simd>(
    simd: S,
    data_row: &[f64],
    other_row: &[f64],
) -> f64 {
    let mut a0 = f64x2::splat(simd, 0.0);
    let mut a1 = f64x2::splat(simd, 0.0);
    let (pc4, pr4) = data_row.as_chunks::<4>();
    let (cc4, cr4) = other_row.as_chunks::<4>();
    for (pp, cc) in pc4.iter().zip(cc4) {
        let d0 = f64x2::from_slice(simd, &pp[0..2]) - f64x2::from_slice(simd, &cc[0..2]);
        let d1 = f64x2::from_slice(simd, &pp[2..4]) - f64x2::from_slice(simd, &cc[2..4]);
        a0 += d0 * d0;
        a1 += d1 * d1;
    }
    let (pc2, pr2) = pr4.as_chunks::<2>();
    let (cc2, cr2) = cr4.as_chunks::<2>();
    for (pp, cc) in pc2.iter().zip(cc2) {
        let d0 = f64x2::from_slice(simd, pp.as_slice()) - f64x2::from_slice(simd, cc.as_slice());
        a0 += d0 * d0;
    }
    let sum_v = a0 + a1;
    let mut total = sum_v[0] + sum_v[1];
    for (&pv, &cv) in pr2.iter().zip(cr2) {
        let diff = pv - cv;
        total += diff * diff;
    }
    total
}

#[inline(always)]
fn dist_4x_row_f64<S: fearless_simd::Simd>(simd: S, p: &[f64], rows: [&[f64]; 4]) -> [f64; 4] {
    let z = f64x2::splat(simd, 0.0);
    let (mut a00, mut a01, mut a10, mut a11) = (z, z, z, z);
    let (mut a20, mut a21, mut a30, mut a31) = (z, z, z, z);
    let (pc4, pr4) = p.as_chunks::<4>();
    for ((((pp, c0), c1), c2), c3) in pc4
        .iter()
        .zip(rows[0].as_chunks::<4>().0)
        .zip(rows[1].as_chunks::<4>().0)
        .zip(rows[2].as_chunks::<4>().0)
        .zip(rows[3].as_chunks::<4>().0)
    {
        let p0 = f64x2::from_slice(simd, &pp[0..2]);
        let p1 = f64x2::from_slice(simd, &pp[2..4]);
        let d = p0 - f64x2::from_slice(simd, &c0[0..2]);
        a00 += d * d;
        let d = p1 - f64x2::from_slice(simd, &c0[2..4]);
        a01 += d * d;
        let d = p0 - f64x2::from_slice(simd, &c1[0..2]);
        a10 += d * d;
        let d = p1 - f64x2::from_slice(simd, &c1[2..4]);
        a11 += d * d;
        let d = p0 - f64x2::from_slice(simd, &c2[0..2]);
        a20 += d * d;
        let d = p1 - f64x2::from_slice(simd, &c2[2..4]);
        a21 += d * d;
        let d = p0 - f64x2::from_slice(simd, &c3[0..2]);
        a30 += d * d;
        let d = p1 - f64x2::from_slice(simd, &c3[2..4]);
        a31 += d * d;
    }
    let (pc2, pr2) = pr4.as_chunks::<2>();
    let r0 = &rows[0][rows[0].len() - pr4.len()..];
    let r1 = &rows[1][rows[1].len() - pr4.len()..];
    let r2 = &rows[2][rows[2].len() - pr4.len()..];
    let r3 = &rows[3][rows[3].len() - pr4.len()..];
    for ((((pp, c0), c1), c2), c3) in pc2
        .iter()
        .zip(r0.as_chunks::<2>().0)
        .zip(r1.as_chunks::<2>().0)
        .zip(r2.as_chunks::<2>().0)
        .zip(r3.as_chunks::<2>().0)
    {
        let p0 = f64x2::from_slice(simd, pp.as_slice());
        let d = p0 - f64x2::from_slice(simd, c0.as_slice());
        a00 += d * d;
        let d = p0 - f64x2::from_slice(simd, c1.as_slice());
        a10 += d * d;
        let d = p0 - f64x2::from_slice(simd, c2.as_slice());
        a20 += d * d;
        let d = p0 - f64x2::from_slice(simd, c3.as_slice());
        a30 += d * d;
    }
    let s0 = a00 + a01;
    let s1 = a10 + a11;
    let s2 = a20 + a21;
    let s3 = a30 + a31;
    let mut out = [s0[0] + s0[1], s1[0] + s1[1], s2[0] + s2[1], s3[0] + s3[1]];
    let tail = p.len() - pr2.len();
    for i in tail..p.len() {
        let pv = p[i];
        let d0 = pv - rows[0][i];
        let d1 = pv - rows[1][i];
        let d2 = pv - rows[2][i];
        let d3 = pv - rows[3][i];
        out[0] += d0 * d0;
        out[1] += d1 * d1;
        out[2] += d2 * d2;
        out[3] += d3 * d3;
    }
    out
}

#[inline(always)]
fn dist_sq_f32_simd<S: Simd>(simd: S, p: &[f32], c: &[f32]) -> f32 {
    let z = f32x4::<S>::splat(simd, 0.0);
    let mut a0 = z;
    let mut a1 = z;
    let (pc8, pr8) = p.as_chunks::<8>();
    let (cc8, cr8) = c.as_chunks::<8>();
    for (pp, cc) in pc8.iter().zip(cc8) {
        let d0 = f32x4::<S>::from_slice(simd, &pp[0..4]) - f32x4::<S>::from_slice(simd, &cc[0..4]);
        let d1 = f32x4::<S>::from_slice(simd, &pp[4..8]) - f32x4::<S>::from_slice(simd, &cc[4..8]);
        a0 += d0 * d0;
        a1 += d1 * d1;
    }
    let (pc4, pr4) = pr8.as_chunks::<4>();
    let (cc4, cr4) = cr8.as_chunks::<4>();
    for (pp, cc) in pc4.iter().zip(cc4) {
        let d0 = f32x4::<S>::from_slice(simd, pp.as_slice())
            - f32x4::<S>::from_slice(simd, cc.as_slice());
        a0 += d0 * d0;
    }
    let s = a0 + a1;
    let mut sum = (s[0] + s[1]) + (s[2] + s[3]);
    for (&pv, &cv) in pr4.iter().zip(cr4) {
        let diff = pv - cv;
        sum += diff * diff;
    }
    sum
}

#[inline(always)]
fn dist_4x_row_f32<S: Simd>(simd: S, p: &[f32], rows: [&[f32]; 4]) -> [f32; 4] {
    let z = f32x4::<S>::splat(simd, 0.0);
    let (mut a0, mut a1, mut a2, mut a3) = (z, z, z, z);
    let (pc, pr) = p.as_chunks::<4>();
    for ((((pp, c0), c1), c2), c3) in pc
        .iter()
        .zip(rows[0].as_chunks::<4>().0)
        .zip(rows[1].as_chunks::<4>().0)
        .zip(rows[2].as_chunks::<4>().0)
        .zip(rows[3].as_chunks::<4>().0)
    {
        let pv = f32x4::<S>::from_slice(simd, pp.as_slice());
        let d0 = pv - f32x4::<S>::from_slice(simd, c0.as_slice());
        let d1 = pv - f32x4::<S>::from_slice(simd, c1.as_slice());
        let d2 = pv - f32x4::<S>::from_slice(simd, c2.as_slice());
        let d3 = pv - f32x4::<S>::from_slice(simd, c3.as_slice());
        a0 += d0 * d0;
        a1 += d1 * d1;
        a2 += d2 * d2;
        a3 += d3 * d3;
    }
    let mut out = [
        (a0[0] + a0[1]) + (a0[2] + a0[3]),
        (a1[0] + a1[1]) + (a1[2] + a1[3]),
        (a2[0] + a2[1]) + (a2[2] + a2[3]),
        (a3[0] + a3[1]) + (a3[2] + a3[3]),
    ];
    let tail = p.len() - pr.len();
    for i in tail..p.len() {
        let pv = p[i];
        let d0 = pv - rows[0][i];
        let d1 = pv - rows[1][i];
        let d2 = pv - rows[2][i];
        let d3 = pv - rows[3][i];
        out[0] += d0 * d0;
        out[1] += d1 * d1;
        out[2] += d2 * d2;
        out[3] += d3 * d3;
    }
    out
}

/// Computes a 4×4 matrix of dot products `A[r] · B[c]` in `f32x4` (16 FMAs per 4 dims).
#[inline]
pub(crate) fn gram_4x4_f32<S: Simd>(simd: S, a: [&[f32]; 4], b: [&[f32]; 4]) -> [[f32; 4]; 4] {
    let z = f32x4::<S>::splat(simd, 0.0);
    let mut acc = [[z; 4]; 4];
    let dims = a[0].len();
    let chunks = dims / 4;
    for chunk in 0..chunks {
        let o = chunk * 4;
        let av = [
            f32x4::<S>::from_slice(simd, &a[0][o..o + 4]),
            f32x4::<S>::from_slice(simd, &a[1][o..o + 4]),
            f32x4::<S>::from_slice(simd, &a[2][o..o + 4]),
            f32x4::<S>::from_slice(simd, &a[3][o..o + 4]),
        ];
        let bv = [
            f32x4::<S>::from_slice(simd, &b[0][o..o + 4]),
            f32x4::<S>::from_slice(simd, &b[1][o..o + 4]),
            f32x4::<S>::from_slice(simd, &b[2][o..o + 4]),
            f32x4::<S>::from_slice(simd, &b[3][o..o + 4]),
        ];
        for r in 0..4 {
            for c in 0..4 {
                acc[r][c] += av[r] * bv[c];
            }
        }
    }
    let mut out = [[0.0f32; 4]; 4];
    let tail = chunks * 4;
    for r in 0..4 {
        for c in 0..4 {
            let v = acc[r][c];
            let mut s = (v[0] + v[1]) + (v[2] + v[3]);
            for d in tail..dims {
                s += a[r][d] * b[c][d];
            }
            out[r][c] = s;
        }
    }
    out
}

/// Computes a 4×4 matrix of dot products `A[r] · B[c]` in `f64x2`.
#[inline(never)]
fn gram_4x4_f64<S: Simd>(simd: S, a: [&[f64]; 4], b: [&[f64]; 4]) -> [[f64; 4]; 4] {
    let z = f64x2::<S>::splat(simd, 0.0);
    let mut acc = [[z; 4]; 4];
    let dims = a[0].len();
    let chunks = dims / 2;
    for chunk in 0..chunks {
        let o = chunk * 2;
        let av = [
            f64x2::<S>::from_slice(simd, &a[0][o..o + 2]),
            f64x2::<S>::from_slice(simd, &a[1][o..o + 2]),
            f64x2::<S>::from_slice(simd, &a[2][o..o + 2]),
            f64x2::<S>::from_slice(simd, &a[3][o..o + 2]),
        ];
        let bv = [
            f64x2::<S>::from_slice(simd, &b[0][o..o + 2]),
            f64x2::<S>::from_slice(simd, &b[1][o..o + 2]),
            f64x2::<S>::from_slice(simd, &b[2][o..o + 2]),
            f64x2::<S>::from_slice(simd, &b[3][o..o + 2]),
        ];
        for r in 0..4 {
            for c in 0..4 {
                acc[r][c] += av[r] * bv[c];
            }
        }
    }
    let mut out = [[0.0f64; 4]; 4];
    let tail = chunks * 2;
    for r in 0..4 {
        for c in 0..4 {
            let v = acc[r][c];
            let mut s = v[0] + v[1];
            if tail < dims {
                s += a[r][tail] * b[c][tail];
            }
            out[r][c] = s;
        }
    }
    out
}

fn kmeans_pp_core_f32(data: &[f32], dims: usize, k: usize, seed: Option<u32>) -> Vec<f32> {
    let n = data.len().checked_div(dims).unwrap_or(0);
    if n == 0 || dims == 0 || k == 0 {
        return Vec::new();
    }
    let mut rng = seed.map_or_else(
        crate::kmeans_triangle::Random::new,
        crate::kmeans_triangle::Random::from_seed,
    );
    let mut out = Vec::with_capacity(k * dims);
    let first = ((rng.next() * n as f64) as usize).min(n - 1);
    out.extend_from_slice(&data[first * dims..(first + 1) * dims]);
    if k == 1 {
        return out;
    }

    let mut min_d2 = vec![f64::INFINITY; n];
    let mut owner = vec![0usize; n];
    let mut seed_indices = Vec::with_capacity(k);
    seed_indices.push(first);
    let mut quarter_cc = Vec::with_capacity(k);
    let mut q_idx = [0usize; 4];

    dispatch!(Level::baseline(), simd => {
        let mut norms = Vec::with_capacity(n);
        let z = f32x4::splat(simd, 0.0);
        for row in data.chunks_exact(dims) {
            let mut acc = z;
            let (rc, rr) = row.as_chunks::<4>();
            for c in rc {
                let v = f32x4::from_slice(simd, c.as_slice());
                acc += v * v;
            }
            let mut ns = (acc[0] + acc[1]) + (acc[2] + acc[3]);
            for &x in rr {
                ns += x * x;
            }
            norms.push(ns.sqrt());
        }

        let mut last_idx = first;
        for step in 1..k {
            let last_row = &data[last_idx * dims..(last_idx + 1) * dims];
            let last_norm = norms[last_idx];
            quarter_cc.clear();
            for &s_idx in &seed_indices {
                let s_row = &data[s_idx * dims..(s_idx + 1) * dims];
                let cc = f64::from(dist_sq_f32_simd(simd, s_row, last_row));
                quarter_cc.push(0.25 * (1.0 - 1e-5) * cc);
            }

            let mut total = 0.0f64;
            let mut q_len = 0usize;
            for i in 0..n {
                if step > 1 {
                    let cur = min_d2[i];
                    let rn = f64::from(norms[i] - last_norm);
                    if cur <= quarter_cc[owner[i]] || rn * rn >= cur * (1.0 + 1e-5) {
                        total += cur;
                        continue;
                    }
                }
                q_idx[q_len] = i;
                q_len += 1;
                if q_len == 4 {
                    let d2s = dist_4x_row_f32(
                        simd,
                        last_row,
                        [
                            &data[q_idx[0] * dims..(q_idx[0] + 1) * dims],
                            &data[q_idx[1] * dims..(q_idx[1] + 1) * dims],
                            &data[q_idx[2] * dims..(q_idx[2] + 1) * dims],
                            &data[q_idx[3] * dims..(q_idx[3] + 1) * dims],
                        ],
                    );
                    for m in 0..4 {
                        let idx = q_idx[m];
                        let d2 = f64::from(d2s[m]);
                        if d2 < min_d2[idx] {
                            min_d2[idx] = d2;
                            owner[idx] = step - 1;
                        }
                        total += min_d2[idx];
                    }
                    q_len = 0;
                }
            }
            for &idx in &q_idx[..q_len] {
                let d2 = f64::from(dist_sq_f32_simd(
                    simd,
                    &data[idx * dims..(idx + 1) * dims],
                    last_row,
                ));
                if d2 < min_d2[idx] {
                    min_d2[idx] = d2;
                    owner[idx] = step - 1;
                }
                total += min_d2[idx];
            }

            let chosen = if total <= 0.0 || !total.is_finite() {
                ((rng.next() * n as f64) as usize).min(n - 1)
            } else {
                let target = rng.next() * total;
                let mut acc = 0.0f64;
                let mut pick = n - 1;
                for (i, &w) in min_d2.iter().enumerate() {
                    acc += w;
                    if acc >= target {
                        pick = i;
                        break;
                    }
                }
                pick
            };
            last_idx = chosen;
            seed_indices.push(chosen);
            out.extend_from_slice(&data[chosen * dims..(chosen + 1) * dims]);
        }
    });
    out
}

fn kmeans_pp_core_f64(data: &[f64], dims: usize, k: usize, seed: Option<u32>) -> Vec<f64> {
    let n = data.len().checked_div(dims).unwrap_or(0);
    if n == 0 || dims == 0 || k == 0 {
        return Vec::new();
    }
    let mut rng = seed.map_or_else(
        crate::kmeans_triangle::Random::new,
        crate::kmeans_triangle::Random::from_seed,
    );
    let mut out = Vec::with_capacity(k * dims);
    let first = ((rng.next() * n as f64) as usize).min(n - 1);
    out.extend_from_slice(&data[first * dims..(first + 1) * dims]);
    if k == 1 {
        return out;
    }

    let mut min_d2 = vec![f64::INFINITY; n];
    let mut owner = vec![0usize; n];
    let mut seed_indices = Vec::with_capacity(k);
    seed_indices.push(first);
    let mut quarter_cc = Vec::with_capacity(k);
    let mut q_idx = [0usize; 4];

    dispatch!(Level::baseline(), simd => {
        let mut norms = Vec::with_capacity(n);
        let z = f64x2::splat(simd, 0.0);
        for row in data.chunks_exact(dims) {
            let mut acc = z;
            let (rc, rr) = row.as_chunks::<2>();
            for c in rc {
                let v = f64x2::from_slice(simd, c.as_slice());
                acc += v * v;
            }
            let mut ns = acc[0] + acc[1];
            for &x in rr {
                ns += x * x;
            }
            norms.push(ns.sqrt());
        }

        let mut last_idx = first;
        for step in 1..k {
            let last_row = &data[last_idx * dims..(last_idx + 1) * dims];
            let last_norm = norms[last_idx];
            quarter_cc.clear();
            for &s_idx in &seed_indices {
                let s_row = &data[s_idx * dims..(s_idx + 1) * dims];
                let cc = row_dist_sq_f64_simd(simd, s_row, last_row);
                quarter_cc.push(0.25 * (1.0 - 1e-12) * cc);
            }

            let mut total = 0.0f64;
            let mut q_len = 0usize;
            for i in 0..n {
                if step > 1 {
                    let cur = min_d2[i];
                    let rn = (norms[i] - last_norm).abs();
                    if cur <= quarter_cc[owner[i]] || rn * rn * (1.0 - 1e-12) >= cur {
                        total += cur;
                        continue;
                    }
                }
                q_idx[q_len] = i;
                q_len += 1;
                if q_len == 4 {
                    let d2s = dist_4x_row_f64(
                        simd,
                        last_row,
                        [
                            &data[q_idx[0] * dims..(q_idx[0] + 1) * dims],
                            &data[q_idx[1] * dims..(q_idx[1] + 1) * dims],
                            &data[q_idx[2] * dims..(q_idx[2] + 1) * dims],
                            &data[q_idx[3] * dims..(q_idx[3] + 1) * dims],
                        ],
                    );
                    for m in 0..4 {
                        let idx = q_idx[m];
                        if d2s[m] < min_d2[idx] {
                            min_d2[idx] = d2s[m];
                            owner[idx] = step - 1;
                        }
                        total += min_d2[idx];
                    }
                    q_len = 0;
                }
            }
            for &idx in &q_idx[..q_len] {
                let d2 = row_dist_sq_f64_simd(
                    simd,
                    &data[idx * dims..(idx + 1) * dims],
                    last_row,
                );
                if d2 < min_d2[idx] {
                    min_d2[idx] = d2;
                    owner[idx] = step - 1;
                }
                total += min_d2[idx];
            }

            let chosen = if total <= 0.0 || !total.is_finite() {
                ((rng.next() * n as f64) as usize).min(n - 1)
            } else {
                let target = rng.next() * total;
                let mut acc = 0.0f64;
                let mut pick = n - 1;
                for (i, &w) in min_d2.iter().enumerate() {
                    acc += w;
                    if acc >= target {
                        pick = i;
                        break;
                    }
                }
                pick
            };
            last_idx = chosen;
            seed_indices.push(chosen);
            out.extend_from_slice(&data[chosen * dims..(chosen + 1) * dims]);
        }
    });
    out
}

/// Exact D²-weighted k-means++ centroid seeding for row-major `f32` vectors.
pub fn kmeans_pp_f32(data: &[f32], dims: usize, k: usize, seed: Option<u32>) -> Vec<f32> {
    if validate_and_classify_f32(data) == Some(true) {
        kmeans_pp_core_f32(data, dims, k, seed)
    } else {
        let d64: Vec<f64> = data.iter().map(|&v| f64::from(v)).collect();
        kmeans_pp_core_f64(&d64, dims, k, seed)
            .into_iter()
            .map(|v| v as f32)
            .collect()
    }
}

/// Exact D²-weighted k-means++ centroid seeding for row-major `f64` vectors.
pub fn kmeans_pp_f64(data: &[f64], dims: usize, k: usize, seed: Option<u32>) -> Vec<f64> {
    kmeans_pp_core_f64(data, dims, k, seed)
}

fn silhouette_nd_f32_core(
    centered: &[f32],
    dense: &[usize],
    m: usize,
    dims: usize,
    active_k: usize,
) -> Vec<f64> {
    let mut dist_sums = vec![0.0f64; m * active_k];
    dispatch!(Level::baseline(), simd => {
        let z = f32x4::splat(simd, 0.0);
        let mut norms_sq = Vec::with_capacity(m);
        for row in centered.chunks_exact(dims) {
            let mut acc = z;
            let (rc, rr) = row.as_chunks::<4>();
            for c in rc {
                let v = f32x4::from_slice(simd, c.as_slice());
                acc += v * v;
            }
            let mut ns = (acc[0] + acc[1]) + (acc[2] + acc[3]);
            for &x in rr {
                ns += x * x;
            }
            norms_sq.push(ns);
        }

        let two = f32x4::splat(simd, 2.0);
        let mut i = 0usize;
        while i + 4 <= m {
            let a_rows = [
                &centered[i * dims..(i + 1) * dims],
                &centered[(i + 1) * dims..(i + 2) * dims],
                &centered[(i + 2) * dims..(i + 3) * dims],
                &centered[(i + 3) * dims..(i + 4) * dims],
            ];
            for r in 0..4 {
                let ir = i + r;
                let cir = dense[ir];
                for c in (r + 1)..4 {
                    let ic = i + c;
                    let dist = f64::from(dist_sq_f32_simd(simd, a_rows[r], a_rows[c]).sqrt());
                    dist_sums[ir * active_k + dense[ic]] += dist;
                    dist_sums[ic * active_k + cir] += dist;
                }
            }
            let mut j = i + 4;
            while j + 4 <= m {
                let b_rows = [
                    &centered[j * dims..(j + 1) * dims],
                    &centered[(j + 1) * dims..(j + 2) * dims],
                    &centered[(j + 2) * dims..(j + 3) * dims],
                    &centered[(j + 3) * dims..(j + 4) * dims],
                ];
                let dots = gram_4x4_f32(simd, a_rows, b_rows);
                let nb = f32x4::from_slice(simd, &norms_sq[j..j + 4]);
                for (r, dot_row) in dots.iter().enumerate() {
                    let ir = i + r;
                    let cir = dense[ir];
                    let i_base = ir * active_k;
                    let na = f32x4::splat(simd, norms_sq[ir]);
                    let dot_v = f32x4::from_slice(simd, dot_row);
                    let dists = (na + nb - two * dot_v).max(z).sqrt();
                    for c in 0..4 {
                        let jc = j + c;
                        let dist = f64::from(dists[c]);
                        dist_sums[i_base + dense[jc]] += dist;
                        dist_sums[jc * active_k + cir] += dist;
                    }
                }
                j += 4;
            }
            while j < m {
                let bj = &centered[j * dims..(j + 1) * dims];
                let cj = dense[j];
                let d2s = dist_4x_row_f32(simd, bj, a_rows);
                let dists = f32x4::from_slice(simd, &d2s).sqrt();
                for r in 0..4 {
                    let ir = i + r;
                    let dist = f64::from(dists[r]);
                    dist_sums[ir * active_k + cj] += dist;
                    dist_sums[j * active_k + dense[ir]] += dist;
                }
                j += 1;
            }
            i += 4;
        }
        while i < m {
            let ri = &centered[i * dims..(i + 1) * dims];
            let ci = dense[i];
            let i_base = i * active_k;
            for j in (i + 1)..m {
                let rj = &centered[j * dims..(j + 1) * dims];
                let dist = f64::from(dist_sq_f32_simd(simd, ri, rj).sqrt());
                dist_sums[i_base + dense[j]] += dist;
                dist_sums[j * active_k + ci] += dist;
            }
            i += 1;
        }
    });
    dist_sums
}

fn silhouette_nd_f64_core(
    centered: &[f64],
    dense: &[usize],
    m: usize,
    dims: usize,
    active_k: usize,
) -> Vec<f64> {
    let mut dist_sums = vec![0.0f64; m * active_k];
    dispatch!(Level::baseline(), simd => {
        let z = f64x2::splat(simd, 0.0);
        let mut norms_sq = Vec::with_capacity(m);
        for row in centered.chunks_exact(dims) {
            let mut acc = z;
            let (rc, rr) = row.as_chunks::<2>();
            for c in rc {
                let v = f64x2::from_slice(simd, c.as_slice());
                acc += v * v;
            }
            let mut ns = acc[0] + acc[1];
            for &x in rr {
                ns += x * x;
            }
            norms_sq.push(ns);
        }

        let two = f64x2::splat(simd, 2.0);
        let mut i = 0usize;
        while i + 4 <= m {
            let a_rows = [
                &centered[i * dims..(i + 1) * dims],
                &centered[(i + 1) * dims..(i + 2) * dims],
                &centered[(i + 2) * dims..(i + 3) * dims],
                &centered[(i + 3) * dims..(i + 4) * dims],
            ];
            for r in 0..4 {
                let ir = i + r;
                let cir = dense[ir];
                for c in (r + 1)..4 {
                    let ic = i + c;
                    let dist = row_dist_sq_f64_simd(simd, a_rows[r], a_rows[c]).sqrt();
                    dist_sums[ir * active_k + dense[ic]] += dist;
                    dist_sums[ic * active_k + cir] += dist;
                }
            }
            let mut j = i + 4;
            while j + 4 <= m {
                let b_rows = [
                    &centered[j * dims..(j + 1) * dims],
                    &centered[(j + 1) * dims..(j + 2) * dims],
                    &centered[(j + 2) * dims..(j + 3) * dims],
                    &centered[(j + 3) * dims..(j + 4) * dims],
                ];
                let dots = gram_4x4_f64(simd, a_rows, b_rows);
                let nb01 = f64x2::from_slice(simd, &norms_sq[j..j + 2]);
                let nb23 = f64x2::from_slice(simd, &norms_sq[j + 2..j + 4]);
                for (r, dot_row) in dots.iter().enumerate() {
                    let ir = i + r;
                    let cir = dense[ir];
                    let i_base = ir * active_k;
                    let na = f64x2::splat(simd, norms_sq[ir]);
                    let d01 = (na + nb01 - two * f64x2::from_slice(simd, &dot_row[0..2]))
                        .max(z)
                        .sqrt();
                    let d23 = (na + nb23 - two * f64x2::from_slice(simd, &dot_row[2..4]))
                        .max(z)
                        .sqrt();
                    let dists = [d01[0], d01[1], d23[0], d23[1]];
                    for (c, &dist) in dists.iter().enumerate() {
                        let jc = j + c;
                        dist_sums[i_base + dense[jc]] += dist;
                        dist_sums[jc * active_k + cir] += dist;
                    }
                }
                j += 4;
            }
            while j < m {
                let bj = &centered[j * dims..(j + 1) * dims];
                let cj = dense[j];
                let d2s = dist_4x_row_f64(simd, bj, a_rows);
                let s01 = f64x2::from_slice(simd, &d2s[0..2]).sqrt();
                let s23 = f64x2::from_slice(simd, &d2s[2..4]).sqrt();
                let dists = [s01[0], s01[1], s23[0], s23[1]];
                for (r, &dist) in dists.iter().enumerate() {
                    let ir = i + r;
                    dist_sums[ir * active_k + cj] += dist;
                    dist_sums[j * active_k + dense[ir]] += dist;
                }
                j += 1;
            }
            i += 4;
        }
        while i < m {
            let ri = &centered[i * dims..(i + 1) * dims];
            let ci = dense[i];
            let i_base = i * active_k;
            for j in (i + 1)..m {
                let rj = &centered[j * dims..(j + 1) * dims];
                let dist = row_dist_sq_f64_simd(simd, ri, rj).sqrt();
                dist_sums[i_base + dense[j]] += dist;
                dist_sums[j * active_k + ci] += dist;
            }
            i += 1;
        }
    });
    dist_sums
}

/// Exact (when `max_samples == 0` or `>= n`) or deterministically sampled mean
/// silhouette score in `[-1, 1]` (Rousseeuw, 1987).
pub fn silhouette<T: Float>(
    data: &[T],
    idxs: &[u32],
    dims: usize,
    max_samples: usize,
    seed: Option<u32>,
) -> f64 {
    let n = data.len().checked_div(dims).unwrap_or(0);
    if n < 2 || dims == 0 || idxs.len() != n {
        return 0.0;
    }

    let sample_indices: Vec<usize> = if max_samples == 0 || max_samples >= n {
        (0..n).collect()
    } else {
        let m = max_samples.max(2);
        let mut pool: Vec<usize> = (0..n).collect();
        let mut rng = seed.map_or_else(
            crate::kmeans_triangle::Random::new,
            crate::kmeans_triangle::Random::from_seed,
        );
        for i in 0..m {
            let j = i + ((rng.next() * (n - i) as f64) as usize).min(n - i - 1);
            pool.swap(i, j);
        }
        pool.truncate(m);
        pool
    };
    let m = sample_indices.len();

    // Compress active cluster labels in the sample into dense 0..active_k.
    let mut active_labels: Vec<u32> = sample_indices.iter().map(|&i| idxs[i]).collect();
    active_labels.sort_unstable();
    active_labels.dedup();
    let active_k = active_labels.len();
    if active_k < 2 {
        return 0.0;
    }

    let mut dense = Vec::with_capacity(m);
    let mut counts = vec![0usize; active_k];
    for &idx in &sample_indices {
        let c = active_labels
            .binary_search(&idxs[idx])
            .expect("label present in deduped list");
        dense.push(c);
        counts[c] += 1;
    }

    if dims == 1 {
        return crate::mono::silhouette_1d(data, &sample_indices, &dense, &counts);
    }

    // Compute sample mean for translation-centered Gram contraction (eliminates shift cancellation).
    let mut mean = vec![0.0f64; dims];
    for &idx in &sample_indices {
        let row = &data[idx * dims..(idx + 1) * dims];
        for (dst, &src) in mean.iter_mut().zip(row) {
            *dst += src.to_f64();
        }
    }
    let inv_m = 1.0 / m as f64;
    for mu in &mut mean {
        *mu *= inv_m;
    }

    let use_f32_gram = std::mem::size_of::<T>() == 4 && dims >= 4;
    let dist_sums = if use_f32_gram {
        let mut centered32 = Vec::with_capacity(m * dims);
        for &idx in &sample_indices {
            let row = &data[idx * dims..(idx + 1) * dims];
            for (&src, &mu) in row.iter().zip(&mean) {
                centered32.push((src.to_f64() - mu) as f32);
            }
        }
        if validate_and_classify_f32(&centered32) == Some(true)
            && centroids_dot_safe(&centered32, dims)
        {
            silhouette_nd_f32_core(&centered32, &dense, m, dims, active_k)
        } else {
            let mut centered64 = Vec::with_capacity(m * dims);
            for &idx in &sample_indices {
                let row = &data[idx * dims..(idx + 1) * dims];
                for (&src, &mu) in row.iter().zip(&mean) {
                    centered64.push(src.to_f64() - mu);
                }
            }
            silhouette_nd_f64_core(&centered64, &dense, m, dims, active_k)
        }
    } else {
        let mut centered64 = Vec::with_capacity(m * dims);
        for &idx in &sample_indices {
            let row = &data[idx * dims..(idx + 1) * dims];
            for (&src, &mu) in row.iter().zip(&mean) {
                centered64.push(src.to_f64() - mu);
            }
        }
        silhouette_nd_f64_core(&centered64, &dense, m, dims, active_k)
    };

    let mut total_score = 0.0f64;
    for i in 0..m {
        let ci = dense[i];
        if counts[ci] <= 1 {
            // Singleton clusters have silhouette 0.0 by definition.
            continue;
        }
        let row_sums = &dist_sums[i * active_k..(i + 1) * active_k];
        let a = row_sums[ci] / (counts[ci] - 1) as f64;
        let mut b = f64::INFINITY;
        for (c, &cnt) in counts.iter().enumerate() {
            if c != ci && cnt > 0 {
                let mean_d = row_sums[c] / cnt as f64;
                if mean_d < b {
                    b = mean_d;
                }
            }
        }
        let denom = a.max(b);
        if denom > 0.0 && b.is_finite() {
            total_score += (b - a) / denom;
        }
    }

    total_score / m as f64
}
