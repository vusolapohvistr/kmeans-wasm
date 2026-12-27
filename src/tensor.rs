//! Composable row-major tensor primitives shared across clustering, mapping, and APIs.

use fearless_simd::{Level, SimdBase, dispatch, f64x2};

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
    let dot_safe = k >= 4 && centroids_dot_safe(centroids, dims);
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
