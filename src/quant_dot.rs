//! Zero-`unsafe` global-scale `i16x8` Cauchy–Schwarz quantized SIMD engine.
//!
//! Exploits the finite-precision and bounded-range property of dot products:
//! using a single global scale `s = max_abs / q_max` (`q_max <= 1024`),
//! `scale` divides out of every score comparison, per-row residual arrays vanish
//! (replaced by the exact worst-case bound `r_max = 0.5 * sqrt(D)`), and
//! quantization runs in baseline `simd128` (`f32x4` / `f64x2` -> `i16x8_narrow_i32x4`
//! + `i32x4_dot_i16x8` for `q_norm`). Bounds are evaluated in `f32x4` with
//!   `i32x4_bitmask` survivor extraction (~96–97% pruned, 0 mismatches).
//!
//! Zero `unsafe` blocks across every target.

#[cfg(target_arch = "wasm32")]
use core::arch::wasm32::{
    f32x4, f32x4_abs, f32x4_add, f32x4_convert_i32x4, f32x4_extract_lane, f32x4_le, f32x4_max,
    f32x4_min, f32x4_mul, f32x4_nearest, f32x4_splat, f32x4_sub, f64x2, f64x2_abs, f64x2_add,
    f64x2_extract_lane, f64x2_max, f64x2_mul, f64x2_nearest, f64x2_splat, i16x8,
    i16x8_extract_lane, i16x8_narrow_i32x4, i32x4, i32x4_add, i32x4_bitmask, i32x4_dot_i16x8,
    i32x4_extract_lane, i32x4_shuffle, i32x4_splat, i32x4_trunc_sat_f32x4,
    i32x4_trunc_sat_f64x2_zero, v128, v128_bitselect,
};

const MAX_Q: u64 = 1024;
const SPIKE_RATIO: f64 = 16.0;
const REL_PAD: f32 = 5e-5;
const ABS_PAD: f32 = 1e-4;
const MIN_F32_SCALE: f64 = 1e-18;
const MAX_F32_SCALE: f64 = 1e15;
const MIN_F64_SCALE: f64 = 1e-140;
const MAX_F64_SCALE: f64 = 1e150;

#[inline(always)]
fn compute_q_max(d_pad: usize) -> f64 {
    // Guarantee `d_pad * q_max^2 < 2^30` so `i32x4_dot_i16x8` + horizontal sum never overflows i32.
    let limit = ((1u64 << 30) - 1) / (d_pad.max(8) as u64);
    limit.isqrt().clamp(1, MAX_Q) as f64
}

#[inline(always)]
fn compute_r_max(dims: usize) -> f32 {
    0.5 * (dims as f32).sqrt() * (1.0 + REL_PAD)
}

#[inline(always)]
fn is_safe_scale(max_abs: f64, sum_sq: f64, total_elems: usize, is_f32: bool) -> bool {
    if !max_abs.is_finite() || !sum_sq.is_finite() || max_abs == 0.0 || total_elems == 0 {
        return false;
    }
    let (lo, hi) = if is_f32 {
        (MIN_F32_SCALE, MAX_F32_SCALE)
    } else {
        (MIN_F64_SCALE, MAX_F64_SCALE)
    };
    if !(lo..=hi).contains(&max_abs) {
        return false;
    }
    let rms = (sum_sq / total_elems as f64).sqrt();
    if !rms.is_finite() || rms == 0.0 {
        return false;
    }
    max_abs <= SPIKE_RATIO * rms
}

/// Global-scale quantized `i16` point matrix padded to 8 lanes per row.
pub(crate) struct GlobalQuantized {
    pub(crate) rows: usize,
    pub(crate) d_pad: usize,
    pub(crate) q_max: f64,
    pub(crate) scale: f64,
    pub(crate) inv_scale: f64,
    pub(crate) r_max: f32,
    pub(crate) data: Vec<i16>,
    pub(crate) q_norms: Vec<f32>,
    /// Squared point norms in units of `scale^2` (`||x||^2 / scale^2`).
    pub(crate) norms_sq: Vec<f32>,
}

/// Global-scale quantized `i16` centroid matrix padded to 4 centroids × 8 lanes.
pub(crate) struct GlobalCentroids {
    pub(crate) k: usize,
    pub(crate) k_pad: usize,
    pub(crate) dims: usize,
    pub(crate) d_pad: usize,
    pub(crate) data: Vec<i16>,
    /// Stores `||q_c|| + r_max` for `c < k`, `0.0` for padding.
    pub(crate) q_norms: Vec<f32>,
    /// Lower bound on `||c||^2 / scale^2` (`f32::INFINITY` for padding).
    pub(crate) ns_lo: Vec<f32>,
    /// Upper bound on `||c||^2 / scale^2` (`f32::INFINITY` for padding).
    pub(crate) ns_hi: Vec<f32>,
}

#[cfg(target_arch = "wasm32")]
#[inline(always)]
fn load_i16x8(c: &[i16; 8]) -> v128 {
    i16x8(c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7])
}

#[cfg(target_arch = "wasm32")]
#[inline(always)]
fn store_i16x8(dst: &mut [i16; 8], v: v128) {
    dst[0] = i16x8_extract_lane::<0>(v);
    dst[1] = i16x8_extract_lane::<1>(v);
    dst[2] = i16x8_extract_lane::<2>(v);
    dst[3] = i16x8_extract_lane::<3>(v);
    dst[4] = i16x8_extract_lane::<4>(v);
    dst[5] = i16x8_extract_lane::<5>(v);
    dst[6] = i16x8_extract_lane::<6>(v);
    dst[7] = i16x8_extract_lane::<7>(v);
}

#[cfg(target_arch = "wasm32")]
#[inline(always)]
fn load_f32x4(c: &[f32; 4]) -> v128 {
    f32x4(c[0], c[1], c[2], c[3])
}

#[cfg(target_arch = "wasm32")]
#[inline(always)]
fn store_f32x4(dst: &mut [f32; 4], v: v128) {
    dst[0] = f32x4_extract_lane::<0>(v);
    dst[1] = f32x4_extract_lane::<1>(v);
    dst[2] = f32x4_extract_lane::<2>(v);
    dst[3] = f32x4_extract_lane::<3>(v);
}

#[cfg(target_arch = "wasm32")]
#[inline(always)]
fn hsum_i32x4(v: v128) -> i32 {
    (i32x4_extract_lane::<0>(v) + i32x4_extract_lane::<1>(v))
        + (i32x4_extract_lane::<2>(v) + i32x4_extract_lane::<3>(v))
}

#[cfg(target_arch = "wasm32")]
#[inline(always)]
fn hsum_f32x4(v: v128) -> f32 {
    (f32x4_extract_lane::<0>(v) + f32x4_extract_lane::<1>(v))
        + (f32x4_extract_lane::<2>(v) + f32x4_extract_lane::<3>(v))
}

#[cfg(target_arch = "wasm32")]
#[inline(always)]
fn hmin_f32x4(v: v128) -> f32 {
    f32x4_extract_lane::<0>(v)
        .min(f32x4_extract_lane::<1>(v))
        .min(f32x4_extract_lane::<2>(v).min(f32x4_extract_lane::<3>(v)))
}

#[cfg(target_arch = "wasm32")]
#[inline(always)]
fn scan_max_and_sum_sq_f32(slices: &[&[f32]]) -> Option<(f64, f64)> {
    let mut vmax = f32x4_splat(0.0);
    let mut vsum = f32x4_splat(0.0);
    let mut tail_sum = 0.0f32;
    for &s in slices {
        let (chunks, rem) = s.as_chunks::<8>();
        for c in chunks {
            let v0 = f32x4(c[0], c[1], c[2], c[3]);
            let v1 = f32x4(c[4], c[5], c[6], c[7]);
            vmax = f32x4_max(vmax, f32x4_max(f32x4_abs(v0), f32x4_abs(v1)));
            vsum = f32x4_add(vsum, f32x4_add(f32x4_mul(v0, v0), f32x4_mul(v1, v1)));
        }
        for &x in rem {
            if !x.is_finite() {
                return None;
            }
            let av = x.abs();
            if av > 0.0 {
                vmax = f32x4_max(vmax, f32x4_splat(av));
            }
            tail_sum += x * x;
        }
    }
    let m = f32x4_extract_lane::<0>(vmax)
        .max(f32x4_extract_lane::<1>(vmax))
        .max(f32x4_extract_lane::<2>(vmax).max(f32x4_extract_lane::<3>(vmax)));
    let sum_sq = hsum_f32x4(vsum) + tail_sum;
    Some((f64::from(m), f64::from(sum_sq)))
}

#[cfg(not(target_arch = "wasm32"))]
fn scan_max_and_sum_sq_f32(slices: &[&[f32]]) -> Option<(f64, f64)> {
    let mut max_abs = 0.0f64;
    let mut sum_sq = 0.0f64;
    for &s in slices {
        for &x in s {
            if !x.is_finite() {
                return None;
            }
            let xf = f64::from(x);
            let av = xf.abs();
            if av > max_abs {
                max_abs = av;
            }
            sum_sq += xf * xf;
        }
    }
    Some((max_abs, sum_sq))
}

#[cfg(target_arch = "wasm32")]
#[inline(always)]
fn scan_max_and_sum_sq_f64(data: &[f64], mean: Option<&[f64]>, dims: usize) -> Option<(f64, f64)> {
    let mut vmax = f64x2_splat(0.0);
    let mut vsum = f64x2_splat(0.0);
    let mut tail_max = 0.0f64;
    let mut tail_sum = 0.0f64;
    if let Some(mu) = mean {
        for row in data.chunks_exact(dims) {
            let (rc, rr) = row.as_chunks::<2>();
            let (mc, mr) = mu.as_chunks::<2>();
            for (r, m) in rc.iter().zip(mc) {
                let v = f64x2(r[0] - m[0], r[1] - m[1]);
                vmax = f64x2_max(vmax, f64x2_abs(v));
                vsum = f64x2_add(vsum, f64x2_mul(v, v));
            }
            for (&rv, &mv) in rr.iter().zip(mr) {
                let v = rv - mv;
                if !v.is_finite() {
                    return None;
                }
                let av = v.abs();
                if av > tail_max {
                    tail_max = av;
                }
                tail_sum += v * v;
            }
        }
    } else {
        let (dc, dr) = data.as_chunks::<2>();
        for c in dc {
            let v = f64x2(c[0], c[1]);
            vmax = f64x2_max(vmax, f64x2_abs(v));
            vsum = f64x2_add(vsum, f64x2_mul(v, v));
        }
        for &v in dr {
            if !v.is_finite() {
                return None;
            }
            let av = v.abs();
            if av > tail_max {
                tail_max = av;
            }
            tail_sum += v * v;
        }
    }
    let m = f64x2_extract_lane::<0>(vmax)
        .max(f64x2_extract_lane::<1>(vmax))
        .max(tail_max);
    let sum_sq = f64x2_extract_lane::<0>(vsum) + f64x2_extract_lane::<1>(vsum) + tail_sum;
    Some((m, sum_sq))
}

#[cfg(not(target_arch = "wasm32"))]
fn scan_max_and_sum_sq_f64(data: &[f64], mean: Option<&[f64]>, dims: usize) -> Option<(f64, f64)> {
    let mut max_abs = 0.0f64;
    let mut sum_sq = 0.0f64;
    if let Some(mu) = mean {
        for row in data.chunks_exact(dims) {
            for (&rv, &mv) in row.iter().zip(mu) {
                let v = rv - mv;
                if !v.is_finite() {
                    return None;
                }
                let av = v.abs();
                if av > max_abs {
                    max_abs = av;
                }
                sum_sq += v * v;
            }
        }
    } else {
        for &v in data {
            if !v.is_finite() {
                return None;
            }
            let av = v.abs();
            if av > max_abs {
                max_abs = av;
            }
            sum_sq += v * v;
        }
    }
    Some((max_abs, sum_sq))
}

#[cfg(target_arch = "wasm32")]
#[inline(always)]
fn quantize_row_f32_to_i16<const CHECK_BOUNDS: bool, const NEED_NORM_SQ: bool>(
    row: &[f32],
    dst: &mut [i16],
    inv_scale: f32,
    q_max: f32,
) -> Option<(f32, f32)> {
    let vinv = f32x4_splat(inv_scale);
    let vqmax = f32x4_splat(q_max);
    let vnqmax = f32x4_splat(-q_max);
    let lim = q_max * (1.0 + 1e-5);
    let mut q_ns = i32x4_splat(0);
    let mut x_ns = f32x4_splat(0.0);
    let (rc, rr) = row.as_chunks::<8>();
    let (dc, dr) = dst.as_chunks_mut::<8>();
    for (r8, d8) in rc.iter().zip(dc) {
        let f0 = f32x4_mul(f32x4(r8[0], r8[1], r8[2], r8[3]), vinv);
        let f1 = f32x4_mul(f32x4(r8[4], r8[5], r8[6], r8[7]), vinv);
        if CHECK_BOUNDS {
            let am = f32x4_max(f32x4_abs(f0), f32x4_abs(f1));
            let m = f32x4_extract_lane::<0>(am)
                .max(f32x4_extract_lane::<1>(am))
                .max(f32x4_extract_lane::<2>(am).max(f32x4_extract_lane::<3>(am)));
            if !m.is_finite() || m > lim {
                return None;
            }
        }
        if NEED_NORM_SQ {
            x_ns = f32x4_add(x_ns, f32x4_add(f32x4_mul(f0, f0), f32x4_mul(f1, f1)));
        }
        let r0 = f32x4_min(f32x4_max(f32x4_nearest(f0), vnqmax), vqmax);
        let r1 = f32x4_min(f32x4_max(f32x4_nearest(f1), vnqmax), vqmax);
        let packed = i16x8_narrow_i32x4(i32x4_trunc_sat_f32x4(r0), i32x4_trunc_sat_f32x4(r1));
        store_i16x8(d8, packed);
        q_ns = i32x4_add(q_ns, i32x4_dot_i16x8(packed, packed));
    }
    let mut tail_xns = if NEED_NORM_SQ { hsum_f32x4(x_ns) } else { 0.0 };
    let mut tail_qns = hsum_i32x4(q_ns);
    if !rr.is_empty() {
        let mut last = [0i16; 8];
        for (idx, &v) in rr.iter().enumerate() {
            let fv = v * inv_scale;
            if CHECK_BOUNDS && (!fv.is_finite() || fv.abs() > lim) {
                return None;
            }
            if NEED_NORM_SQ {
                tail_xns += fv * fv;
            }
            let qi = fv.round_ties_even().clamp(-q_max, q_max) as i16;
            last[idx] = qi;
            tail_qns += i32::from(qi) * i32::from(qi);
        }
        if dr.len() == 8 {
            dr.copy_from_slice(&last);
        }
    }
    Some(((tail_qns as f32).sqrt(), tail_xns))
}

#[cfg(not(target_arch = "wasm32"))]
fn quantize_row_f32_to_i16<const CHECK_BOUNDS: bool, const NEED_NORM_SQ: bool>(
    row: &[f32],
    dst: &mut [i16],
    inv_scale: f32,
    q_max: f32,
) -> Option<(f32, f32)> {
    let lim = q_max * (1.0 + 1e-5);
    dst.fill(0);
    let mut q_ns = 0i32;
    let mut x_ns = 0.0f32;
    for (o, &v) in dst.iter_mut().zip(row) {
        let fv = v * inv_scale;
        if CHECK_BOUNDS && (!fv.is_finite() || fv.abs() > lim) {
            return None;
        }
        if NEED_NORM_SQ {
            x_ns += fv * fv;
        }
        let qi = fv.round_ties_even().clamp(-q_max, q_max) as i16;
        *o = qi;
        q_ns += i32::from(qi) * i32::from(qi);
    }
    Some(((q_ns as f32).sqrt(), x_ns))
}

#[cfg(target_arch = "wasm32")]
#[inline(always)]
fn quantize_row_f64_to_i16<const CHECK_BOUNDS: bool, const NEED_NORM_SQ: bool>(
    row: &[f64],
    mean: Option<&[f64]>,
    dst: &mut [i16],
    inv_scale: f64,
    q_max: f64,
) -> Option<(f32, f32)> {
    let vinv = f64x2_splat(inv_scale);
    let lim = q_max * (1.0 + 1e-5);
    let mut q_ns = i32x4_splat(0);
    let mut x_ns = f64x2_splat(0.0);
    let (rc, rr) = row.as_chunks::<8>();
    let (dc, dr) = dst.as_chunks_mut::<8>();
    if let Some(mu) = mean {
        let (mc, mr) = mu.as_chunks::<8>();
        for ((r8, m8), d8) in rc.iter().zip(mc).zip(dc) {
            let f0 = f64x2_mul(f64x2(r8[0] - m8[0], r8[1] - m8[1]), vinv);
            let f1 = f64x2_mul(f64x2(r8[2] - m8[2], r8[3] - m8[3]), vinv);
            let f2 = f64x2_mul(f64x2(r8[4] - m8[4], r8[5] - m8[5]), vinv);
            let f3 = f64x2_mul(f64x2(r8[6] - m8[6], r8[7] - m8[7]), vinv);
            if CHECK_BOUNDS {
                let am = f64x2_max(
                    f64x2_max(f64x2_abs(f0), f64x2_abs(f1)),
                    f64x2_max(f64x2_abs(f2), f64x2_abs(f3)),
                );
                let m = f64x2_extract_lane::<0>(am).max(f64x2_extract_lane::<1>(am));
                if !m.is_finite() || m > lim {
                    return None;
                }
            }
            if NEED_NORM_SQ {
                x_ns = f64x2_add(
                    x_ns,
                    f64x2_add(
                        f64x2_add(f64x2_mul(f0, f0), f64x2_mul(f1, f1)),
                        f64x2_add(f64x2_mul(f2, f2), f64x2_mul(f3, f3)),
                    ),
                );
            }
            let i0 = i32x4_trunc_sat_f64x2_zero(f64x2_nearest(f0));
            let i1 = i32x4_trunc_sat_f64x2_zero(f64x2_nearest(f1));
            let i2 = i32x4_trunc_sat_f64x2_zero(f64x2_nearest(f2));
            let i3 = i32x4_trunc_sat_f64x2_zero(f64x2_nearest(f3));
            let packed = i16x8_narrow_i32x4(
                i32x4_shuffle::<0, 1, 4, 5>(i0, i1),
                i32x4_shuffle::<0, 1, 4, 5>(i2, i3),
            );
            store_i16x8(d8, packed);
            q_ns = i32x4_add(q_ns, i32x4_dot_i16x8(packed, packed));
        }
        let mut tail_xns = if NEED_NORM_SQ {
            f64x2_extract_lane::<0>(x_ns) + f64x2_extract_lane::<1>(x_ns)
        } else {
            0.0
        };
        let mut tail_qns = hsum_i32x4(q_ns);
        if !rr.is_empty() {
            let mut last = [0i16; 8];
            for (idx, (&rv, &mv)) in rr.iter().zip(mr).enumerate() {
                let fv = (rv - mv) * inv_scale;
                if CHECK_BOUNDS && (!fv.is_finite() || fv.abs() > lim) {
                    return None;
                }
                if NEED_NORM_SQ {
                    tail_xns += fv * fv;
                }
                let qi = fv.round_ties_even().clamp(-q_max, q_max) as i16;
                last[idx] = qi;
                tail_qns += i32::from(qi) * i32::from(qi);
            }
            if dr.len() == 8 {
                dr.copy_from_slice(&last);
            }
        }
        Some(((tail_qns as f32).sqrt(), tail_xns as f32))
    } else {
        for (r8, d8) in rc.iter().zip(dc) {
            let f0 = f64x2_mul(f64x2(r8[0], r8[1]), vinv);
            let f1 = f64x2_mul(f64x2(r8[2], r8[3]), vinv);
            let f2 = f64x2_mul(f64x2(r8[4], r8[5]), vinv);
            let f3 = f64x2_mul(f64x2(r8[6], r8[7]), vinv);
            if CHECK_BOUNDS {
                let am = f64x2_max(
                    f64x2_max(f64x2_abs(f0), f64x2_abs(f1)),
                    f64x2_max(f64x2_abs(f2), f64x2_abs(f3)),
                );
                let m = f64x2_extract_lane::<0>(am).max(f64x2_extract_lane::<1>(am));
                if !m.is_finite() || m > lim {
                    return None;
                }
            }
            if NEED_NORM_SQ {
                x_ns = f64x2_add(
                    x_ns,
                    f64x2_add(
                        f64x2_add(f64x2_mul(f0, f0), f64x2_mul(f1, f1)),
                        f64x2_add(f64x2_mul(f2, f2), f64x2_mul(f3, f3)),
                    ),
                );
            }
            let i0 = i32x4_trunc_sat_f64x2_zero(f64x2_nearest(f0));
            let i1 = i32x4_trunc_sat_f64x2_zero(f64x2_nearest(f1));
            let i2 = i32x4_trunc_sat_f64x2_zero(f64x2_nearest(f2));
            let i3 = i32x4_trunc_sat_f64x2_zero(f64x2_nearest(f3));
            let packed = i16x8_narrow_i32x4(
                i32x4_shuffle::<0, 1, 4, 5>(i0, i1),
                i32x4_shuffle::<0, 1, 4, 5>(i2, i3),
            );
            store_i16x8(d8, packed);
            q_ns = i32x4_add(q_ns, i32x4_dot_i16x8(packed, packed));
        }
        let mut tail_xns = if NEED_NORM_SQ {
            f64x2_extract_lane::<0>(x_ns) + f64x2_extract_lane::<1>(x_ns)
        } else {
            0.0
        };
        let mut tail_qns = hsum_i32x4(q_ns);
        if !rr.is_empty() {
            let mut last = [0i16; 8];
            for (idx, &rv) in rr.iter().enumerate() {
                let fv = rv * inv_scale;
                if CHECK_BOUNDS && (!fv.is_finite() || fv.abs() > lim) {
                    return None;
                }
                if NEED_NORM_SQ {
                    tail_xns += fv * fv;
                }
                let qi = fv.round_ties_even().clamp(-q_max, q_max) as i16;
                last[idx] = qi;
                tail_qns += i32::from(qi) * i32::from(qi);
            }
            if dr.len() == 8 {
                dr.copy_from_slice(&last);
            }
        }
        Some(((tail_qns as f32).sqrt(), tail_xns as f32))
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn quantize_row_f64_to_i16<const CHECK_BOUNDS: bool, const NEED_NORM_SQ: bool>(
    row: &[f64],
    mean: Option<&[f64]>,
    dst: &mut [i16],
    inv_scale: f64,
    q_max: f64,
) -> Option<(f32, f32)> {
    let lim = q_max * (1.0 + 1e-5);
    dst.fill(0);
    let mut q_ns = 0i32;
    let mut x_ns = 0.0f64;
    if let Some(mu) = mean {
        for (o, (&rv, &mv)) in dst.iter_mut().zip(row.iter().zip(mu)) {
            let fv = (rv - mv) * inv_scale;
            if CHECK_BOUNDS && (!fv.is_finite() || fv.abs() > lim) {
                return None;
            }
            if NEED_NORM_SQ {
                x_ns += fv * fv;
            }
            let qi = fv.round_ties_even().clamp(-q_max, q_max) as i16;
            *o = qi;
            q_ns += i32::from(qi) * i32::from(qi);
        }
    } else {
        for (o, &rv) in dst.iter_mut().zip(row) {
            let fv = rv * inv_scale;
            if CHECK_BOUNDS && (!fv.is_finite() || fv.abs() > lim) {
                return None;
            }
            if NEED_NORM_SQ {
                x_ns += fv * fv;
            }
            let qi = fv.round_ties_even().clamp(-q_max, q_max) as i16;
            *o = qi;
            q_ns += i32::from(qi) * i32::from(qi);
        }
    }
    Some(((q_ns as f32).sqrt(), x_ns as f32))
}

impl GlobalQuantized {
    fn alloc_inner(rows: usize, dims: usize, max_abs: f64, need_norms_sq: bool) -> Self {
        let d_pad = dims.div_ceil(8) * 8;
        let q_max = compute_q_max(d_pad);
        let scale = max_abs / q_max;
        let inv_scale = q_max / max_abs;
        let r_max = compute_r_max(dims);
        Self {
            rows,
            d_pad,
            q_max,
            scale,
            inv_scale,
            r_max,
            data: vec![0i16; rows * d_pad],
            q_norms: vec![0.0f32; rows],
            norms_sq: if need_norms_sq {
                vec![0.0f32; rows]
            } else {
                Vec::new()
            },
        }
    }

    pub(crate) fn from_f32_with_centroids(
        data: &[f32],
        centroids: &[f32],
        dims: usize,
    ) -> Option<Self> {
        Self::from_f32_inner::<true>(data, centroids, dims)
    }

    fn from_f32_for_assign(data: &[f32], centroids: &[f32], dims: usize) -> Option<Self> {
        Self::from_f32_inner::<false>(data, centroids, dims)
    }

    fn from_f32_inner<const NEED_NORM_SQ: bool>(
        data: &[f32],
        centroids: &[f32],
        dims: usize,
    ) -> Option<Self> {
        if dims == 0 || !data.len().is_multiple_of(dims) || !centroids.len().is_multiple_of(dims) {
            return None;
        }
        let rows = data.len() / dims;
        if rows == 0 {
            return None;
        }
        let (max_abs, sum_sq) = scan_max_and_sum_sq_f32(&[data, centroids])?;
        if !is_safe_scale(max_abs, sum_sq, data.len() + centroids.len(), true) {
            return None;
        }
        let mut qm = Self::alloc_inner(rows, dims, max_abs, NEED_NORM_SQ);
        let dp = qm.d_pad;
        let inv = qm.inv_scale as f32;
        let qm_f32 = qm.q_max as f32;
        if !inv.is_finite() || !(qm.scale as f32).is_finite() || (qm.scale * qm.scale) == 0.0 {
            return None;
        }
        for (i, row) in data.chunks_exact(dims).enumerate() {
            let (qn, xns) = quantize_row_f32_to_i16::<false, NEED_NORM_SQ>(
                row,
                &mut qm.data[i * dp..(i + 1) * dp],
                inv,
                qm_f32,
            )?;
            qm.q_norms[i] = qn;
            if NEED_NORM_SQ {
                qm.norms_sq[i] = xns;
            }
        }
        Some(qm)
    }

    pub(crate) fn from_f64_centered(data: &[f64], mean: &[f64], dims: usize) -> Option<Self> {
        if dims == 0 || mean.len() != dims || !data.len().is_multiple_of(dims) {
            return None;
        }
        let rows = data.len() / dims;
        if rows == 0 {
            return None;
        }
        let (max_abs, sum_sq) = scan_max_and_sum_sq_f64(data, Some(mean), dims)?;
        if !is_safe_scale(max_abs, sum_sq, data.len(), false) {
            return None;
        }
        let mut qm = Self::alloc_inner(rows, dims, max_abs, true);
        let dp = qm.d_pad;
        let inv = qm.inv_scale;
        let q_max = qm.q_max;
        if !inv.is_finite() || qm.scale == 0.0 || !(qm.scale * qm.scale).is_finite() {
            return None;
        }
        for (i, row) in data.chunks_exact(dims).enumerate() {
            let (qn, xns) = quantize_row_f64_to_i16::<false, true>(
                row,
                Some(mean),
                &mut qm.data[i * dp..(i + 1) * dp],
                inv,
                q_max,
            )?;
            qm.q_norms[i] = qn;
            qm.norms_sq[i] = xns;
        }
        Some(qm)
    }

    fn from_f64_for_assign(data: &[f64], centroids: &[f64], dims: usize) -> Option<Self> {
        if dims == 0 || !data.len().is_multiple_of(dims) || !centroids.len().is_multiple_of(dims) {
            return None;
        }
        let rows = data.len() / dims;
        if rows == 0 {
            return None;
        }
        let (m1, s1) = scan_max_and_sum_sq_f64(data, None, dims)?;
        let (m2, s2) = scan_max_and_sum_sq_f64(centroids, None, dims)?;
        let max_abs = m1.max(m2);
        let sum_sq = s1 + s2;
        if !is_safe_scale(max_abs, sum_sq, data.len() + centroids.len(), false) {
            return None;
        }
        let mut qm = Self::alloc_inner(rows, dims, max_abs, false);
        let dp = qm.d_pad;
        let inv = qm.inv_scale;
        let q_max = qm.q_max;
        if !inv.is_finite() || qm.scale == 0.0 || !(qm.scale * qm.scale).is_finite() {
            return None;
        }
        for (i, row) in data.chunks_exact(dims).enumerate() {
            let (qn, _) = quantize_row_f64_to_i16::<false, false>(
                row,
                None,
                &mut qm.data[i * dp..(i + 1) * dp],
                inv,
                q_max,
            )?;
            qm.q_norms[i] = qn;
        }
        Some(qm)
    }

    #[inline(always)]
    pub(crate) fn row(&self, idx: usize) -> &[i16] {
        &self.data[idx * self.d_pad..(idx + 1) * self.d_pad]
    }
}

impl GlobalCentroids {
    pub(crate) fn empty_for(k: usize, dims: usize) -> Self {
        let k_pad = k.div_ceil(4) * 4;
        let d_pad = dims.div_ceil(8) * 8;
        Self {
            k,
            k_pad,
            dims,
            d_pad,
            data: vec![0i16; k_pad * d_pad],
            q_norms: vec![0.0f32; k_pad],
            ns_lo: vec![f32::INFINITY; k_pad],
            ns_hi: vec![f32::INFINITY; k_pad],
        }
    }

    pub(crate) fn quantize_f32_into(&mut self, q_pts: &GlobalQuantized, centroids: &[f32]) -> bool {
        let d = self.dims;
        let dp = self.d_pad;
        let inv = q_pts.inv_scale as f32;
        let q_max = q_pts.q_max as f32;
        let r_max = q_pts.r_max;
        if centroids.len() != self.k * d {
            return false;
        }
        for (c, row) in centroids.chunks_exact(d).enumerate() {
            let Some((qn, xns)) = quantize_row_f32_to_i16::<true, true>(
                row,
                &mut self.data[c * dp..(c + 1) * dp],
                inv,
                q_max,
            ) else {
                return false;
            };
            self.q_norms[c] = qn + r_max;
            self.ns_lo[c] = xns * (1.0 - REL_PAD) - ABS_PAD;
            self.ns_hi[c] = xns * (1.0 + REL_PAD) + ABS_PAD;
        }
        true
    }

    pub(crate) fn quantize_f64_into(
        &mut self,
        q_pts: &GlobalQuantized,
        centroids: &[f64],
        mean: Option<&[f64]>,
    ) -> bool {
        let d = self.dims;
        let dp = self.d_pad;
        let inv = q_pts.inv_scale;
        let q_max = q_pts.q_max;
        let r_max = q_pts.r_max;
        if centroids.len() != self.k * d {
            return false;
        }
        for (c, row) in centroids.chunks_exact(d).enumerate() {
            let Some((qn, xns)) = quantize_row_f64_to_i16::<true, true>(
                row,
                mean,
                &mut self.data[c * dp..(c + 1) * dp],
                inv,
                q_max,
            ) else {
                return false;
            };
            self.q_norms[c] = qn + r_max;
            self.ns_lo[c] = xns * (1.0 - REL_PAD) - ABS_PAD;
            self.ns_hi[c] = xns * (1.0 + REL_PAD) + ABS_PAD;
        }
        true
    }

    #[inline(always)]
    pub(crate) fn row(&self, idx: usize) -> &[i16] {
        &self.data[idx * self.d_pad..(idx + 1) * self.d_pad]
    }
}

#[cfg(target_arch = "wasm32")]
#[inline(always)]
pub(crate) fn dot_i16_1x1(p: &[i16], c: &[i16]) -> i32 {
    let mut acc = i32x4_splat(0);
    for (pq, cq) in p.as_chunks::<8>().0.iter().zip(c.as_chunks::<8>().0) {
        acc = i32x4_add(acc, i32x4_dot_i16x8(load_i16x8(pq), load_i16x8(cq)));
    }
    hsum_i32x4(acc)
}

#[cfg(not(target_arch = "wasm32"))]
#[inline(always)]
pub(crate) fn dot_i16_1x1(p: &[i16], c: &[i16]) -> i32 {
    let mut acc = 0i32;
    for (pq, cq) in p.as_chunks::<8>().0.iter().zip(c.as_chunks::<8>().0) {
        for m in 0..8 {
            acc += i32::from(pq[m]) * i32::from(cq[m]);
        }
    }
    acc
}

#[cfg(target_arch = "wasm32")]
#[inline(never)]
pub(crate) fn dot_i16_1x4(p: &[i16], c: [&[i16]; 4]) -> [i32; 4] {
    let z = i32x4_splat(0);
    let (mut a0, mut a1, mut a2, mut a3) = (z, z, z, z);
    for ((((pq, k0), k1), k2), k3) in p
        .as_chunks::<8>()
        .0
        .iter()
        .zip(c[0].as_chunks::<8>().0)
        .zip(c[1].as_chunks::<8>().0)
        .zip(c[2].as_chunks::<8>().0)
        .zip(c[3].as_chunks::<8>().0)
    {
        let vp = load_i16x8(pq);
        a0 = i32x4_add(a0, i32x4_dot_i16x8(vp, load_i16x8(k0)));
        a1 = i32x4_add(a1, i32x4_dot_i16x8(vp, load_i16x8(k1)));
        a2 = i32x4_add(a2, i32x4_dot_i16x8(vp, load_i16x8(k2)));
        a3 = i32x4_add(a3, i32x4_dot_i16x8(vp, load_i16x8(k3)));
    }
    [
        hsum_i32x4(a0),
        hsum_i32x4(a1),
        hsum_i32x4(a2),
        hsum_i32x4(a3),
    ]
}

#[cfg(not(target_arch = "wasm32"))]
#[inline(never)]
pub(crate) fn dot_i16_1x4(p: &[i16], c: [&[i16]; 4]) -> [i32; 4] {
    let mut acc = [0i32; 4];
    for ((((pq, k0), k1), k2), k3) in p
        .as_chunks::<8>()
        .0
        .iter()
        .zip(c[0].as_chunks::<8>().0)
        .zip(c[1].as_chunks::<8>().0)
        .zip(c[2].as_chunks::<8>().0)
        .zip(c[3].as_chunks::<8>().0)
    {
        for m in 0..8 {
            let pv = i32::from(pq[m]);
            acc[0] += pv * i32::from(k0[m]);
            acc[1] += pv * i32::from(k1[m]);
            acc[2] += pv * i32::from(k2[m]);
            acc[3] += pv * i32::from(k3[m]);
        }
    }
    acc
}

#[cfg(target_arch = "wasm32")]
#[inline(never)]
pub(crate) fn dot_i16_2x4(p: [&[i16]; 2], c: [&[i16]; 4]) -> [[i32; 4]; 2] {
    let z = i32x4_splat(0);
    let (mut a00, mut a01, mut a02, mut a03) = (z, z, z, z);
    let (mut a10, mut a11, mut a12, mut a13) = (z, z, z, z);
    for (((((q0, q1), k0), k1), k2), k3) in p[0]
        .as_chunks::<8>()
        .0
        .iter()
        .zip(p[1].as_chunks::<8>().0)
        .zip(c[0].as_chunks::<8>().0)
        .zip(c[1].as_chunks::<8>().0)
        .zip(c[2].as_chunks::<8>().0)
        .zip(c[3].as_chunks::<8>().0)
    {
        let vp0 = load_i16x8(q0);
        let vp1 = load_i16x8(q1);
        let vc0 = load_i16x8(k0);
        let vc1 = load_i16x8(k1);
        let vc2 = load_i16x8(k2);
        let vc3 = load_i16x8(k3);
        a00 = i32x4_add(a00, i32x4_dot_i16x8(vp0, vc0));
        a01 = i32x4_add(a01, i32x4_dot_i16x8(vp0, vc1));
        a02 = i32x4_add(a02, i32x4_dot_i16x8(vp0, vc2));
        a03 = i32x4_add(a03, i32x4_dot_i16x8(vp0, vc3));
        a10 = i32x4_add(a10, i32x4_dot_i16x8(vp1, vc0));
        a11 = i32x4_add(a11, i32x4_dot_i16x8(vp1, vc1));
        a12 = i32x4_add(a12, i32x4_dot_i16x8(vp1, vc2));
        a13 = i32x4_add(a13, i32x4_dot_i16x8(vp1, vc3));
    }
    [
        [
            hsum_i32x4(a00),
            hsum_i32x4(a01),
            hsum_i32x4(a02),
            hsum_i32x4(a03),
        ],
        [
            hsum_i32x4(a10),
            hsum_i32x4(a11),
            hsum_i32x4(a12),
            hsum_i32x4(a13),
        ],
    ]
}

#[cfg(not(target_arch = "wasm32"))]
#[inline(never)]
pub(crate) fn dot_i16_2x4(p: [&[i16]; 2], c: [&[i16]; 4]) -> [[i32; 4]; 2] {
    let mut acc = [[0i32; 4]; 2];
    for (((((q0, q1), k0), k1), k2), k3) in p[0]
        .as_chunks::<8>()
        .0
        .iter()
        .zip(p[1].as_chunks::<8>().0)
        .zip(c[0].as_chunks::<8>().0)
        .zip(c[1].as_chunks::<8>().0)
        .zip(c[2].as_chunks::<8>().0)
        .zip(c[3].as_chunks::<8>().0)
    {
        for m in 0..8 {
            let v0 = i32::from(q0[m]);
            let v1 = i32::from(q1[m]);
            let c0 = i32::from(k0[m]);
            let c1 = i32::from(k1[m]);
            let c2 = i32::from(k2[m]);
            let c3 = i32::from(k3[m]);
            acc[0][0] += v0 * c0;
            acc[0][1] += v0 * c1;
            acc[0][2] += v0 * c2;
            acc[0][3] += v0 * c3;
            acc[1][0] += v1 * c0;
            acc[1][1] += v1 * c1;
            acc[1][2] += v1 * c2;
            acc[1][3] += v1 * c3;
        }
    }
    acc
}

/// Exact Partial Distance Elimination (PDE) for `f64` squared distance.
#[inline(always)]
pub(crate) fn dist_sq_pde_f64(p: &[f64], c: &[f64], limit: f64) -> f64 {
    let mut sum = 0.0f64;
    let (pc, pr) = p.as_chunks::<8>();
    let (cc, cr) = c.as_chunks::<8>();
    for (pp, qq) in pc.iter().zip(cc) {
        let d0 = pp[0] - qq[0];
        let d1 = pp[1] - qq[1];
        let d2 = pp[2] - qq[2];
        let d3 = pp[3] - qq[3];
        let d4 = pp[4] - qq[4];
        let d5 = pp[5] - qq[5];
        let d6 = pp[6] - qq[6];
        let d7 = pp[7] - qq[7];
        sum += ((d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3))
            + ((d4 * d4 + d5 * d5) + (d6 * d6 + d7 * d7));
        if sum > limit {
            return sum;
        }
    }
    for (&pv, &cv) in pr.iter().zip(cr) {
        let d = pv - cv;
        sum += d * d;
    }
    sum
}

/// SIMD `f32x4` squared distance for surviving candidate checks.
#[cfg(target_arch = "wasm32")]
#[inline(always)]
fn dist_sq_f32_fast(p: &[f32], c: &[f32]) -> f32 {
    let mut a0 = f32x4_splat(0.0);
    let mut a1 = f32x4_splat(0.0);
    let (pc, pr) = p.as_chunks::<8>();
    let (cc, cr) = c.as_chunks::<8>();
    for (pp, qq) in pc.iter().zip(cc) {
        let d0 = f32x4_sub(
            f32x4(pp[0], pp[1], pp[2], pp[3]),
            f32x4(qq[0], qq[1], qq[2], qq[3]),
        );
        let d1 = f32x4_sub(
            f32x4(pp[4], pp[5], pp[6], pp[7]),
            f32x4(qq[4], qq[5], qq[6], qq[7]),
        );
        a0 = f32x4_add(a0, f32x4_mul(d0, d0));
        a1 = f32x4_add(a1, f32x4_mul(d1, d1));
    }
    let mut sum = hsum_f32x4(f32x4_add(a0, a1));
    for (&pv, &cv) in pr.iter().zip(cr) {
        let d = pv - cv;
        sum += d * d;
    }
    sum
}

#[cfg(not(target_arch = "wasm32"))]
#[inline(always)]
fn dist_sq_f32_fast(p: &[f32], c: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (&pv, &cv) in p.iter().zip(c) {
        let d = pv - cv;
        sum += d * d;
    }
    sum
}

/// Computes `(score_lo, score_hi)` bounding `||c||^2/s^2 - 2 <x/s, c/s>` via Cauchy–Schwarz.
#[inline(always)]
fn score_bounds_scalar(
    p_qn: f32,
    r_max: f32,
    c_qn: f32,
    ns_lo: f32,
    ns_hi: f32,
    dot_i: i32,
) -> (f32, f32) {
    let dot = dot_i as f32;
    let eps = (p_qn + c_qn) * r_max + REL_PAD * (p_qn * c_qn + 1.0);
    (ns_lo - 2.0 * (dot + eps), ns_hi - 2.0 * (dot - eps))
}

/// Evaluates vectorized `score_lo` / `score_hi` for 4 centroids at `base_c..base_c+4`.
#[cfg(target_arch = "wasm32")]
#[inline(always)]
fn fill_bounds_2x4(
    q_pts: &GlobalQuantized,
    p_idxs: [usize; 2],
    q_cents: &GlobalCentroids,
    lo_buf: &mut [f32],
) -> [f32; 2] {
    let kp = q_cents.k_pad;
    let r_max = q_pts.r_max;
    let v_rmax = f32x4_splat(r_max);
    let v_rel = f32x4_splat(REL_PAD);
    let v_one = f32x4_splat(1.0);
    let v_neg2 = f32x4_splat(-2.0);
    let p0 = q_pts.row(p_idxs[0]);
    let p1 = q_pts.row(p_idxs[1]);
    let p0_qn = f32x4_splat(q_pts.q_norms[p_idxs[0]]);
    let p1_qn = f32x4_splat(q_pts.q_norms[p_idxs[1]]);
    let mut min_hi0 = f32x4_splat(f32::INFINITY);
    let mut min_hi1 = f32x4_splat(f32::INFINITY);

    let mut c = 0usize;
    while c < kp {
        let dots = dot_i16_2x4(
            [p0, p1],
            [
                q_cents.row(c),
                q_cents.row(c + 1),
                q_cents.row(c + 2),
                q_cents.row(c + 3),
            ],
        );
        let d0 = f32x4_convert_i32x4(i32x4(dots[0][0], dots[0][1], dots[0][2], dots[0][3]));
        let d1 = f32x4_convert_i32x4(i32x4(dots[1][0], dots[1][1], dots[1][2], dots[1][3]));
        let cqn = load_f32x4(q_cents.q_norms[c..c + 4].try_into().unwrap());
        let ns_lo = load_f32x4(q_cents.ns_lo[c..c + 4].try_into().unwrap());
        let ns_hi = load_f32x4(q_cents.ns_hi[c..c + 4].try_into().unwrap());

        let eps0 = f32x4_add(
            f32x4_mul(f32x4_add(p0_qn, cqn), v_rmax),
            f32x4_mul(v_rel, f32x4_add(f32x4_mul(p0_qn, cqn), v_one)),
        );
        let eps1 = f32x4_add(
            f32x4_mul(f32x4_add(p1_qn, cqn), v_rmax),
            f32x4_mul(v_rel, f32x4_add(f32x4_mul(p1_qn, cqn), v_one)),
        );
        let lo0 = f32x4_add(ns_lo, f32x4_mul(v_neg2, f32x4_add(d0, eps0)));
        let hi0 = f32x4_add(ns_hi, f32x4_mul(v_neg2, f32x4_sub(d0, eps0)));
        let lo1 = f32x4_add(ns_lo, f32x4_mul(v_neg2, f32x4_add(d1, eps1)));
        let hi1 = f32x4_add(ns_hi, f32x4_mul(v_neg2, f32x4_sub(d1, eps1)));
        store_f32x4((&mut lo_buf[c..c + 4]).try_into().unwrap(), lo0);
        store_f32x4((&mut lo_buf[kp + c..kp + c + 4]).try_into().unwrap(), lo1);
        min_hi0 = f32x4_min(min_hi0, hi0);
        min_hi1 = f32x4_min(min_hi1, hi1);
        c += 4;
    }
    [hmin_f32x4(min_hi0), hmin_f32x4(min_hi1)]
}

#[cfg(not(target_arch = "wasm32"))]
fn fill_bounds_2x4(
    q_pts: &GlobalQuantized,
    p_idxs: [usize; 2],
    q_cents: &GlobalCentroids,
    lo_buf: &mut [f32],
) -> [f32; 2] {
    let kp = q_cents.k_pad;
    let r_max = q_pts.r_max;
    let p0 = q_pts.row(p_idxs[0]);
    let p1 = q_pts.row(p_idxs[1]);
    let pqn = [q_pts.q_norms[p_idxs[0]], q_pts.q_norms[p_idxs[1]]];
    let mut min_hi = [f32::INFINITY; 2];
    let mut c = 0usize;
    while c < kp {
        let dots = dot_i16_2x4(
            [p0, p1],
            [
                q_cents.row(c),
                q_cents.row(c + 1),
                q_cents.row(c + 2),
                q_cents.row(c + 3),
            ],
        );
        for r in 0..2 {
            for (m, &dot_i) in dots[r].iter().enumerate() {
                let ci = c + m;
                let (lo, hi) = score_bounds_scalar(
                    pqn[r],
                    r_max,
                    q_cents.q_norms[ci],
                    q_cents.ns_lo[ci],
                    q_cents.ns_hi[ci],
                    dot_i,
                );
                lo_buf[r * kp + ci] = lo;
                if hi < min_hi[r] {
                    min_hi[r] = hi;
                }
            }
        }
        c += 4;
    }
    min_hi
}

#[cfg(target_arch = "wasm32")]
#[inline(always)]
fn fill_bounds_1x4(
    q_pts: &GlobalQuantized,
    p_idx: usize,
    q_cents: &GlobalCentroids,
    lo_buf: &mut [f32],
) -> f32 {
    let kp = q_cents.k_pad;
    let r_max = q_pts.r_max;
    let v_rmax = f32x4_splat(r_max);
    let v_rel = f32x4_splat(REL_PAD);
    let v_one = f32x4_splat(1.0);
    let v_neg2 = f32x4_splat(-2.0);
    let p = q_pts.row(p_idx);
    let p_qn = f32x4_splat(q_pts.q_norms[p_idx]);
    let mut min_hi = f32x4_splat(f32::INFINITY);

    let mut c = 0usize;
    while c < kp {
        let dots = dot_i16_1x4(
            p,
            [
                q_cents.row(c),
                q_cents.row(c + 1),
                q_cents.row(c + 2),
                q_cents.row(c + 3),
            ],
        );
        let d0 = f32x4_convert_i32x4(i32x4(dots[0], dots[1], dots[2], dots[3]));
        let cqn = load_f32x4(q_cents.q_norms[c..c + 4].try_into().unwrap());
        let ns_lo = load_f32x4(q_cents.ns_lo[c..c + 4].try_into().unwrap());
        let ns_hi = load_f32x4(q_cents.ns_hi[c..c + 4].try_into().unwrap());
        let eps = f32x4_add(
            f32x4_mul(f32x4_add(p_qn, cqn), v_rmax),
            f32x4_mul(v_rel, f32x4_add(f32x4_mul(p_qn, cqn), v_one)),
        );
        let lo = f32x4_add(ns_lo, f32x4_mul(v_neg2, f32x4_add(d0, eps)));
        let hi = f32x4_add(ns_hi, f32x4_mul(v_neg2, f32x4_sub(d0, eps)));
        store_f32x4((&mut lo_buf[c..c + 4]).try_into().unwrap(), lo);
        min_hi = f32x4_min(min_hi, hi);
        c += 4;
    }
    hmin_f32x4(min_hi)
}

#[cfg(not(target_arch = "wasm32"))]
fn fill_bounds_1x4(
    q_pts: &GlobalQuantized,
    p_idx: usize,
    q_cents: &GlobalCentroids,
    lo_buf: &mut [f32],
) -> f32 {
    let kp = q_cents.k_pad;
    let r_max = q_pts.r_max;
    let p = q_pts.row(p_idx);
    let p_qn = q_pts.q_norms[p_idx];
    let mut min_hi = f32::INFINITY;
    let mut c = 0usize;
    while c < kp {
        let dots = dot_i16_1x4(
            p,
            [
                q_cents.row(c),
                q_cents.row(c + 1),
                q_cents.row(c + 2),
                q_cents.row(c + 3),
            ],
        );
        for (m, &di) in dots.iter().enumerate() {
            let ci = c + m;
            let (lo, hi) = score_bounds_scalar(
                p_qn,
                r_max,
                q_cents.q_norms[ci],
                q_cents.ns_lo[ci],
                q_cents.ns_hi[ci],
                di,
            );
            lo_buf[ci] = lo;
            if hi < min_hi {
                min_hi = hi;
            }
        }
        c += 4;
    }
    min_hi
}

/// Extracts survivors (`lo <= min_hi`) for `k <= 32` into a `u32` bitmask,
/// returning `(survivor_mask, min_pruned_lo)`.
#[cfg(target_arch = "wasm32")]
#[inline(always)]
fn extract_survivor_mask<const NEED_PRUNED: bool>(
    lo_row: &[f32],
    k: usize,
    min_hi: f32,
) -> (u32, f32) {
    let thresh = f32x4_splat(min_hi);
    let v_inf = f32x4_splat(f32::INFINITY);
    let mut mask = 0u32;
    let mut min_pruned_v = v_inf;
    for (chunk_i, chunk) in lo_row.as_chunks::<4>().0.iter().enumerate() {
        let base = chunk_i * 4;
        let lv = load_f32x4(chunk);
        let cmp = f32x4_le(lv, thresh);
        mask |= (i32x4_bitmask(cmp) as u32) << base;
        if NEED_PRUNED {
            // Padding lanes (>= k) already have lo == +INFINITY.
            min_pruned_v = f32x4_min(min_pruned_v, v128_bitselect(v_inf, lv, cmp));
        }
    }
    if k < 32 {
        mask &= (1u32 << k) - 1;
    }
    let min_pruned = if NEED_PRUNED {
        hmin_f32x4(min_pruned_v)
    } else {
        f32::INFINITY
    };
    (mask, min_pruned)
}

#[cfg(not(target_arch = "wasm32"))]
#[inline(always)]
fn extract_survivor_mask<const NEED_PRUNED: bool>(
    lo_row: &[f32],
    k: usize,
    min_hi: f32,
) -> (u32, f32) {
    let mut mask = 0u32;
    let mut min_pruned = f32::INFINITY;
    for (ci, &lv) in lo_row.iter().enumerate().take(k) {
        if lv <= min_hi {
            mask |= 1u32 << ci;
        } else if NEED_PRUNED && lv < min_pruned {
            min_pruned = lv;
        }
    }
    (mask, min_pruned)
}

/// Extracts survivors (`lo <= min_hi`) for arbitrary `k` into `survivors`,
/// returning `min_pruned_lo`.
#[cfg(target_arch = "wasm32")]
#[inline(always)]
fn extract_survivors_vec<const NEED_PRUNED: bool>(
    lo_row: &[f32],
    k: usize,
    min_hi: f32,
    survivors: &mut Vec<usize>,
) -> f32 {
    survivors.clear();
    let thresh = f32x4_splat(min_hi);
    let v_inf = f32x4_splat(f32::INFINITY);
    let mut min_pruned_v = v_inf;
    for (chunk_i, chunk) in lo_row.as_chunks::<4>().0.iter().enumerate() {
        let base = chunk_i * 4;
        let lv = load_f32x4(chunk);
        let cmp = f32x4_le(lv, thresh);
        let bits = i32x4_bitmask(cmp) as u32;
        if bits != 0 {
            let mut m = bits;
            while m != 0 {
                let b = m.trailing_zeros() as usize;
                m &= m - 1;
                if base + b < k {
                    survivors.push(base + b);
                }
            }
        }
        if NEED_PRUNED {
            min_pruned_v = f32x4_min(min_pruned_v, v128_bitselect(v_inf, lv, cmp));
        }
    }
    if NEED_PRUNED {
        hmin_f32x4(min_pruned_v)
    } else {
        f32::INFINITY
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[inline(always)]
fn extract_survivors_vec<const NEED_PRUNED: bool>(
    lo_row: &[f32],
    k: usize,
    min_hi: f32,
    survivors: &mut Vec<usize>,
) -> f32 {
    survivors.clear();
    let mut min_pruned = f32::INFINITY;
    for (ci, &lv) in lo_row.iter().enumerate().take(k) {
        if lv <= min_hi {
            survivors.push(ci);
        } else if NEED_PRUNED && lv < min_pruned {
            min_pruned = lv;
        }
    }
    min_pruned
}

/// Single `dot_i16_1x1` exact upper bound on `||x_i - c_c||` in original units.
#[inline(always)]
pub(crate) fn tighten_upper_i16(
    q_pts: &GlobalQuantized,
    p_idx: usize,
    q_cents: &GlobalCentroids,
    c_idx: usize,
) -> f64 {
    let dot_i = dot_i16_1x1(q_pts.row(p_idx), q_cents.row(c_idx));
    let (_, hi) = score_bounds_scalar(
        q_pts.q_norms[p_idx],
        q_pts.r_max,
        q_cents.q_norms[c_idx],
        q_cents.ns_lo[c_idx],
        q_cents.ns_hi[c_idx],
        dot_i,
    );
    let p_ns = f64::from(q_pts.norms_sq[p_idx]) * (1.0 + f64::from(REL_PAD));
    ((p_ns + f64::from(hi)).max(0.0)).sqrt() * q_pts.scale
}

/// Filters candidate centroids for `p_idx` against exact squared distance `cur_d2`,
/// returning `min_pruned_lb_d2` in original units.
#[inline(always)]
pub(crate) fn filter_candidates_i16(
    q_pts: &GlobalQuantized,
    p_idx: usize,
    q_cents: &GlobalCentroids,
    cands: &[usize],
    cur_d2: f64,
    survivors: &mut Vec<usize>,
) -> f64 {
    let p_q = q_pts.row(p_idx);
    let p_qn = q_pts.q_norms[p_idx];
    let r_max = q_pts.r_max;
    let p_ns = f64::from(q_pts.norms_sq[p_idx]) * (1.0 - f64::from(REL_PAD));
    let s2 = q_pts.scale * q_pts.scale;
    survivors.clear();
    let mut min_pruned_lb = f64::INFINITY;
    let mut i = 0usize;
    while i + 4 <= cands.len() {
        let cs = [cands[i], cands[i + 1], cands[i + 2], cands[i + 3]];
        let dots = dot_i16_1x4(p_q, cs.map(|cc| q_cents.row(cc)));
        for (m, &di) in dots.iter().enumerate() {
            let cc = cs[m];
            let (lo, _) = score_bounds_scalar(
                p_qn,
                r_max,
                q_cents.q_norms[cc],
                q_cents.ns_lo[cc],
                q_cents.ns_hi[cc],
                di,
            );
            let lb_d2 = (p_ns + f64::from(lo)).max(0.0) * s2;
            if lb_d2 <= cur_d2 {
                survivors.push(cc);
            } else if lb_d2 < min_pruned_lb {
                min_pruned_lb = lb_d2;
            }
        }
        i += 4;
    }
    while i < cands.len() {
        let cc = cands[i];
        let di = dot_i16_1x1(p_q, q_cents.row(cc));
        let (lo, _) = score_bounds_scalar(
            p_qn,
            r_max,
            q_cents.q_norms[cc],
            q_cents.ns_lo[cc],
            q_cents.ns_hi[cc],
            di,
        );
        let lb_d2 = (p_ns + f64::from(lo)).max(0.0) * s2;
        if lb_d2 <= cur_d2 {
            survivors.push(cc);
        } else if lb_d2 < min_pruned_lb {
            min_pruned_lb = lb_d2;
        }
        i += 1;
    }
    min_pruned_lb
}

/// Exact nearest-centroid assignment for `f32` using global-scale `i16x8` + `f32x4` bounds.
pub(crate) fn assign_exact_i16_f32(
    points: &[f32],
    centroids: &[f32],
    dims: usize,
) -> Option<Vec<u32>> {
    let q_pts = GlobalQuantized::from_f32_for_assign(points, centroids, dims)?;
    let n = q_pts.rows;
    let k = centroids.len() / dims;
    if n == 0 || k == 0 {
        return Some(Vec::new());
    }
    let mut q_cents = GlobalCentroids::empty_for(k, dims);
    if !q_cents.quantize_f32_into(&q_pts, centroids) {
        return None;
    }
    let kp = q_cents.k_pad;
    let mut out = vec![0u32; n];
    let mut lo_buf = vec![0.0f32; 2 * kp];
    let mut survivors = Vec::with_capacity(if k <= 32 { 0 } else { k });

    let mut i = 0usize;
    while i + 2 <= n {
        let min_hi = fill_bounds_2x4(&q_pts, [i, i + 1], &q_cents, &mut lo_buf);
        for (r, &mh) in min_hi.iter().enumerate() {
            let p_idx = i + r;
            let lo_row = &lo_buf[r * kp..(r + 1) * kp];
            if k <= 32 {
                let (mask, _) = extract_survivor_mask::<false>(lo_row, k, mh);
                if mask.count_ones() == 1 {
                    out[p_idx] = mask.trailing_zeros();
                } else {
                    let pr = &points[p_idx * dims..(p_idx + 1) * dims];
                    let mut bc = 0u32;
                    let mut bd2 = f32::INFINITY;
                    let mut m = mask;
                    while m != 0 {
                        let ci = m.trailing_zeros() as usize;
                        m &= m - 1;
                        let d2 = dist_sq_f32_fast(pr, &centroids[ci * dims..(ci + 1) * dims]);
                        if d2 < bd2 || (d2 == bd2 && (ci as u32) < bc) {
                            bd2 = d2;
                            bc = ci as u32;
                        }
                    }
                    out[p_idx] = bc;
                }
            } else {
                extract_survivors_vec::<false>(lo_row, k, mh, &mut survivors);
                if survivors.len() == 1 {
                    out[p_idx] = survivors[0] as u32;
                } else {
                    let pr = &points[p_idx * dims..(p_idx + 1) * dims];
                    let mut bc = survivors[0];
                    let mut bd2 = f32::INFINITY;
                    for &ci in &survivors {
                        let d2 = dist_sq_f32_fast(pr, &centroids[ci * dims..(ci + 1) * dims]);
                        if d2 < bd2 || (d2 == bd2 && ci < bc) {
                            bd2 = d2;
                            bc = ci;
                        }
                    }
                    out[p_idx] = bc as u32;
                }
            }
        }
        i += 2;
    }
    if i < n {
        let mh = fill_bounds_1x4(&q_pts, i, &q_cents, &mut lo_buf[..kp]);
        let lo_row = &lo_buf[..kp];
        if k <= 32 {
            let (mask, _) = extract_survivor_mask::<false>(lo_row, k, mh);
            if mask.count_ones() == 1 {
                out[i] = mask.trailing_zeros();
            } else {
                let pr = &points[i * dims..(i + 1) * dims];
                let mut bc = 0u32;
                let mut bd2 = f32::INFINITY;
                let mut m = mask;
                while m != 0 {
                    let ci = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let d2 = dist_sq_f32_fast(pr, &centroids[ci * dims..(ci + 1) * dims]);
                    if d2 < bd2 || (d2 == bd2 && (ci as u32) < bc) {
                        bd2 = d2;
                        bc = ci as u32;
                    }
                }
                out[i] = bc;
            }
        } else {
            extract_survivors_vec::<false>(lo_row, k, mh, &mut survivors);
            if survivors.len() == 1 {
                out[i] = survivors[0] as u32;
            } else {
                let pr = &points[i * dims..(i + 1) * dims];
                let mut bc = survivors[0];
                let mut bd2 = f32::INFINITY;
                for &ci in &survivors {
                    let d2 = dist_sq_f32_fast(pr, &centroids[ci * dims..(ci + 1) * dims]);
                    if d2 < bd2 || (d2 == bd2 && ci < bc) {
                        bd2 = d2;
                        bc = ci;
                    }
                }
                out[i] = bc as u32;
            }
        }
    }
    Some(out)
}

/// Exact nearest-centroid assignment for `f64` using pre-quantized centered `points`.
pub(crate) fn assign_exact_i16_f64_prequant(
    points: &[f64],
    q_pts: &GlobalQuantized,
    mean: Option<&[f64]>,
    centroids: &[f64],
    dims: usize,
) -> Option<Vec<u32>> {
    let n = q_pts.rows;
    let k = centroids.len().checked_div(dims)?;
    if n == 0 || k == 0 {
        return Some(Vec::new());
    }
    let mut q_cents = GlobalCentroids::empty_for(k, dims);
    if !q_cents.quantize_f64_into(q_pts, centroids, mean) {
        return None;
    }
    let kp = q_cents.k_pad;
    let mut out = vec![0u32; n];
    let mut lo_buf = vec![0.0f32; 2 * kp];
    let mut survivors = Vec::with_capacity(if k <= 32 { 0 } else { k });

    let mut i = 0usize;
    while i + 2 <= n {
        let min_hi = fill_bounds_2x4(q_pts, [i, i + 1], &q_cents, &mut lo_buf);
        for (r, &mh) in min_hi.iter().enumerate() {
            let p_idx = i + r;
            let lo_row = &lo_buf[r * kp..(r + 1) * kp];
            if k <= 32 {
                let (mask, _) = extract_survivor_mask::<false>(lo_row, k, mh);
                if mask.count_ones() == 1 {
                    out[p_idx] = mask.trailing_zeros();
                } else {
                    let pr = &points[p_idx * dims..(p_idx + 1) * dims];
                    let mut bc = 0u32;
                    let mut bd2 = f64::INFINITY;
                    let mut m = mask;
                    while m != 0 {
                        let ci = m.trailing_zeros() as usize;
                        m &= m - 1;
                        let d2 = dist_sq_pde_f64(pr, &centroids[ci * dims..(ci + 1) * dims], bd2);
                        if d2 < bd2 || (d2 == bd2 && (ci as u32) < bc) {
                            bd2 = d2;
                            bc = ci as u32;
                        }
                    }
                    out[p_idx] = bc;
                }
            } else {
                extract_survivors_vec::<false>(lo_row, k, mh, &mut survivors);
                if survivors.len() == 1 {
                    out[p_idx] = survivors[0] as u32;
                } else {
                    let pr = &points[p_idx * dims..(p_idx + 1) * dims];
                    let mut bc = survivors[0];
                    let mut bd2 = f64::INFINITY;
                    for &ci in &survivors {
                        let d2 = dist_sq_pde_f64(pr, &centroids[ci * dims..(ci + 1) * dims], bd2);
                        if d2 < bd2 || (d2 == bd2 && ci < bc) {
                            bd2 = d2;
                            bc = ci;
                        }
                    }
                    out[p_idx] = bc as u32;
                }
            }
        }
        i += 2;
    }
    if i < n {
        let mh = fill_bounds_1x4(q_pts, i, &q_cents, &mut lo_buf[..kp]);
        let lo_row = &lo_buf[..kp];
        if k <= 32 {
            let (mask, _) = extract_survivor_mask::<false>(lo_row, k, mh);
            if mask.count_ones() == 1 {
                out[i] = mask.trailing_zeros();
            } else {
                let pr = &points[i * dims..(i + 1) * dims];
                let mut bc = 0u32;
                let mut bd2 = f64::INFINITY;
                let mut m = mask;
                while m != 0 {
                    let ci = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let d2 = dist_sq_pde_f64(pr, &centroids[ci * dims..(ci + 1) * dims], bd2);
                    if d2 < bd2 || (d2 == bd2 && (ci as u32) < bc) {
                        bd2 = d2;
                        bc = ci as u32;
                    }
                }
                out[i] = bc;
            }
        } else {
            extract_survivors_vec::<false>(lo_row, k, mh, &mut survivors);
            if survivors.len() == 1 {
                out[i] = survivors[0] as u32;
            } else {
                let pr = &points[i * dims..(i + 1) * dims];
                let mut bc = survivors[0];
                let mut bd2 = f64::INFINITY;
                for &ci in &survivors {
                    let d2 = dist_sq_pde_f64(pr, &centroids[ci * dims..(ci + 1) * dims], bd2);
                    if d2 < bd2 || (d2 == bd2 && ci < bc) {
                        bd2 = d2;
                        bc = ci;
                    }
                }
                out[i] = bc as u32;
            }
        }
    }
    Some(out)
}

/// Exact nearest-centroid assignment for `f64` using global-scale `i16x8` + `f32x4` bounds.
pub(crate) fn assign_exact_i16_f64(
    points: &[f64],
    centroids: &[f64],
    dims: usize,
) -> Option<Vec<u32>> {
    let q_pts = GlobalQuantized::from_f64_for_assign(points, centroids, dims)?;
    assign_exact_i16_f64_prequant(points, &q_pts, None, centroids, dims)
}

/// Evaluates top-2 bounds for 2 `f32` points using global-scale `i16x8` + `f32x4` bounds.
/// Returns `([best_c; 2], [best_dist_ub; 2], [second_dist_lb; 2])` in original coordinate scale.
#[allow(clippy::too_many_arguments)]
pub(crate) fn top2_exact_i16_2x_f32(
    idxs: [usize; 2],
    data: &[f32],
    centroids: &[f32],
    dims: usize,
    k: usize,
    q_pts: &GlobalQuantized,
    q_cents: &GlobalCentroids,
    lo_buf: &mut [f32],
    survivors: &mut Vec<usize>,
) -> ([usize; 2], [f32; 2], [f32; 2]) {
    let kp = q_cents.k_pad;
    let s2 = q_pts.scale * q_pts.scale;
    let min_hi = fill_bounds_2x4(q_pts, idxs, q_cents, lo_buf);
    let mut out_c = [0usize; 2];
    let mut out_u = [0.0f32; 2];
    let mut out_l = [0.0f32; 2];
    for (r, &mh) in min_hi.iter().enumerate() {
        let p_idx = idxs[r];
        let p_ns_hi = f64::from(q_pts.norms_sq[p_idx]) * (1.0 + f64::from(REL_PAD));
        let p_ns_lo = f64::from(q_pts.norms_sq[p_idx]) * (1.0 - f64::from(REL_PAD));
        let lo_row = &lo_buf[r * kp..(r + 1) * kp];
        if k <= 32 {
            let (mask, min_pruned) = extract_survivor_mask::<true>(lo_row, k, mh);
            let pruned_d2 = if min_pruned.is_finite() {
                (p_ns_lo + f64::from(min_pruned)).max(0.0) * s2
            } else {
                f64::INFINITY
            };
            if mask.count_ones() == 1 {
                out_c[r] = mask.trailing_zeros() as usize;
                out_u[r] = ((p_ns_hi + f64::from(mh)).max(0.0) * s2).sqrt() as f32;
                out_l[r] = pruned_d2.sqrt() as f32;
            } else {
                let pr = &data[p_idx * dims..(p_idx + 1) * dims];
                let mut bc = 0usize;
                let mut bd2 = f32::INFINITY;
                let mut sd2 = f32::INFINITY;
                let mut m = mask;
                while m != 0 {
                    let ci = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let d2 = dist_sq_f32_fast(pr, &centroids[ci * dims..(ci + 1) * dims]);
                    if d2 < bd2 || (d2 == bd2 && ci < bc) {
                        sd2 = bd2;
                        bd2 = d2;
                        bc = ci;
                    } else if d2 < sd2 {
                        sd2 = d2;
                    }
                }
                out_c[r] = bc;
                out_u[r] = bd2.sqrt();
                out_l[r] = f64::from(sd2).min(pruned_d2).sqrt() as f32;
            }
        } else {
            let min_pruned = extract_survivors_vec::<true>(lo_row, k, mh, survivors);
            let pruned_d2 = if min_pruned.is_finite() {
                (p_ns_lo + f64::from(min_pruned)).max(0.0) * s2
            } else {
                f64::INFINITY
            };
            if survivors.len() == 1 {
                out_c[r] = survivors[0];
                out_u[r] = ((p_ns_hi + f64::from(mh)).max(0.0) * s2).sqrt() as f32;
                out_l[r] = pruned_d2.sqrt() as f32;
            } else {
                let pr = &data[p_idx * dims..(p_idx + 1) * dims];
                let mut bc = survivors[0];
                let mut bd2 = f32::INFINITY;
                let mut sd2 = f32::INFINITY;
                for &ci in survivors.iter() {
                    let d2 = dist_sq_f32_fast(pr, &centroids[ci * dims..(ci + 1) * dims]);
                    if d2 < bd2 || (d2 == bd2 && ci < bc) {
                        sd2 = bd2;
                        bd2 = d2;
                        bc = ci;
                    } else if d2 < sd2 {
                        sd2 = d2;
                    }
                }
                out_c[r] = bc;
                out_u[r] = bd2.sqrt();
                out_l[r] = f64::from(sd2).min(pruned_d2).sqrt() as f32;
            }
        }
    }
    (out_c, out_u, out_l)
}

/// Evaluates top-2 bounds for 1 `f32` point using global-scale `i16x8` + `f32x4` bounds.
#[allow(clippy::too_many_arguments)]
pub(crate) fn top2_exact_i16_1x_f32(
    p_idx: usize,
    data: &[f32],
    centroids: &[f32],
    dims: usize,
    k: usize,
    q_pts: &GlobalQuantized,
    q_cents: &GlobalCentroids,
    lo_buf: &mut [f32],
    survivors: &mut Vec<usize>,
) -> (usize, f32, f32) {
    let kp = q_cents.k_pad;
    let s2 = q_pts.scale * q_pts.scale;
    let mh = fill_bounds_1x4(q_pts, p_idx, q_cents, &mut lo_buf[..kp]);
    let p_ns_hi = f64::from(q_pts.norms_sq[p_idx]) * (1.0 + f64::from(REL_PAD));
    let p_ns_lo = f64::from(q_pts.norms_sq[p_idx]) * (1.0 - f64::from(REL_PAD));
    let lo_row = &lo_buf[..kp];
    if k <= 32 {
        let (mask, min_pruned) = extract_survivor_mask::<true>(lo_row, k, mh);
        let pruned_d2 = if min_pruned.is_finite() {
            (p_ns_lo + f64::from(min_pruned)).max(0.0) * s2
        } else {
            f64::INFINITY
        };
        if mask.count_ones() == 1 {
            return (
                mask.trailing_zeros() as usize,
                ((p_ns_hi + f64::from(mh)).max(0.0) * s2).sqrt() as f32,
                pruned_d2.sqrt() as f32,
            );
        }
        let pr = &data[p_idx * dims..(p_idx + 1) * dims];
        let mut bc = 0usize;
        let mut bd2 = f32::INFINITY;
        let mut sd2 = f32::INFINITY;
        let mut m = mask;
        while m != 0 {
            let ci = m.trailing_zeros() as usize;
            m &= m - 1;
            let d2 = dist_sq_f32_fast(pr, &centroids[ci * dims..(ci + 1) * dims]);
            if d2 < bd2 || (d2 == bd2 && ci < bc) {
                sd2 = bd2;
                bd2 = d2;
                bc = ci;
            } else if d2 < sd2 {
                sd2 = d2;
            }
        }
        (bc, bd2.sqrt(), f64::from(sd2).min(pruned_d2).sqrt() as f32)
    } else {
        let min_pruned = extract_survivors_vec::<true>(lo_row, k, mh, survivors);
        let pruned_d2 = if min_pruned.is_finite() {
            (p_ns_lo + f64::from(min_pruned)).max(0.0) * s2
        } else {
            f64::INFINITY
        };
        if survivors.len() == 1 {
            return (
                survivors[0],
                ((p_ns_hi + f64::from(mh)).max(0.0) * s2).sqrt() as f32,
                pruned_d2.sqrt() as f32,
            );
        }
        let pr = &data[p_idx * dims..(p_idx + 1) * dims];
        let mut bc = survivors[0];
        let mut bd2 = f32::INFINITY;
        let mut sd2 = f32::INFINITY;
        for &ci in survivors.iter() {
            let d2 = dist_sq_f32_fast(pr, &centroids[ci * dims..(ci + 1) * dims]);
            if d2 < bd2 || (d2 == bd2 && ci < bc) {
                sd2 = bd2;
                bd2 = d2;
                bc = ci;
            } else if d2 < sd2 {
                sd2 = d2;
            }
        }
        (bc, bd2.sqrt(), f64::from(sd2).min(pruned_d2).sqrt() as f32)
    }
}

/// Evaluates top-2 bounds for 2 `f64` points (used by `HamerlyOperator` Iter 0).
/// Returns `([best_c; 2], [best_dist_ub; 2], [second_dist_lb; 2], pruned_evals)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn top2_exact_i16_2x_f64(
    idxs: [usize; 2],
    data: &[f64],
    centroids: &[f64],
    dims: usize,
    k: usize,
    q_pts: &GlobalQuantized,
    q_cents: &GlobalCentroids,
    lo_buf: &mut [f32],
    survivors: &mut Vec<usize>,
) -> ([usize; 2], [f64; 2], [f64; 2], u64, u64) {
    let kp = q_cents.k_pad;
    let s2 = q_pts.scale * q_pts.scale;
    let min_hi = fill_bounds_2x4(q_pts, idxs, q_cents, lo_buf);
    let mut out_c = [0usize; 2];
    let mut out_u = [0.0f64; 2];
    let mut out_l = [0.0f64; 2];
    let mut full_evals = 0u64;
    let mut pruned_evals = 0u64;
    for (r, &mh) in min_hi.iter().enumerate() {
        let p_idx = idxs[r];
        let p_ns_hi = f64::from(q_pts.norms_sq[p_idx]) * (1.0 + f64::from(REL_PAD));
        let p_ns_lo = f64::from(q_pts.norms_sq[p_idx]) * (1.0 - f64::from(REL_PAD));
        let lo_row = &lo_buf[r * kp..(r + 1) * kp];
        if k <= 32 {
            let (mask, min_pruned) = extract_survivor_mask::<true>(lo_row, k, mh);
            let cnt = mask.count_ones() as usize;
            pruned_evals += (k - cnt) as u64;
            let pruned_d2 = if min_pruned.is_finite() {
                (p_ns_lo + f64::from(min_pruned)).max(0.0) * s2
            } else {
                f64::INFINITY
            };
            if cnt == 1 {
                out_c[r] = mask.trailing_zeros() as usize;
                out_u[r] = ((p_ns_hi + f64::from(mh)).max(0.0) * s2).sqrt();
                out_l[r] = pruned_d2.sqrt();
            } else {
                let pr = &data[p_idx * dims..(p_idx + 1) * dims];
                let mut bc = 0usize;
                let mut bd2 = f64::INFINITY;
                let mut sd2 = f64::INFINITY;
                let mut m = mask;
                while m != 0 {
                    let ci = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let d2 = dist_sq_pde_f64(pr, &centroids[ci * dims..(ci + 1) * dims], sd2);
                    if d2 < bd2 || (d2 == bd2 && ci < bc) {
                        sd2 = bd2;
                        bd2 = d2;
                        bc = ci;
                    } else if d2 < sd2 {
                        sd2 = d2;
                    }
                }
                full_evals += cnt as u64;
                out_c[r] = bc;
                out_u[r] = bd2.sqrt();
                out_l[r] = sd2.min(pruned_d2).sqrt();
            }
        } else {
            let min_pruned = extract_survivors_vec::<true>(lo_row, k, mh, survivors);
            let cnt = survivors.len();
            pruned_evals += (k - cnt) as u64;
            let pruned_d2 = if min_pruned.is_finite() {
                (p_ns_lo + f64::from(min_pruned)).max(0.0) * s2
            } else {
                f64::INFINITY
            };
            if cnt == 1 {
                out_c[r] = survivors[0];
                out_u[r] = ((p_ns_hi + f64::from(mh)).max(0.0) * s2).sqrt();
                out_l[r] = pruned_d2.sqrt();
            } else {
                let pr = &data[p_idx * dims..(p_idx + 1) * dims];
                let mut bc = survivors[0];
                let mut bd2 = f64::INFINITY;
                let mut sd2 = f64::INFINITY;
                for &ci in survivors.iter() {
                    let d2 = dist_sq_pde_f64(pr, &centroids[ci * dims..(ci + 1) * dims], sd2);
                    if d2 < bd2 || (d2 == bd2 && ci < bc) {
                        sd2 = bd2;
                        bd2 = d2;
                        bc = ci;
                    } else if d2 < sd2 {
                        sd2 = d2;
                    }
                }
                full_evals += cnt as u64;
                out_c[r] = bc;
                out_u[r] = bd2.sqrt();
                out_l[r] = sd2.min(pruned_d2).sqrt();
            }
        }
    }
    (out_c, out_u, out_l, full_evals, pruned_evals)
}
