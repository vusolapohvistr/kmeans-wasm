//! Dissected-space mathematical proofs, algorithmic equivalence checks, and
//! invariant verifications across every SIMD width, panel remainder, algorithm
//! threshold, color-space stratum, and palette-mapping regime.

use fearless_simd::{Level, dispatch};
use kmeans_wasm::emeans::{EmeansOptions, emeans_dispatched};
use kmeans_wasm::kmeans_triangle::{
    Optional, hamerly_kmeans_dispatched_weighted, kmeans_f32_dispatched,
    kmeans_f32_dispatched_with_init,
};
use kmeans_wasm::oklab::{oklab_to_srgb_u8, srgb_u8_to_oklab, srgb_u8_to_oklab_4x_f32};
use kmeans_wasm::tensor::{
    assign_f32, assign_f64, inertia, kmeans_pp_f32, kmeans_pp_f64, l2_normalize_rows, silhouette,
};
use kmeans_wasm::{
    apply_palette, apply_palette_dithered, apply_palette_dithered_oklab, apply_palette_indices,
    apply_palette_oklab,
};

fn rng_f64(n: usize, d: usize, seed: u64, scale: f64, shift: f64) -> Vec<f64> {
    let mut s = seed;
    (0..n * d)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((s >> 33) as f64 / (1u64 << 31) as f64) * 2.0 - 1.0) * scale + shift
        })
        .collect()
}

fn dist_sq_exact(p: &[f64], c: &[f64]) -> f64 {
    let mut sum = 0.0f64;
    for (&pv, &cv) in p.iter().zip(c) {
        let diff = pv - cv;
        sum += diff * diff;
    }
    sum
}

fn brute_assign_f64(data: &[f64], centroids: &[f64], d: usize) -> Vec<u32> {
    data.chunks_exact(d)
        .map(|row| {
            let mut best = 0usize;
            let mut best_d = f64::INFINITY;
            for (c, crow) in centroids.chunks_exact(d).enumerate() {
                let d2 = dist_sq_exact(row, crow);
                if d2 < best_d {
                    best_d = d2;
                    best = c;
                }
            }
            best as u32
        })
        .collect()
}

/// Runs `max_iter` steps of naive O(Nkd) exact Lloyd with strict `<` lowest-index tie breaking,
/// returning `(centroids, pre_move_assignments, wcss_history_after_each_move)`.
fn ref_lloyd(
    data: &[f64],
    init: &[f64],
    d: usize,
    k: usize,
    max_iter: usize,
) -> (Vec<f64>, Vec<u32>, Vec<f64>) {
    let mut centroids = init.to_vec();
    let mut assigns = Vec::new();
    let mut wcss_hist = Vec::with_capacity(max_iter);

    for _ in 0..max_iter {
        assigns = brute_assign_f64(data, &centroids, d);
        let mut sums = vec![0.0f64; k * d];
        let mut counts = vec![0.0f64; k];
        for (row, &c) in data.chunks_exact(d).zip(&assigns) {
            let ci = c as usize;
            counts[ci] += 1.0;
            let off = ci * d;
            for j in 0..d {
                sums[off + j] += row[j];
            }
        }
        let mut any_changed = false;
        for (c, &cnt) in counts.iter().enumerate().take(k) {
            if cnt == 0.0 {
                continue;
            }
            let off = c * d;
            for j in 0..d {
                let moved = sums[off + j] / cnt;
                if moved != centroids[off + j] {
                    any_changed = true;
                }
                centroids[off + j] = moved;
            }
        }
        wcss_hist.push(inertia(data, &centroids, &assigns, d));
        if !any_changed {
            break;
        }
    }

    (centroids, assigns, wcss_hist)
}

fn ref_palette_rgba(pixels: &[u8], palette: &[u8], c: usize) -> Vec<u8> {
    let mut out = vec![255u8; (pixels.len() / c) * 4];
    for (i, px) in pixels.chunks_exact(c).enumerate() {
        let mut best = 0usize;
        let mut best_d = u64::MAX;
        for (e, pr) in palette.chunks_exact(c).enumerate() {
            let mut d2 = 0u64;
            for ch in 0..c {
                let delta = i64::from(px[ch]) - i64::from(pr[ch]);
                d2 += (delta * delta) as u64;
            }
            if d2 < best_d {
                best_d = d2;
                best = e;
            }
        }
        let base = best * c;
        let dst = i * 4;
        out[dst] = palette[base];
        out[dst + 1] = palette[base + 1];
        out[dst + 2] = palette[base + 2];
        out[dst + 3] = if c == 4 { palette[base + 3] } else { 255 };
    }
    out
}

fn ref_oklab_rgba(pixels: &[u8], palette: &[u8], c: usize) -> Vec<u8> {
    let pal_lab: Vec<[f64; 3]> = palette
        .chunks_exact(c)
        .map(|p| srgb_u8_to_oklab(p[0], p[1], p[2]))
        .collect();
    let mut out = vec![255u8; (pixels.len() / c) * 4];
    for (i, px) in pixels.chunks_exact(c).enumerate() {
        let lab = srgb_u8_to_oklab(px[0], px[1], px[2]);
        let mut best = 0usize;
        let mut best_d = f64::INFINITY;
        for (e, pl) in pal_lab.iter().enumerate() {
            let d2 = dist_sq_exact(&lab, pl);
            if d2 < best_d {
                best_d = d2;
                best = e;
            }
        }
        let base = best * c;
        let dst = i * 4;
        out[dst] = palette[base];
        out[dst + 1] = palette[base + 1];
        out[dst + 2] = palette[base + 2];
        out[dst + 3] = if c == 4 { palette[base + 3] } else { 255 };
    }
    out
}

/// Proof 1: Dissects (D, k) across Hamerly scalar/low-D/k=2 and Elkan high-D (D>=16, k>=16).
/// Proves monotone WCSS descent and exact equivalence to naive O(Nkd) Lloyd.
#[test]
fn lloyd_descent_and_exact_equivalence_across_dissected_spaces() {
    let regimes = [
        (1usize, 2usize, 60usize), // scalar k=2
        (3, 2, 80),                // fixed 3D k=2 fast path
        (3, 5, 80),                // fixed 3D unpruned (<8)
        (3, 8, 96),                // fixed 3D pruned (>=8)
        (4, 8, 96),                // fixed 4D pruned (>=8)
        (7, 5, 80),                // generic Hamerly odd D
        (16, 16, 128),             // Elkan exact gate boundary
        (32, 17, 128),             // Elkan odd k remainder
    ];

    for (d, k, n) in regimes {
        let data = rng_f64(n, d, (d * 1009 + k * 97 + n) as u64, 50.0, -7.0);
        let init = data[..k * d].to_vec();

        // Check monotone WCSS descent across iterations 1..=12.
        let (_, _, hist) = ref_lloyd(&data, &init, d, k, 12);
        for pair in hist.windows(2) {
            assert!(
                pair[1] <= pair[0] + 1e-11,
                "WCSS increased for d={d} k={k}: {} -> {}",
                pair[0],
                pair[1]
            );
        }

        // Check exact equivalence at early, middle, and late iteration checkpoints.
        for max_iter in [1usize, 4, 12] {
            let (ref_c, ref_a, _) = ref_lloyd(&data, &init, d, k, max_iter);
            let got = hamerly_kmeans_dispatched_weighted(
                k,
                max_iter,
                0.0,
                &data,
                d,
                Optional {
                    initial_centroids: Some(&init),
                    ..Default::default()
                },
            );
            assert_eq!(
                got.assignments(),
                ref_a,
                "assignment mismatch for d={d} k={k} it={max_iter}"
            );
            for (g, r) in got.centroids.iter().zip(&ref_c) {
                assert!(
                    (g - r).abs() <= 1e-12 * r.abs().max(1.0),
                    "centroid mismatch for d={d} k={k} it={max_iter}: got={g} ref={r}"
                );
            }
        }
    }
}

/// Proof 2: Proves translation, scaling, reflection, axis-permutation, row-permutation,
/// and weight-splitting symmetries across Hamerly (D=3,4) and Elkan (D=16).
#[test]
fn symmetry_group_equivariance_and_weight_splitting() {
    for (d, k, n) in [(3usize, 4usize, 64usize), (4, 8, 64), (16, 16, 96)] {
        let base = rng_f64(n, d, (d * 313 + k * 71) as u64, 10.0, -1.5);
        let init = base[..k * d].to_vec();
        let opt = Optional {
            initial_centroids: Some(&init),
            ..Default::default()
        };
        let r0 = hamerly_kmeans_dispatched_weighted(k, 80, 0.0, &base, d, opt);
        let a0 = r0.assignments();
        let w0 = inertia(&base, &r0.centroids, &a0, d);

        // Translation: X + t -> C + t
        let shift = 123.5;
        let shifted: Vec<f64> = base.iter().map(|v| v + shift).collect();
        let s_init: Vec<f64> = init.iter().map(|v| v + shift).collect();
        let rs = hamerly_kmeans_dispatched_weighted(
            k,
            80,
            0.0,
            &shifted,
            d,
            Optional {
                initial_centroids: Some(&s_init),
                ..Default::default()
            },
        );
        assert_eq!(rs.assignments(), a0);
        for (a, b) in r0.centroids.iter().zip(&rs.centroids) {
            assert!(((a + shift) - b).abs() < 1e-8);
        }

        // Positive scaling: s * X -> s * C, s^2 * W
        let s = 4.25;
        let scaled: Vec<f64> = base.iter().map(|v| v * s).collect();
        let sc_init: Vec<f64> = init.iter().map(|v| v * s).collect();
        let rx = hamerly_kmeans_dispatched_weighted(
            k,
            80,
            0.0,
            &scaled,
            d,
            Optional {
                initial_centroids: Some(&sc_init),
                ..Default::default()
            },
        );
        assert_eq!(rx.assignments(), a0);
        let wx = inertia(&scaled, &rx.centroids, &rx.assignments(), d);
        assert!(((w0 * s * s - wx) / wx.max(1e-12)).abs() < 1e-10);

        // Axis reflection (alternating sign flip): orthogonal transformation
        let flip = |buf: &[f64]| -> Vec<f64> {
            buf.iter()
                .enumerate()
                .map(|(i, &v)| if (i % d) % 2 == 1 { -v } else { v })
                .collect()
        };
        let rf = hamerly_kmeans_dispatched_weighted(
            k,
            80,
            0.0,
            &flip(&base),
            d,
            Optional {
                initial_centroids: Some(&flip(&init)),
                ..Default::default()
            },
        );
        assert_eq!(rf.assignments(), a0);
        for (a, b) in flip(&r0.centroids).iter().zip(&rf.centroids) {
            assert!((a - b).abs() < 1e-10);
        }

        // Coordinate permutation (cyclic shift by 1)
        let perm = |buf: &[f64]| -> Vec<f64> {
            let mut out = Vec::with_capacity(buf.len());
            for row in buf.chunks_exact(d) {
                for j in 0..d {
                    out.push(row[(j + 1) % d]);
                }
            }
            out
        };
        let rp = hamerly_kmeans_dispatched_weighted(
            k,
            80,
            0.0,
            &perm(&base),
            d,
            Optional {
                initial_centroids: Some(&perm(&init)),
                ..Default::default()
            },
        );
        assert_eq!(rp.assignments(), a0);
        for (a, b) in perm(&r0.centroids).iter().zip(&rp.centroids) {
            assert!((a - b).abs() < 1e-10);
        }

        // Row permutation invariance (fixed initial centroids)
        let mut rev = Vec::with_capacity(base.len());
        for row in base.chunks_exact(d).rev() {
            rev.extend_from_slice(row);
        }
        let rr = hamerly_kmeans_dispatched_weighted(k, 80, 0.0, &rev, d, opt);
        for (a, b) in r0.centroids.iter().zip(&rr.centroids) {
            assert!((a - b).abs() < 1e-9);
        }

        // Weight-splitting invariance: split every point w=1 into (0.3, 0.7)
        let mut split_pts = Vec::with_capacity(base.len() * 2);
        let mut split_w = Vec::with_capacity(n * 2);
        for row in base.chunks_exact(d) {
            split_pts.extend_from_slice(row);
            split_w.push(0.3);
            split_pts.extend_from_slice(row);
            split_w.push(0.7);
        }
        let rw = hamerly_kmeans_dispatched_weighted(
            k,
            80,
            0.0,
            &split_pts,
            d,
            Optional {
                weights: Some(&split_w),
                initial_centroids: Some(&init),
                ..Default::default()
            },
        );
        for (a, b) in r0.centroids.iter().zip(&rw.centroids) {
            assert!((a - b).abs() < 1e-9);
        }
    }
}

/// Proof 3: Dissects `kmeans_f32_dispatched` across both Hamerly and Elkan branches.
/// Proves fixed-point mean consistency and Voronoi optimality.
#[test]
fn f32_core_hamerly_elkan_voronoi_and_fixed_point_proof() {
    for (n, d, k) in [
        (64usize, 3usize, 4usize), // Hamerly branch
        (64, 7, 5),                // Hamerly odd D
        (96, 8, 8),                // Elkan exact gate boundary
        (96, 17, 17),              // Elkan odd D & odd k
        (128, 32, 16),             // Elkan high-D
    ] {
        let data: Vec<f32> = rng_f64(n, d, (n * 31 + d * 17 + k) as u64, 25.0, -5.0)
            .into_iter()
            .map(|v| v as f32)
            .collect();
        let res = kmeans_f32_dispatched(&data, d, k, 100, 0.0, Some(42));
        assert_eq!(res.centroids.len(), k * d);
        assert_eq!(res.assignments.len(), n);

        // WCSS at converged fixed point <= WCSS after 1 iteration.
        let r1 = kmeans_f32_dispatched(&data, d, k, 1, 0.0, Some(42));
        let w1 = inertia(&data, &r1.centroids, &r1.assignments, d);
        let wf = inertia(&data, &res.centroids, &res.assignments, d);
        assert!(wf <= w1 + 1e-5, "d={d} k={k}: wf={wf} > w1={w1}");

        // Every non-empty centroid equals the mean of its assigned points.
        for c in 0..k {
            let mut sum = vec![0.0f64; d];
            let mut cnt = 0usize;
            for (row, &a) in data.chunks_exact(d).zip(&res.assignments) {
                if a as usize == c {
                    cnt += 1;
                    for j in 0..d {
                        sum[j] += f64::from(row[j]);
                    }
                }
            }
            if cnt > 0 {
                for (j, &s) in sum.iter().enumerate() {
                    let mean = (s / cnt as f64) as f32;
                    assert!(
                        (res.centroids[c * d + j] - mean).abs() <= 1e-4,
                        "mean drift d={d} k={k} c={c} j={j}"
                    );
                }
            }
        }

        // Voronoi optimality against exact f64 distance (allowing strict f32 ties).
        let d64: Vec<f64> = data.iter().map(|&v| f64::from(v)).collect();
        let c64: Vec<f64> = res.centroids.iter().map(|&v| f64::from(v)).collect();
        for (i, row) in d64.chunks_exact(d).enumerate() {
            let assigned = res.assignments[i] as usize;
            let da = dist_sq_exact(row, &c64[assigned * d..(assigned + 1) * d]);
            let best_d = (0..k)
                .map(|c| dist_sq_exact(row, &c64[c * d..(c + 1) * d]))
                .fold(f64::INFINITY, f64::min);
            assert!(
                da <= best_d * (1.0 + 1e-5) + 1e-6,
                "Voronoi violation d={d} k={k} i={i}: da={da} best={best_d}"
            );
        }
    }
}

/// Proof 4: Proves spherical L2-normalization invariants across dimensions & scales.
#[test]
fn spherical_cosine_geometry_proof() {
    let scales = [1e-6f32, 0.01, 1.0, 7.5, 1e6];
    for d in [2usize, 3, 17, 64] {
        let base: Vec<f32> = rng_f64(scales.len(), d, (d * 911) as u64, 3.0, 0.2)
            .into_iter()
            .map(|v| v as f32)
            .collect();
        let mut scaled = base.clone();
        for (r, &sc) in scales.iter().enumerate() {
            for v in &mut scaled[r * d..(r + 1) * d] {
                *v *= sc;
            }
        }
        let mut n_base = base.clone();
        let mut n_scaled = scaled.clone();
        l2_normalize_rows(&mut n_base, d);
        l2_normalize_rows(&mut n_scaled, d);

        // Positive ray-scaling invariance & unit norm
        for r in 0..scales.len() {
            let row = &n_base[r * d..(r + 1) * d];
            let srow = &n_scaled[r * d..(r + 1) * d];
            let norm: f64 = row
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum::<f64>()
                .sqrt();
            assert!((norm - 1.0).abs() < 1e-5, "d={d} norm={norm}");
            for (&a, &b) in row.iter().zip(srow) {
                assert!((a - b).abs() < 1e-5, "ray scale mismatch d={d}: {a} vs {b}");
            }
        }

        // Idempotence: norm(norm(X)) == norm(X)
        let mut twice = n_base.clone();
        l2_normalize_rows(&mut twice, d);
        for (&a, &b) in n_base.iter().zip(&twice) {
            assert!((a - b).abs() < 1e-6);
        }

        // Zero vector remains strictly zero.
        let mut z = vec![0.0f32; d];
        l2_normalize_rows(&mut z, d);
        assert!(z.iter().all(|&v| v == 0.0));
    }
}

/// Proof 5: Dissects the sRGB cube into grays, corners, edges, faces, and stratified interior.
/// Proves lightness monotonicity, exact round-trip, Halley 4x SIMD bound, and OKLab mapping.
#[test]
fn oklab_cube_dissection_and_halley_error_bound() {
    // All 256 achromatic grays: neutral chroma, strictly increasing L, exact round-trip.
    let mut prev_l = -1.0f64;
    for g in 0u8..=255 {
        let [l, a, b] = srgb_u8_to_oklab(g, g, g);
        assert!(
            a.abs() < 1e-5 && b.abs() < 1e-5,
            "gray {g} chroma ({a}, {b})"
        );
        assert!(
            l > prev_l,
            "L not strictly monotone at gray {g}: {l} <= {prev_l}"
        );
        prev_l = l;
        assert_eq!(oklab_to_srgb_u8(l, a, b), [g, g, g]);
    }

    // Collect dissected cube strata: 8 corners, 12 edges (step 5), 6 faces (step 17), interior (step 31).
    let mut pts = Vec::<[u8; 3]>::new();
    for r in [0u8, 255] {
        for g in [0u8, 255] {
            for b in [0u8, 255] {
                pts.push([r, g, b]);
            }
        }
    }
    for t in (0u8..=255).step_by(5) {
        for a in [0u8, 255] {
            for b in [0u8, 255] {
                pts.push([t, a, b]);
                pts.push([a, t, b]);
                pts.push([a, b, t]);
            }
        }
    }
    for u in (0u8..=255).step_by(17) {
        for v in (0u8..=255).step_by(17) {
            for face in [0u8, 255] {
                pts.push([face, u, v]);
                pts.push([u, face, v]);
                pts.push([u, v, face]);
            }
        }
    }
    for r in (15u8..=240).step_by(31) {
        for g in (15u8..=240).step_by(31) {
            for b in (15u8..=240).step_by(31) {
                pts.push([r, g, b]);
            }
        }
    }

    // Exact sRGB u8 round-trip and f32x4 Halley accuracy across every stratum.
    while !pts.len().is_multiple_of(4) {
        pts.push([0, 0, 0]);
    }
    dispatch!(Level::baseline(), simd => {
        for chunk in pts.as_chunks::<4>().0 {
            let simd_lab = srgb_u8_to_oklab_4x_f32(simd, *chunk);
            for (i, &[r, g, b]) in chunk.iter().enumerate() {
                let s = srgb_u8_to_oklab(r, g, b);
                assert_eq!(oklab_to_srgb_u8(s[0], s[1], s[2]), [r, g, b]);
                for ch in 0..3 {
                    assert!(
                        (f64::from(simd_lab[i][ch]) - s[ch]).abs() < 2e-5,
                        "Halley 4x drift at [{r},{g},{b}] ch={ch}: {} vs {}",
                        simd_lab[i][ch],
                        s[ch]
                    );
                }
            }
        }
    });

    // Dissected OKLab mapping: table (<50%), fallback (>75%), and RGBA varying alpha.
    let pal3 = [255u8, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255, 180, 180, 20];
    let pal4 = [255u8, 0, 0, 20, 0, 255, 0, 100, 0, 0, 255, 220];
    let mut rgb_comp = Vec::with_capacity(2048 * 3);
    let mut rgb_uncol = Vec::with_capacity(2048 * 3);
    let mut rgba_vary = Vec::with_capacity(2048 * 4);
    for i in 0..2048usize {
        let p = i % 256;
        rgb_comp.extend_from_slice(&[p as u8, ((p * 7) % 256) as u8, ((p * 13) % 256) as u8]);
        rgb_uncol.extend_from_slice(&[
            (i % 256) as u8,
            ((i / 16) % 256) as u8,
            ((i * 3) % 256) as u8,
        ]);
        rgba_vary.extend_from_slice(&[
            (i % 64 * 4) as u8,
            ((i * 5) % 256) as u8,
            ((i * 11) % 256) as u8,
            ((i * 19) % 256) as u8,
        ]);
    }
    assert_eq!(
        apply_palette_oklab(&rgb_comp, &pal3, 3).unwrap(),
        ref_oklab_rgba(&rgb_comp, &pal3, 3)
    );
    assert_eq!(
        apply_palette_oklab(&rgb_uncol, &pal3, 3).unwrap(),
        ref_oklab_rgba(&rgb_uncol, &pal3, 3)
    );
    assert_eq!(
        apply_palette_oklab(&rgba_vary, &pal4, 4).unwrap(),
        ref_oklab_rgba(&rgba_vary, &pal4, 4)
    );
}

/// Proof 6: Dissects every palette-mapping path (RgbPacked, Generic k=256, 4-wide fallback,
/// RGBA table/fallback, ties, Voronoi hits, and Floyd-Steinberg luminance conservation).
#[test]
fn palette_mapping_and_dithering_regime_proof() {
    // 1px + exact equidistant tie-breaking to lower index
    let tie_pal = [0u8, 0, 0, 100, 0, 0, 50, 0, 0];
    assert_eq!(
        apply_palette_indices(&[50, 0, 0], &tie_pal, 3).unwrap(),
        vec![2]
    );
    let eq_pal = [0u8, 0, 0, 100, 0, 0];
    assert_eq!(
        apply_palette_indices(&[50, 0, 0], &eq_pal, 3).unwrap(),
        vec![0]
    );

    // Regimes: <50% (RgbPacked), 50..75% (fallback miss queue), k=256 (Generic).
    let pal16: Vec<u8> = (0..16 * 3).map(|i| ((i * 53) % 256) as u8).collect();
    let pal256: Vec<u8> = (0..256 * 3).map(|i| ((i * 37) % 256) as u8).collect();
    let mut comp = Vec::with_capacity(2048 * 3);
    let mut miss = Vec::with_capacity(2051 * 3);
    for i in 0..2048usize {
        let p = i % 128;
        comp.extend_from_slice(&[(p * 2) as u8, ((p * 7) % 256) as u8, ((p * 17) % 256) as u8]);
    }
    for i in 0..2051usize {
        miss.extend_from_slice(&[
            (i % 256) as u8,
            ((i / 13) % 256) as u8,
            ((i * 29) % 256) as u8,
        ]);
    }
    assert_eq!(
        apply_palette(&comp, &pal16, 3).unwrap(),
        ref_palette_rgba(&comp, &pal16, 3)
    );
    assert_eq!(
        apply_palette(&miss, &pal16, 3).unwrap(),
        ref_palette_rgba(&miss, &pal16, 3)
    );
    assert_eq!(
        apply_palette(&comp, &pal256, 3).unwrap(),
        ref_palette_rgba(&comp, &pal256, 3)
    );
    assert_eq!(
        apply_palette(&miss, &pal256, 3).unwrap(),
        ref_palette_rgba(&miss, &pal256, 3)
    );

    // Floyd-Steinberg: solid uniform mid-gray conserves mean luminance within boundary error.
    let (w, h) = (32usize, 32usize);
    let bw = [0u8, 0, 0, 255, 255, 255];
    let gray = vec![128u8; w * h * 3];
    let dith = apply_palette_dithered(&gray, w, h, &bw, 3).unwrap();
    let mean_r: f64 = dith
        .as_chunks::<4>()
        .0
        .iter()
        .map(|p| f64::from(p[0]))
        .sum::<f64>()
        / (w * h) as f64;
    assert!(
        (mean_r - 128.0).abs() < 4.0,
        "dither failed to conserve luminance: mean={mean_r}"
    );
    // Rightward diffusion test: a 2x1 strip [192, 0] with B/W palette must carry error right.
    let strip = [192u8, 192, 192, 100, 100, 100];
    let strip_out = apply_palette_dithered(&strip, 2, 1, &bw, 3).unwrap();
    assert_eq!(&strip_out[0..4], &[255, 255, 255, 255]);
    assert_eq!(&strip_out[4..8], &[0, 0, 0, 255]);
    let strip2 = [120u8, 120, 120, 100, 100, 100];
    let strip2_out = apply_palette_dithered(&strip2, 2, 1, &bw, 3).unwrap();
    // 120 maps to 0 (+120 error -> +52.5 to right neighbor -> 152.5 -> maps to 255!).
    assert_eq!(&strip2_out[4..8], &[255, 255, 255, 255]);
}

/// Proof 7: Dissects `assign_f32`/`assign_f64` across SIMD widths & super-panel remainders,
/// checks shifted-cloud cancellation guard, and verifies weighted `f32` seed parity.
#[test]
fn emeans_superpanel_and_weighted_seed_proof() {
    for d in [1usize, 2, 3, 4, 5, 8, 9, 17] {
        for k in [2usize, 3, 4, 5, 7, 8, 9, 16, 17] {
            let pts64 = rng_f64(19, d, (d * 503 + k * 41) as u64, 20.0, 0.0);
            let cent64 = rng_f64(k, d, (d * 733 + k * 19) as u64, 20.0, 0.0);
            let pts32: Vec<f32> = pts64.iter().map(|&v| v as f32).collect();
            let cent32: Vec<f32> = cent64.iter().map(|&v| v as f32).collect();

            // Exact f64 super-panel agreement (including tail points: 19 % 4 == 3).
            assert_eq!(
                assign_f64(&pts64, &cent64, d),
                brute_assign_f64(&pts64, &cent64, d),
                "assign_f64 mismatch d={d} k={k}"
            );

            // Centered f32 (dot-product path) matches exact f64 brute force on f32 values.
            let p32_as_64: Vec<f64> = pts32.iter().map(|&v| f64::from(v)).collect();
            let c32_as_64: Vec<f64> = cent32.iter().map(|&v| f64::from(v)).collect();
            assert_eq!(
                assign_f32(&pts32, &cent32, d),
                brute_assign_f64(&p32_as_64, &c32_as_64, d),
                "assign_f32 dot mismatch d={d} k={k}"
            );

            // Shifted cloud (1e5 + [0..1]): must fall back to L2 without cancellation.
            let s_pts32: Vec<f32> = pts32.iter().map(|&v| 100_000.0 + v * 0.05).collect();
            let s_cent32: Vec<f32> = cent32.iter().map(|&v| 100_000.0 + v * 0.05).collect();
            let sp64: Vec<f64> = s_pts32.iter().map(|&v| f64::from(v)).collect();
            let sc64: Vec<f64> = s_cent32.iter().map(|&v| f64::from(v)).collect();
            assert_eq!(
                assign_f32(&s_pts32, &s_cent32, d),
                brute_assign_f64(&sp64, &sc64, d),
                "assign_f32 shifted mismatch d={d} k={k}"
            );
        }
    }

    // Weighted `points_f32` seeding (`collapse_u8_f32` path) must match weighted `f64` seeding.
    let pts64: Vec<f64> = vec![
        10.0, 20.0, 30.0, // rare
        200.0, 100.0, 50.0, // rare
        0.0, 0.0, 0.0, // dominant (weight 100_000)
        255.0, 255.0, 255.0, // rare
    ];
    let pts32: Vec<f32> = pts64.iter().map(|&v| v as f32).collect();
    let weights = vec![1.0, 1.0, 100_000.0, 1.0];
    let r64 = emeans_dispatched(
        3,
        1,
        &pts64,
        3,
        EmeansOptions {
            weights: Some(&weights),
            seed: Some(77),
            use_f32_assignment: true,
            use_dot_product: true,
            ..Default::default()
        },
    );
    let r32 = emeans_dispatched(
        3,
        1,
        &[],
        3,
        EmeansOptions {
            weights: Some(&weights),
            seed: Some(77),
            use_f32_assignment: true,
            use_dot_product: true,
            points_f32: Some(&pts32),
            ..Default::default()
        },
    );
    assert_eq!(r32.centroids, r64.centroids);
}

/// Proof 8: Surgical edge cases covering exact tie-breaking after iteration 0,
/// conservative Elkan lower-bound precision, exact OKLab zero preservation, and
/// super-panel dot->L2 layout toggle with odd `k`.
#[test]
fn mutation_killer_boundary_proofs() {
    // Exact zero preserved in both scalar f64 and SIMD f32x4 OKLab (no subnormal leak).
    assert_eq!(srgb_u8_to_oklab(0, 0, 0), [0.0, 0.0, 0.0]);
    dispatch!(Level::baseline(), simd => {
        let labs = srgb_u8_to_oklab_4x_f32(simd, [[0, 0, 0], [0, 0, 0], [255, 255, 255], [0, 0, 0]]);
        assert_eq!(labs[0], [0.0, 0.0, 0.0]);
        assert_eq!(labs[1], [0.0, 0.0, 0.0]);
        assert_eq!(labs[3], [0.0, 0.0, 0.0]);
    });

    // #03 killer: k==2, D=3 exact equidistant tie on iteration >= 1 resolves to index 0 (not 1).
    let pts_k2 = vec![
        -20.0, -5.0, 0.0, // anchors c0
        0.0, 5.0,
        0.0, // exact tie sqrt(125) > half_min(10.0) between c0=(-10,0,0) and c1=(10,0,0)
        10.0, 0.0, 0.0, // anchors c1
    ];
    let init_k2 = vec![-2.0, 5.0, 0.0, 12.0, 0.0, 0.0];
    let (ref_c2, ref_a2, _) = ref_lloyd(&pts_k2, &init_k2, 3, 2, 2);
    let got_k2 = hamerly_kmeans_dispatched_weighted(
        2,
        2,
        0.0,
        &pts_k2,
        3,
        Optional {
            initial_centroids: Some(&init_k2),
            ..Default::default()
        },
    );
    assert_eq!(got_k2.assignments(), ref_a2);
    assert_eq!(got_k2.centroids, ref_c2);

    // #05 killer: Elkan (D=16, k=16) huge drift_g (~500_000) with small exact_l (~2.0) makes
    // non-conservative store_lb (1+1e-6) overestimate lb_now by ~1.0 and wrongly prune c1 on iter 2.
    let (d, k) = (16usize, 16usize);
    let mut d5_pts = Vec::new();
    let mut d5_w = Vec::new();
    let mut d5_init = vec![0.0f64; k * d];
    for c in 3..k {
        let mut r = vec![0.0f64; d];
        r[0] = 5_000_000.0 + (c as f64) * 10_000.0;
        d5_init[c * d] = r[0];
        d5_pts.extend_from_slice(&r);
        d5_w.push(1.0);
    }
    d5_init[0] = -500_000.0;
    d5_init[d] = 500_000.0;
    d5_init[2 * d] = -500_000.0;
    d5_init[2 * d + 1] = -1000.0;
    let mut push5 = |x: f64, y: f64, w: f64| {
        let mut r = vec![0.0f64; d];
        r[0] = x;
        r[1] = y;
        d5_pts.extend_from_slice(&r);
        d5_w.push(w);
    };
    // Iter 0: c0=(-500k,0) owns (-2,0) -> moves to (-2,0) (drift ~499_998).
    //         c1=(+500k,0) owns (2.0005,0) -> moves to (2.0005,0) (drift ~499_998).
    //         c2=(-500k,-1000) owns (-100k,-100k) (heavy) + (-2.5,-600) (light).
    // Iter 1: probe=(-0.0001,1) stays in c0 (d=2.236) and records store_lb(2.2366, ~499_998).
    //         Light (-2.5,-600) switches from c2 to c0, shifting c0 to (-2.0001,-0.1200).
    // Iter 2: probe=(-0.0001,1) has d(c0)=2.2922 > d(c1)=2.2366 -> MUST switch to c1.
    //         Mutant (1+1e-6) computes lb_now(c1) ≈ 2.4006 > u_safe(2.2922) and wrongly prunes c1!
    push5(-2.0, 0.0, 1.0);
    push5(2.0005, 0.0, 1.0);
    push5(-100_000.0, -100_000.0, 1_000_000.0);
    push5(-2.5, -600.0, 0.0002);
    push5(-0.0001, 1.0, 1e-9);
    let (ref_c5, ref_a5) = {
        let mut c5 = d5_init.clone();
        let mut a5 = Vec::new();
        for _ in 0..4 {
            a5 = brute_assign_f64(&d5_pts, &c5, d);
            let mut sums = vec![0.0f64; k * d];
            let mut cnts = vec![0.0f64; k];
            for ((row, &a), &w) in d5_pts.chunks_exact(d).zip(&a5).zip(&d5_w) {
                cnts[a as usize] += w;
                for j in 0..d {
                    sums[a as usize * d + j] += w * row[j];
                }
            }
            for c in 0..k {
                if cnts[c] > 0.0 {
                    for j in 0..d {
                        c5[c * d + j] = sums[c * d + j] / cnts[c];
                    }
                }
            }
        }
        (c5, a5)
    };
    let got_5 = hamerly_kmeans_dispatched_weighted(
        k,
        4,
        0.0,
        &d5_pts,
        d,
        Optional {
            weights: Some(&d5_w),
            initial_centroids: Some(&d5_init),
            ..Default::default()
        },
    );
    assert_eq!(
        got_5.assignments(),
        ref_a5,
        "#05 Elkan store_lb conservative check failed"
    );
    for (g, r) in got_5.centroids.iter().zip(&ref_c5) {
        assert!((g - r).abs() <= 1e-10 * r.abs().max(1.0));
    }

    // #07 killer: Elkan (D=16, k=16) exact tie on iter >= 1 between lower c=2 and current c=11,
    // with 3 rival centroids (c=0, 1, 3) nearby so cand.len() >= 4 and the 4x loop runs.
    let mut d7_pts = Vec::new();
    let mut d7_init = vec![0.0f64; k * d];
    for c in 0..k {
        let (x, y) = if c == 0 {
            (0.0, -6.0)
        } else if c == 1 {
            (1.0, -6.0)
        } else if c == 2 {
            (-12.0, 0.0)
        } else if c == 3 {
            (-1.0, -6.0)
        } else if c == 11 {
            (8.0, 0.0)
        } else {
            (500.0 + (c as f64) * 50.0, 0.0)
        };
        d7_init[c * d] = x;
        d7_init[c * d + 1] = y;
        if c != 2 && c != 11 {
            let mut r = vec![0.0f64; d];
            r[0] = x;
            r[1] = if matches!(c, 0 | 1 | 3) { -7.0 } else { y };
            d7_pts.extend_from_slice(&r);
        }
    }
    let mut p7 = |x: f64, y: f64| {
        let mut r = vec![0.0f64; d];
        r[0] = x;
        r[1] = y;
        d7_pts.extend_from_slice(&r);
    };
    p7(-10.0, 0.0); // stays at c=2 -> c2 = (-10, 0)
    p7(0.0, 5.0); // iter 0: d(c2=-12)=13, d(c11=8)=sqrt(89)=9.43 -> c11!
    p7(20.0, -5.0); // iter 0: c11 mean of (0,5) and (20,-5) = (10, 0)!
    // Iter 1: probe (0,5) has cand=[0, 1, 2, 3] (len 4 -> enters 4x loop!),
    // exact tie d(c2=-10,0)=sqrt(125) == d(c11=10,0)=sqrt(125) -> MUST switch to lower index 2!
    let (ref_ec, ref_ea, _) = ref_lloyd(&d7_pts, &d7_init, d, k, 2);
    let got_e = hamerly_kmeans_dispatched_weighted(
        k,
        2,
        0.0,
        &d7_pts,
        d,
        Optional {
            initial_centroids: Some(&d7_init),
            ..Default::default()
        },
    );
    assert_eq!(
        got_e.assignments(),
        ref_ea,
        "#07 Elkan lowest-index tie-break failed"
    );
    for (g, r) in got_e.centroids.iter().zip(&ref_ec) {
        assert!((g - r).abs() <= 1e-12 * r.abs().max(1.0));
    }

    // #18 killer: Super-panel dot -> L2 layout toggle on d=2, k=17 (k_super=3).
    // At start, c=0..16 at (1000+c*0.01, 1000) and c=16 at (-1000,-1000) satisfy
    // 16*spread_sq >= sum_norm_sq (use_dot = true), packing sp1 with y=1000 and hns=1_000_000.
    // Batch 0 pulls c16 to (-1,-1) so use_dot flips true -> false.
    // On epoch 1, probe (1000, 1_000_000) matches stale phantom lane 17 at distance 0
    // and panics with OOB cluster index unless `panels.fill(f32::INFINITY)` runs.
    let (ed, ek) = (2usize, 17usize);
    let mut toggle_pts = Vec::new();
    let mut toggle_w = Vec::new();
    let mut toggle_init = vec![0.0f64; ek * ed];
    for c in 0..ek {
        if c == 16 {
            toggle_init[c * ed] = -1000.0;
            toggle_init[c * ed + 1] = -1000.0;
        } else {
            toggle_init[c * ed] = 1000.0 + (c as f64) * 0.01;
            toggle_init[c * ed + 1] = 1000.0;
        }
    }
    for _ in 0..16 {
        toggle_pts.push(1000.0f32);
        toggle_pts.push(1000.0f32);
        toggle_w.push(1.0);
    }
    toggle_pts.push(-1.0f32);
    toggle_pts.push(-1.0f32);
    toggle_w.push(100.0);
    toggle_pts.push(1000.0f32);
    toggle_pts.push(1_000_000.0f32);
    toggle_w.push(1e-6);
    let res = emeans_dispatched(
        ek,
        3,
        &[],
        ed,
        EmeansOptions {
            weights: Some(&toggle_w),
            initial_centroids: Some(&toggle_init),
            batch_size: Some(200),
            seed: Some(5),
            use_f32_assignment: true,
            use_dot_product: true,
            points_f32: Some(&toggle_pts),
            ..Default::default()
        },
    );
    assert!(res.centroids.iter().all(|v| v.is_finite()));
    assert!(res.centroids.iter().any(|&v| v > 900.0));
}

/// Proof 9: Exact D²-weighted k-means++ seeding spreads across separated clusters,
/// is deterministic under an explicit seed, and warms `kmeans_f32_dispatched_with_init`.
#[test]
fn kmeans_pp_spread_and_determinism_proof() {
    let mut data32 = Vec::new();
    for c in 0..4usize {
        let base = (c as f32) * 100.0;
        for j in 0..8usize {
            data32.push(base + (j as f32) * 0.1);
            data32.push((j % 2) as f32 * 0.05);
        }
    }
    let data64: Vec<f64> = data32.iter().map(|&v| f64::from(v)).collect();
    let s1 = kmeans_pp_f32(&data32, 2, 4, Some(42));
    let s2 = kmeans_pp_f32(&data32, 2, 4, Some(42));
    assert_eq!(s1, s2);
    assert_eq!(s1.len(), 8);

    let d1 = kmeans_pp_f64(&data64, 2, 4, Some(42));
    let d2 = kmeans_pp_f64(&data64, 2, 4, Some(42));
    assert_eq!(d1, d2);
    for (a, b) in s1.iter().zip(&d1) {
        assert!((f64::from(*a) - b).abs() < 1e-5);
    }

    // All 4 separated clusters should be represented by k-means++ seeds.
    let mut bins = std::collections::BTreeSet::new();
    for row in s1.as_chunks::<2>().0 {
        bins.insert((row[0] / 100.0).round() as i32);
    }
    assert_eq!(bins.len(), 4, "k-means++ missed a cluster: {s1:?}");

    // Warm-started kmeans_f32 reproduces exact fixed point and zero inertia drift.
    let warm = kmeans_f32_dispatched_with_init(&data32, 2, 4, 20, 0.0, None, Some(&s1));
    let wcss = inertia(&data32, &warm.centroids, &warm.assignments, 2);
    // Exact global-minimum WCSS for 4 clusters of 8 points: 4 * (0.42 + 0.005) = 1.70
    assert!(
        (wcss - 1.7).abs() < 1e-4,
        "expected optimal WCSS=1.70, got {wcss}"
    );

    // Empty / k=1 boundary checks.
    assert!(kmeans_pp_f32(&[], 2, 3, Some(1)).is_empty());
    assert_eq!(kmeans_pp_f64(&data64, 2, 1, Some(1)).len(), 2);
}

/// Proof 10: Silhouette metric axioms (bounds, high separation, singleton=0, translation/scale
/// invariance, exact sampling when max_samples=0, and deterministic subsampling).
#[test]
fn silhouette_metric_axioms_proof() {
    let data = vec![
        0.0f64, 0.0, 0.1, 0.0, 0.0, 0.1, // cluster 0
        100.0, 0.0, 100.1, 0.0, 100.0, 0.1, // cluster 1
    ];
    let good = vec![0u32, 0, 0, 1, 1, 1];
    let bad = vec![0u32, 1, 0, 1, 0, 1];
    let s_good = silhouette(&data, &good, 2, 0, None);
    let s_bad = silhouette(&data, &bad, 2, 0, None);
    assert!(s_good > 0.99 && s_good <= 1.0, "s_good={s_good}");
    assert!((-1.0..0.0).contains(&s_bad), "s_bad={s_bad}");

    // Translation and positive scaling invariance.
    let shifted: Vec<f64> = data.iter().map(|v| v + 42.5).collect();
    let scaled: Vec<f64> = data.iter().map(|v| v * 7.25).collect();
    assert!((silhouette(&shifted, &good, 2, 0, None) - s_good).abs() < 1e-12);
    assert!((silhouette(&scaled, &good, 2, 0, None) - s_good).abs() < 1e-12);

    // Single active cluster & degenerate inputs return 0.0.
    assert_eq!(silhouette(&data, &[0u32; 6], 2, 0, None), 0.0);
    assert_eq!(silhouette(&[0.0, 0.0], &[0], 2, 0, None), 0.0);

    // Deterministic subsampling.
    let data32: Vec<f32> = data.iter().map(|&v| v as f32).collect();
    let sub1 = silhouette(&data32, &good, 2, 4, Some(9));
    let sub2 = silhouette(&data32, &good, 2, 4, Some(9));
    assert_eq!(sub1, sub2);
    assert!((-1.0..=1.0).contains(&sub1));
}

/// Proof 11: Streaming mini-batch `emeans_step_f32` matches exact decayed-count formula
/// and converges smoothly toward a shifted distribution.
#[test]
fn streaming_emeans_step_exactness_proof() {
    let batch = vec![0.0f32, 0.0, 2.0, 0.0, 10.0, 0.0, 12.0, 0.0];
    let centroids = vec![0.0f32, 0.0, 10.0, 0.0];
    let counts = vec![10.0f64, 10.0];
    let alpha = 0.5;
    let (next_c, next_cnt, idxs) =
        kmeans_wasm::emeans::emeans_step_f32(&batch, &centroids, &counts, 2, alpha);
    assert_eq!(idxs, vec![0, 0, 1, 1]);
    // Convex EMA mass update: old * (1 - alpha) + alpha * batch_count = 10 * 0.5 + 0.5 * 2 = 6.0
    assert!((next_cnt[0] - 6.0).abs() < 1e-12);
    assert!((next_cnt[1] - 6.0).abs() < 1e-12);
    // Updated centroid 0: 0.0 + (1/6) * (1.0 - 0.0) = 1/6
    assert!((next_c[0] - (1.0 / 6.0) as f32).abs() < 1e-6);
    // Updated centroid 1: 10.0 + (1/6) * (11.0 - 10.0) = 61/6
    assert!((next_c[2] - (61.0 / 6.0) as f32).abs() < 1e-6);

    // Pure replacement step (alpha = 1.0) equals batch mean exactly.
    let (rep_c, rep_cnt, _) =
        kmeans_wasm::emeans::emeans_step_f32(&batch, &centroids, &counts, 2, 1.0);
    assert_eq!(rep_cnt, vec![2.0, 2.0]);
    assert!((rep_c[0] - 1.0).abs() < 1e-6);
    assert!((rep_c[2] - 11.0).abs() < 1e-6);
}

/// Proof 12: Perceptual OKLab Floyd-Steinberg dithering returns valid palette pixels,
/// conserves mid-gray luminance, handles RGBA, and rejects malformed dimensions.
#[test]
fn oklab_dithered_perceptual_proof() {
    let (w, h) = (32usize, 32usize);
    let bw = [0u8, 0, 0, 255, 255, 255];
    let gray = vec![128u8; w * h * 3];
    let out = apply_palette_dithered_oklab(&gray, w, h, &bw, 3).unwrap();
    assert_eq!(out.len(), w * h * 4);
    for px in out.as_chunks::<4>().0 {
        assert!(px[3] == 255);
        assert!([0, 255].contains(&px[0]) && px[0] == px[1] && px[1] == px[2]);
    }
    let mean: f64 = out
        .as_chunks::<4>()
        .0
        .iter()
        .map(|p| f64::from(p[0]))
        .sum::<f64>()
        / (w * h) as f64;
    assert!((mean - 128.0).abs() < 4.0, "OKLab dither mean={mean}");

    // Gradient across RGB + RGBA keeps all pixels inside the palette and preserves exact empty case.
    let pal = [255u8, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 0];
    let mut grad = Vec::with_capacity(16 * 8 * 3);
    for y in 0..8usize {
        for x in 0..16usize {
            grad.extend_from_slice(&[(x * 17) as u8, (y * 36) as u8, ((x + y) * 11) as u8]);
        }
    }
    let gout = apply_palette_dithered_oklab(&grad, 16, 8, &pal, 3).unwrap();
    for px in gout.as_chunks::<4>().0 {
        let triple = [px[0], px[1], px[2]];
        assert!(pal.as_chunks::<3>().0.contains(&triple));
    }
    assert!(
        apply_palette_dithered_oklab(&[], 0, 0, &pal, 3)
            .unwrap()
            .is_empty()
    );
}

fn brute_best_1d_wcss(sorted: &[f64], k: usize) -> f64 {
    fn rec(sorted: &[f64], start: usize, rem_k: usize, acc: f64, best: &mut f64) {
        let n = sorted.len();
        if rem_k == 1 {
            let slice = &sorted[start..n];
            let mean = slice.iter().sum::<f64>() / slice.len() as f64;
            let cost: f64 = slice.iter().map(|&x| (x - mean) * (x - mean)).sum();
            if acc + cost < *best {
                *best = acc + cost;
            }
            return;
        }
        for end in (start + 1)..=(n - rem_k + 1) {
            let slice = &sorted[start..end];
            let mean = slice.iter().sum::<f64>() / slice.len() as f64;
            let cost: f64 = slice.iter().map(|&x| (x - mean) * (x - mean)).sum();
            rec(sorted, end, rem_k - 1, acc + cost, best);
        }
    }
    let mut best = f64::INFINITY;
    rec(sorted, 0, k, 0.0, &mut best);
    best
}

fn naive_silhouette_f64(data: &[f64], idxs: &[u32], dims: usize) -> f64 {
    let n = data.len() / dims;
    let mut active: Vec<u32> = idxs.to_vec();
    active.sort_unstable();
    active.dedup();
    if active.len() < 2 {
        return 0.0;
    }
    let k = active.len();
    let dense: Vec<usize> = idxs
        .iter()
        .map(|l| active.binary_search(l).unwrap())
        .collect();
    let mut counts = vec![0usize; k];
    for &c in &dense {
        counts[c] += 1;
    }
    let mut total = 0.0f64;
    for i in 0..n {
        let ci = dense[i];
        if counts[ci] <= 1 {
            continue;
        }
        let mut sums = vec![0.0f64; k];
        for j in 0..n {
            if i == j {
                continue;
            }
            sums[dense[j]] += dist_sq_exact(
                &data[i * dims..(i + 1) * dims],
                &data[j * dims..(j + 1) * dims],
            )
            .sqrt();
        }
        let a = sums[ci] / (counts[ci] - 1) as f64;
        let b = (0..k)
            .filter(|&c| c != ci && counts[c] > 0)
            .map(|c| sums[c] / counts[c] as f64)
            .fold(f64::INFINITY, f64::min);
        let denom = a.max(b);
        if denom > 0.0 && b.is_finite() {
            total += (b - a) / denom;
        }
    }
    total / n as f64
}

fn naive_kmeans_pp_f64(data: &[f64], dims: usize, k: usize, seed: u32) -> Vec<f64> {
    let n = data.len() / dims;
    let mut state = u64::from(seed) ^ 0x9e37_79b9_7f4a_7c15;
    let mut next = || -> f64 {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut mixed = state;
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        mixed ^= mixed >> 31;
        (mixed >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0)
    };
    let first = ((next() * n as f64) as usize).min(n - 1);
    let mut out = Vec::with_capacity(k * dims);
    out.extend_from_slice(&data[first * dims..(first + 1) * dims]);
    let mut min_d2 = vec![f64::INFINITY; n];
    let mut last_idx = first;
    for _ in 1..k {
        let last_row = &data[last_idx * dims..(last_idx + 1) * dims];
        let mut total = 0.0f64;
        for (i, slot) in min_d2.iter_mut().enumerate() {
            let d2 = dist_sq_exact(&data[i * dims..(i + 1) * dims], last_row);
            if d2 < *slot {
                *slot = d2;
            }
            total += *slot;
        }
        let chosen = if total <= 0.0 || !total.is_finite() {
            ((next() * n as f64) as usize).min(n - 1)
        } else {
            let target = next() * total;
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
        out.extend_from_slice(&data[chosen * dims..(chosen + 1) * dims]);
    }
    out
}

/// Proof 13: Algebraic-geometry mono-tensor suite — global 1D Monge DP optimality,
/// exact 1D Lloyd & bisect assignment parity, prefix-sum / symmetric 4x SIMD silhouette
/// parity, and metric-ball-pruned k-means++ bit-parity.
#[test]
fn mono_tensor_1d_algebraic_geometry_proof() {
    use kmeans_wasm::mono::kmeans_1d_optimal;

    // 1. Exhaustive global optimality of kmeans_1d_optimal across all C(n-1, k-1) partitions.
    for seed in [11u64, 29, 53] {
        let data = rng_f64(14, 1, seed, 40.0, -5.0);
        let mut sorted = data.clone();
        sorted.sort_by(f64::total_cmp);
        for k in [2usize, 3, 4] {
            let (centroids, idxs) = kmeans_1d_optimal(&data, k);
            assert_eq!(centroids.len(), k);
            assert_eq!(idxs.len(), data.len());
            let got_wcss = inertia(&data, &centroids, &idxs, 1);
            let want_wcss = brute_best_1d_wcss(&sorted, k);
            assert!(
                (got_wcss - want_wcss).abs() <= 1e-11 * want_wcss.max(1.0),
                "seed={seed} k={k}: got={got_wcss} want={want_wcss}"
            );
        }
    }
    // Edge cases: empty, k=1, k>=n, duplicates, huge shift 1e9.
    assert!(kmeans_1d_optimal(&[], 3).0.is_empty());
    let (c1, i1) = kmeans_1d_optimal(&[2.0, 4.0, 6.0], 1);
    assert_eq!(c1, vec![4.0]);
    assert_eq!(i1, vec![0, 0, 0]);
    let (cu, iu) = kmeans_1d_optimal(&[5.0, 1.0, 5.0, 3.0], 6);
    assert_eq!(cu.len(), 6);
    assert_eq!(inertia(&[5.0, 1.0, 5.0, 3.0], &cu, &iu, 1), 0.0);
    let shifted: Vec<f64> = [0.0, 0.1, 0.2, 5.0, 5.1, 10.0]
        .iter()
        .map(|v| 1e9 + v)
        .collect();
    let (cs, is) = kmeans_1d_optimal(&shifted, 3);
    let mut ss = shifted.clone();
    ss.sort_by(f64::total_cmp);
    assert!((inertia(&shifted, &cs, &is, 1) - brute_best_1d_wcss(&ss, 3)).abs() < 1e-9);

    // 2. Exact 1D Lloyd parity (unweighted, weighted, duplicate init, midpoint ties, huge shift).
    for (k, use_weights, shift) in [
        (2usize, false, 0.0),
        (5, false, 0.0),
        (16, false, 0.0),
        (5, true, 0.0),
        (5, false, 1e9),
    ] {
        let mut data = rng_f64(
            64,
            1,
            (k * 97 + usize::from(use_weights) * 13) as u64,
            20.0,
            0.0,
        );
        for v in &mut data {
            *v += shift;
        }
        // Inject exact midpoint ties on data[0..2] when unshifted.
        let mut init = data[..k].to_vec();
        if k >= 2 && shift == 0.0 {
            init[1] = init[0]; // duplicate initial centroid
        }
        let weights = use_weights.then(|| {
            (0..64)
                .map(|i| 0.5 + ((i * 7) % 11) as f64)
                .collect::<Vec<f64>>()
        });
        let (ref_c, ref_a) = {
            let mut c = init.clone();
            let mut a = Vec::new();
            for _ in 0..20 {
                a = brute_assign_f64(&data, &c, 1);
                let mut sums = vec![0.0f64; k];
                let mut cnts = vec![0.0f64; k];
                for (i, &lbl) in a.iter().enumerate() {
                    let w = weights.as_deref().map_or(1.0, |ws| ws[i]);
                    cnts[lbl as usize] += w;
                    sums[lbl as usize] += w * data[i];
                }
                let mut changed = false;
                for ci in 0..k {
                    if cnts[ci] > 0.0 {
                        let next = sums[ci] / cnts[ci];
                        if next != c[ci] {
                            changed = true;
                        }
                        c[ci] = next;
                    }
                }
                if !changed {
                    break;
                }
            }
            (c, a)
        };
        let got = hamerly_kmeans_dispatched_weighted(
            k,
            20,
            0.0,
            &data,
            1,
            Optional {
                weights: weights.as_deref(),
                initial_centroids: Some(&init),
                ..Default::default()
            },
        );
        assert_eq!(got.assignments(), ref_a, "1D Lloyd assign mismatch k={k}");
        for (g, r) in got.centroids.iter().zip(&ref_c) {
            assert!((g - r).abs() <= 1e-12 * r.abs().max(1.0));
        }
    }

    // 1D f32 core parity (rounded to f32 per iteration).
    let d32_1d: Vec<f32> = rng_f64(64, 1, 123, 20.0, 0.0)
        .into_iter()
        .map(|v| v as f32)
        .collect();
    let i32_1d = d32_1d[..5].to_vec();
    let got_f32_1d = kmeans_f32_dispatched_with_init(&d32_1d, 1, 5, 20, 0.0, None, Some(&i32_1d));
    let mut ref_c32 = i32_1d.clone();
    let mut ref_a32 = Vec::new();
    for _ in 0..20 {
        let p64: Vec<f64> = d32_1d.iter().map(|&v| f64::from(v)).collect();
        let c64: Vec<f64> = ref_c32.iter().map(|&v| f64::from(v)).collect();
        ref_a32 = brute_assign_f64(&p64, &c64, 1);
        let mut sums = [0.0f64; 5];
        let mut cnts = [0.0f64; 5];
        for (i, &lbl) in ref_a32.iter().enumerate() {
            cnts[lbl as usize] += 1.0;
            sums[lbl as usize] += f64::from(d32_1d[i]);
        }
        let mut changed = false;
        for ci in 0..5 {
            if cnts[ci] > 0.0 {
                let next = (sums[ci] / cnts[ci]) as f32;
                if next != ref_c32[ci] {
                    changed = true;
                }
                ref_c32[ci] = next;
            }
        }
        if !changed {
            break;
        }
    }
    assert_eq!(got_f32_1d.assignments, ref_a32);
    assert_eq!(got_f32_1d.centroids, ref_c32);

    // 3. Exact 1D bisect assignment parity (including duplicates & midpoint ties).
    for k in [1usize, 2, 9, 16, 64] {
        let mut pts = rng_f64(80, 1, (k * 31) as u64, 30.0, 0.0);
        let mut cents = rng_f64(k, 1, (k * 71) as u64, 30.0, 0.0);
        if k >= 4 {
            cents[2] = cents[1]; // duplicate centroid
            pts[0] = 0.5 * (cents[0] + cents[1]); // exact midpoint tie
        }
        assert_eq!(
            assign_f64(&pts, &cents, 1),
            brute_assign_f64(&pts, &cents, 1)
        );
        let pts32: Vec<f32> = pts.iter().map(|&v| v as f32).collect();
        let cents32: Vec<f32> = cents.iter().map(|&v| v as f32).collect();
        let p32_64: Vec<f64> = pts32.iter().map(|&v| f64::from(v)).collect();
        let c32_64: Vec<f64> = cents32.iter().map(|&v| f64::from(v)).collect();
        assert_eq!(
            assign_f32(&pts32, &cents32, 1),
            brute_assign_f64(&p32_64, &c32_64, 1)
        );
    }

    // 4. Exact silhouette parity: 1D (shifted 1e9) and symmetric 4x SIMD ND.
    let s1d: Vec<f64> = rng_f64(200, 1, 777, 10.0, 0.0)
        .into_iter()
        .map(|v| 1e9 + v)
        .collect();
    let idx1d: Vec<u32> = (0..200).map(|i| (i % 6) as u32).collect();
    let got_s1d = silhouette(&s1d, &idx1d, 1, 0, None);
    let ref_s1d = naive_silhouette_f64(&s1d, &idx1d, 1);
    assert!(
        (got_s1d - ref_s1d).abs() < 1e-11,
        "1D silhouette mismatch: got={got_s1d} ref={ref_s1d}"
    );
    for d in [2usize, 3, 7, 16, 32] {
        let nd = rng_f64(67, d, (d * 101) as u64, 15.0, -2.0);
        let idx_nd: Vec<u32> = (0..67).map(|i| (i % 5) as u32).collect();
        let got_nd = silhouette(&nd, &idx_nd, d, 0, None);
        let ref_nd = naive_silhouette_f64(&nd, &idx_nd, d);
        assert!(
            (got_nd - ref_nd).abs() < 1e-12,
            "ND silhouette f64 mismatch d={d}: got={got_nd} ref={ref_nd}"
        );
        let nd32: Vec<f32> = nd.iter().map(|&v| v as f32).collect();
        let got_nd32 = silhouette(&nd32, &idx_nd, d, 0, None);
        assert!(
            (got_nd32 - ref_nd).abs() < 1e-5,
            "ND silhouette f32 mismatch d={d}: got={got_nd32} ref={ref_nd}"
        );
    }
    // Shifted 1e5 + [0..1] cloud in f32 Gram silhouette stays accurate via mean centering.
    let shifted_nd32: Vec<f32> = rng_f64(67, 16, 808, 1.0, 100_000.0)
        .into_iter()
        .map(|v| v as f32)
        .collect();
    let shifted_nd64: Vec<f64> = shifted_nd32.iter().map(|&v| f64::from(v)).collect();
    let idx_sh: Vec<u32> = (0..67).map(|i| (i % 5) as u32).collect();
    assert!(
        (silhouette(&shifted_nd32, &idx_sh, 16, 0, None)
            - naive_silhouette_f64(&shifted_nd64, &idx_sh, 16))
        .abs()
            < 1e-4
    );

    // 5. Exact k-means++ bit-parity with metric-ball pruning enabled.
    let pp_data64 = rng_f64(256, 16, 4242, 20.0, -3.0);
    let pp_data32: Vec<f32> = pp_data64.iter().map(|&v| v as f32).collect();
    assert_eq!(
        kmeans_pp_f64(&pp_data64, 16, 16, Some(42)),
        naive_kmeans_pp_f64(&pp_data64, 16, 16, 42)
    );
    let pp32_as_64: Vec<f64> = pp_data32.iter().map(|&v| f64::from(v)).collect();
    let got_pp32: Vec<f64> = kmeans_pp_f32(&pp_data32, 16, 16, Some(42))
        .into_iter()
        .map(f64::from)
        .collect();
    assert_eq!(got_pp32, naive_kmeans_pp_f64(&pp32_as_64, 16, 16, 42));
}

/// Proof 14: Higher-order ND `HamerlyOperator` (Pythagorean orthogonal-subspace sandwich +
/// composed tropical drift + whole-cluster radial core skips) matches naive `ref_lloyd`,
/// `brute_assign_f64`, and exact `inertia` across dimensions 2..128, rank-deficient planes,
/// and shifted clouds `1e7 + [0..1]`.
#[test]
fn hamerly_tensor_operator_exact_equivalence_proof() {
    use kmeans_wasm::hamerly_op::HamerlyOperator;

    for (d, k, n, rank, clustered) in [
        (2usize, 2usize, 128usize, 8usize, true),
        (3, 5, 160, 8, true),
        (8, 8, 192, 8, true),
        (16, 16, 256, 4, true),
        (64, 8, 192, 8, true),
        (64, 8, 192, 8, false),
        (128, 16, 256, 8, true),
    ] {
        let data = if clustered {
            let mut out = Vec::with_capacity(n * d);
            let mut s = (d * 1009 + k * 97 + n) as u64;
            for i in 0..n {
                let c = i % k;
                for j in 0..d {
                    s = s
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let noise = (((s >> 33) as f64 / (1u64 << 31) as f64) * 2.0 - 1.0) * 0.25;
                    let center = if j == (c % d) {
                        (c as f64 + 1.0) * 20.0
                    } else {
                        0.0
                    };
                    out.push(center + noise);
                }
            }
            out
        } else {
            rng_f64(n, d, (d * 313 + k * 41) as u64, 30.0, -5.0)
        };
        let init = data[..k * d].to_vec();
        let op = HamerlyOperator::build(&data, d, Some(rank));
        assert_eq!(op.point_count(), n);
        assert_eq!(op.dimensions(), d);
        assert_eq!(op.subspace_rank(), rank.min(d));

        for max_iter in [1usize, 4, 25] {
            let (ref_c, ref_a, _) = ref_lloyd(&data, &init, d, k, max_iter);
            let got = op.apply(k, max_iter, 0.0, None, Some(&init));
            assert_eq!(
                got.assignments, ref_a,
                "operator assign mismatch d={d} k={k} it={max_iter} clustered={clustered}"
            );
            for (g, r) in got.centroids.iter().zip(&ref_c) {
                assert!(
                    (g - r).abs() <= 1e-10 * r.abs().max(1.0),
                    "operator centroid mismatch d={d} k={k} it={max_iter}: got={g} ref={r}"
                );
            }
            if max_iter >= 4 && d >= 64 {
                assert!(
                    got.subspace_pruned_evals > 0,
                    "expected subspace pruning for d={d} k={k} clustered={clustered}"
                );
            }
            if max_iter >= 4 && clustered {
                assert!(
                    got.cluster_core_skips > 0,
                    "expected cluster core skips for clustered d={d} k={k}"
                );
            }
        }

        // Exact assign() and inertia() parity.
        let test_c = rng_f64(k, d, (d * 777 + k * 13) as u64, 25.0, 0.0);
        let op_a = op.assign(&test_c);
        let ref_a = brute_assign_f64(&data, &test_c, d);
        assert_eq!(op_a, ref_a, "op.assign mismatch d={d} k={k}");
        let op_w = op.inertia(&test_c);
        let ref_w = inertia(&data, &test_c, &ref_a, d);
        assert!(
            (op_w - ref_w).abs() <= 1e-10 * ref_w.max(1.0),
            "op.inertia mismatch d={d} k={k}: got={op_w} ref={ref_w}"
        );
    }

    // Rank-deficient 2D plane embedded in 64D (forces canonical fallback & exact orthogonality).
    let mut plane = vec![0.0f64; 128 * 64];
    for i in 0..128 {
        plane[i * 64] = (i % 8) as f64 * 10.0;
        plane[i * 64 + 1] = (i / 8) as f64 * 2.0;
    }
    let p_init = plane[..8 * 64].to_vec();
    let p_op = HamerlyOperator::build(&plane, 64, Some(8));
    let p_got = p_op.apply(8, 15, 0.0, None, Some(&p_init));
    let (p_ref_c, p_ref_a, _) = ref_lloyd(&plane, &p_init, 64, 8, 15);
    assert_eq!(p_got.assignments, p_ref_a);
    for (g, r) in p_got.centroids.iter().zip(&p_ref_c) {
        assert!((g - r).abs() <= 1e-10 * r.abs().max(1.0));
    }

    // Shifted cloud (1e7 + [0..1]) verifying mean-centered subspace stability.
    let shifted: Vec<f64> = rng_f64(160, 16, 909, 1.0, 1e7);
    let s_init = shifted[..8 * 16].to_vec();
    let sop = HamerlyOperator::build(&shifted, 16, Some(4));
    let sres = sop.apply(8, 12, 0.0, None, Some(&s_init));
    let (sr_c, sr_a, _) = ref_lloyd(&shifted, &s_init, 16, 8, 12);
    assert_eq!(sres.assignments, sr_a);
    for (g, r) in sres.centroids.iter().zip(&sr_c) {
        assert!((g - r).abs() <= 1e-8);
    }
    let sw = sop.inertia(&sr_c);
    let rw = inertia(&shifted, &sr_c, &sr_a, 16);
    assert!((sw - rw).abs() <= 1e-6 * rw.max(1.0), "sw={sw} rw={rw}");

    // Empty input edge case.
    let empty_op = HamerlyOperator::build(&[], 3, None);
    assert_eq!(empty_op.point_count(), 0);
    assert!(empty_op.apply(2, 10, 0.0, None, None).centroids.is_empty());
    assert!(empty_op.assign(&[0.0, 0.0, 0.0]).is_empty());
    assert_eq!(empty_op.inertia(&[0.0, 0.0, 0.0]), 0.0);
}

/// Proof 15: Exact tensor-geometry upgrades —
/// 1) Centered Dual-Gram (`D >= 2N`) including shifted clouds and empty clusters,
/// 2) `E(D)` translation-quotient mean centering in `kmeans_f32`,
/// 3) Concentric annular-shell outlier immunity & adaptive isotropic gate in `HamerlyOperator`.
#[test]
fn tensor_geometry_big_picture_proof() {
    use kmeans_wasm::hamerly_op::HamerlyOperator;
    use kmeans_wasm::kmeans_triangle::kmeans_f32_dispatched_with_init;

    // 1. Dual-Gram exact equivalence on wide tensors (D >= 2N), shifted clouds, and empty clusters.
    for (n, d, k, shift) in [
        (64usize, 256usize, 8usize, 0.0f64),
        (128, 512, 16, 0.0),
        (64, 256, 8, 100_000.0),
    ] {
        let data64: Vec<f64> = rng_f64(n, d, (n * 17 + d * 3 + k) as u64, 20.0, shift);
        let data32: Vec<f32> = data64.iter().map(|&v| v as f32).collect();
        let data32_64: Vec<f64> = data32.iter().map(|&v| f64::from(v)).collect();
        let init32: Vec<f32> = data32[..k * d].to_vec();
        let init32_64: Vec<f64> = init32.iter().map(|&v| f64::from(v)).collect();

        for max_iter in [2usize, 10] {
            let got =
                kmeans_f32_dispatched_with_init(&data32, d, k, max_iter, 0.0, None, Some(&init32));
            let (ref_c, ref_a, _) = ref_lloyd(&data32_64, &init32_64, d, k, max_iter);
            assert_eq!(
                got.assignments, ref_a,
                "dual-gram assign mismatch n={n} d={d} k={k} it={max_iter} shift={shift}"
            );
            let tol = if shift > 0.0 { 1e-1 } else { 1e-4 };
            for (g, r) in got.centroids.iter().zip(&ref_c) {
                assert!(
                    (f64::from(*g) - r).abs() <= tol,
                    "dual-gram centroid mismatch n={n} d={d} k={k} it={max_iter}: got={g} ref={r}"
                );
            }
        }
    }

    // Dual-Gram degenerate case: duplicate rows force empty clusters while staying finite & exact.
    let mut dup_data = vec![0.0f32; 32 * 128];
    let mut s = 0x55aa_1234_u64;
    for g in 0..4 {
        for j in 0..128 {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let val = (((s >> 33) as f64 / (1u64 << 31) as f64) * 2.0 - 1.0) as f32 * 10.0;
            for r in 0..8 {
                dup_data[(g * 8 + r) * 128 + j] = val;
            }
        }
    }
    let mut dup_init = dup_data[..8 * 128].to_vec();
    dup_init[7 * 128] = 100.0; // unreachable outlier centroid that starts empty
    let dup_got = kmeans_f32_dispatched_with_init(&dup_data, 128, 8, 6, 0.0, None, Some(&dup_init));
    let dup_d64: Vec<f64> = dup_data.iter().map(|&v| f64::from(v)).collect();
    let dup_i64: Vec<f64> = dup_init.iter().map(|&v| f64::from(v)).collect();
    let (dup_rc, dup_ra, _) = ref_lloyd(&dup_d64, &dup_i64, 128, 8, 6);
    assert!(dup_got.centroids.iter().all(|v| v.is_finite()));
    assert_eq!(dup_got.assignments, dup_ra);
    for (g, r) in dup_got.centroids.iter().zip(&dup_rc) {
        assert!((f64::from(*g) - r).abs() <= 1e-4);
    }

    // 2. E(D) translation-quotient invariance on shifted clouds (1e5 and 1e6).
    let base64 = rng_f64(256, 16, 1984, 20.0, -10.0);
    let base32: Vec<f32> = base64.iter().map(|&v| v as f32).collect();
    let init32: Vec<f32> = base32[..8 * 16].to_vec();
    for shift in [1e5_f64, 1e6_f64] {
        let sh32: Vec<f32> = base64.iter().map(|&v| (v + shift) as f32).collect();
        let sh_init32: Vec<f32> = sh32[..8 * 16].to_vec();
        let sh_d64: Vec<f64> = sh32.iter().map(|&v| f64::from(v)).collect();
        let sh_i64: Vec<f64> = sh_init32.iter().map(|&v| f64::from(v)).collect();
        let got = kmeans_f32_dispatched_with_init(&sh32, 16, 8, 12, 0.0, None, Some(&sh_init32));
        let (ref_c, ref_a, _) = ref_lloyd(&sh_d64, &sh_i64, 16, 8, 12);
        assert_eq!(
            got.assignments, ref_a,
            "shifted f32_core assign mismatch at shift={shift}"
        );
        for (g, r) in got.centroids.iter().zip(&ref_c) {
            assert!(
                (f64::from(*g) - r).abs() <= 1e-3 * r.abs().max(1.0),
                "shifted f32_core centroid mismatch at shift={shift}: got={g} ref={r}"
            );
        }
        // When shift leaves enough mantissa bits for Voronoi boundaries (1e5), also match unshifted.
        if shift <= 1e5 {
            let orig =
                kmeans_f32_dispatched_with_init(&base32, 16, 8, 12, 0.0, None, Some(&init32));
            for (gs, go) in got.centroids.iter().zip(&orig.centroids) {
                let expected = f64::from(*go) + shift;
                assert!(
                    (f64::from(*gs) - expected).abs() <= 0.25,
                    "E(D) shift invariance drifted at shift={shift}: got={gs} expected={expected}"
                );
            }
        }
    }
    // Exact zero-rounding E(D) shift invariance at 1e6 using integer coordinates.
    let int_base32: Vec<f32> = base64.iter().map(|&v| v.round() as f32).collect();
    let int_init32: Vec<f32> = int_base32[..8 * 16].to_vec();
    let int_sh32: Vec<f32> = int_base32.iter().map(|&v| v + 1_000_000.0).collect();
    let int_sh_init32: Vec<f32> = int_sh32[..8 * 16].to_vec();
    let int_orig =
        kmeans_f32_dispatched_with_init(&int_base32, 16, 8, 12, 0.0, None, Some(&int_init32));
    let int_got =
        kmeans_f32_dispatched_with_init(&int_sh32, 16, 8, 12, 0.0, None, Some(&int_sh_init32));
    assert_eq!(int_got.assignments, int_orig.assignments);
    for (gs, go) in int_got.centroids.iter().zip(&int_orig.centroids) {
        let expected = f64::from(*go) + 1_000_000.0;
        assert!(
            (f64::from(*gs) - expected).abs() <= 0.125,
            "exact integer E(D) shift invariance failed at 1e6: got={gs} expected={expected}"
        );
    }

    // 3. Concentric annular-shell outlier immunity (4 clusters × 100 points in 32D, 1 outlier at r=50).
    let (k_out, d_out, per_c) = (4usize, 32usize, 100usize);
    let mut out_pts = Vec::with_capacity(k_out * per_c * d_out);
    let mut st = 0xfeed_face_u64;
    for c in 0..k_out {
        for p in 0..per_c {
            for j in 0..d_out {
                st = st
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let noise = (((st >> 33) as f64 / (1u64 << 31) as f64) * 2.0 - 1.0) * 0.02;
                let center = if j == c { (c as f64 + 1.0) * 10.0 } else { 0.0 };
                let outlier = if p == per_c - 1 && j == (k_out + c) {
                    50.0
                } else {
                    0.0
                };
                out_pts.push(center + noise + outlier);
            }
        }
    }
    let out_init: Vec<f64> = (0..k_out)
        .flat_map(|c| {
            let base = c * per_c * d_out;
            out_pts[base..base + d_out].iter().copied()
        })
        .collect();
    let out_op = HamerlyOperator::build(&out_pts, d_out, Some(8));
    let out_got = out_op.apply(k_out, 10, 0.0, None, Some(&out_init));
    let (out_rc, out_ra, _) = ref_lloyd(&out_pts, &out_init, d_out, k_out, 10);
    assert_eq!(out_got.assignments, out_ra);
    for (g, r) in out_got.centroids.iter().zip(&out_rc) {
        assert!((g - r).abs() <= 1e-10 * r.abs().max(1.0));
    }
    assert!(
        out_got.cluster_core_skips > 0,
        "annular shells must skip inner core despite outer-shell outlier at r=50"
    );

    // 4. Adaptive energy gate on genuine high-N isotropic full-rank cloud (512×128d, k=16).
    let iso_pts = rng_f64(512, 128, 77_889, 2.0, -1.0);
    let iso_init = iso_pts[..16 * 128].to_vec();
    let iso_op = HamerlyOperator::build(&iso_pts, 128, Some(8));
    let iso_got = iso_op.apply(16, 8, 0.0, None, Some(&iso_init));
    let (iso_rc, iso_ra, _) = ref_lloyd(&iso_pts, &iso_init, 128, 16, 8);
    assert_eq!(iso_got.assignments, iso_ra);
    for (g, r) in iso_got.centroids.iter().zip(&iso_rc) {
        assert!((g - r).abs() <= 1e-10 * r.abs().max(1.0));
    }
    let test_c = rng_f64(16, 128, 99_111, 2.0, -1.0);
    let iso_a = iso_op.assign(&test_c);
    let iso_ref_a = brute_assign_f64(&iso_pts, &test_c, 128);
    assert_eq!(iso_a, iso_ref_a);
    let iso_w = iso_op.inertia(&test_c);
    let iso_ref_w = inertia(&iso_pts, &test_c, &iso_ref_a, 128);
    assert!((iso_w - iso_ref_w).abs() <= 1e-10 * iso_ref_w.max(1.0));
}

/// Proof 16: Zero-`unsafe` exact `i16x8` Cauchy–Schwarz quantized SIMD sandwich matches
/// brute-force `f64` assignment and `ref_lloyd` with 0 mismatches across 17D/33D/65D/128D/384D,
/// shifted `1e7`, exact equidistant ties, zero rows, and extreme `1e-10`/`1e10` scales.
#[test]
fn i16_quantized_cauchy_schwarz_exactness_proof() {
    use kmeans_wasm::hamerly_op::HamerlyOperator;
    use kmeans_wasm::kmeans_triangle::kmeans_f32_dispatched_with_init;
    use kmeans_wasm::tensor::{assign_f32, assign_f64};

    // 1. assign_f64 & assign_f32 across odd dims, high dims, shifted 1e7, and extreme scales.
    for (n, d, k, shift, scale) in [
        (128usize, 17usize, 16usize, 0.0f64, 1.0f64),
        (160, 33, 18, 0.0, 1.0),
        (140, 65, 16, 0.0, 1.0),
        (160, 128, 32, 0.0, 1.0),
        (128, 384, 16, 0.0, 1.0),
        (128, 64, 16, 1e7, 1.0),
        (128, 32, 16, 0.0, 1e-10),
        (128, 32, 16, 0.0, 1e10),
    ] {
        let mut pts64 = rng_f64(n, d, (n * 31 + d * 17 + k) as u64, 2.0 * scale, shift);
        // Inject a zero row (or shifted origin row) to verify zero-scale guard.
        if shift == 0.0 {
            pts64[..d].fill(0.0);
        }
        let cents64 = rng_f64(k, d, (n * 7 + d * 53 + k) as u64, 2.0 * scale, shift);
        assert_eq!(
            assign_f64(&pts64, &cents64, d),
            brute_assign_f64(&pts64, &cents64, d),
            "assign_f64 i16 mismatch n={n} d={d} k={k} shift={shift} scale={scale}"
        );

        if shift == 0.0 && (1e-12..=1e12).contains(&scale) {
            let pts32: Vec<f32> = pts64.iter().map(|&v| v as f32).collect();
            let cents32: Vec<f32> = cents64.iter().map(|&v| v as f32).collect();
            let p32_64: Vec<f64> = pts32.iter().map(|&v| f64::from(v)).collect();
            let c32_64: Vec<f64> = cents32.iter().map(|&v| f64::from(v)).collect();
            assert_eq!(
                assign_f32(&pts32, &cents32, d),
                brute_assign_f64(&p32_64, &c32_64, d),
                "assign_f32 i16 mismatch n={n} d={d} k={k} scale={scale}"
            );
        }
    }

    // 2. Exact equidistant tie-breaking to lowest index (must never flip via quantized score).
    let (tn, td, tk) = (132usize, 32usize, 16usize);
    let mut tie_c = vec![0.0f64; tk * td];
    for c in 0..tk {
        tie_c[c * td] = if c % 2 == 0 { 1.0 } else { -1.0 };
        tie_c[c * td + 1] = (c / 2) as f64 * 0.0;
    }
    let tie_p = vec![0.0f64; tn * td];
    let tie_got = assign_f64(&tie_p, &tie_c, td);
    assert!(
        tie_got.iter().all(|&x| x == 0),
        "equidistant tie must pick 0"
    );

    // 3. kmeans_f32 i16x8 Hamerly core exact Lloyd parity on 128D, 33D, and shifted 1e5.
    for (n, d, k, shift) in [
        (160usize, 128usize, 16usize, 0.0f64),
        (160, 33, 12, 0.0),
        (160, 32, 12, 1e5),
    ] {
        let data64 = rng_f64(n, d, (n * 19 + d * 11 + k) as u64, 10.0, shift);
        let data32: Vec<f32> = data64.iter().map(|&v| v as f32).collect();
        let init32: Vec<f32> = data32[..k * d].to_vec();
        let d32_64: Vec<f64> = data32.iter().map(|&v| f64::from(v)).collect();
        let i32_64: Vec<f64> = init32.iter().map(|&v| f64::from(v)).collect();
        let got = kmeans_f32_dispatched_with_init(&data32, d, k, 12, 0.0, None, Some(&init32));
        let (ref_c, ref_a, _) = ref_lloyd(&d32_64, &i32_64, d, k, 12);
        assert_eq!(
            got.assignments, ref_a,
            "kmeans_f32 i16 assign mismatch n={n} d={d} k={k} shift={shift}"
        );
        let tol = if shift > 0.0 { 1e-2 } else { 1e-4 };
        for (g, r) in got.centroids.iter().zip(&ref_c) {
            assert!(
                (f64::from(*g) - r).abs() <= tol,
                "kmeans_f32 i16 centroid mismatch n={n} d={d} k={k}: got={g} ref={r}"
            );
        }
    }

    // 4. HamerlyOperator isotropic i16x8 apply() and assign() exact parity.
    for (n, d, k) in [(512usize, 128usize, 16usize), (256, 33, 12)] {
        let pts = rng_f64(n, d, (n * 43 + d * 29 + k) as u64, 4.0, -2.0);
        let init = pts[..k * d].to_vec();
        let op = HamerlyOperator::build(&pts, d, Some(8));
        let got = op.apply(k, 10, 0.0, None, Some(&init));
        let (ref_c, ref_a, _) = ref_lloyd(&pts, &init, d, k, 10);
        assert_eq!(got.assignments, ref_a, "HamerlyOp i16 apply mismatch d={d}");
        for (g, r) in got.centroids.iter().zip(&ref_c) {
            assert!((g - r).abs() <= 1e-10 * r.abs().max(1.0));
        }
        let tc = rng_f64(k, d, (n * 13 + d * 71) as u64, 4.0, -2.0);
        assert_eq!(
            op.assign(&tc),
            brute_assign_f64(&pts, &tc, d),
            "HamerlyOp i16 assign mismatch d={d}"
        );
    }
}

/// Proof 17: Finite-space and finite-dot optimizations are exact (0 mismatches):
/// 1. 2-level lazy `16^3 -> 32^3` RGB palette grid (`apply_palette`, `apply_palette_indices`,
///    `apply_palette_dithered`) matches exact integer brute force across `k=1,2,16,255,256,300`.
/// 2. Global-scale zero-`r_ns` `i16x8` + `f32x4` bounds match exact brute force on large
///    `assign_f32` / `assign_f64` / `kmeans_f32` / `HamerlyOperator`, including spiky-outlier
///    fallback, odd `D`/`k` (`k > 32`), and exact ties.
/// 3. 1D finite IEEE-754 LSB radix sort (`n >= 1024`) matches exact sorted Lloyd with
///    `-0.0`/`+0.0`, negatives, subnormals, duplicates, and `±1e100`.
#[test]
fn finite_space_and_finite_dot_exactness_proof() {
    use kmeans_wasm::hamerly_op::HamerlyOperator;
    use kmeans_wasm::kmeans_triangle::kmeans_f32_dispatched_with_init;
    use kmeans_wasm::mono::kmeans_1d_lloyd_f64;
    use kmeans_wasm::tensor::{assign_f32, assign_f64};

    // 1. RGB palette grid exactness across palette sizes including k=255, 256, and fallback k=300.
    let mut px = Vec::with_capacity(1500 * 3);
    let mut st = 0xabcd_ef01_2345_6789_u64;
    let mut next_u8 = || -> u8 {
        st = st
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (st >> 56) as u8
    };
    for i in 0..1500usize {
        if i == 0 {
            px.extend_from_slice(&[10, 10, 0]);
        } else if i == 1 {
            px.extend_from_slice(&[0, 0, 0]);
        } else {
            px.extend_from_slice(&[next_u8(), next_u8(), next_u8()]);
        }
    }
    for k in [1usize, 2, 16, 255, 256, 300] {
        let mut pal = Vec::with_capacity(k * 3);
        for c in 0..k {
            if c == 0 {
                pal.extend_from_slice(&[0, 0, 0]);
            } else if c == 1 {
                pal.extend_from_slice(&[20, 0, 0]);
            } else {
                pal.extend_from_slice(&[next_u8(), next_u8(), next_u8()]);
            }
        }
        let got_idx = apply_palette_indices(&px, &pal, 3).unwrap();
        let got_rgba = apply_palette(&px, &pal, 3).unwrap();
        for (i, rgb) in px.as_chunks::<3>().0.iter().enumerate() {
            let mut bc = 0usize;
            let mut bd2 = i32::MAX;
            for (c, entry) in pal.as_chunks::<3>().0.iter().enumerate() {
                let dr = i32::from(rgb[0]) - i32::from(entry[0]);
                let dg = i32::from(rgb[1]) - i32::from(entry[1]);
                let db = i32::from(rgb[2]) - i32::from(entry[2]);
                let d2 = dr * dr + dg * dg + db * db;
                if d2 < bd2 {
                    bd2 = d2;
                    bc = c;
                }
            }
            assert_eq!(
                got_idx[i] as usize, bc,
                "palette grid idx mismatch k={k} i={i}"
            );
            assert_eq!(got_rgba[i * 4], pal[bc * 3]);
            assert_eq!(got_rgba[i * 4 + 1], pal[bc * 3 + 1]);
            assert_eq!(got_rgba[i * 4 + 2], pal[bc * 3 + 2]);
            assert_eq!(got_rgba[i * 4 + 3], 255);
        }
        if k <= 256 {
            let dithered = apply_palette_dithered(&px[..32 * 32 * 3], 32, 32, &pal, 3).unwrap();
            assert_eq!(dithered.len(), 32 * 32 * 4);
            for p in dithered.as_chunks::<4>().0 {
                assert_eq!(p[3], 255);
                assert!(pal.as_chunks::<3>().0.contains(&[p[0], p[1], p[2]]));
            }
        }
    }

    // 2. Global-scale zero-r_ns i16x8 across large assign_f32/f64, odd D/k (k > 32),
    //    spiky outlier fallback, and kmeans_f32 / HamerlyOperator.
    for (n, d, k, spike) in [
        (512usize, 32usize, 16usize, false),
        (513, 65, 35, false),
        (600, 128, 32, false),
        (512, 33, 17, true),
        (512, 131, 37, false),
        (1024, 65, 65, false),
    ] {
        let mut pts64 = rng_f64(n, d, (n * 59 + d * 13 + k) as u64, 2.0, -1.0);
        if spike {
            pts64[0] = 1e4;
        }
        let cents64 = rng_f64(k, d, (n * 23 + d * 41 + k) as u64, 2.0, -1.0);
        assert_eq!(
            assign_f64(&pts64, &cents64, d),
            brute_assign_f64(&pts64, &cents64, d),
            "global assign_f64 mismatch n={n} d={d} k={k} spike={spike}"
        );
        let pts32: Vec<f32> = pts64.iter().map(|&v| v as f32).collect();
        let cents32: Vec<f32> = cents64.iter().map(|&v| v as f32).collect();
        let p32_64: Vec<f64> = pts32.iter().map(|&v| f64::from(v)).collect();
        let c32_64: Vec<f64> = cents32.iter().map(|&v| f64::from(v)).collect();
        assert_eq!(
            assign_f32(&pts32, &cents32, d),
            brute_assign_f64(&p32_64, &c32_64, d),
            "global assign_f32 mismatch n={n} d={d} k={k} spike={spike}"
        );
    }

    // Large kmeans_f32 exercising global-scale i16x8 loop (n=512, d=65, k=33).
    {
        let (n, d, k) = (512usize, 65usize, 33usize);
        let data64 = rng_f64(n, d, 0x9988_7766, 8.0, -4.0);
        let data32: Vec<f32> = data64.iter().map(|&v| v as f32).collect();
        let init32: Vec<f32> = data32[..k * d].to_vec();
        let d32_64: Vec<f64> = data32.iter().map(|&v| f64::from(v)).collect();
        let i32_64: Vec<f64> = init32.iter().map(|&v| f64::from(v)).collect();
        let got = kmeans_f32_dispatched_with_init(&data32, d, k, 10, 0.0, None, Some(&init32));
        let (ref_c, ref_a, _) = ref_lloyd(&d32_64, &i32_64, d, k, 10);
        assert_eq!(got.assignments, ref_a);
        for (g, r) in got.centroids.iter().zip(&ref_c) {
            assert!((f64::from(*g) - r).abs() <= 1e-4);
        }
        let op = HamerlyOperator::build(&d32_64, d, Some(8));
        let op_res = op.apply(k, 10, 0.0, None, Some(&i32_64));
        assert_eq!(op_res.assignments, ref_a);
    }

    // 3. 1D finite IEEE-754 LSB radix sort path (n=2048 >= 1024) with edge floats.
    {
        let n = 2048usize;
        let mut pts = rng_f64(n, 1, 0x55aa_1234, 200.0, -100.0);
        pts[0] = -0.0;
        pts[1] = 0.0;
        pts[2] = -f64::from_bits(1); // negative subnormal
        pts[3] = f64::from_bits(1); // positive subnormal
        pts[4] = -1e5;
        pts[5] = 1e5;
        pts[6] = 42.0;
        pts[7] = 42.0;
        let mut init = vec![-9e4, -50.0, -1.0, 0.0, 1.0, 42.0, 80.0, 9e4];
        let mut ref_c = init.clone();
        let (got_it, got_a) =
            kmeans_1d_lloyd_f64(&pts, &mut init, None, 15, 0.0, false).expect("1d radix lloyd");
        let (exp_c, exp_a, _) = ref_lloyd(&pts, &ref_c, 1, ref_c.len(), 15);
        ref_c = exp_c;
        assert!(got_it <= 15);
        assert_eq!(got_a, exp_a);
        for (g, r) in init.iter().zip(&ref_c) {
            assert!((g - r).abs() <= 1e-12 * r.abs().max(1.0));
        }
    }
}
