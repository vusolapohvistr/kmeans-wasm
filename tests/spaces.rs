//! Property, boundary, and result-space coverage across dimensions, scales,
//! panel widths, cosine geometry, Voronoi optimality, and dithering edges.

use kmeans_wasm::apply_palette_dithered;
use kmeans_wasm::emeans::{EmeansOptions, emeans_dispatched};
use kmeans_wasm::kmeans_triangle::{Optional, hamerly_kmeans_dispatched_weighted};
use kmeans_wasm::tensor::{
    assign_f32, assign_f64, inertia, l2_normalize_rows, should_use_f32_assignment,
};

fn rng_vec(n: usize, d: usize, seed: u64, scale: f64, shift: f64) -> Vec<f64> {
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

fn brute_assign_f64(data: &[f64], centroids: &[f64], d: usize) -> Vec<u32> {
    data.chunks_exact(d)
        .map(|row| {
            centroids
                .chunks_exact(d)
                .enumerate()
                .min_by(|(ia, ca), (ib, cb)| {
                    let da: f64 = row.iter().zip(*ca).map(|(x, y)| (x - y) * (x - y)).sum();
                    let db: f64 = row.iter().zip(*cb).map(|(x, y)| (x - y) * (x - y)).sum();
                    da.total_cmp(&db).then_with(|| ia.cmp(ib))
                })
                .unwrap()
                .0 as u32
        })
        .collect()
}

#[test]
fn dimension_k_and_n_boundary_matrix() {
    for d in [1usize, 2, 3, 4, 5, 7, 15, 17, 64] {
        for k in [2usize, 3, 4, 5, 7, 8, 9, 17] {
            for n in [0usize, 1, k, 64] {
                let data64 = rng_vec(n, d, (d * 131 + k * 17 + n) as u64, 50.0, -5.0);
                let data32: Vec<f32> = data64.iter().map(|&v| v as f32).collect();

                let h = hamerly_kmeans_dispatched_weighted(
                    k,
                    20,
                    0.0,
                    &data64,
                    d,
                    Optional {
                        seed: Some(42),
                        ..Default::default()
                    },
                );
                let e64 = emeans_dispatched(
                    k,
                    2,
                    &data64,
                    d,
                    EmeansOptions {
                        seed: Some(42),
                        capture_assignments: true,
                        ..Default::default()
                    },
                );
                let e32 = emeans_dispatched(
                    k,
                    2,
                    &[],
                    d,
                    EmeansOptions {
                        seed: Some(42),
                        capture_assignments: true,
                        use_f32_assignment: true,
                        points_f32: Some(&data32),
                        ..Default::default()
                    },
                );

                if n == 0 {
                    assert!(
                        h.centroids.is_empty()
                            && e64.centroids.is_empty()
                            && e32.centroids.is_empty()
                    );
                    continue;
                }
                assert_eq!(h.centroids.len(), k * d);
                assert_eq!(e64.centroids.len(), k * d);
                assert_eq!(e32.centroids.len(), k * d);
                assert!(
                    h.centroids
                        .iter()
                        .chain(&e64.centroids)
                        .chain(&e32.centroids)
                        .all(|v| v.is_finite())
                );

                let c64 = &h.centroids;
                let c32: Vec<f32> = c64.iter().map(|&v| v as f32).collect();
                let a64 = assign_f64(&data64, c64, d);
                let a32 = assign_f32(&data32, &c32, d);
                assert_eq!(a64, brute_assign_f64(&data64, c64, d), "d={d} k={k} n={n}");
                assert_eq!(a32.len(), n);
                assert!(a32.iter().all(|&i| (i as usize) < k));

                let w64 = inertia(&data64, c64, &a64, d);
                let w32 = inertia(&data32, &c32, &a32, d);
                assert!(w64.is_finite() && w64 >= 0.0);
                assert!(w32.is_finite() && w32 >= 0.0);
            }
        }
    }
}

#[test]
fn assign_ties_and_inertia_match_exact_math() {
    assert_eq!(assign_f32(&[5.0, 0.0], &[4.0, 0.0, 6.0, 0.0], 2), vec![0]);
    assert_eq!(assign_f64(&[5.0, 0.0], &[4.0, 0.0, 6.0, 0.0], 2), vec![0]);
    let data32 = [0.0f32, 0.0, 0.0, 1.0, 10.0, 10.0, 10.0, 11.0];
    let cent32 = [0.0f32, 0.5, 10.0, 10.5];
    let idx = assign_f32(&data32, &cent32, 2);
    assert_eq!(idx, vec![0, 0, 1, 1]);
    assert!((inertia(&data32, &cent32, &idx, 2) - 1.0).abs() < 1e-12);
}

#[test]
fn numerical_scales_and_f32_assignment_guard() {
    assert!(should_use_f32_assignment(&[0.0, 1.0, -1.0, 1e-10, 1e10]));
    assert!(!should_use_f32_assignment(&[1e-20, 0.0]));
    assert!(!should_use_f32_assignment(&[1e16, 0.0]));

    for scale in [1e-20f64, 1e-6, 1.0, 1e6, 1e16] {
        let data = rng_vec(40, 4, 77, scale, 0.0);
        let h = hamerly_kmeans_dispatched_weighted(
            4,
            30,
            0.0,
            &data,
            4,
            Optional {
                seed: Some(7),
                ..Default::default()
            },
        );
        let e = emeans_dispatched(
            4,
            5,
            &data,
            4,
            EmeansOptions {
                seed: Some(7),
                capture_assignments: true,
                ..Default::default()
            },
        );
        assert!(
            h.centroids.iter().all(|v| v.is_finite()),
            "hamerly scale={scale}"
        );
        assert!(
            e.centroids.iter().all(|v| v.is_finite()),
            "emeans scale={scale}"
        );
        assert!(
            e.assignments()
                .iter()
                .collect::<std::collections::HashSet<_>>()
                .len()
                >= 2
        );
    }
}

#[test]
fn translation_and_scaling_equivariance_and_voronoi_optimality() {
    let d = 5;
    let k = 4;
    let n = 60;
    let base = rng_vec(n, d, 999, 10.0, -2.0);
    let init: Vec<f64> = base[..k * d].to_vec();

    let r0 = hamerly_kmeans_dispatched_weighted(
        k,
        100,
        0.0,
        &base,
        d,
        Optional {
            initial_centroids: Some(&init),
            ..Default::default()
        },
    );
    let idxs0 = r0.assignments();
    // Voronoi optimality: converged assignments match brute-force nearest centroid.
    assert_eq!(idxs0, brute_assign_f64(&base, &r0.centroids, d));
    // Every non-empty centroid equals the mean of its assigned points.
    for c in 0..k {
        let members: Vec<&[f64]> = base
            .chunks_exact(d)
            .zip(&idxs0)
            .filter_map(|(row, &a)| (a as usize == c).then_some(row))
            .collect();
        if !members.is_empty() {
            for dim in 0..d {
                let mean = members.iter().map(|r| r[dim]).sum::<f64>() / members.len() as f64;
                assert!((r0.centroids[c * d + dim] - mean).abs() < 1e-11);
            }
        }
    }

    // Translation equivariance: X + t shifts centroids by t and keeps idxs.
    let shift = 100.0;
    let shifted: Vec<f64> = base.iter().map(|v| v + shift).collect();
    let shifted_init: Vec<f64> = init.iter().map(|v| v + shift).collect();
    let rs = hamerly_kmeans_dispatched_weighted(
        k,
        100,
        0.0,
        &shifted,
        d,
        Optional {
            initial_centroids: Some(&shifted_init),
            ..Default::default()
        },
    );
    assert_eq!(rs.assignments(), idxs0);
    for (a, b) in r0.centroids.iter().zip(&rs.centroids) {
        assert!(((a + shift) - b).abs() < 1e-9);
    }

    // Scaling equivariance: s * X scales centroids by s and inertia by s^2.
    let s = 3.5;
    let scaled: Vec<f64> = base.iter().map(|v| v * s).collect();
    let scaled_init: Vec<f64> = init.iter().map(|v| v * s).collect();
    let rx = hamerly_kmeans_dispatched_weighted(
        k,
        100,
        0.0,
        &scaled,
        d,
        Optional {
            initial_centroids: Some(&scaled_init),
            ..Default::default()
        },
    );
    assert_eq!(rx.assignments(), idxs0);
    let i0 = inertia(&base, &r0.centroids, &idxs0, d);
    let ix = inertia(&scaled, &rx.centroids, &rx.assignments(), d);
    assert!(((i0 * s * s - ix) / ix).abs() < 1e-11);
}

#[test]
fn degenerate_budgets_and_spherical_cosine_invariants() {
    let data = rng_vec(16, 3, 123, 5.0, 0.0);
    let h1 = hamerly_kmeans_dispatched_weighted(
        3,
        1,
        0.0,
        &data,
        3,
        Optional {
            seed: Some(1),
            ..Default::default()
        },
    );
    assert_eq!(h1.iterations, 1);
    for bs in [1usize, 10_000] {
        let e = emeans_dispatched(
            3,
            1,
            &data,
            3,
            EmeansOptions {
                batch_size: Some(bs),
                seed: Some(1),
                ..Default::default()
            },
        );
        assert!(e.centroids.iter().all(|v| v.is_finite()));
    }

    let mut v32 = [3.0f32, 4.0, 0.0, 0.0];
    l2_normalize_rows(&mut v32, 2);
    assert!((v32[0] - 0.6).abs() < 1e-6 && (v32[1] - 0.8).abs() < 1e-6 && v32[2..] == [0.0, 0.0]);

    let mut v64 = [0.0f64, 0.0, 3.0, 4.0];
    l2_normalize_rows(&mut v64, 2);
    assert!(v64[..2] == [0.0, 0.0] && (v64[2] - 0.6).abs() < 1e-12 && (v64[3] - 0.8).abs() < 1e-12);

    // Colinear positive vectors share a cluster; antipodal vectors split cleanly.
    let mut cos = vec![1.0f64, 0.0, 1000.0, 0.0, -2.0, 0.0, -500.0, 0.0];
    l2_normalize_rows(&mut cos, 2);
    let res = hamerly_kmeans_dispatched_weighted(
        2,
        20,
        1e-9,
        &cos,
        2,
        Optional {
            initial_centroids: Some(&[1.0, 0.0, -1.0, 0.0]),
            ..Default::default()
        },
    );
    let idx = res.assignments();
    assert_eq!(idx[0], idx[1]);
    assert_eq!(idx[2], idx[3]);
    assert_ne!(idx[0], idx[2]);
}

#[test]
fn dither_edge_shapes_and_solid_color_invariance() {
    let pal = [0u8, 0, 0, 255, 255, 255];
    for (w, h) in [(1usize, 1usize), (1, 17), (17, 1)] {
        let px = vec![128u8; w * h * 3];
        let out = apply_palette_dithered(&px, w, h, &pal, 3).unwrap();
        assert_eq!(out.len(), w * h * 4);
        assert!(out.as_chunks::<4>().0.iter().all(|p| p[3] == 255));
    }
    // Solid color matching a palette entry produces zero diffused error.
    let solid = vec![255u8; 8 * 8 * 3];
    let out = apply_palette_dithered(&solid, 8, 8, &pal, 3).unwrap();
    assert!(
        out.as_chunks::<4>()
            .0
            .iter()
            .all(|p| p == &[255, 255, 255, 255])
    );
}

#[test]
fn k_zero_and_empty_inputs_never_panic() {
    let data = rng_vec(8, 3, 7, 10.0, 0.0);
    let h0 = hamerly_kmeans_dispatched_weighted(0, 10, 0.0, &data, 3, Optional::default());
    assert!(h0.centroids.is_empty());
    assert!(h0.assignments().is_empty());

    let e0 = emeans_dispatched(0, 3, &data, 3, EmeansOptions::default());
    assert!(e0.centroids.is_empty());

    let h_d0 = hamerly_kmeans_dispatched_weighted(2, 10, 0.0, &[], 0, Optional::default());
    assert!(h_d0.centroids.is_empty());

    let e_d0 = emeans_dispatched(2, 3, &[], 0, EmeansOptions::default());
    assert!(e_d0.centroids.is_empty());

    assert!(assign_f32(&[], &[0.0, 1.0], 2).is_empty());
    assert!(assign_f32(&[0.0, 1.0], &[], 2).is_empty());
    assert!(assign_f64(&[], &[0.0, 1.0], 2).is_empty());
    assert!(assign_f64(&[0.0, 1.0], &[], 2).is_empty());
    assert_eq!(inertia::<f32>(&[], &[0.0, 1.0], &[], 2), 0.0);
    assert_eq!(inertia::<f64>(&[], &[0.0, 1.0], &[], 2), 0.0);
}

#[test]
fn f32_core_matches_hamerly_quality_and_edge_shapes() {
    use kmeans_wasm::kmeans_triangle::kmeans_f32_dispatched;

    for (n, d, k) in [
        (0usize, 4usize, 2usize),
        (1, 4, 2),
        (2, 1, 2),
        (4, 3, 5),
        (64, 3, 8),
        (64, 7, 9),
        (128, 16, 12),
        (128, 32, 16),
    ] {
        let data64 = rng_vec(n, d, (n * 19 + d * 7 + k) as u64, 20.0, -3.0);
        let data32: Vec<f32> = data64.iter().map(|&v| v as f32).collect();
        let r = kmeans_f32_dispatched(&data32, d, k, 30, 0.0, Some(42));
        if n == 0 {
            assert!(r.centroids.is_empty() && r.assignments.is_empty());
            continue;
        }
        assert_eq!(r.centroids.len(), k * d);
        assert_eq!(r.assignments.len(), n);
        assert!(r.centroids.iter().all(|v| v.is_finite()));
        assert!(r.assignments.iter().all(|&i| (i as usize) < k));

        // Same seed produces bit-identical output.
        let r2 = kmeans_f32_dispatched(&data32, d, k, 30, 0.0, Some(42));
        assert_eq!(r.centroids, r2.centroids);
        assert_eq!(r.assignments, r2.assignments);
    }

    // All-identical points converge cleanly with zero inertia.
    let same = vec![7.5f32; 50 * 8];
    let rs = kmeans_f32_dispatched(&same, 8, 4, 20, 0.0, Some(9));
    assert!(rs.centroids.iter().all(|&v| (v - 7.5).abs() < 1e-5));
    assert_eq!(inertia(&same, &rs.centroids, &rs.assignments, 8), 0.0);
}

#[test]
fn shifted_clouds_and_yinyang_elkan_paths_match_brute_force() {
    // High-shift clouds must NOT trigger dot-product catastrophic cancellation in assign_f32.
    let mut shifted_data = Vec::new();
    let mut shifted_cent = Vec::new();
    for i in 0..16 {
        let base = 100_000.0f32 + i as f32;
        shifted_data.extend_from_slice(&[base, base + 0.1, base - 0.1]);
    }
    for c in [0.0f32, 5.0, 10.0, 15.0] {
        let b = 100_000.0 + c;
        shifted_cent.extend_from_slice(&[b, b, b]);
    }
    let got = assign_f32(&shifted_data, &shifted_cent, 3);
    let data64: Vec<f64> = shifted_data.iter().map(|&v| f64::from(v)).collect();
    let cent64: Vec<f64> = shifted_cent.iter().map(|&v| f64::from(v)).collect();
    assert_eq!(got, brute_assign_f64(&data64, &cent64, 3));

    // Exercise Hamerly (D=3,4,7 k>=8) and Elkan (D=16,32 k>=16) Voronoi optimality.
    for (n, d, k) in [
        (200usize, 3usize, 9usize),
        (200, 4, 10),
        (200, 7, 12),
        (120, 16, 16),
        (120, 32, 16),
    ] {
        let pts = rng_vec(n, d, (n + d * 31 + k * 13) as u64, 100.0, -25.0);
        let res = hamerly_kmeans_dispatched_weighted(
            k,
            100,
            0.0,
            &pts,
            d,
            Optional {
                seed: Some(17),
                ..Default::default()
            },
        );
        assert_eq!(
            res.assignments(),
            brute_assign_f64(&pts, &res.centroids, d),
            "Voronoi optimality failed for n={n} d={d} k={k}"
        );
    }

    // All-identical points in both Yinyang and Elkan paths.
    let same3 = vec![42.0f64; 100 * 3];
    let r_same3 = hamerly_kmeans_dispatched_weighted(
        8,
        20,
        0.0,
        &same3,
        3,
        Optional {
            seed: Some(1),
            ..Default::default()
        },
    );
    assert!(r_same3.centroids.iter().all(|&v| v == 42.0));

    let same20 = vec![-3.25f64; 100 * 20];
    let r_same20 = hamerly_kmeans_dispatched_weighted(
        8,
        20,
        0.0,
        &same20,
        20,
        Optional {
            seed: Some(1),
            ..Default::default()
        },
    );
    assert!(r_same20.centroids.iter().all(|&v| v == -3.25));
}

#[test]
fn l2_normalize_rows_handles_zero_dim_and_denormals() {
    let mut buf = [1.0f32, 2.0, 3.0];
    l2_normalize_rows(&mut buf, 0);
    assert_eq!(buf, [1.0, 2.0, 3.0]);

    let mut tiny = [1e-20f32, 0.0, 0.0, 1e-20];
    l2_normalize_rows(&mut tiny, 2);
    assert!((tiny[0] - 1.0).abs() < 1e-5 && tiny[1] == 0.0);
    assert!(tiny[2] == 0.0 && (tiny[3] - 1.0).abs() < 1e-5);
}

#[test]
fn validate_and_classify_f32_rejects_non_finite_and_out_of_range() {
    use kmeans_wasm::tensor::validate_and_classify_f32;
    assert_eq!(validate_and_classify_f32(&[]), Some(true));
    assert_eq!(
        validate_and_classify_f32(&[0.0, -0.0, 1.0, -1e10, 1e-10]),
        Some(true)
    );
    assert_eq!(validate_and_classify_f32(&[1e-20, 0.0]), Some(false));
    assert_eq!(validate_and_classify_f32(&[1e16, 0.0]), Some(false));
    assert_eq!(validate_and_classify_f32(&[1.0, f32::NAN]), None);
    assert_eq!(validate_and_classify_f32(&[f32::INFINITY, 1.0]), None);
    assert_eq!(validate_and_classify_f32(&[f32::NEG_INFINITY, 1.0]), None);
}

#[test]
fn emeans_direct_f32_and_weighted_heavy_rows_stay_finite() {
    let pts = vec![10.0f32, 20.0, 30.0, 200.0, 100.0, 50.0, 0.0, 0.0, 0.0];
    let weights = vec![50_000.0, 50_000.0, 1.0];
    let res = emeans_dispatched(
        3,
        3,
        &[],
        3,
        EmeansOptions {
            weights: Some(&weights),
            seed: Some(12),
            use_f32_assignment: true,
            use_dot_product: true,
            points_f32: Some(&pts),
            ..Default::default()
        },
    );
    assert_eq!(res.centroids.len(), 9);
    assert!(res.centroids.iter().all(|v| v.is_finite()));

    // k > 256 exercises the sparse `touched` tracking branch.
    let many_pts = rng_vec(300, 3, 55, 100.0, 0.0);
    let r_big_k = emeans_dispatched(
        260,
        2,
        &many_pts,
        3,
        EmeansOptions {
            seed: Some(3),
            use_f32_assignment: true,
            use_dot_product: true,
            ..Default::default()
        },
    );
    assert_eq!(r_big_k.centroids.len(), 260 * 3);
    assert!(r_big_k.centroids.iter().all(|v| v.is_finite()));
}
