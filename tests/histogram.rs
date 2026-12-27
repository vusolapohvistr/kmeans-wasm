//! Differential checks for `collapse` and proof that weighted clustering is
//! bit-identical to clustering the expanded pixels.

use kmeans_wasm::kmeans_triangle::{Optional, hamerly_kmeans_dispatched_weighted};
use kmeans_wasm::packed_histogram::collapse;
use std::collections::HashMap;

type Row = (Vec<u8>, u32);

fn as_rows(points: &[f64], weights: &[f64], components: usize) -> Vec<Row> {
    let mut rows: Vec<Row> = points
        .chunks_exact(components)
        .zip(weights)
        .map(|(r, w)| (r.iter().map(|v| *v as u8).collect(), *w as u32))
        .collect();
    rows.sort();
    rows
}

fn ref_rows(pixels: &[u8], components: usize) -> Vec<Row> {
    let mut counts: HashMap<Vec<u8>, u32> = HashMap::new();
    for px in pixels.chunks_exact(components) {
        *counts.entry(px.to_vec()).or_insert(0) += 1;
    }
    let mut rows: Vec<Row> = counts.into_iter().collect();
    rows.sort();
    rows
}

fn pixels_of(count: usize, components: usize, distinct: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(count * components);
    for i in 0..count {
        let pick = i % distinct;
        for ch in 0..components {
            out.push(((pick * 37 + ch * 11) % 256) as u8);
        }
    }
    out
}

fn bijection_rgb(pixels: usize, distinct: usize) -> Vec<u8> {
    let mut data = Vec::with_capacity(pixels * 3);
    for i in 0..pixels {
        let c = i % distinct;
        data.extend_from_slice(&[(c / 65536) as u8, ((c / 256) % 256) as u8, (c % 256) as u8]);
    }
    data
}

#[test]
fn agrees_with_hashmap_across_shapes_and_extremes() {
    let mut cases = 0;
    for components in [3usize, 4] {
        for count in [1usize, 2, 3, 17, 1000, 4096, 60_000] {
            for distinct in [1usize, 2, 3, 7, 64, 1000, 4096] {
                if distinct > count {
                    continue;
                }
                let pixels = pixels_of(count, components, distinct);
                let got = collapse(&pixels, components).expect("collapses");
                let want = ref_rows(&pixels, components);
                assert_eq!(got.distinct, want.len());
                assert_eq!(got.weights.iter().sum::<f64>(), count as f64);
                assert_eq!(as_rows(&got.points, &got.weights, components), want);
                cases += 1;
            }
        }
        assert!(collapse(&[], components).is_none());
        let one = vec![9u8; components];
        let found = collapse(&one, components).expect("one pixel collapses");
        assert_eq!((found.distinct, found.weights), (1, vec![1.0]));

        let mut extremes = vec![0u8; components * 10];
        for v in [255u8, 0, 128, 1, 0, 255] {
            extremes.extend_from_slice(&[v; 4][..components]);
        }
        let got = collapse(&extremes, components).expect("extremes collapse");
        assert_eq!(
            as_rows(&got.points, &got.weights, components),
            ref_rows(&extremes, components)
        );

        for len in 1..(components * 3) {
            if let Some(found) = collapse(&vec![7u8; len], components) {
                let total: u32 = found.weights.iter().map(|w| *w as u32).sum();
                assert!(total <= (len / components) as u32);
            }
        }
    }
    assert!(cases > 50);
}

#[test]
fn table_boundary_and_long_period_repetition() {
    let limit = 196_608;
    assert_eq!(
        collapse(&bijection_rgb(limit - 1, limit - 1), 3).map(|c| c.distinct),
        Some(limit - 1)
    );
    assert_eq!(
        collapse(&bijection_rgb(limit, limit), 3).map(|c| c.distinct),
        Some(limit)
    );
    assert!(collapse(&bijection_rgb(limit + 1, limit + 1), 3).is_none());

    for distinct in [150_000usize, 90_000, 48_000] {
        let got = collapse(&bijection_rgb(480_000, distinct), 3).expect("should collapse");
        assert_eq!(got.distinct, distinct);
        assert_eq!(got.weights.iter().sum::<f64>(), 480_000.0);
    }
    assert!(collapse(&bijection_rgb(480_000, 240_000), 3).is_none());
}

#[test]
fn weighted_clustering_is_bit_exact_across_many_starts() {
    let mut data = Vec::with_capacity(240 * 180 * 3);
    for y in 0..180usize {
        for x in 0..240usize {
            for ch in 0..3usize {
                data.push(
                    ((x as f64 / 240.0) * 210.0 + (y as f64 / 180.0) * 45.0 + ch as f64 * 13.0)
                        as u8,
                );
            }
        }
    }
    let collapsed = collapse(&data, 3).expect("gradient collapses");
    let wide: Vec<f64> = data.iter().copied().map(f64::from).collect();

    let mut state = 0xfeed_face_cafe_beefu64;
    let mut next = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 33) as usize) % collapsed.distinct
    };

    for k in [2usize, 3, 6, 12, 24] {
        for _ in 0..4 {
            let mut seeds = Vec::with_capacity(k * 3);
            for _ in 0..k {
                let pick = next();
                seeds.extend_from_slice(&collapsed.points[pick * 3..pick * 3 + 3]);
            }
            let full = hamerly_kmeans_dispatched_weighted(
                k,
                100,
                0.0,
                &wide,
                3,
                Optional {
                    initial_centroids: Some(&seeds),
                    ..Default::default()
                },
            );
            let reduced = hamerly_kmeans_dispatched_weighted(
                k,
                100,
                0.0,
                &collapsed.points,
                3,
                Optional {
                    weights: Some(&collapsed.weights),
                    initial_centroids: Some(&seeds),
                    ..Default::default()
                },
            );
            assert_eq!(full.centroids, reduced.centroids, "k={k}");
            assert_eq!(full.iterations, reduced.iterations, "k={k}");
        }
    }
}
