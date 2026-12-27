//! Native tests for the e-means entry points and core.

use kmeans_wasm::emeans::{EmeansOptions, emeans_dispatched};
use kmeans_wasm::{emeans_rgb, emeans_rgba};

fn mse(pixels: &[[u8; 3]], palette: &[[u8; 3]]) -> f64 {
    pixels
        .iter()
        .map(|px| {
            palette
                .iter()
                .map(|c| {
                    (0..3)
                        .map(|i| {
                            let d = f64::from(px[i]) - f64::from(c[i]);
                            d * d
                        })
                        .sum::<f64>()
                })
                .fold(f64::MAX, f64::min)
        })
        .sum::<f64>()
        / pixels.len() as f64
}

#[test]
fn packed_rgb_rgba_empty_solid_and_alpha() {
    assert!(emeans_rgb(&[], 2, Some(5), None, None).unwrap().is_empty());
    assert!(emeans_rgba(&[], 2, Some(5), None, None).unwrap().is_empty());

    let rgb = vec![
        255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 0, 0, 255, 255, 255, 0, 255,
    ];
    assert_eq!(
        emeans_rgb(&rgb, 3, Some(5), None, Some(1)).unwrap().len(),
        9
    );

    let mut rgba = Vec::new();
    for i in 0..64u8 {
        rgba.extend_from_slice(&[i * 4, 128, 64, if i % 2 == 0 { 0 } else { 255 }]);
    }
    let alphas: Vec<u8> = emeans_rgba(&rgba, 2, Some(5), Some(8), Some(2))
        .unwrap()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| c[3])
        .collect();
    assert!(alphas.contains(&0) && alphas.contains(&255));

    for fill in [0u8, 64, 128, 255] {
        let solid = vec![fill; 3 * 2048];
        let pal = emeans_rgb(&solid, 16, Some(5), None, Some(3)).unwrap();
        assert_eq!(pal.len(), 48);
        assert!(pal.iter().all(|&v| v == fill));
    }
}

#[test]
fn seed_determinism_and_separated_groups() {
    let mut rgb = Vec::with_capacity(2000 * 3);
    for i in 0..2000u32 {
        let b = i as u8;
        rgb.extend_from_slice(&[b.wrapping_mul(37), b.wrapping_mul(11), b.wrapping_mul(97)]);
    }
    let a = emeans_rgb(&rgb, 8, Some(5), None, Some(12345)).unwrap();
    let b = emeans_rgb(&rgb, 8, Some(5), None, Some(12345)).unwrap();
    let c = emeans_rgb(&rgb, 8, Some(5), None, Some(99999)).unwrap();
    assert_eq!(a, b);
    assert_ne!(a, c);

    let groups = [
        [10u8, 10, 10],
        [10, 200, 10],
        [10, 10, 200],
        [200, 10, 10],
        [200, 200, 10],
        [200, 10, 200],
        [10, 200, 200],
        [200, 200, 200],
    ];
    let mut sep = Vec::new();
    for (i, g) in groups.iter().enumerate() {
        for _ in 0..(100 + i * 37) {
            sep.extend_from_slice(g);
        }
    }
    let pal = emeans_rgb(&sep, groups.len(), Some(5), None, Some(7)).unwrap();
    assert_eq!(mse(sep.as_chunks::<3>().0, pal.as_chunks::<3>().0), 0.0);
}

#[test]
fn weighted_rows_match_expanded_and_handles_edge_shapes() {
    let rows = [[30.0, 40.0], [30.0, 220.0], [220.0, 40.0], [220.0, 220.0]];
    let weights = [100.0, 50.0, 25.0, 200.0];
    let collapsed: Vec<f64> = rows.iter().flatten().copied().collect();
    let expanded: Vec<f64> = rows
        .iter()
        .zip(weights)
        .flat_map(|(r, w)| std::iter::repeat_n(*r, w as usize).flatten())
        .collect();
    let opts = |w| EmeansOptions {
        weights: w,
        initial_centroids: Some(&collapsed),
        batch_size: Some(1000),
        revival_threshold: Some(0.0),
        ..Default::default()
    };
    let w_res = emeans_dispatched(4, 1, &collapsed, 2, opts(Some(&weights)));
    let p_res = emeans_dispatched(4, 1, &expanded, 2, opts(None));
    assert_eq!(w_res.centroids, p_res.centroids);

    let empty = emeans_dispatched(3, 5, &[], 3, EmeansOptions::default());
    assert!(empty.centroids.is_empty() && empty.epochs == 0 && empty.updates == 0);

    let single = emeans_dispatched(8, 5, &[10.0, 20.0, 30.0], 3, EmeansOptions::default());
    assert!(
        single
            .centroids
            .as_chunks::<3>()
            .0
            .iter()
            .all(|c| c == &[10.0, 20.0, 30.0])
    );
}
