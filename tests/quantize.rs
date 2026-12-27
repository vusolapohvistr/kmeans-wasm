use kmeans_wasm::{kmeans_rgb, kmeans_rgba};

fn sq_dist(a: &[u8; 3], b: &[u8; 3]) -> f64 {
    (0..3)
        .map(|c| {
            let d = f64::from(a[c]) - f64::from(b[c]);
            d * d
        })
        .sum()
}

fn nearest(palette: &[[u8; 3]], px: &[u8; 3]) -> [u8; 3] {
    palette
        .iter()
        .copied()
        .min_by(|a, b| sq_dist(px, a).total_cmp(&sq_dist(px, b)))
        .expect("non-empty palette")
}

#[test]
fn clusters_alpha_and_preserves_distinct_rgb_alpha() {
    let mut rgba = Vec::new();
    for i in 0..64u8 {
        rgba.extend_from_slice(&[i * 4, 128, 64, if i % 2 == 0 { 0 } else { 255 }]);
    }
    let alphas: Vec<u8> = kmeans_rgba(&rgba, 2, 100, Some(0.001), Some(7))
        .unwrap()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| c[3])
        .collect();
    assert!(alphas.contains(&0) && alphas.contains(&255));

    let mut same_rgb = Vec::new();
    for a in [0u8, 255] {
        for _ in 0..500 {
            same_rgb.extend_from_slice(&[10, 20, 30, a]);
        }
    }
    let entries = kmeans_rgba(&same_rgb, 2, 100, Some(0.1), Some(7)).unwrap();
    let mut got_a: Vec<u8> = entries.as_chunks::<4>().0.iter().map(|e| e[3]).collect();
    got_a.sort_unstable();
    assert_eq!(got_a, vec![0, 255]);
    for e in entries.as_chunks::<4>().0 {
        assert_eq!(&e[..3], &[10, 20, 30]);
    }
}

#[test]
fn solid_repeated_and_degenerate_inputs_never_emit_spurious_black() {
    for fill in [0u8, 64, 128, 255] {
        let rgb = vec![fill; 3 * 4096];
        let pal = kmeans_rgb(&rgb, 16, 100, Some(0.1), Some(1)).unwrap();
        assert_eq!(pal.len(), 48);
        assert!(pal.iter().all(|&v| v == fill));
    }

    let one = kmeans_rgb(&[10, 20, 30], 2, 100, Some(0.1), None).unwrap();
    assert_eq!(one, vec![10, 20, 30, 10, 20, 30]);

    let two = vec![10u8, 20, 30, 200, 100, 50];
    let pal = kmeans_rgb(&two, 8, 100, Some(0.1), None).unwrap();
    assert_eq!(pal.len(), 24);
    for c in pal.as_chunks::<3>().0 {
        assert!(two.as_chunks::<3>().0.contains(c));
    }

    let mut repeated = Vec::new();
    for i in 0..8192 {
        let p = i % 40;
        repeated.extend_from_slice(&[(p * 6) as u8, (p * 3) as u8, (255 - p * 6) as u8]);
    }
    let pal = kmeans_rgb(&repeated, 16, 100, Some(0.001), Some(3)).unwrap();
    assert!(!pal.as_chunks::<3>().0.contains(&[0, 0, 0]));
}

#[test]
fn flat_input_threshold_and_solid_black_key() {
    let mut flat = Vec::new();
    for i in 0..4096 {
        let band = (i / 512) % 8;
        flat.extend_from_slice(&[
            (band * 32) as u8,
            (band * 16) as u8,
            255 - (band * 32) as u8,
        ]);
    }
    assert_eq!(
        kmeans_rgb(&flat, 8, 100, None, Some(5)).unwrap(),
        kmeans_rgb(&flat, 8, 100, Some(0.0), Some(5)).unwrap()
    );

    let mut bw = vec![0u8; 3 * 900];
    bw.extend(std::iter::repeat_n(255u8, 3 * 100));
    let pal = kmeans_rgb(&bw, 2, 100, Some(0.1), Some(9)).unwrap();
    let p3 = pal.as_chunks::<3>().0;
    assert!(p3.contains(&[0, 0, 0]) && p3.contains(&[255, 255, 255]));
}

#[test]
fn k_at_or_below_distinct_is_distinct_reachable_and_exact() {
    let groups = [
        [0u8, 0, 0],
        [255, 255, 255],
        [255, 0, 0],
        [0, 255, 0],
        [0, 0, 255],
        [255, 255, 0],
        [0, 255, 255],
        [255, 0, 255],
    ];
    let mut rgb = Vec::new();
    for (i, g) in groups.iter().enumerate() {
        for _ in 0..(200 + i * 37) {
            rgb.extend_from_slice(g);
        }
    }
    let input = rgb.as_chunks::<3>().0;
    for k in 2..=groups.len() {
        let pal = kmeans_rgb(&rgb, k, 100, Some(0.1), Some(42)).unwrap();
        let p3 = pal.as_chunks::<3>().0;
        let mut uniq = p3.to_vec();
        uniq.sort_unstable();
        uniq.dedup();
        assert_eq!(uniq.len(), k);

        let mut mapped: Vec<[u8; 3]> = input.iter().map(|px| nearest(p3, px)).collect();
        mapped.sort_unstable();
        mapped.dedup();
        assert_eq!(mapped.len(), k);
        if k == groups.len() {
            for px in input {
                assert_eq!(nearest(p3, px), *px);
            }
        }
    }

    let mut close = Vec::with_capacity(600 * 3);
    for i in 0..600 {
        close.extend_from_slice(&[100, 100, 100 + (i % 2) as u8]);
    }
    let pal = kmeans_rgb(&close, 2, 100, Some(0.1), Some(11)).unwrap();
    let p3 = pal.as_chunks::<3>().0;
    let mut mapped: Vec<[u8; 3]> = close
        .as_chunks::<3>()
        .0
        .iter()
        .map(|px| nearest(p3, px))
        .collect();
    mapped.sort_unstable();
    mapped.dedup();
    assert_eq!(mapped.len(), 2);
}
