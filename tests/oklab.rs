use kmeans_wasm::oklab::{oklab_to_srgb_u8, srgb_u8_to_oklab};
use kmeans_wasm::{apply_palette_oklab, emeans_oklab, kmeans_oklab};

fn reference_oklab_map(pixels: &[u8], palette: &[u8], components: usize) -> Vec<u8> {
    let pal_lab: Vec<[f64; 3]> = palette
        .chunks_exact(components)
        .map(|p| srgb_u8_to_oklab(p[0], p[1], p[2]))
        .collect();
    let mut out = Vec::with_capacity((pixels.len() / components) * 4);
    for px in pixels.chunks_exact(components) {
        let [l, a, b] = srgb_u8_to_oklab(px[0], px[1], px[2]);
        let mut best = 0usize;
        let mut best_d = f64::INFINITY;
        for (i, &[pl, pa, pb]) in pal_lab.iter().enumerate() {
            let d = (l - pl) * (l - pl) + (a - pa) * (a - pa) + (b - pb) * (b - pb);
            if d < best_d {
                best_d = d;
                best = i;
            }
        }
        let base = best * components;
        out.extend_from_slice(&[
            palette[base],
            palette[base + 1],
            palette[base + 2],
            if components == 4 {
                palette[base + 3]
            } else {
                255
            },
        ]);
    }
    out
}

#[test]
fn roundtrips_grays_primaries_and_dense_grid() {
    for g in 0u8..=255 {
        let [l, a, b] = srgb_u8_to_oklab(g, g, g);
        assert!(a.abs() < 1e-5 && b.abs() < 1e-5);
        assert_eq!(oklab_to_srgb_u8(l, a, b), [g, g, g]);
    }
    for r in (0..=255).step_by(17) {
        for g in (0..=255).step_by(17) {
            for b in (0..=255).step_by(17) {
                let [l, a, ob] = srgb_u8_to_oklab(r, g, b);
                assert_eq!(oklab_to_srgb_u8(l, a, ob), [r, g, b]);
            }
        }
    }
}

#[test]
fn quantizes_and_recovers_separated_colors() {
    let groups = [[220u8, 40, 40], [40, 200, 60], [40, 60, 230]];
    let mut rgb = Vec::new();
    for _ in 0..80 {
        for g in groups {
            rgb.extend_from_slice(&g);
        }
    }
    for pal in [
        kmeans_oklab(&rgb, 3, 30, None, Some(42)).unwrap(),
        emeans_oklab(&rgb, 3, Some(5), None, Some(42)).unwrap(),
    ] {
        assert_eq!(pal.len(), 9);
        for g in groups {
            assert!(
                pal.as_chunks::<3>()
                    .0
                    .iter()
                    .any(|c| { (0..3).all(|i| c[i].abs_diff(g[i]) <= 1) }),
                "missing {g:?} in {pal:?}"
            );
        }
    }
}

#[test]
fn apply_palette_oklab_matches_reference_on_table_and_fallback_paths() {
    assert!(apply_palette_oklab(&[], &[0, 0, 0], 3).unwrap().is_empty());

    // Hash-table path for both RGB and RGBA, including duplicate-entry ties.
    let palette3 = [255u8, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255, 128, 128, 128];
    let mut px3 = Vec::with_capacity(4096 * 3);
    for i in 0..4096 {
        let p = i % 64;
        px3.extend_from_slice(&[(p * 4) as u8, ((p * 7) % 256) as u8, ((p * 13) % 256) as u8]);
    }
    assert_eq!(
        apply_palette_oklab(&px3, &palette3, 3).unwrap(),
        reference_oklab_map(&px3, &palette3, 3)
    );

    let rgba = [255u8, 0, 0, 120, 0, 255, 0, 40, 10, 20, 200, 180];
    let pal4 = [255u8, 0, 0, 255, 0, 255, 0, 50, 0, 0, 255, 200];
    assert_eq!(
        apply_palette_oklab(&rgba, &pal4, 4).unwrap(),
        reference_oklab_map(&rgba, &pal4, 4)
    );

    // Uncollapsed fallback path (> 196,608 distinct RGB values).
    const DISTINCT: usize = 200_000;
    let mut big = Vec::with_capacity(DISTINCT * 3);
    for i in 0..DISTINCT {
        big.extend_from_slice(&[
            (i % 256) as u8,
            ((i / 256) % 256) as u8,
            ((i / 65536) % 256) as u8,
        ]);
    }
    assert!(kmeans_wasm::packed_histogram::collapse(&big, 3).is_none());
    let got = apply_palette_oklab(&big, &palette3, 3).unwrap();
    let want = reference_oklab_map(&big, &palette3, 3);
    assert_eq!(got, want);
}

#[test]
fn oklab_4x_simd_matches_scalar_and_rgba_uncollapsed() {
    use fearless_simd::{Level, dispatch};
    use kmeans_wasm::oklab::srgb_u8_to_oklab_4x_f32;

    let samples: [[u8; 3]; 8] = [
        [0, 0, 0],
        [255, 255, 255],
        [255, 0, 0],
        [0, 255, 0],
        [0, 0, 255],
        [1, 2, 3],
        [128, 64, 200],
        [254, 253, 1],
    ];
    dispatch!(Level::baseline(), simd => {
        for chunk in samples.as_chunks::<4>().0 {
            let batch = srgb_u8_to_oklab_4x_f32(simd, *chunk);
            for (i, &[r, g, b]) in chunk.iter().enumerate() {
                let s = srgb_u8_to_oklab(r, g, b);
                for c in 0..3 {
                    assert!(
                        (f64::from(batch[i][c]) - s[c]).abs() < 1e-5,
                        "mismatch for [{r}, {g}, {b}] ch={c}: simd={} scalar={}",
                        batch[i][c],
                        s[c]
                    );
                }
            }
        }
    });

    // RGBA with differing alpha values collapses on 24-bit RGB key and maps identically.
    let pal4 = [
        255u8, 0, 0, 10, 0, 255, 0, 20, 0, 0, 255, 30, 128, 128, 128, 40,
    ];
    let mut rgba_big = Vec::with_capacity(2049 * 4);
    for i in 0..2049usize {
        rgba_big.extend_from_slice(&[
            (i % 256) as u8,
            ((i * 17) % 256) as u8,
            ((i * 53) % 256) as u8,
            ((i * 7) % 256) as u8,
        ]);
    }
    assert_eq!(
        apply_palette_oklab(&rgba_big, &pal4, 4).unwrap(),
        reference_oklab_map(&rgba_big, &pal4, 4)
    );
    // Out-of-gamut OKLab values clamp cleanly to [0, 255].
    assert_eq!(oklab_to_srgb_u8(2.0, 0.0, 0.0), [255, 255, 255]);
    assert_eq!(oklab_to_srgb_u8(2.0, 1.0, -1.0), [255, 0, 255]);
    assert_eq!(oklab_to_srgb_u8(-1.0, 0.0, 0.0), [0, 0, 0]);
    assert_eq!(oklab_to_srgb_u8(-1.0, -1.0, 1.0), [0, 255, 0]);
}
