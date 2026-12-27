//! Mapping pixels onto a palette.
//!
//! The property that matters is not speed but agreement: `apply_palette` must
//! return byte-for-byte what a caller gets from searching the palette per pixel,
//! because that is what callers do today and any difference would show up as a
//! subtly wrong image rather than an error.

use kmeans_wasm::{apply_palette, apply_palette_dithered, apply_palette_indices};

/// A deliberately naive reference: search the whole palette for every pixel,
/// with a strict `<` so a tie keeps the lower index. This is the loop a caller
/// writes in JavaScript, transcribed.
fn reference(pixels: &[u8], palette: &[u8], components: usize) -> Vec<u8> {
    let pixel_count = pixels.len() / components;
    let mut output = vec![255u8; pixel_count * 4];

    for (index, pixel) in pixels.chunks_exact(components).enumerate() {
        let mut nearest = 0usize;
        let mut nearest_distance = u64::MAX;
        for (entry, centroid) in palette.chunks_exact(components).enumerate() {
            let mut distance = 0u64;
            for channel in 0..components {
                let delta = i64::from(pixel[channel]) - i64::from(centroid[channel]);
                distance += (delta * delta) as u64;
            }
            if distance < nearest_distance {
                nearest_distance = distance;
                nearest = entry;
            }
        }
        let base = nearest * components;
        let target = index * 4;
        output[target] = palette[base];
        output[target + 1] = palette[base + 1];
        output[target + 2] = palette[base + 2];
        output[target + 3] = if components == 4 {
            palette[base + 3]
        } else {
            255
        };
    }

    output
}

/// Deterministic distinct colours, including ties by construction.
fn palette_of(count: usize, components: usize) -> Vec<u8> {
    let mut palette = Vec::with_capacity(count * components);
    for entry in 0..count {
        for channel in 0..components {
            palette.push(((entry * 37 + channel * 11) % 256) as u8);
        }
    }
    palette
}

fn pixels_of(count: usize, components: usize, distinct: usize) -> Vec<u8> {
    let mut pixels = Vec::with_capacity(count * components);
    for index in 0..count {
        let pick = index % distinct;
        for channel in 0..components {
            pixels.push(((pick * 37 + channel * 11) % 256) as u8);
        }
    }
    pixels
}

#[test]
fn matches_a_per_pixel_search_over_many_shapes() {
    for components in [3usize, 4] {
        for (pixels_count, distinct) in [
            (1usize, 1usize),
            (2, 1),
            (2, 2),
            (7, 3),
            (100, 5),
            (4_096, 40),
            (4_096, 4_096),
            (4_096, 3),
        ] {
            for entries in [1usize, 2, 3, 8, 64] {
                let palette = palette_of(entries, components);
                let pixels = pixels_of(pixels_count, components, distinct);
                let got = apply_palette(&pixels, &palette, components).unwrap();
                let want = reference(&pixels, &palette, components);
                assert_eq!(
                    got, want,
                    "{pixels_count} px, {distinct} distinct, {entries} entries, {components} components"
                );
                let indices = apply_palette_indices(&pixels, &palette, components).unwrap();
                assert_eq!(indices.len(), pixels_count);
                for (px_idx, &entry_idx) in indices.iter().enumerate() {
                    let base = entry_idx as usize * components;
                    let out = px_idx * 4;
                    assert_eq!(got[out], palette[base]);
                    assert_eq!(got[out + 1], palette[base + 1]);
                    assert_eq!(got[out + 2], palette[base + 2]);
                    if components == 4 {
                        assert_eq!(got[out + 3], palette[base + 3]);
                    }
                }
            }
        }
    }
}

#[test]
fn ties_resolve_to_the_lower_index() {
    // Two identical entries, so every pixel is exactly equidistant and the strict
    // comparison must pick the first.
    let palette = vec![10u8, 20, 30, 10, 20, 30];
    let pixels = vec![10u8, 20, 30, 200, 100, 50, 11, 20, 30];

    let mapped = apply_palette(&pixels, &palette, 3).unwrap();

    // Entries 0 and 1 are identical, so the first three channels are entry 0's.
    assert_eq!(&mapped[0..3], &[10, 20, 30]);
    // The middle pixel is nearer entry 1, at distance 0 versus a squared
    // distance of 3*190*190, so it maps to entry 1, which is the same colours.
    assert_eq!(&mapped[4..7], &[10, 20, 30]);
    // The last pixel is one unit away in red, so still entry 0.
    assert_eq!(&mapped[8..11], &[10, 20, 30]);
}

#[test]
fn alpha_is_carried_through_and_synthesised() {
    // Distinct colours per alpha, so nothing is a tie and each pixel has exactly
    // one nearest entry. A tie would send both pixels to the lower index, which
    // is correct but would not test alpha at all.
    let palette = vec![10u8, 20, 30, 0, 90, 80, 70, 255];
    let pixels = vec![10u8, 20, 30, 0, 90, 80, 70, 255];

    let mapped = apply_palette(&pixels, &palette, 4).unwrap();
    assert_eq!(&mapped[0..4], &[10, 20, 30, 0], "transparent stays");
    assert_eq!(&mapped[4..8], &[90, 80, 70, 255], "opaque stays");

    // From an RGB source the alpha is always opaque, never read from the palette.
    let rgb_palette = vec![10u8, 20, 30];
    let mapped = apply_palette(&[10u8, 20, 30], &rgb_palette, 3).unwrap();
    assert_eq!(&mapped, &[10, 20, 30, 255]);
}

#[test]
fn output_is_always_rgba() {
    let palette = vec![0u8, 0, 0, 0, 0, 0];
    let rgb = apply_palette(&[1u8, 2, 3, 4, 5, 6, 7, 8, 9], &palette, 3).unwrap();
    assert_eq!(rgb.len(), 3 * 4, "three pixels, four values each");

    let rgba_palette = vec![0u8, 0, 0, 0, 0, 0, 0, 0];
    let rgba = apply_palette(&[1u8, 2, 3, 4], &rgba_palette, 4).unwrap();
    assert_eq!(rgba.len(), 4);
}

#[test]
fn solid_black_is_a_key_not_an_empty_slot() {
    // Key zero is what a naive table would use for an empty slot, and black is a
    // real colour, so it has to be counted like any other.
    let palette = vec![255u8, 255, 255, 0, 0, 0];
    let mut pixels = vec![0u8; 3 * 900];
    pixels.extend_from_slice(&[255, 255, 255, 255, 255, 255, 255, 255, 255]);

    let mapped = apply_palette(&pixels, &palette, 3).unwrap();
    assert_eq!(mapped, reference(&pixels, &palette, 3));
    // The black pixels map to the black entry, the white ones to the white entry.
    assert_eq!(&mapped[0..3], &[0, 0, 0]);
    assert_eq!(&mapped[mapped.len() - 3..], &[255, 255, 255]);
}

// Rejected input builds a `JsValue`, which aborts on native targets, so those
// cases live in `tests/web.rs`.

#[test]
fn an_empty_buffer_maps_to_an_empty_buffer() {
    let palette = vec![0u8, 0, 0];
    assert_eq!(apply_palette(&[], &palette, 3).unwrap(), Vec::<u8>::new());
    assert_eq!(
        apply_palette_indices(&[], &palette, 3).unwrap(),
        Vec::<u32>::new()
    );
    assert_eq!(
        apply_palette_dithered(&[], 0, 0, &palette, 3).unwrap(),
        Vec::<u8>::new()
    );
}

/// The search-per-pixel fallback. It runs when the buffer holds more distinct
/// values than the table can, which the small shapes above never reach, so it was
/// written by hand and untested. It was once wrong: the fallback built the colour
/// key little-endian while the table and the unpacking are big-endian, so red and
/// blue were swapped and every pixel with unequal red and blue was mismapped.
/// Nothing above would have caught that, because nothing above reaches this path.
#[test]
fn the_fallback_path_agrees_when_the_table_cannot_be_built() {
    // The table holds 2^18 slots and gives up past three quarters of them, so
    // this needs more than 196,608 distinct values in one buffer.
    const DISTINCT: usize = 200_000;
    let components = 3;
    let k = 8;

    // Every pixel distinct, packed so the whole 24-bit space is not needed but
    // far more than the table can hold.
    let mut pixels = Vec::with_capacity(DISTINCT * components);
    for index in 0..DISTINCT {
        pixels.push((index % 256) as u8);
        pixels.push(((index / 256) % 256) as u8);
        pixels.push(((index / (256 * 256)) % 256) as u8);
    }

    // Confirm the premise rather than trusting it: this really is the fallback.
    assert!(
        kmeans_wasm::packed_histogram::collapse(&pixels, components).is_none(),
        "the table should decline this input, or this is not testing the fallback"
    );

    let palette: Vec<u8> = (0..(k * components))
        .map(|i| (i as u8).wrapping_mul(11))
        .collect();
    let got = apply_palette(&pixels, &palette, components).unwrap();
    assert_eq!(got, reference(&pixels, &palette, components));
    let indices = apply_palette_indices(&pixels, &palette, components).unwrap();
    assert_eq!(indices.len(), DISTINCT);
    for (idx, &entry) in indices.iter().enumerate() {
        let base = entry as usize * components;
        let out = idx * 4;
        assert_eq!(got[out..out + 3], palette[base..base + 3]);
    }
}

/// A single-entry palette, and a palette with duplicate entries so that ties are
/// forced everywhere rather than by luck.
#[test]
fn degenerate_palettes() {
    let components = 3;
    let pixels = vec![10u8, 20, 30, 200, 100, 50, 0, 0, 0, 255, 255, 255];

    // One entry: everything becomes it.
    let single = vec![7u8, 8, 9];
    assert_eq!(
        apply_palette(&pixels, &single, components).unwrap(),
        vec![7, 8, 9, 255, 7, 8, 9, 255, 7, 8, 9, 255, 7, 8, 9, 255]
    );

    // Duplicate entries: every pixel is exactly equidistant from entries 0 and 1
    // at best, and the strict comparison has to keep the lower one.
    let duplicated = vec![10u8, 20, 30, 10, 20, 30, 200, 100, 50];
    let mapped = apply_palette(&pixels, &duplicated, components).unwrap();
    assert_eq!(&mapped[0..3], &[10, 20, 30], "a tie keeps the lower entry");
    assert_eq!(mapped, reference(&pixels, &duplicated, components));
}

/// Four components, where alpha is carried through rather than synthesised, over
/// enough distinct values to use the table.
#[test]
fn rgba_through_the_table() {
    let components = 4;
    let count = 20_000;
    let mut pixels = Vec::with_capacity(count * components);
    for index in 0..count {
        pixels.push((index % 256) as u8);
        pixels.push(((index * 7) % 256) as u8);
        pixels.push(((index * 13) % 256) as u8);
        // Alpha repeats only 8 ways, so the buffer stays compressible while
        // having many distinct colours overall.
        pixels.push((index % 8) as u8);
    }
    let k = 16;
    let palette: Vec<u8> = (0..(k * components))
        .map(|i| (i as u8).wrapping_mul(7))
        .collect();

    let got = apply_palette(&pixels, &palette, components).unwrap();
    assert_eq!(got, reference(&pixels, &palette, components));
    // Every alpha in the output came from the palette, never invented.
    let (got_rows, _) = got.as_chunks::<4>();
    let (palette_rows, _) = palette.as_chunks::<4>();
    for pixel in got_rows {
        assert!(
            palette_rows.contains(pixel),
            "{pixel:?} is not a palette entry"
        );
    }
}

#[test]
fn dithered_mapping_produces_palette_colours_and_diffuses_gradients() {
    let width = 16;
    let height = 8;
    let mut pixels = Vec::with_capacity(width * height * 3);
    for y in 0..height {
        for x in 0..width {
            let level = ((x * 255) / (width - 1)) as u8;
            pixels.extend_from_slice(&[level, level, (y * 32) as u8]);
        }
    }
    let palette = vec![0u8, 0, 0, 255, 255, 255];

    let dithered = apply_palette_dithered(&pixels, width, height, &palette, 3).unwrap();
    assert_eq!(dithered.len(), width * height * 4);
    let (dithered_rows, _) = dithered.as_chunks::<4>();
    assert!(dithered_rows.iter().all(|px| px[3] == 255));
    for px in dithered_rows {
        let triple = [px[0], px[1], px[2]];
        assert!(
            triple == [0, 0, 0] || triple == [255, 255, 255],
            "unexpected non-palette pixel {triple:?}"
        );
    }
    // Mid-gray pixels should produce a mix of black and white pixels via dithering.
    let whites = dithered_rows.iter().filter(|px| px[0] == 255).count();
    assert!(whites > 10 && whites < width * height - 10);

    // RGBA dithering preserves palette alpha.
    let rgba_pixels = vec![120u8, 120, 120, 200, 130, 130, 130, 50];
    let rgba_palette = vec![0u8, 0, 0, 0, 255, 255, 255, 255];
    let rgba_out = apply_palette_dithered(&rgba_pixels, 2, 1, &rgba_palette, 4).unwrap();
    assert_eq!(rgba_out.len(), 8);
    for &px in rgba_out.as_chunks::<4>().0 {
        assert!(px == [0, 0, 0, 0] || px == [255, 255, 255, 255]);
    }
}

#[test]
fn large_rgb_palette_over_255_entries_matches_reference() {
    // Exercises the generic PaletteMap & non-compact dither cache (> 255 entries).
    let palette = palette_of(260, 3);
    let pixels = pixels_of(64, 3, 16);
    let got = apply_palette(&pixels, &palette, 3).unwrap();
    assert_eq!(got, reference(&pixels, &palette, 3));
    let dithered = apply_palette_dithered(&pixels, 8, 8, &palette, 3).unwrap();
    assert_eq!(dithered.len(), 64 * 4);
    assert!(dithered.as_chunks::<4>().0.iter().all(|px| px[3] == 255));
}

#[test]
fn rgb_packed_map_handles_high_distinct_ratio_and_1px() {
    // 1x1 RGB and RGBA dithering.
    let p3 = [10u8, 20, 30, 200, 210, 220];
    assert_eq!(
        apply_palette_dithered(&[11, 21, 31], 1, 1, &p3, 3).unwrap(),
        vec![10, 20, 30, 255]
    );
    // Large compressible buffer (> 1024 px, < 50% distinct) hits RgbPacked map.
    let pixels = pixels_of(2048, 3, 512);
    assert_eq!(
        apply_palette(&pixels, &p3, 3).unwrap(),
        reference(&pixels, &p3, 3)
    );
    // Large > 50% distinct buffer hits 4-wide miss-queue fallback.
    let uncol = pixels_of(2048, 3, 2000);
    assert_eq!(
        apply_palette(&uncol, &p3, 3).unwrap(),
        reference(&uncol, &p3, 3)
    );
}

#[test]
fn rgba_fallback_4_wide_miss_queue_matches_reference() {
    let palette = palette_of(12, 4);
    let pixels = pixels_of(2051, 4, 2051);
    assert_eq!(
        apply_palette(&pixels, &palette, 4).unwrap(),
        reference(&pixels, &palette, 4)
    );
    let idxs = apply_palette_indices(&pixels, &palette, 4).unwrap();
    assert_eq!(idxs.len(), 2051);
    assert!(idxs.iter().all(|&i| (i as usize) < 12));
}
