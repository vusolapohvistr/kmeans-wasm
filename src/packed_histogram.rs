//! Collapse a packed colour buffer to its distinct values with weights, and
//! map pixels onto palettes with `f32x4` SIMD + Voronoi ball hints.

use fearless_simd::{Level, Simd, SimdBase, dispatch, f32x4};

use crate::emeans::assignment::{
    nearest_4x_f32_3_dot, nearest_4x_f32_4_dot, nearest_f32_3_dot, nearest_f32_4_dot,
};
use crate::oklab::{srgb_u8_to_oklab, srgb_u8_to_oklab_4x_f32};

/// Slots are a power of two, so the probe sequence is `key * PHI >> shift`.
const PHI: u32 = 2_654_435_761;
/// Fixed table capacity (`2^18` slots; bail-out at 196,608 distinct values).
const MAX_SLOTS: usize = 1 << 18;
const MAX_LOAD_NUMERATOR: usize = 3;
const MAX_LOAD_DENOMINATOR: usize = 4;

/// The distinct values, widened to `f64`, with a weight per value.
pub struct Collapsed {
    pub points: Vec<f64>,
    pub weights: Vec<f64>,
    pub distinct: usize,
}

#[inline(always)]
fn key_of_fixed<const C: usize>(pixel: &[u8]) -> u32 {
    if C == 4 {
        u32::from_be_bytes([pixel[0], pixel[1], pixel[2], pixel[3]])
    } else {
        (u32::from(pixel[0]) << 16) | (u32::from(pixel[1]) << 8) | u32::from(pixel[2])
    }
}

#[inline(always)]
fn unpack_key<const C: usize>(key: u32) -> [f32; C] {
    let mut out = [0.0f32; C];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = f32::from((key >> ((C - 1 - i) * 8)) as u8);
    }
    out
}

fn palette_to_rgba(palette: &[u8], components: usize) -> Vec<[u8; 4]> {
    palette
        .chunks_exact(components)
        .map(|e| [e[0], e[1], e[2], if components == 4 { e[3] } else { 255 }])
        .collect()
}

fn round_up_to_power_of_two(value: usize) -> usize {
    let mut slots = 1;
    while slots < value {
        slots <<= 1;
    }
    slots
}

#[derive(Clone, Copy, Default)]
struct Slot {
    key: u32,
    value: u32,
}

/// Open-addressing colour table.
pub(crate) struct Table {
    entries: Vec<Slot>,
    shift: u32,
    mask: usize,
    distinct: usize,
}

impl Table {
    pub(crate) fn build_with_cap(slice: &[u8], components: usize, cap: usize) -> Option<Self> {
        match components {
            3 => Self::build_fixed::<3>(slice, cap),
            4 => Self::build_fixed::<4>(slice, cap),
            _ => None,
        }
    }

    pub(crate) fn build_rgb_keys(slice: &[u8], components: usize, cap: usize) -> Option<Self> {
        let pixel_count = slice.len() / components;
        if pixel_count == 0 {
            return None;
        }
        let slots = round_up_to_power_of_two(pixel_count.saturating_mul(2).min(MAX_SLOTS));
        let load_limit = (slots / MAX_LOAD_DENOMINATOR * MAX_LOAD_NUMERATOR)
            .max(1)
            .min(cap.max(1));
        let shift = 32 - slots.trailing_zeros();

        let mut entries = vec![Slot::default(); slots];
        let mut distinct = 0usize;
        let mask = slots - 1;
        let mut prev_key = key_of_fixed::<3>(&slice[..3]) ^ 1;
        let mut prev_index = 0usize;

        for pixel in slice.chunks_exact(components) {
            let key = key_of_fixed::<3>(pixel);
            if key == prev_key {
                entries[prev_index].value += 1;
                continue;
            }
            let mut index = (key.wrapping_mul(PHI) >> shift) as usize;
            loop {
                let slot = &mut entries[index];
                if slot.value == 0 {
                    slot.key = key;
                    slot.value = 1;
                    distinct += 1;
                    if distinct > load_limit {
                        return None;
                    }
                    prev_key = key;
                    prev_index = index;
                    break;
                }
                if slot.key == key {
                    slot.value += 1;
                    prev_key = key;
                    prev_index = index;
                    break;
                }
                index = (index + 1) & mask;
            }
        }

        Some(Self {
            entries,
            shift,
            mask,
            distinct,
        })
    }

    fn build_fixed<const C: usize>(slice: &[u8], cap: usize) -> Option<Self> {
        let pixel_count = slice.len() / C;
        if pixel_count == 0 {
            return None;
        }
        let slots = round_up_to_power_of_two(pixel_count.saturating_mul(2).min(MAX_SLOTS));
        let load_limit = (slots / MAX_LOAD_DENOMINATOR * MAX_LOAD_NUMERATOR)
            .max(1)
            .min(cap.max(1));
        let shift = 32 - slots.trailing_zeros();

        let mut entries = vec![Slot::default(); slots];
        let mut distinct = 0usize;
        let mask = slots - 1;
        let mut prev_key = key_of_fixed::<C>(&slice[..C]) ^ 1;
        let mut prev_index = 0usize;

        for pixel in slice.as_chunks::<C>().0 {
            let key = key_of_fixed::<C>(pixel);
            if key == prev_key {
                entries[prev_index].value += 1;
                continue;
            }

            let mut index = (key.wrapping_mul(PHI) >> shift) as usize;
            loop {
                let slot = &mut entries[index];
                if slot.value == 0 {
                    slot.key = key;
                    slot.value = 1;
                    distinct += 1;
                    if distinct > load_limit {
                        return None;
                    }
                    prev_key = key;
                    prev_index = index;
                    break;
                }
                if slot.key == key {
                    slot.value += 1;
                    prev_key = key;
                    prev_index = index;
                    break;
                }
                index = (index + 1) & mask;
            }
        }

        Some(Self {
            entries,
            shift,
            mask,
            distinct,
        })
    }
}

/// 4-lane panel-packed `f32x4` palette reusing `emeans::assignment` half-norm dot kernels.
///
/// For `u8` inputs, `max(norm_sq) = 260,100 < 2^19`, so `0.5 * norm_sq - <p, c>`
/// is exact in `f32` and matches strict `<` integer distance tie-breaking.
pub(crate) struct PaletteLut {
    k_panels: usize,
    panels: Vec<f32>,
    min_dist_sq: Vec<f32>,
}

impl PaletteLut {
    pub(crate) fn new(palette: &[u8], components: usize) -> Self {
        let coords: Vec<f32> = palette.iter().copied().map(f32::from).collect();
        Self::from_f32(&coords, components)
    }

    pub(crate) fn from_f32(coords: &[f32], components: usize) -> Self {
        let entries = coords.len() / components;
        let k_panels = entries.div_ceil(4);
        let stride = (components + 1) * 4;
        let mut panels = vec![f32::INFINITY; k_panels * stride];

        for (i, chunk) in coords.chunks_exact(components).enumerate() {
            let panel = (i >> 2) * stride;
            let lane = i & 3;
            let mut n2 = 0.0f32;
            for (c, &v) in chunk.iter().enumerate() {
                panels[panel + c * 4 + lane] = v;
                n2 += v * v;
            }
            panels[panel + components * 4 + lane] = 0.5 * n2;
        }

        let mut min_dist_sq = vec![f32::INFINITY; entries];
        for i in 0..entries {
            let ib = (i >> 2) * stride + (i & 3);
            for j in (i + 1)..entries {
                let jb = (j >> 2) * stride + (j & 3);
                let mut d2 = 0.0f32;
                for c in 0..components {
                    let diff = panels[ib + c * 4] - panels[jb + c * 4];
                    d2 += diff * diff;
                }
                if d2 < min_dist_sq[i] {
                    min_dist_sq[i] = d2;
                }
                if d2 < min_dist_sq[j] {
                    min_dist_sq[j] = d2;
                }
            }
        }

        Self {
            k_panels,
            panels,
            min_dist_sq,
        }
    }

    #[inline(always)]
    fn voronoi_hit<const C: usize>(&self, p: &[f32; C], hint: usize) -> bool {
        let stride = (C + 1) * 4;
        let base = (hint >> 2) * stride + (hint & 3);
        let mut d2 = 0.0f32;
        for (c, &val) in p.iter().enumerate() {
            let diff = val - self.panels[base + c * 4];
            d2 += diff * diff;
        }
        4.0 * d2 < self.min_dist_sq[hint]
    }

    #[inline(always)]
    fn nearest<const C: usize, S: Simd>(&self, simd: S, p: &[f32; C]) -> usize {
        if C == 4 {
            nearest_f32_4_dot(simd, p, &self.panels, self.k_panels)
        } else {
            nearest_f32_3_dot(simd, p, &self.panels, self.k_panels)
        }
    }

    #[inline(always)]
    fn nearest_4x<const C: usize, S: Simd>(&self, simd: S, pts: [[f32; C]; 4]) -> [usize; 4] {
        if C == 4 {
            let rows = pts.map(|p| [p[0], p[1], p[2], p[3]]);
            nearest_4x_f32_4_dot(simd, rows, &self.panels, self.k_panels)
        } else {
            let rows = pts.map(|p| [p[0], p[1], p[2]]);
            nearest_4x_f32_3_dot(simd, rows, &self.panels, self.k_panels)
        }
    }
}

/// Collapses `slice` into distinct values with weights, or returns `None` when the
/// input repeats too little for the reduction to pay.
pub fn collapse(slice: &[u8], components: usize) -> Option<Collapsed> {
    collapse_with_cap(slice, components, usize::MAX)
}

/// Like [`collapse`], but bails out once distinct colours exceed `distinct_cap`.
pub fn collapse_with_cap(
    slice: &[u8],
    components: usize,
    distinct_cap: usize,
) -> Option<Collapsed> {
    let table = Table::build_with_cap(slice, components, distinct_cap)?;
    let distinct = table.distinct;
    let mut points = Vec::with_capacity(distinct * components);
    let mut weights = Vec::with_capacity(distinct);

    for slot in &table.entries {
        if slot.value == 0 {
            continue;
        }
        for component in (0..components).rev() {
            points.push(f64::from((slot.key >> (component * 8)) as u8));
        }
        weights.push(f64::from(slot.value));
    }

    Some(Collapsed {
        points,
        weights,
        distinct,
    })
}

/// Collapses `slice` directly into `f32` distinct rows with `f64` weights.
pub fn collapse_f32_with_cap(
    slice: &[u8],
    components: usize,
    distinct_cap: usize,
) -> Option<(Vec<f32>, Vec<f64>)> {
    let table = Table::build_with_cap(slice, components, distinct_cap)?;
    let distinct = table.distinct;
    let mut points = Vec::with_capacity(distinct * components);
    let mut weights = Vec::with_capacity(distinct);

    for slot in &table.entries {
        if slot.value == 0 {
            continue;
        }
        for component in (0..components).rev() {
            points.push(f32::from((slot.key >> (component * 8)) as u8));
        }
        weights.push(f64::from(slot.value));
    }

    Some((points, weights))
}

/// A colour to the palette entry it becomes, resolved once per distinct colour.
pub(crate) enum PaletteMap {
    /// Compact 1 MB packed `u32` table for `C == 3 && k <= 255`: `((entry + 1) << 24) | rgb24`.
    RgbPacked {
        entries: Vec<u32>,
        shift: u32,
        mask: usize,
    },
    Generic {
        table: Table,
    },
}

fn resolve_slots<const C: usize, S: Simd>(simd: S, entries: &mut [Slot], lut: &PaletteLut) {
    let mut buf = [0usize; 4];
    let mut buf_len = 0usize;

    for slot_idx in 0..entries.len() {
        if entries[slot_idx].value == 0 {
            continue;
        }
        buf[buf_len] = slot_idx;
        buf_len += 1;
        if buf_len == 4 {
            let pts = buf.map(|idx| unpack_key::<C>(entries[idx].key));
            let res = lut.nearest_4x::<C, S>(simd, pts);
            for m in 0..4 {
                entries[buf[m]].value = res[m] as u32 + 1;
            }
            buf_len = 0;
        }
    }
    for &slot_idx in &buf[..buf_len] {
        let pt = unpack_key::<C>(entries[slot_idx].key);
        entries[slot_idx].value = lut.nearest::<C, S>(simd, &pt) as u32 + 1;
    }
}

fn resolve_slots_oklab<S: Simd>(simd: S, entries: &mut [Slot], lut: &PaletteLut) {
    let mut buf = [0usize; 4];
    let mut buf_len = 0usize;

    for slot_idx in 0..entries.len() {
        if entries[slot_idx].value == 0 {
            continue;
        }
        buf[buf_len] = slot_idx;
        buf_len += 1;
        if buf_len == 4 {
            let rgbs = buf.map(|idx| {
                let k = entries[idx].key;
                [(k >> 16) as u8, (k >> 8) as u8, k as u8]
            });
            let labs = srgb_u8_to_oklab_4x_f32(simd, rgbs);
            let res = lut.nearest_4x::<3, S>(simd, labs);
            for m in 0..4 {
                entries[buf[m]].value = res[m] as u32 + 1;
            }
            buf_len = 0;
        }
    }
    for &slot_idx in &buf[..buf_len] {
        let k = entries[slot_idx].key;
        let [l, a, b] = srgb_u8_to_oklab((k >> 16) as u8, (k >> 8) as u8, k as u8);
        entries[slot_idx].value =
            lut.nearest::<3, S>(simd, &[l as f32, a as f32, b as f32]) as u32 + 1;
    }
}

fn build_rgb_packed(slice: &[u8], cap: usize, lut: &PaletteLut) -> Option<PaletteMap> {
    let pixel_count = slice.len() / 3;
    if pixel_count == 0 {
        return None;
    }
    let slots = round_up_to_power_of_two(pixel_count.saturating_mul(2).min(MAX_SLOTS));
    let load_limit = (slots / MAX_LOAD_DENOMINATOR * MAX_LOAD_NUMERATOR)
        .max(1)
        .min(cap.max(1));
    let shift = 32 - slots.trailing_zeros();
    let mask = slots - 1;

    // Bit 24..32 == 0 marks empty; occupied during build holds `0x0100_0000 | rgb24`.
    let mut entries = vec![0u32; slots];
    let mut distinct = 0usize;
    let mut prev_key = key_of_fixed::<3>(&slice[..3]) ^ 1;

    for pixel in slice.as_chunks::<3>().0 {
        let key = key_of_fixed::<3>(pixel);
        if key == prev_key {
            continue;
        }
        prev_key = key;
        let tag = 0x0100_0000 | key;
        let mut index = (key.wrapping_mul(PHI) >> shift) as usize;
        loop {
            let cur = entries[index];
            if cur == 0 {
                entries[index] = tag;
                distinct += 1;
                if distinct > load_limit {
                    return None;
                }
                break;
            }
            if cur == tag {
                break;
            }
            index = (index + 1) & mask;
        }
    }

    dispatch!(Level::baseline(), simd => {
        let mut buf = [0usize; 4];
        let mut buf_len = 0usize;
        for slot_idx in 0..entries.len() {
            if entries[slot_idx] == 0 {
                continue;
            }
            buf[buf_len] = slot_idx;
            buf_len += 1;
            if buf_len == 4 {
                let pts = buf.map(|idx| unpack_key::<3>(entries[idx] & 0x00ff_ffff));
                let res = lut.nearest_4x::<3, _>(simd, pts);
                for m in 0..4 {
                    let key = entries[buf[m]] & 0x00ff_ffff;
                    entries[buf[m]] = ((res[m] as u32 + 1) << 24) | key;
                }
                buf_len = 0;
            }
        }
        for &slot_idx in &buf[..buf_len] {
            let key = entries[slot_idx] & 0x00ff_ffff;
            let pt = unpack_key::<3>(key);
            let res = lut.nearest::<3, _>(simd, &pt);
            entries[slot_idx] = ((res as u32 + 1) << 24) | key;
        }
    });

    Some(PaletteMap::RgbPacked {
        entries,
        shift,
        mask,
    })
}

impl PaletteMap {
    pub(crate) fn build(slice: &[u8], components: usize, palette: &[u8]) -> Option<Self> {
        if palette.is_empty() {
            return None;
        }
        let pixel_count = slice.len() / components;
        let cap = if pixel_count >= 1024 {
            pixel_count / 2
        } else {
            usize::MAX
        };
        let lut = PaletteLut::new(palette, components);
        if components == 3 && palette.len() / 3 <= 255 {
            return build_rgb_packed(slice, cap, &lut);
        }
        let mut table = Table::build_with_cap(slice, components, cap)?;
        dispatch!(Level::baseline(), simd => {
            if components == 4 {
                resolve_slots::<4, _>(simd, &mut table.entries, &lut);
            } else {
                resolve_slots::<3, _>(simd, &mut table.entries, &lut);
            }
        });
        Some(PaletteMap::Generic { table })
    }

    #[inline(always)]
    pub(crate) fn lookup_key(&self, key: u32) -> usize {
        match self {
            PaletteMap::RgbPacked {
                entries,
                shift,
                mask,
            } => {
                let mut index = (key.wrapping_mul(PHI) >> *shift) as usize;
                loop {
                    let slot = entries[index];
                    if slot == 0 {
                        return 0;
                    }
                    if (slot & 0x00ff_ffff) == key {
                        return ((slot >> 24) - 1) as usize;
                    }
                    index = (index + 1) & *mask;
                }
            }
            PaletteMap::Generic { table } => {
                let mut index = (key.wrapping_mul(PHI) >> table.shift) as usize;
                loop {
                    let slot = table.entries[index];
                    if slot.value == 0 {
                        return 0;
                    }
                    if slot.key == key {
                        return (slot.value - 1) as usize;
                    }
                    index = (index + 1) & table.mask;
                }
            }
        }
    }
}

fn scan_table<const C: usize, T: Copy>(
    pixels: &[u8],
    map: &PaletteMap,
    out: &mut [T],
    emit: impl Fn(usize) -> T,
) {
    let mut prev_key = key_of_fixed::<C>(&pixels[..C]) ^ 1;
    let mut prev_val = emit(0);
    for (pixel, slot) in pixels.as_chunks::<C>().0.iter().zip(out.iter_mut()) {
        let key = key_of_fixed::<C>(pixel);
        if key != prev_key {
            prev_key = key;
            prev_val = emit(map.lookup_key(key));
        }
        *slot = prev_val;
    }
}

#[inline(always)]
fn scan_fallback<const C: usize, T: Copy>(
    pixels: &[u8],
    lut: &PaletteLut,
    out: &mut [T],
    emit: impl Fn(usize) -> T,
) {
    let mut prev = 0usize;
    let mut q_idx = [0usize; 4];
    let mut q_pts = [[0.0f32; C]; 4];
    let mut q_len = 0usize;

    dispatch!(Level::baseline(), simd => {
        for (px_i, pixel) in pixels.as_chunks::<C>().0.iter().enumerate() {
            let mut pt = [0.0f32; C];
            for (dst, &src) in pt.iter_mut().zip(pixel.iter()) {
                *dst = f32::from(src);
            }
            if lut.voronoi_hit::<C>(&pt, prev) {
                out[px_i] = emit(prev);
            } else {
                q_idx[q_len] = px_i;
                q_pts[q_len] = pt;
                q_len += 1;
                if q_len == 4 {
                    let res = lut.nearest_4x::<C, _>(simd, q_pts);
                    for m in 0..4 {
                        out[q_idx[m]] = emit(res[m]);
                    }
                    prev = res[3];
                    q_len = 0;
                }
            }
        }
        for m in 0..q_len {
            let res = lut.nearest::<C, _>(simd, &q_pts[m]);
            out[q_idx[m]] = emit(res);
        }
    });
}

fn map_dispatch<T: Copy + Default>(
    pixels: &[u8],
    palette: &[u8],
    components: usize,
    emit: impl Fn(usize) -> T,
) -> Vec<T> {
    let pixel_count = pixels.len() / components;
    if pixel_count == 0 {
        return Vec::new();
    }
    if components == 3 && pixel_count >= 1024 && palette.len() / 3 <= 256 {
        let mut grid = crate::rgb_grid::RgbPaletteGrid::new(palette);
        let mut out = vec![T::default(); pixel_count];
        let mut prev_key = key_of_fixed::<3>(&pixels[..3]) ^ 1;
        let mut prev_val = emit(0);
        for (pixel, slot) in pixels.as_chunks::<3>().0.iter().zip(out.iter_mut()) {
            let key = key_of_fixed::<3>(pixel);
            if key != prev_key {
                prev_key = key;
                prev_val = emit(grid.lookup(pixel[0], pixel[1], pixel[2]));
            }
            *slot = prev_val;
        }
        return out;
    }
    let map = PaletteMap::build(pixels, components, palette);
    let mut out = vec![T::default(); pixel_count];
    match (map, components) {
        (Some(map), 4) => scan_table::<4, T>(pixels, &map, &mut out, emit),
        (Some(map), _) => scan_table::<3, T>(pixels, &map, &mut out, emit),
        (None, 4) => scan_fallback::<4, T>(pixels, &PaletteLut::new(palette, 4), &mut out, emit),
        (None, _) => scan_fallback::<3, T>(pixels, &PaletteLut::new(palette, 3), &mut out, emit),
    }
    out
}

/// Maps packed pixels onto an RGBA buffer ready for `putImageData`.
pub(crate) fn map_to_rgba(pixels: &[u8], palette: &[u8], components: usize) -> Vec<u8> {
    if pixels.is_empty() {
        return Vec::new();
    }
    let palette_rgba = palette_to_rgba(palette, components);
    map_dispatch(pixels, palette, components, |idx| palette_rgba[idx]).into_flattened()
}

/// Maps each packed pixel to its nearest palette entry index.
pub(crate) fn map_to_indices(pixels: &[u8], palette: &[u8], components: usize) -> Vec<u32> {
    map_dispatch(pixels, palette, components, |idx| idx as u32)
}

/// Maps packed pixels onto an RGBA buffer choosing nearest palette entries in OKLab space.
pub(crate) fn map_to_rgba_oklab(pixels: &[u8], palette: &[u8], components: usize) -> Vec<u8> {
    let pixel_count = pixels.len() / components;
    if pixel_count == 0 {
        return Vec::new();
    }
    let palette_rgba = palette_to_rgba(palette, components);
    let mut palette_lab = Vec::with_capacity(palette_rgba.len() * 3);
    for entry in &palette_rgba {
        let [l, a, b] = srgb_u8_to_oklab(entry[0], entry[1], entry[2]);
        palette_lab.extend_from_slice(&[l as f32, a as f32, b as f32]);
    }
    let lut = PaletteLut::from_f32(&palette_lab, 3);
    let cap = if pixel_count >= 1024 {
        pixel_count * 3 / 4
    } else {
        usize::MAX
    };
    let table_opt = Table::build_rgb_keys(pixels, components, cap);
    let mut out = vec![[0u8; 4]; pixel_count];

    if let Some(mut table) = table_opt {
        dispatch!(Level::baseline(), simd => {
            resolve_slots_oklab(simd, &mut table.entries, &lut);
        });
        let map = PaletteMap::Generic { table };
        let mut prev_key = key_of_fixed::<3>(&pixels[..3]) ^ 1;
        let mut prev_val = palette_rgba[0];
        for (pixel, slot) in pixels.chunks_exact(components).zip(out.iter_mut()) {
            let key = key_of_fixed::<3>(pixel);
            if key != prev_key {
                prev_key = key;
                prev_val = palette_rgba[map.lookup_key(key)];
            }
            *slot = prev_val;
        }
    } else {
        dispatch!(Level::baseline(), simd => {
            let mut prev_key = key_of_fixed::<3>(&pixels[..3]) ^ 1;
            let mut prev_idx = 0usize;
            let mut q_idx = [0usize; 4];
            let mut q_rgb = [[0u8; 3]; 4];
            let mut q_len = 0usize;

            for (px_i, pixel) in pixels.chunks_exact(components).enumerate() {
                let key = key_of_fixed::<3>(pixel);
                if key == prev_key {
                    out[px_i] = palette_rgba[prev_idx];
                    continue;
                }
                q_idx[q_len] = px_i;
                q_rgb[q_len] = [pixel[0], pixel[1], pixel[2]];
                q_len += 1;
                if q_len == 4 {
                    let labs = srgb_u8_to_oklab_4x_f32(simd, q_rgb);
                    let res = lut.nearest_4x::<3, _>(simd, labs);
                    for m in 0..4 {
                        out[q_idx[m]] = palette_rgba[res[m]];
                    }
                    prev_idx = res[3];
                    prev_key = key_of_fixed::<3>(&q_rgb[3]);
                    q_len = 0;
                }
            }
            for m in 0..q_len {
                let [l, a, b] = srgb_u8_to_oklab(q_rgb[m][0], q_rgb[m][1], q_rgb[m][2]);
                let idx = lut.nearest::<3, _>(simd, &[l as f32, a as f32, b as f32]);
                out[q_idx[m]] = palette_rgba[idx];
            }
        });
    }

    out.into_flattened()
}

/// Maps packed pixels onto a palette with Floyd–Steinberg error diffusion in sRGB space.
pub(crate) fn map_to_rgba_dithered(
    pixels: &[u8],
    width: usize,
    height: usize,
    palette: &[u8],
    components: usize,
) -> Vec<u8> {
    if width == 0 || height == 0 || pixels.is_empty() {
        return Vec::new();
    }

    let palette_rgba = palette_to_rgba(palette, components);
    let palette_f32: Vec<[f32; 4]> = palette_rgba.iter().map(|e| e.map(f32::from)).collect();
    let mut output = vec![0u8; width * height * 4];

    dispatch!(Level::baseline(), simd => {
        if components == 3 && palette_rgba.len() <= 256 {
            let mut grid = crate::rgb_grid::RgbPaletteGrid::new(palette);
            dither_rgb_grid(simd, pixels, width, height, &mut grid, &palette_rgba, &palette_f32, &mut output);
        } else {
            let lut = PaletteLut::new(palette, components);
            if components == 4 {
                dither_fixed::<4, false, _>(simd, pixels, width, height, &lut, &palette_rgba, &palette_f32, &mut output);
            } else {
                dither_fixed::<3, false, _>(simd, pixels, width, height, &lut, &palette_rgba, &palette_f32, &mut output);
            }
        }
    });

    output
}

#[allow(clippy::too_many_arguments)]
fn dither_rgb_grid<S: Simd>(
    simd: S,
    pixels: &[u8],
    width: usize,
    height: usize,
    grid: &mut crate::rgb_grid::RgbPaletteGrid,
    palette_rgba: &[[u8; 4]],
    palette_f32: &[[f32; 4]],
    output: &mut [u8],
) {
    let mut cur_err = vec![[0.0f32; 4]; width + 2];
    let out_rows = output.as_chunks_mut::<4>().0;
    let in_rows = pixels.as_chunks::<3>().0;

    let zero = f32x4::<S>::splat(simd, 0.0);
    let w7 = f32x4::<S>::splat(simd, 7.0 / 16.0);
    let w3 = f32x4::<S>::splat(simd, 3.0 / 16.0);
    let w5 = f32x4::<S>::splat(simd, 5.0 / 16.0);
    let w1 = f32x4::<S>::splat(simd, 1.0 / 16.0);

    for y in 0..height {
        let mut right_err = zero;
        let mut n_prev = zero;
        let mut n_cur = zero;
        let row_start = y * width;
        for x in 0..width {
            let px = &in_rows[row_start + x];
            let err = f32x4::<S>::from_slice(simd, &cur_err[x + 1]) + right_err;
            let t0 = (f32::from(px[0]) + err[0]).clamp(0.0, 255.0);
            let t1 = (f32::from(px[1]) + err[1]).clamp(0.0, 255.0);
            let t2 = (f32::from(px[2]) + err[2]).clamp(0.0, 255.0);
            let r0 = t0.round_ties_even() as u8;
            let r1 = t1.round_ties_even() as u8;
            let r2 = t2.round_ties_even() as u8;
            let entry = grid.lookup(r0, r1, r2);
            out_rows[row_start + x] = palette_rgba[entry];
            let e = f32x4::<S>::from_slice(simd, &[t0, t1, t2, 255.0])
                - f32x4::<S>::from_slice(simd, &palette_f32[entry]);
            right_err = e * w7;
            let flush = n_prev + e * w3;
            cur_err[x] = [flush[0], flush[1], flush[2], flush[3]];
            n_prev = n_cur + e * w5;
            n_cur = e * w1;
        }
        cur_err[width] = [n_prev[0], n_prev[1], n_prev[2], n_prev[3]];
        cur_err[width + 1] = [n_cur[0], n_cur[1], n_cur[2], n_cur[3]];
    }
}

/// Maps packed pixels onto a palette with perceptual OKLab nearest-color matching
/// and Floyd–Steinberg error diffusion.
pub(crate) fn map_to_rgba_dithered_oklab(
    pixels: &[u8],
    width: usize,
    height: usize,
    palette: &[u8],
    components: usize,
) -> Vec<u8> {
    if width == 0 || height == 0 || pixels.is_empty() {
        return Vec::new();
    }

    let palette_rgba = palette_to_rgba(palette, components);
    let palette_f32: Vec<[f32; 4]> = palette_rgba.iter().map(|e| e.map(f32::from)).collect();
    let mut palette_lab = Vec::with_capacity(palette_rgba.len() * 3);
    for entry in &palette_rgba {
        let [l, a, b] = srgb_u8_to_oklab(entry[0], entry[1], entry[2]);
        palette_lab.extend_from_slice(&[l as f32, a as f32, b as f32]);
    }
    let lut = PaletteLut::from_f32(&palette_lab, 3);
    let mut output = vec![0u8; width * height * 4];

    dispatch!(Level::baseline(), simd => {
        if components == 4 {
            dither_fixed::<4, true, _>(simd, pixels, width, height, &lut, &palette_rgba, &palette_f32, &mut output);
        } else {
            dither_fixed::<3, true, _>(simd, pixels, width, height, &lut, &palette_rgba, &palette_f32, &mut output);
        }
    });

    output
}

#[allow(clippy::too_many_arguments)]
fn dither_fixed<const C: usize, const OKLAB: bool, S: Simd>(
    simd: S,
    pixels: &[u8],
    width: usize,
    height: usize,
    lut: &PaletteLut,
    palette_rgba: &[[u8; 4]],
    palette_f32: &[[f32; 4]],
    output: &mut [u8],
) {
    let mut cur_err = vec![[0.0f32; 4]; width + 2];
    let compact_cache = (C == 3 || OKLAB) && palette_rgba.len() <= 255;
    let mut cache_u32 = if compact_cache {
        vec![0u32; 4096]
    } else {
        Vec::new()
    };
    let mut cache_pair = if compact_cache {
        Vec::new()
    } else {
        vec![(0u32, 0u32); 4096]
    };
    let out_rows = output.as_chunks_mut::<4>().0;
    let in_rows = pixels.as_chunks::<C>().0;
    let mut prev_entry = 0usize;
    let mut prev2_entry = 0usize;

    let zero = f32x4::<S>::splat(simd, 0.0);
    let w7 = f32x4::<S>::splat(simd, 7.0 / 16.0);
    let w3 = f32x4::<S>::splat(simd, 3.0 / 16.0);
    let w5 = f32x4::<S>::splat(simd, 5.0 / 16.0);
    let w1 = f32x4::<S>::splat(simd, 1.0 / 16.0);

    let resolve_entry = |simd: S, r: [f32; 4], prev: &mut usize, prev2: &mut usize| -> usize {
        if OKLAB {
            let [l, a, b] = srgb_u8_to_oklab(r[0] as u8, r[1] as u8, r[2] as u8);
            let lab = [l as f32, a as f32, b as f32];
            if lut.voronoi_hit::<3>(&lab, *prev) {
                *prev
            } else if *prev2 != *prev && lut.voronoi_hit::<3>(&lab, *prev2) {
                *prev2
            } else {
                lut.nearest::<3, S>(simd, &lab)
            }
        } else {
            let mut pt = [0.0f32; C];
            pt.copy_from_slice(&r[..C]);
            if lut.voronoi_hit::<C>(&pt, *prev) {
                *prev
            } else if *prev2 != *prev && lut.voronoi_hit::<C>(&pt, *prev2) {
                *prev2
            } else {
                lut.nearest::<C, S>(simd, &pt)
            }
        }
    };

    for y in 0..height {
        let mut right_err = zero;
        let mut n_prev = zero;
        let mut n_cur = zero;
        let row_start = y * width;
        for x in 0..width {
            let px = &in_rows[row_start + x];
            let err = f32x4::<S>::from_slice(simd, &cur_err[x + 1]) + right_err;

            let t0 = (f32::from(px[0]) + err[0]).clamp(0.0, 255.0);
            let t1 = (f32::from(px[1]) + err[1]).clamp(0.0, 255.0);
            let t2 = (f32::from(px[2]) + err[2]).clamp(0.0, 255.0);
            let t3 = if C == 4 {
                (f32::from(px[3]) + err[3]).clamp(0.0, 255.0)
            } else {
                255.0
            };

            let r = [
                t0.round_ties_even(),
                t1.round_ties_even(),
                t2.round_ties_even(),
                if C == 4 { t3.round_ties_even() } else { 0.0 },
            ];
            let qkey = if C == 4 && !OKLAB {
                u32::from_be_bytes([r[0] as u8, r[1] as u8, r[2] as u8, r[3] as u8])
            } else {
                (u32::from(r[0] as u8) << 16) | (u32::from(r[1] as u8) << 8) | u32::from(r[2] as u8)
            };

            let slot_idx = (qkey.wrapping_mul(PHI) >> 20) as usize;
            let entry = if compact_cache {
                let cached = cache_u32[slot_idx];
                if cached != 0 && (cached & 0x00ff_ffff) == qkey {
                    ((cached >> 24) - 1) as usize
                } else {
                    let resolved = resolve_entry(simd, r, &mut prev_entry, &mut prev2_entry);
                    cache_u32[slot_idx] = ((resolved as u32 + 1) << 24) | qkey;
                    resolved
                }
            } else {
                let cached = cache_pair[slot_idx];
                if cached.1 != 0 && cached.0 == qkey {
                    (cached.1 - 1) as usize
                } else {
                    let resolved = resolve_entry(simd, r, &mut prev_entry, &mut prev2_entry);
                    cache_pair[slot_idx] = (qkey, resolved as u32 + 1);
                    resolved
                }
            };

            if entry != prev_entry {
                prev2_entry = prev_entry;
                prev_entry = entry;
            }

            out_rows[row_start + x] = palette_rgba[entry];
            let e = f32x4::<S>::from_slice(simd, &[t0, t1, t2, t3])
                - f32x4::<S>::from_slice(simd, &palette_f32[entry]);

            right_err = e * w7;
            let flush = n_prev + e * w3;
            cur_err[x] = [flush[0], flush[1], flush[2], flush[3]];
            n_prev = n_cur + e * w5;
            n_cur = e * w1;
        }
        cur_err[width] = [n_prev[0], n_prev[1], n_prev[2], n_prev[3]];
        cur_err[width + 1] = [n_cur[0], n_cur[1], n_cur[2], n_cur[3]];
    }
}
