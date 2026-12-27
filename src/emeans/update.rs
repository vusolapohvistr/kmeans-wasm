//! Update phase: the EMA centroid updates and revival tools used by e-means.

use crate::emeans::util::Scramble;

/// Packs row-major `f64` centroids for 3D or 4D `f32x4` dot-product searches into
/// contiguous 16-float (`[cx0..3, cy0..3, cz0..3, hns0..3]`) or 20-float panels,
/// assuming unused trailing lanes were initialized to `f32::INFINITY` at allocation.
pub(crate) fn pack_centroids_f32_dot_panels(
    centroids: &[f64],
    dimensions: usize,
    panels: &mut [f32],
) {
    let stride = (dimensions + 1) * 4;
    for (cluster, row) in centroids.chunks_exact(dimensions).enumerate() {
        let panel = (cluster >> 2) * stride;
        let lane = cluster & 3;
        let mut norm_sq = 0.0f32;
        for (part, value) in row.iter().enumerate() {
            let v = *value as f32;
            panels[panel + part * 4 + lane] = v;
            norm_sq += v * v;
        }
        panels[panel + dimensions * 4 + lane] = 0.5 * norm_sq;
    }
}

/// Checks whether centroids are well-centered and safely scaled for `0.5 * ||c||^2 - <p, c>`
/// in `f32` without catastrophic cancellation (e.g. rejects shifted clouds like `1e5 + [0..1]`).
pub(crate) fn centroids_dot_safe<T: crate::tensor::Float>(centroids: &[T], dims: usize) -> bool {
    let k = centroids.len().checked_div(dims).unwrap_or(0);
    if k == 0 || dims == 0 {
        return false;
    }
    let mut sum_norm_sq = 0.0f64;
    let mut max_norm_sq = 0.0f64;
    let mut mean = vec![0.0f64; dims];
    for row in centroids.chunks_exact(dims) {
        let mut ns = 0.0f64;
        for (d, &v) in row.iter().enumerate() {
            let x = v.to_f64();
            ns += x * x;
            mean[d] += x;
        }
        sum_norm_sq += ns;
        if ns > max_norm_sq {
            max_norm_sq = ns;
        }
    }
    if !(1e-30..=1e30).contains(&max_norm_sq) {
        return false;
    }
    let inv_k = 1.0 / k as f64;
    for m in &mut mean {
        *m *= inv_k;
    }
    let mut spread_sq = 0.0f64;
    for row in centroids.chunks_exact(dims) {
        for (d, &v) in row.iter().enumerate() {
            let diff = v.to_f64() - mean[d];
            spread_sq += diff * diff;
        }
    }
    spread_sq > 0.0 && sum_norm_sq <= 16.0 * spread_sq
}

/// Packs centroids into 8-cluster super-panels (`[d0: c0..3, c4..7, ..., hns: c0..3, c4..7]`)
/// with stride `(dims + 1) * 8`, initializing trailing lanes to `f32::INFINITY`.
pub(crate) fn pack_superpanels_f32_dot<T: crate::tensor::Float>(
    centroids: &[T],
    dims: usize,
    panels: &mut [f32],
) {
    let stride = (dims + 1) * 8;
    for (cluster, row) in centroids.chunks_exact(dims).enumerate() {
        let super_panel = (cluster >> 3) * stride;
        let lane = cluster & 7;
        let mut norm_sq = 0.0f32;
        for (part, &v) in row.iter().enumerate() {
            let x = v.to_f32();
            panels[super_panel + part * 8 + lane] = x;
            norm_sq += x * x;
        }
        panels[super_panel + dims * 8 + lane] = 0.5 * norm_sq;
    }
}

/// Packs centroids into 8-cluster super-panels (`[d0: c0..3, c4..7, ...]`) with stride `dims * 8`.
pub(crate) fn pack_superpanels_f32_l2<T: crate::tensor::Float>(
    centroids: &[T],
    dims: usize,
    panels: &mut [f32],
) {
    let stride = dims * 8;
    for (cluster, row) in centroids.chunks_exact(dims).enumerate() {
        let super_panel = (cluster >> 3) * stride;
        let lane = cluster & 7;
        for (part, &v) in row.iter().enumerate() {
            panels[super_panel + part * 8 + lane] = v.to_f32();
        }
    }
}

/// Packs `f64` centroids into 4-cluster super-panels (`[d0: c0..1, c2..3, ...]`) with stride `dims * 4`.
pub(crate) fn pack_superpanels_f64_l2(centroids: &[f64], dims: usize, panels: &mut [f64]) {
    let stride = dims * 4;
    for (cluster, row) in centroids.chunks_exact(dims).enumerate() {
        let super_panel = (cluster >> 2) * stride;
        let lane = cluster & 3;
        for (part, &v) in row.iter().enumerate() {
            panels[super_panel + part * 4 + lane] = v;
        }
    }
}

/// One line of Equation 2. `usage` decays for every cluster, and only the
/// clusters a batch touched get a new observation folded in. Untouched clusters
/// therefore keep their position and lose mass, which is exactly the EMA.
#[inline(never)]
pub(super) fn apply_batch(
    centroids: &mut [f64],
    usage: &mut [f64],
    dimensions: usize,
    counts: &[f64],
    sums: &[f64],
    touched: &[usize],
    alpha: f64,
) {
    let decay = 1.0 - alpha;
    for mass in usage.iter_mut() {
        *mass *= decay;
    }

    for &cluster in touched {
        let count = counts[cluster];
        if count <= 0.0 {
            continue;
        }
        let mass = usage[cluster] + alpha * count;
        if mass <= 0.0 {
            continue;
        }
        let move_fraction = alpha * count / mass;
        let base = cluster * dimensions;
        for (sum, position) in sums[base..base + dimensions]
            .iter()
            .zip(centroids[base..base + dimensions].iter_mut())
        {
            let mean = *sum / count;
            *position += move_fraction * (mean - *position);
        }
        usage[cluster] = mass;
    }
}

/// Split a donor cluster into two slightly separated children, giving one to
/// the under-used slot. The perturbation alternates sign by component, as in
/// Equation 8, so the split plane passes through the donor centroid.
pub(super) fn split_centroid(
    centroids: &mut [f64],
    dimensions: usize,
    donor: usize,
    target: usize,
) {
    let donor_base = donor * dimensions;
    let target_base = target * dimensions;
    let mut child = [0.0f64; 16];

    // Dimensions above the stack buffer are far outside the packed paths and
    // rare for e-means, so fall back to a heap row rather than a fixed limit.
    let mut heap;
    let child: &mut [f64] = if dimensions <= child.len() {
        &mut child[..dimensions]
    } else {
        heap = vec![0.0; dimensions];
        &mut heap
    };

    for part in 0..dimensions {
        let sign = if part.is_multiple_of(2) { 1.0 } else { -1.0 };
        let offset = SPLIT_EPSILON * sign;
        let value = centroids[donor_base + part];
        centroids[donor_base + part] = value * (1.0 - offset);
        child[part] = value * (1.0 + offset);
    }

    // A zero or otherwise symmetric coordinate can survive the perturbation
    // unchanged. The children must still be distinct, or the revived cluster is
    // an exact duplicate of its donor.
    if (0..dimensions).all(|part| centroids[donor_base + part] == child[part]) {
        let next = child[0].next_up();
        child[0] = if next.is_finite() {
            next
        } else {
            child[0].next_down()
        };
    }

    centroids[target_base..target_base + dimensions].copy_from_slice(child);
}

const SPLIT_EPSILON: f64 = 0.000_1;

/// Revive under-used clusters, measured in batch updates.
#[inline(never)]
pub(super) fn revive_unused(
    centroids: &mut [f64],
    usage: &mut [f64],
    dimensions: usize,
    threshold: f64,
    random: &mut Scramble,
) -> usize {
    if threshold <= 0.0 || usage.is_empty() {
        return 0;
    }

    let mean = usage.iter().sum::<f64>() / usage.len() as f64;
    let cutoff = threshold * mean;
    if !usage.iter().any(|mass| *mass < cutoff) {
        return 0;
    }

    // Weighted sampling without replacement, drawn by inverse CDF over the
    // remaining donor mass. This is the same distribution as the
    // Efraimidis-Spirakis `log(u) / weight` keys, but it needs one draw per
    // split rather than one per cluster, and it avoids sorting a key per
    // cluster. A donor chosen for one under-used slot cannot be chosen again,
    // and under-used targets cannot serve as donors.
    let unused: Vec<usize> = usage
        .iter()
        .enumerate()
        .filter_map(|(cluster, mass)| (*mass < cutoff).then_some(cluster))
        .collect();
    let mut blocked = vec![false; usage.len()];
    for &cluster in &unused {
        blocked[cluster] = true;
    }

    let mut splits = 0;
    for &target in &unused {
        let total = donor_sum(usage, &blocked);
        if total <= 0.0 {
            break;
        }
        let pick = random.next() * total;
        let Some(donor) = donor_pick(usage, &blocked, pick) else {
            break;
        };

        split_centroid(centroids, dimensions, donor, target);
        let half = usage[donor] / 2.0;
        usage[donor] = half;
        usage[target] = half;
        blocked[donor] = true;
        splits += 1;
    }

    splits
}

fn donor_sum(usage: &[f64], blocked: &[bool]) -> f64 {
    usage
        .iter()
        .zip(blocked.iter())
        .filter_map(|(mass, is_blocked)| (!*is_blocked && *mass > 0.0).then_some(*mass))
        .sum()
}

fn donor_pick(usage: &[f64], blocked: &[bool], pick: f64) -> Option<usize> {
    let mut cumulative = 0.0;
    let mut last_eligible = None;
    for (cluster, (mass, is_blocked)) in usage.iter().zip(blocked.iter()).enumerate() {
        if !*is_blocked && *mass > 0.0 {
            last_eligible = Some(cluster);
            cumulative += *mass;
            if cumulative >= pick {
                return Some(cluster);
            }
        }
    }
    last_eligible
}
