//! Mutation operators over flat gene vectors, plus a convenience `Genome`.
//!
//! # Determinism contract
//!
//! Each operator consumes RNG draws in a documented, frozen order.
//! Downstream projects replay seeded runs against golden-master fixtures;
//! reordering draws (even without changing the distribution) breaks them.
//! Per gene the order is: rate draw; then, only on a hit, the jump draw,
//! then the gaussian step.

use crate::rng::Pcg32;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug)]
pub struct MutationParams {
    /// Per-gene chance of mutating at all.
    pub rate: f32,
    /// Gaussian step size for ordinary mutations.
    pub sigma: f32,
    /// Chance a mutation uses `big_jump_sigma` instead of `sigma`.
    pub big_jump_chance: f32,
    pub big_jump_sigma: f32,
}

/// Gaussian init, `next_gaussian() * init_sigma` per param. Small sigmas
/// keep tanh networks in their near-linear regime at birth.
pub fn random_params(n: usize, init_sigma: f32, rng: &mut Pcg32) -> Vec<f32> {
    (0..n).map(|_| rng.next_gaussian() * init_sigma).collect()
}

pub fn mutate_params(params: &mut [f32], m: &MutationParams, rng: &mut Pcg32) {
    for p in params.iter_mut() {
        if rng.next_f32() < m.rate {
            let sigma = if rng.next_f32() < m.big_jump_chance {
                m.big_jump_sigma
            } else {
                m.sigma
            };
            *p += rng.next_gaussian() * sigma;
        }
    }
}

/// Uniform init within each `(lo, hi)` range, one gene per range.
pub fn random_bounded(ranges: &[(f32, f32)], rng: &mut Pcg32) -> Vec<f32> {
    ranges
        .iter()
        .map(|&(lo, hi)| lo + rng.next_f32() * (hi - lo))
        .collect()
}

/// Like `mutate_params`, but sigma scales by each gene's own range span
/// (so a 0..1 gene and a 2000..20000 gene mutate comparably), and the
/// result is pinned into its range: non-finite values reset to `lo`, then
/// everything clamps to `[lo, hi]`. No lineage can evolve a NaN.
///
/// Panics if `genes.len() != ranges.len()` — a silent zip would leave the
/// tail unmutated and unclamped.
pub fn mutate_bounded(genes: &mut [f32], ranges: &[(f32, f32)], m: &MutationParams, rng: &mut Pcg32) {
    assert_eq!(
        genes.len(),
        ranges.len(),
        "{} genes but {} ranges",
        genes.len(),
        ranges.len()
    );
    for (v, &(lo, hi)) in genes.iter_mut().zip(ranges) {
        if rng.next_f32() < m.rate {
            let span = hi - lo;
            let sigma = if rng.next_f32() < m.big_jump_chance {
                m.big_jump_sigma
            } else {
                m.sigma
            };
            *v += rng.next_gaussian() * sigma * span;
        }
        if !v.is_finite() {
            *v = lo;
        }
        *v = v.clamp(lo, hi);
    }
}

/// Flat NN parameters plus bounded scalar genes, for projects that do not
/// wrap the genes in a domain struct of their own.
#[derive(Clone, Serialize, Deserialize)]
pub struct Genome {
    pub params: Vec<f32>,
    pub genes: Vec<f32>,
}

impl Genome {
    pub fn random(n_params: usize, init_sigma: f32, ranges: &[(f32, f32)], rng: &mut Pcg32) -> Self {
        Genome {
            params: random_params(n_params, init_sigma, rng),
            genes: random_bounded(ranges, rng),
        }
    }

    pub fn mutated(&self, m: &MutationParams, ranges: &[(f32, f32)], rng: &mut Pcg32) -> Self {
        let mut child = self.clone();
        mutate_params(&mut child.params, m, rng);
        mutate_bounded(&mut child.genes, ranges, m, rng);
        child
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RANGES: [(f32, f32); 3] = [(0.0, 1.0), (1.0, 8.0), (2000.0, 20000.0)];

    fn m() -> MutationParams {
        MutationParams {
            rate: 0.1,
            sigma: 0.1,
            big_jump_chance: 0.05,
            big_jump_sigma: 1.0,
        }
    }

    #[test]
    fn random_params_has_the_requested_count() {
        assert_eq!(random_params(100, 0.3, &mut Pcg32::new(1, 1)).len(), 100);
    }

    #[test]
    fn random_bounded_starts_inside_its_ranges() {
        let g = random_bounded(&RANGES, &mut Pcg32::new(2, 2));
        for (v, &(lo, hi)) in g.iter().zip(&RANGES) {
            assert!(*v >= lo && *v < hi);
        }
    }

    #[test]
    fn mutation_changes_some_params_but_not_all() {
        let parent = random_params(1000, 0.3, &mut Pcg32::new(3, 3));
        let mut child = parent.clone();
        mutate_params(&mut child, &m(), &mut Pcg32::new(4, 4));
        let changed = parent.iter().zip(&child).filter(|(a, b)| a != b).count();
        assert!(changed > 0, "mutation changed nothing");
        assert!(changed < parent.len(), "mutation changed everything");
    }

    #[test]
    fn mutation_is_deterministic_for_a_given_rng_state() {
        let parent = Genome::random(50, 0.3, &RANGES, &mut Pcg32::new(5, 5));
        let a = parent.mutated(&m(), &RANGES, &mut Pcg32::new(6, 6));
        let b = parent.mutated(&m(), &RANGES, &mut Pcg32::new(6, 6));
        assert_eq!(a.params, b.params);
        assert_eq!(a.genes, b.genes);
    }

    #[test]
    fn bounded_genes_survive_violent_mutation_in_range() {
        let violent = MutationParams {
            rate: 1.0,
            sigma: 10.0,
            big_jump_chance: 1.0,
            big_jump_sigma: 10.0,
        };
        let mut rng = Pcg32::new(7, 7);
        let mut g = random_bounded(&RANGES, &mut rng);
        for _ in 0..200 {
            mutate_bounded(&mut g, &RANGES, &violent, &mut rng);
        }
        for (v, &(lo, hi)) in g.iter().zip(&RANGES) {
            assert!(*v >= lo && *v <= hi, "gene {v} escaped [{lo},{hi}]");
            assert!(v.is_finite());
        }
    }

    #[test]
    fn non_finite_genes_reset_to_the_range_floor() {
        let never = MutationParams {
            rate: 0.0,
            sigma: 0.0,
            big_jump_chance: 0.0,
            big_jump_sigma: 0.0,
        };
        let mut g = [f32::NAN, f32::INFINITY, -5.0];
        mutate_bounded(&mut g, &RANGES, &never, &mut Pcg32::new(8, 8));
        assert_eq!(g[0], RANGES[0].0);
        assert_eq!(g[1], RANGES[1].0);
        assert_eq!(g[2], RANGES[2].0); // clamped up to lo
    }

    #[test]
    #[should_panic(expected = "genes but")]
    fn mutate_bounded_rejects_mismatched_lengths() {
        let mut g = [0.5f32; 2];
        mutate_bounded(&mut g, &RANGES, &m(), &mut Pcg32::new(9, 9));
    }

    #[test]
    fn genome_roundtrips_through_serde() {
        let g = Genome::random(10, 0.3, &RANGES, &mut Pcg32::new(10, 10));
        let bytes = bincode::serialize(&g).unwrap();
        let back: Genome = bincode::deserialize(&bytes).unwrap();
        assert_eq!(g.params, back.params);
        assert_eq!(g.genes, back.genes);
    }
}
