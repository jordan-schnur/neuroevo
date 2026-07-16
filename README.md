# neuroevo

A deterministic, dependency-light neuroevolution core, extracted from
[antsim2]. Three pieces:

- `rng` — hand-rolled PCG-XSH-RR 64/32. Hand-rolled so determinism cannot
  be broken by a dependency bump; seeded runs replay exactly.
- `net` — a two-hidden-layer tanh MLP with const-generic layer sizes
  (`Mlp<IN, H1, H2, OUT>`). Zero-allocation forward pass over a flat
  `&[f32]` parameter slice; returns every layer's activations.
- `genome` — mutation operators (`random_params`, `mutate_params`,
  `random_bounded`, `mutate_bounded`) plus a convenience `Genome`
  (flat NN params + bounded scalar genes).

Everything is deterministic given a seeded `Pcg32`; the operators consume
RNG draws in a documented, stable order, so downstream golden-master tests
survive refactors here only if that order is preserved.

Only dependency: `serde`.
