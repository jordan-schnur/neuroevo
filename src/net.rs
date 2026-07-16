//! A two-hidden-layer tanh MLP over a flat parameter slice.
//!
//! Parameter layout, in order:
//!   W1 [IN x H1], B1 [H1],
//!   W2 [H1 x H2], B2 [H2],
//!   W3 [H2 x OUT], B3 [OUT]
//!
//! The math (accumulation order, tanh placement) is frozen: downstream
//! projects check golden-master fixtures against this exact forward pass.

/// Every layer's activation. Callers that render network internals (e.g.
/// antsim2's inspector) need all of them, so `forward` returns them rather
/// than only the outputs.
#[derive(Clone, Debug)]
pub struct Activations<const IN: usize, const H1: usize, const H2: usize, const OUT: usize> {
    pub inputs: [f32; IN],
    pub h1: [f32; H1],
    pub h2: [f32; H2],
    pub outputs: [f32; OUT],
}

/// The network shape, carried entirely in const generics. Stateless: the
/// parameters live in the caller's genome as a flat `&[f32]`.
pub struct Mlp<const IN: usize, const H1: usize, const H2: usize, const OUT: usize>;

impl<const IN: usize, const H1: usize, const H2: usize, const OUT: usize>
    Mlp<IN, H1, H2, OUT>
{
    pub const N_PARAMS: usize = IN * H1 + H1 + H1 * H2 + H2 + H2 * OUT + OUT;

    /// Panics if `params.len() != N_PARAMS`: a silently mis-sized slice
    /// would misread every layer past the first split.
    pub fn forward(params: &[f32], inputs: &[f32; IN]) -> Activations<IN, H1, H2, OUT> {
        assert_eq!(
            params.len(),
            Self::N_PARAMS,
            "param slice is {} long, this Mlp needs {}",
            params.len(),
            Self::N_PARAMS
        );
        let (w1, rest) = params.split_at(IN * H1);
        let (b1, rest) = rest.split_at(H1);
        let (w2, rest) = rest.split_at(H1 * H2);
        let (b2, rest) = rest.split_at(H2);
        let (w3, b3) = rest.split_at(H2 * OUT);

        let mut h1 = [0.0f32; H1];
        for (j, hj) in h1.iter_mut().enumerate() {
            let mut acc = b1[j];
            for (i, x) in inputs.iter().enumerate() {
                acc += x * w1[i * H1 + j];
            }
            *hj = acc.tanh();
        }

        let mut h2 = [0.0f32; H2];
        for (j, hj) in h2.iter_mut().enumerate() {
            let mut acc = b2[j];
            for (i, x) in h1.iter().enumerate() {
                acc += x * w2[i * H2 + j];
            }
            *hj = acc.tanh();
        }

        let mut outputs = [0.0f32; OUT];
        for (j, oj) in outputs.iter_mut().enumerate() {
            let mut acc = b3[j];
            for (i, x) in h2.iter().enumerate() {
                acc += x * w3[i * OUT + j];
            }
            *oj = acc.tanh();
        }

        Activations {
            inputs: *inputs,
            h1,
            h2,
            outputs,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Pcg32;

    type Small = Mlp<4, 3, 3, 2>;

    fn random_params(n: usize, rng: &mut Pcg32) -> Vec<f32> {
        (0..n).map(|_| rng.next_gaussian() * 0.3).collect()
    }

    #[test]
    fn n_params_matches_the_layout_formula() {
        assert_eq!(Small::N_PARAMS, 4 * 3 + 3 + 3 * 3 + 3 + 3 * 2 + 2);
        // antsim2's production shape; its lib.rs asserts the same value.
        assert_eq!(Mlp::<60, 16, 16, 10>::N_PARAMS, 1418);
    }

    #[test]
    fn forward_is_pure() {
        let p = random_params(Small::N_PARAMS, &mut Pcg32::new(1, 1));
        let inputs = [0.3f32; 4];
        assert_eq!(
            Small::forward(&p, &inputs).outputs,
            Small::forward(&p, &inputs).outputs
        );
    }

    #[test]
    fn all_outputs_are_bounded_by_tanh() {
        let p = random_params(Small::N_PARAMS, &mut Pcg32::new(2, 2));
        for o in Small::forward(&p, &[1e6f32; 4]).outputs {
            assert!((-1.0..=1.0).contains(&o), "output {o} escaped tanh range");
            assert!(o.is_finite());
        }
    }

    #[test]
    fn different_inputs_give_different_outputs() {
        let p = random_params(Small::N_PARAMS, &mut Pcg32::new(3, 3));
        assert!(Small::forward(&p, &[0.0; 4]).outputs != Small::forward(&p, &[1.0; 4]).outputs);
    }

    #[test]
    fn zero_params_output_zero() {
        let p = vec![0.0f32; Small::N_PARAMS];
        for o in Small::forward(&p, &[0.7; 4]).outputs {
            assert_eq!(o, 0.0);
        }
    }

    #[test]
    fn activations_expose_every_layer() {
        let p = random_params(Small::N_PARAMS, &mut Pcg32::new(5, 5));
        let a = Small::forward(&p, &[0.2; 4]);
        assert_eq!(a.inputs.len(), 4);
        assert_eq!(a.h1.len(), 3);
        assert_eq!(a.h2.len(), 3);
        assert_eq!(a.outputs.len(), 2);
    }

    #[test]
    #[should_panic(expected = "param slice")]
    fn forward_panics_on_a_mis_sized_param_slice() {
        let p = vec![0.0f32; Small::N_PARAMS - 1];
        Small::forward(&p, &[0.0; 4]);
    }
}
