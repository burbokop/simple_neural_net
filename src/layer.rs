use std::{
    iter::Sum,
    ops::{Add, Mul, Sub},
    sync::OnceLock,
};

use crate::{Arr, Perceptron};
use serde::{Deserialize, Serialize};

pub trait Layer<T, const INPUT_SIZE: usize, const OUTPUT_SIZE: usize> {
    /// `normalizer` (activation function) is generic, not a function pointer, so it can be
    /// inlined and vectorized.
    fn proceed<F: Fn(T) -> T + Copy>(
        &self,
        input: &[T; INPUT_SIZE],
        normalizer: F,
    ) -> Arr<T, OUTPUT_SIZE>;
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PerceptronLayer<T, const INPUT_SIZE: usize, const OUTPUT_SIZE: usize> {
    perceptrons: Arr<Perceptron<T, INPUT_SIZE>, OUTPUT_SIZE>,
    /// Input-major copy of the weights for the forward pass, made on its first use and dropped
    /// whenever the perceptrons may change. Not serialized: the format is the perceptrons only.
    #[serde(skip, default = "OnceLock::new")]
    transposed: OnceLock<Transposed<T, INPUT_SIZE, OUTPUT_SIZE>>,
}

/// Weights of a layer stored input-major: `weights[i][j]` is the weight of input `i` in neuron
/// `j`. The forward pass adds each input's contribution to all neurons at once: the neuron sums
/// are contiguous, so they fill whole SIMD registers and stay in them, with no horizontal
/// reductions and no leftover elements when the input size isn't a multiple of the SIMD width.
#[derive(Clone, Debug)]
struct Transposed<T, const INPUT_SIZE: usize, const OUTPUT_SIZE: usize> {
    weights: [[T; OUTPUT_SIZE]; INPUT_SIZE],
    biases: [T; OUTPUT_SIZE],
}

impl<T: Copy, const INPUT_SIZE: usize, const OUTPUT_SIZE: usize>
    Transposed<T, INPUT_SIZE, OUTPUT_SIZE>
{
    fn new(perceptrons: &Arr<Perceptron<T, INPUT_SIZE>, OUTPUT_SIZE>) -> Self {
        Self {
            weights: core::array::from_fn(|i| {
                core::array::from_fn(|j| perceptrons[j].weights()[i])
            }),
            biases: core::array::from_fn(|j| *perceptrons[j].bias()),
        }
    }
}

impl<T, const INPUT_SIZE: usize, const OUTPUT_SIZE: usize>
    PerceptronLayer<T, INPUT_SIZE, OUTPUT_SIZE>
{
    pub fn perceptrons(&self) -> &Arr<Perceptron<T, INPUT_SIZE>, OUTPUT_SIZE> {
        &self.perceptrons
    }

    pub fn perceptrons_mut(&mut self) -> &mut Arr<Perceptron<T, INPUT_SIZE>, OUTPUT_SIZE> {
        // the caller may change the weights: the transposed copy is made again when needed
        self.transposed = OnceLock::new();
        &mut self.perceptrons
    }
}

impl<T, const INPUT_SIZE: usize, const OUTPUT_SIZE: usize>
    From<[Perceptron<T, INPUT_SIZE>; OUTPUT_SIZE]> for PerceptronLayer<T, INPUT_SIZE, OUTPUT_SIZE>
{
    #[inline(always)]
    fn from(value: [Perceptron<T, INPUT_SIZE>; OUTPUT_SIZE]) -> Self {
        Self {
            perceptrons: Arr::from(value),
            transposed: OnceLock::new(),
        }
    }
}

impl<T, const INPUT_SIZE: usize, const OUTPUT_SIZE: usize> Layer<T, INPUT_SIZE, OUTPUT_SIZE>
    for PerceptronLayer<T, INPUT_SIZE, OUTPUT_SIZE>
where
    T: Copy,
    T: Add<Output = T>,
    T: Mul<Output = T>,
    T: Sub<Output = T>,
    T: Sum<T>,
{
    #[inline(always)]
    fn proceed<F: Fn(T) -> T + Copy>(
        &self,
        input: &[T; INPUT_SIZE],
        normalizer: F,
    ) -> Arr<T, OUTPUT_SIZE> {
        let t = self
            .transposed
            .get_or_init(|| Transposed::new(&self.perceptrons));
        // additive identity without requiring a `Zero` trait
        let zero: T = core::iter::empty().sum();
        // Each neuron's sum is accumulated in input order, like a sequential dot product.
        let mut sums = [zero; OUTPUT_SIZE];
        for (x, weights) in input.iter().zip(&t.weights) {
            for (sum, w) in sums.iter_mut().zip(weights) {
                *sum = *sum + *x * *w;
            }
        }
        // All weighted sums first, then the normalizer in a separate pass: the normalizer calls
        // (often containing a division) don't depend on each other, so they can overlap.
        core::array::from_fn::<T, OUTPUT_SIZE, _>(|j| normalizer(sums[j] - t.biases[j])).into()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layer() -> PerceptronLayer<f64, 5, 3> {
        let p = |k: f64| -> Perceptron<f64, 5> {
            (
                core::array::from_fn(|i| (i as f64 * 0.7 + k).sin()),
                k * 0.1,
            )
                .into()
        };
        [p(1.), p(2.), p(3.)].into()
    }

    fn per_perceptron(layer: &PerceptronLayer<f64, 5, 3>, input: &[f64; 5]) -> [f64; 3] {
        core::array::from_fn(|j| {
            let p = &layer.perceptrons()[j];
            let sum: f64 = input
                .iter()
                .zip(p.weights().iter())
                .map(|(x, w)| x * w)
                .sum();
            sum - p.bias()
        })
    }

    #[test]
    fn transposed_forward_pass_matches_perceptrons() {
        let layer = layer();
        let input = [0.3, -0.5, 0.9, 0.1, -0.7];
        let out = layer.proceed(&input, |x| x);
        // the sums are accumulated in input order, like a sequential dot product
        assert_eq!(*out, per_perceptron(&layer, &input));
    }

    #[test]
    fn changed_weights_are_used() {
        let mut layer = layer();
        let input = [0.3, -0.5, 0.9, 0.1, -0.7];
        let _ = layer.proceed(&input, |x| x);
        layer.perceptrons_mut()[1].weights_mut()[2] = 10.;
        *layer.perceptrons_mut()[2].bias_mut() = -4.;
        assert_eq!(
            *layer.proceed(&input, |x| x),
            per_perceptron(&layer, &input)
        );
    }

    #[test]
    fn serialized_as_perceptrons_only() {
        let layer = layer();
        let _ = layer.proceed(&[0.; 5], |x| x);
        let json = serde_json::to_string(&layer).unwrap();
        assert_eq!(
            json,
            format!(
                "{{\"perceptrons\":{}}}",
                serde_json::to_string(layer.perceptrons()).unwrap()
            )
        );
        let back: PerceptronLayer<f64, 5, 3> = serde_json::from_str(&json).unwrap();
        let input = [0.3, -0.5, 0.9, 0.1, -0.7];
        // serde_json's default float parsing may change the last bit
        let (a, b) = (back.proceed(&input, |x| x), layer.proceed(&input, |x| x));
        assert!(a.iter().zip(b.iter()).all(|(a, b)| (a - b).abs() < 1e-12));
    }

    #[test]
    fn layers_can_be_shared_between_threads() {
        fn assert_send_sync<S: Send + Sync>() {}
        assert_send_sync::<PerceptronLayer<f64, 5, 3>>();
    }
}
