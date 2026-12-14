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

    /// The forward pass (shared by [`PerceptronLayer`] and [`LayerBank`], so both give the same
    /// results to the last bit).
    #[inline(always)]
    fn proceed<F: Fn(T) -> T + Copy>(
        &self,
        input: &[T; INPUT_SIZE],
        normalizer: F,
    ) -> Arr<T, OUTPUT_SIZE>
    where
        T: Add<Output = T> + Mul<Output = T> + Sub<Output = T> + Sum<T>,
    {
        // additive identity without requiring a `Zero` trait
        let zero: T = core::iter::empty().sum();
        // Each neuron's sum is accumulated in input order, like a sequential dot product.
        let mut sums = [zero; OUTPUT_SIZE];
        for (x, weights) in input.iter().zip(&self.weights) {
            for (sum, w) in sums.iter_mut().zip(weights) {
                *sum = *sum + *x * *w;
            }
        }
        // All weighted sums first, then the normalizer in a separate pass: the normalizer calls
        // (often containing a division) don't depend on each other, so they can overlap.
        core::array::from_fn::<T, OUTPUT_SIZE, _>(|j| normalizer(sums[j] - self.biases[j])).into()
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
        self.transposed
            .get_or_init(|| Transposed::new(&self.perceptrons))
            .proceed(input, normalizer)
    }
}

/// Many layers of the same shape, one per slot, stored next to each other in one array (with
/// input-major weights, see [`PerceptronLayer`]). Each slot has its own weights.
///
/// Made for many small nets that each run once per step (e.g. one per agent of a simulation):
/// going through the slots in order reads the array from start to end, so the hardware
/// prefetcher streams the weights and the forward passes are limited by memory bandwidth instead
/// of memory latency, as they are with each net in its own allocation. Slots stay dense: removing
/// a slot moves the last one into it.
#[derive(Clone, Debug)]
pub struct LayerBank<T, const INPUT_SIZE: usize, const OUTPUT_SIZE: usize> {
    slots: Vec<Transposed<T, INPUT_SIZE, OUTPUT_SIZE>>,
}

impl<T, const INPUT_SIZE: usize, const OUTPUT_SIZE: usize> Default
    for LayerBank<T, INPUT_SIZE, OUTPUT_SIZE>
{
    fn default() -> Self {
        Self { slots: Vec::new() }
    }
}

impl<T: Copy, const INPUT_SIZE: usize, const OUTPUT_SIZE: usize>
    LayerBank<T, INPUT_SIZE, OUTPUT_SIZE>
{
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            slots: Vec::with_capacity(capacity),
        }
    }

    pub fn len(&self) -> usize {
        self.slots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// Adds a slot with the weights of `perceptrons` at the end. Returns its index.
    pub fn push(&mut self, perceptrons: &Arr<Perceptron<T, INPUT_SIZE>, OUTPUT_SIZE>) -> usize {
        self.slots.push(Transposed::new(perceptrons));
        self.slots.len() - 1
    }

    /// Replaces the weights of `slot`.
    pub fn set(&mut self, slot: usize, perceptrons: &Arr<Perceptron<T, INPUT_SIZE>, OUTPUT_SIZE>) {
        self.slots[slot] = Transposed::new(perceptrons);
    }

    /// Removes `slot`: the last slot moves into it (like [`Vec::swap_remove`]).
    pub fn swap_remove(&mut self, slot: usize) {
        self.slots.swap_remove(slot);
    }

    /// Removes all slots after the first `len`.
    pub fn truncate(&mut self, len: usize) {
        self.slots.truncate(len);
    }

    /// The forward pass of the layer in `slot`: the same result as
    /// [`PerceptronLayer::proceed`] of the layer it was made from.
    #[inline(always)]
    pub fn proceed<F: Fn(T) -> T + Copy>(
        &self,
        slot: usize,
        input: &[T; INPUT_SIZE],
        normalizer: F,
    ) -> Arr<T, OUTPUT_SIZE>
    where
        T: Add<Output = T> + Mul<Output = T> + Sub<Output = T> + Sum<T>,
    {
        self.slots[slot].proceed(input, normalizer)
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
        assert_send_sync::<LayerBank<f64, 5, 3>>();
    }

    fn other_layer() -> PerceptronLayer<f64, 5, 3> {
        let p = |k: f64| -> Perceptron<f64, 5> {
            (
                core::array::from_fn(|i| (i as f64 * 1.3 - k).cos()),
                -k * 0.2,
            )
                .into()
        };
        [p(4.), p(5.), p(6.)].into()
    }

    #[test]
    fn bank_slots_match_their_layers() {
        let (a, b) = (layer(), other_layer());
        let mut bank = LayerBank::default();
        assert_eq!(bank.push(a.perceptrons()), 0);
        assert_eq!(bank.push(b.perceptrons()), 1);
        let input = [0.3, -0.5, 0.9, 0.1, -0.7];
        let n = |x: f64| x / (1. + x.abs());
        assert_eq!(*bank.proceed(0, &input, n), *a.proceed(&input, n));
        assert_eq!(*bank.proceed(1, &input, n), *b.proceed(&input, n));
    }

    #[test]
    fn bank_removal_moves_the_last_slot() {
        let (a, b) = (layer(), other_layer());
        let mut bank = LayerBank::with_capacity(3);
        bank.push(a.perceptrons());
        bank.push(a.perceptrons());
        bank.push(b.perceptrons());
        bank.swap_remove(0);
        assert_eq!(bank.len(), 2);
        let input = [0.3, -0.5, 0.9, 0.1, -0.7];
        assert_eq!(*bank.proceed(0, &input, |x| x), *b.proceed(&input, |x| x));
        assert_eq!(*bank.proceed(1, &input, |x| x), *a.proceed(&input, |x| x));
        bank.set(1, b.perceptrons());
        assert_eq!(*bank.proceed(1, &input, |x| x), *b.proceed(&input, |x| x));
        bank.truncate(1);
        assert_eq!(bank.len(), 1);
    }
}
