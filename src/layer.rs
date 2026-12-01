use std::{
    iter::Sum,
    ops::{Add, Mul, Sub},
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
}

impl<T, const INPUT_SIZE: usize, const OUTPUT_SIZE: usize>
    PerceptronLayer<T, INPUT_SIZE, OUTPUT_SIZE>
{
    pub fn perceptrons(&self) -> &Arr<Perceptron<T, INPUT_SIZE>, OUTPUT_SIZE> {
        &self.perceptrons
    }

    pub fn perceptrons_mut(&mut self) -> &mut Arr<Perceptron<T, INPUT_SIZE>, OUTPUT_SIZE> {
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
        // All weighted sums first, then the normalizer in a separate pass: the normalizer calls
        // (often containing a division) don't depend on each other, so they can overlap.
        let sums: [T; OUTPUT_SIZE] =
            core::array::from_fn(|i| self.perceptrons[i].weighted_sum(input));
        sums.map(normalizer).into()
    }
}
