use std::{
    iter::Sum,
    ops::{Add, Mul, Sub},
};

use super::Arr;

use rand::Rng;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Perceptron<T, const SIZE: usize> {
    weights: Arr<T, SIZE>,
    bias: T,
}

impl<const SIZE: usize> Default for Perceptron<f64, SIZE> {
    #[inline(always)]
    fn default() -> Self {
        let mut rng = rand::thread_rng();
        Self {
            weights: Arr::rand(&mut rng, (-1.)..=(1.)),
            bias: rng.gen_range((-1.)..=(1.)),
        }
    }
}

impl<T, const SIZE: usize> From<([T; SIZE], T)> for Perceptron<T, SIZE> {
    #[inline(always)]
    fn from(value: ([T; SIZE], T)) -> Self {
        Self {
            weights: Arr::from(value.0),
            bias: value.1,
        }
    }
}

impl<T, const SIZE: usize> Perceptron<T, SIZE> {
    #[inline(always)]
    pub fn new(weights: Arr<T, SIZE>, bias: T) -> Self {
        Self { weights, bias }
    }

    #[inline(always)]
    pub fn bias(&self) -> &T {
        &self.bias
    }

    #[inline(always)]
    pub fn weights(&self) -> &Arr<T, SIZE> {
        &self.weights
    }

    #[inline(always)]
    pub fn bias_mut(&mut self) -> &mut T {
        &mut self.bias
    }

    #[inline(always)]
    pub fn weights_mut(&mut self) -> &mut Arr<T, SIZE> {
        &mut self.weights
    }

    #[inline(always)]
    pub fn proceed<F: Fn(T) -> T>(&self, activations: &[T; SIZE], normalizer: F) -> T
    where
        T: Copy,
        T: Add<Output = T>,
        T: Mul<Output = T>,
        T: Sub<Output = T>,
        T: Sum<T>,
    {
        normalizer(self.weighted_sum(activations))
    }

    /// Weighted sum of `activations` minus bias (the value passed to the normalizer).
    #[inline(always)]
    pub fn weighted_sum(&self, activations: &[T; SIZE]) -> T
    where
        T: Copy,
        T: Add<Output = T>,
        T: Mul<Output = T>,
        T: Sub<Output = T>,
        T: Sum<T>,
    {
        dot(activations, &self.weights) - self.bias
    }
}

/// Number of independent partial sums in [`dot`].
const LANES: usize = 8;

/// Dot product accumulated in [`LANES`] independent partial sums. A single running sum makes
/// every addition wait for the previous one, and floating point additions may not be reordered
/// by the compiler. Independent sums let the CPU overlap additions and the compiler use SIMD.
/// The result may differ from the sequential sum in the last bits (different summation order).
#[inline(always)]
fn dot<T, const SIZE: usize>(a: &[T; SIZE], b: &[T; SIZE]) -> T
where
    T: Copy,
    T: Add<Output = T>,
    T: Mul<Output = T>,
    T: Sum<T>,
{
    // additive identity without requiring a `Zero` trait
    let zero: T = core::iter::empty().sum();
    let mut acc = [zero; LANES];
    let full = SIZE / LANES * LANES;
    for chunk in (0..full).step_by(LANES) {
        for lane in 0..LANES {
            let i = chunk + lane;
            acc[lane] = acc[lane] + a[i] * b[i];
        }
    }
    let mut sum = acc.into_iter().sum::<T>();
    for i in full..SIZE {
        sum = sum + a[i] * b[i];
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dot_matches_sequential_sum() {
        fn check<const N: usize>() {
            let a: [f64; N] = core::array::from_fn(|i| (i as f64 * 0.37).sin());
            let b: [f64; N] = core::array::from_fn(|i| (i as f64 * 1.3).cos());
            let sequential: f64 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
            assert!((dot(&a, &b) - sequential).abs() < 1e-12, "{N}");
        }
        // full chunks, remainders and sizes below one chunk
        check::<0>();
        check::<1>();
        check::<3>();
        check::<4>();
        check::<7>();
        check::<16>();
        check::<24>();
        check::<33>();
    }
}
