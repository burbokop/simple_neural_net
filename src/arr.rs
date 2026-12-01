use std::{
    iter::Sum,
    ops::{Add, Deref, DerefMut, Index, IndexMut, Mul, Sub},
};

use rand::{
    distributions::uniform::{SampleRange, SampleUniform},
    Rng,
};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// Fixed size array stored inline (no heap allocation), so layers can return their outputs and
/// store their weights without allocating.
#[derive(Debug, Clone)]
pub struct Arr<T, const SIZE: usize>([T; SIZE]);

/// Serialized as a sequence, like the previous `Vec` based version, so existing data still loads
/// (serde implements arrays only up to 32 elements).
impl<T: Serialize, const SIZE: usize> Serialize for Arr<T, SIZE> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        #[derive(Serialize)]
        #[serde(rename = "Arr")]
        struct Seq<'a, T>(&'a [T]);
        Seq(&self.0[..]).serialize(serializer)
    }
}

impl<'de, T: Deserialize<'de>, const SIZE: usize> Deserialize<'de> for Arr<T, SIZE> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(rename = "Arr")]
        struct Seq<T>(Vec<T>);
        let Seq(vec) = Seq::deserialize(deserializer)?;
        let len = vec.len();
        Self::try_from(vec).map_err(|_| {
            serde::de::Error::invalid_length(len, &format!("{SIZE} elements").as_str())
        })
    }
}

impl<T: Default, const SIZE: usize> Default for Arr<T, SIZE> {
    #[inline(always)]
    fn default() -> Self {
        Arr(core::array::from_fn(|_| T::default()))
    }
}

impl<T: Clone, const SIZE: usize> From<T> for Arr<T, SIZE> {
    #[inline(always)]
    fn from(v: T) -> Self {
        Arr(core::array::from_fn(|_| v.clone()))
    }
}

impl<T, const SIZE: usize> Arr<T, SIZE> {
    #[inline(always)]
    pub fn rand<R: Rng, U>(rng: &mut R, range: U) -> Self
    where
        U: SampleRange<T> + Clone,
        T: SampleUniform,
    {
        Arr(core::array::from_fn(|_| rng.gen_range(range.clone())))
    }

    #[inline(always)]
    pub fn map<R, F>(&self, f: F) -> Arr<R, SIZE>
    where
        F: FnMut(&T) -> R,
    {
        Arr(self.0.each_ref().map(f))
    }

    #[inline(always)]
    pub fn map_copy<R, F>(&self, mut f: F) -> Arr<R, SIZE>
    where
        F: FnMut(T) -> R,
        T: Clone,
    {
        Arr(self.0.each_ref().map(|x| f(x.clone())))
    }

    #[inline(always)]
    pub fn sum(self) -> T
    where
        T: Sum,
    {
        self.0.into_iter().sum()
    }

    #[inline(always)]
    pub fn iter(&self) -> impl Iterator<Item = &T> {
        self.0.iter()
    }
}

impl<T, const SIZE: usize> Deref for Arr<T, SIZE> {
    type Target = [T; SIZE];
    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<T, const SIZE: usize> DerefMut for Arr<T, SIZE> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

/// Element-wise binary operation.
#[inline(always)]
fn zip_with<T, const SIZE: usize>(
    a: [T; SIZE],
    b: [T; SIZE],
    mut f: impl FnMut(T, T) -> T,
) -> Arr<T, SIZE> {
    let mut b = b.into_iter();
    Arr(a.map(|x| f(x, b.next().unwrap())))
}

impl<T: Add<Output = T>, const SIZE: usize> Add for Arr<T, SIZE> {
    type Output = Arr<T, SIZE>;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self::Output {
        zip_with(self.0, rhs.0, |a, b| a + b)
    }
}

impl<T: Sub<Output = T>, const SIZE: usize> Sub for Arr<T, SIZE> {
    type Output = Arr<T, SIZE>;
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self::Output {
        zip_with(self.0, rhs.0, |a, b| a - b)
    }
}

impl<T: Mul<Output = T>, const SIZE: usize> Mul for Arr<T, SIZE> {
    type Output = Arr<T, SIZE>;
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self::Output {
        zip_with(self.0, rhs.0, |a, b| a * b)
    }
}

impl<T: Default, const SIZE: usize> Sum for Arr<T, SIZE>
where
    Self: Add<Output = Self>,
{
    #[inline(always)]
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        let mut result = Default::default();
        for i in iter {
            result = result + i;
        }
        result
    }
}

impl<T, const SIZE: usize> Index<usize> for Arr<T, SIZE> {
    type Output = T;
    #[inline(always)]
    fn index(&self, index: usize) -> &Self::Output {
        &self.0[index]
    }
}

impl<T, const SIZE: usize> IndexMut<usize> for Arr<T, SIZE> {
    #[inline(always)]
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        &mut self.0[index]
    }
}

impl<T, const SIZE: usize> TryFrom<Vec<T>> for Arr<T, SIZE> {
    type Error = Vec<T>;

    #[inline(always)]
    fn try_from(value: Vec<T>) -> Result<Self, Self::Error> {
        value.try_into().map(Arr)
    }
}

impl<T: Clone, const SIZE: usize> From<&[T; SIZE]> for Arr<T, SIZE> {
    #[inline(always)]
    fn from(value: &[T; SIZE]) -> Self {
        Self(value.clone())
    }
}

impl<T, const SIZE: usize> From<[T; SIZE]> for Arr<T, SIZE> {
    #[inline(always)]
    fn from(value: [T; SIZE]) -> Self {
        Self(value)
    }
}

impl<T: PartialEq, const SIZE: usize> PartialEq for Arr<T, SIZE> {
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}

#[cfg(test)]
mod tests {
    use super::Arr;

    #[test]
    fn deref_mut() {
        let mut arr: Arr<f64, 16> = Default::default();

        for v in arr.iter_mut() {
            *v = 10.;
        }

        for v in arr.iter() {
            assert_eq!(*v, 10.);
        }
    }

    #[test]
    fn serialized_as_sequence() {
        let arr: Arr<f64, 40> = core::array::from_fn(|i| i as f64).into();
        let json = serde_json::to_string(&arr).unwrap();
        let vec: Vec<f64> = (0..40).map(|i| i as f64).collect();
        assert_eq!(json, serde_json::to_string(&vec).unwrap());
        let back: Arr<f64, 40> = serde_json::from_str(&json).unwrap();
        assert_eq!(back, arr);
        // wrong length is an error, not a panic
        assert!(serde_json::from_str::<Arr<f64, 41>>(&json).is_err());
    }

    #[test]
    fn element_wise_operations() {
        let a: Arr<f64, 3> = [1., 2., 3.].into();
        let b: Arr<f64, 3> = [4., 5., 6.].into();
        assert_eq!(a.clone() + b.clone(), [5., 7., 9.].into());
        assert_eq!(b.clone() - a.clone(), [3., 3., 3.].into());
        assert_eq!(a.clone() * b.clone(), [4., 10., 18.].into());
        assert_eq!(
            vec![a.clone(), b].into_iter().sum::<Arr<f64, 3>>(),
            [5., 7., 9.].into()
        );
        assert!(Arr::<f64, 3>::try_from(vec![1., 2.]).is_err());
        assert_eq!(a.map(|x| x * 2.), [2., 4., 6.].into());
    }
}
