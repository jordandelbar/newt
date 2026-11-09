use bytes::Bytes;

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Tensor(bytes::Bytes);

impl Tensor {
    pub(crate) fn from_bytes(raw: bytes::Bytes) -> Self {
        debug_assert!(
            raw.len().is_multiple_of(4),
            "tensor bytes must be whole f32 values"
        );
        Self(raw)
    }

    pub(crate) fn from_f32(values: &[f32]) -> Self {
        Self::from_bytes(Bytes::from(
            values
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
        ))
    }

    pub(crate) fn as_bytes(&self) -> &[u8] {
        &self.0
    }

    #[cfg(any(feature = "ort", feature = "tract", test))]
    pub(crate) fn f32s(&self) -> impl Iterator<Item = f32> + '_ {
        self.0
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
    }
}

/// Test helper: one `Tensor` per image, for building batches from float literals.
#[cfg(all(test, any(feature = "ort", feature = "tract")))]
pub(crate) fn tensors(images: &[Vec<f32>]) -> Vec<Tensor> {
    images.iter().map(|image| Tensor::from_f32(image)).collect()
}

#[cfg(test)]
mod tests {
    use super::Tensor;
    use bytes::Bytes;

    #[test]
    fn f32_values_survive_a_round_trip_bit_for_bit() {
        let values = [1.5, -0.0, f32::NAN, f32::INFINITY, f32::MIN_POSITIVE / 2.0];
        let back: Vec<f32> = Tensor::from_f32(&values).f32s().collect();
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&back), bits(&values));
    }

    #[test]
    fn bytes_are_read_as_little_endian() {
        let tensor = Tensor::from_bytes(Bytes::from_static(&[0, 0, 128, 63, 0, 0, 0, 192]));
        assert_eq!(tensor.f32s().collect::<Vec<_>>(), [1.0, -2.0]);
    }

    #[test]
    fn as_bytes_returns_the_wrapped_bytes_untouched() {
        let raw = Bytes::from_static(&[1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(Tensor::from_bytes(raw.clone()).as_bytes(), &raw[..]);
    }

    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "whole f32 values")]
    fn bytes_that_are_not_whole_f32_values_are_a_bug() {
        Tensor::from_bytes(Bytes::from_static(&[0, 0, 128]));
    }
}
