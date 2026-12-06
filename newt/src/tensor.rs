use bytes::Bytes;
use half::{bf16, f16};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DataType {
    Bool,
    Uint8,
    Uint16,
    Uint32,
    Uint64,
    Int8,
    Int16,
    Int32,
    Int64,
    Fp16,
    Fp32,
    Fp64,
    Bf16,
}

impl DataType {
    pub(crate) fn parse(name: &str) -> Option<DataType> {
        match name {
            "BOOL" => Some(DataType::Bool),
            "UINT8" => Some(DataType::Uint8),
            "INT8" => Some(DataType::Int8),
            "UINT16" => Some(DataType::Uint16),
            "INT16" => Some(DataType::Int16),
            "UINT32" => Some(DataType::Uint32),
            "INT32" => Some(DataType::Int32),
            "UINT64" => Some(DataType::Uint64),
            "INT64" => Some(DataType::Int64),
            "FP16" => Some(DataType::Fp16),
            "FP32" => Some(DataType::Fp32),
            "FP64" => Some(DataType::Fp64),
            "BF16" => Some(DataType::Bf16),
            _ => None,
        }
    }

    pub(crate) fn size(&self) -> usize {
        match self {
            DataType::Bool => 1,
            DataType::Uint8 => 1,
            DataType::Int8 => 1,
            DataType::Uint16 => 2,
            DataType::Int16 => 2,
            DataType::Uint32 => 4,
            DataType::Int32 => 4,
            DataType::Uint64 => 8,
            DataType::Int64 => 8,
            DataType::Fp16 => 2,
            DataType::Fp32 => 4,
            DataType::Fp64 => 8,
            DataType::Bf16 => 2,
        }
    }

    pub(crate) fn as_str(&self) -> &'static str {
        match self {
            DataType::Bool => "BOOL",
            DataType::Uint8 => "UINT8",
            DataType::Int8 => "INT8",
            DataType::Uint16 => "UINT16",
            DataType::Int16 => "INT16",
            DataType::Uint32 => "UINT32",
            DataType::Int32 => "INT32",
            DataType::Uint64 => "UINT64",
            DataType::Int64 => "INT64",
            DataType::Fp16 => "FP16",
            DataType::Fp32 => "FP32",
            DataType::Fp64 => "FP64",
            DataType::Bf16 => "BF16",
        }
    }
}

pub(crate) trait Element: Copy + Send + std::fmt::Debug + 'static {
    fn read(bytes: &[u8], out: &mut Vec<Self>);
    fn write(values: &[Self]) -> Bytes;
}

macro_rules! element {
    ($($t:ty),*) => {
        $(impl Element for $t {
            fn read(bytes: &[u8], out: &mut Vec<Self>) {
                out.extend(
                bytes
                    .as_chunks::<{ size_of::<Self>() }>()
                    .0
                    .iter()
                    .map(|c| Self::from_le_bytes(*c))
                )
            }

            fn write(values: &[Self]) -> Bytes {
                Bytes::from(
                    values
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect::<Vec<u8>>(),
                )
            }
        })*
    };
}

element!(u8, u16, u32, u64, i8, i16, i32, i64, f16, f32, f64, bf16);

macro_rules! with_element {
    ($datatype:expr, $T:ident => $body:expr) => {
        match $datatype {
            $crate::tensor::DataType::Bool => {
                type $T = bool;
                $body
            }
            $crate::tensor::DataType::Uint8 => {
                type $T = u8;
                $body
            }
            $crate::tensor::DataType::Uint16 => {
                type $T = u16;
                $body
            }
            $crate::tensor::DataType::Uint32 => {
                type $T = u32;
                $body
            }
            $crate::tensor::DataType::Uint64 => {
                type $T = u64;
                $body
            }
            $crate::tensor::DataType::Int8 => {
                type $T = i8;
                $body
            }
            $crate::tensor::DataType::Int16 => {
                type $T = i16;
                $body
            }
            $crate::tensor::DataType::Int32 => {
                type $T = i32;
                $body
            }
            $crate::tensor::DataType::Int64 => {
                type $T = i64;
                $body
            }
            $crate::tensor::DataType::Fp32 => {
                type $T = f32;
                $body
            }
            $crate::tensor::DataType::Fp16 => {
                type $T = ::half::f16;
                $body
            }
            $crate::tensor::DataType::Fp64 => {
                type $T = f64;
                $body
            }
            $crate::tensor::DataType::Bf16 => {
                type $T = ::half::bf16;
                $body
            }
        }
    };
}

pub(crate) use with_element;

impl Element for bool {
    fn read(bytes: &[u8], out: &mut Vec<Self>) {
        out.extend(bytes.iter().map(|&b| b != 0))
    }

    fn write(values: &[Self]) -> Bytes {
        Bytes::from(values.iter().map(|&v| u8::from(v)).collect::<Vec<u8>>())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Tensor {
    bytes: Bytes,
    shape: Shape,
    datatype: DataType,
}

impl Tensor {
    pub(crate) fn from_bytes(bytes: Bytes, shape: Shape, datatype: DataType) -> Self {
        debug_assert_eq!(
            bytes.len(),
            datatype.size() * shape.element_count(),
            "tensor bytes must hold exactly {:?} {} values",
            shape.0,
            datatype.as_str()
        );
        Self {
            bytes,
            shape,
            datatype,
        }
    }

    #[cfg(test)]
    pub(crate) fn from_f32(values: &[f32], shape: Vec<usize>) -> Self {
        Self::from_bytes(f32::write(values), Shape::new(shape), DataType::Fp32)
    }

    pub(crate) fn shape(&self) -> &Shape {
        &self.shape
    }

    pub(crate) fn batch_size(&self) -> usize {
        self.shape.batch()
    }

    pub(crate) fn datatype(&self) -> DataType {
        self.datatype
    }

    pub(crate) fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    pub(crate) fn bytes(&self) -> Bytes {
        self.bytes.clone()
    }

    #[cfg(test)]
    pub(crate) fn f32s(&self) -> impl Iterator<Item = f32> + '_ {
        self.bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Shape(Vec<usize>);

impl Shape {
    pub fn new(dims: Vec<usize>) -> Self {
        assert!(!dims.is_empty(), "a shape needs a batch dimension");
        Self(dims)
    }

    pub fn dims(&self) -> &[usize] {
        &self.0
    }

    pub fn batch(&self) -> usize {
        self.0[0]
    }

    pub fn item(&self) -> &[usize] {
        &self.0[1..]
    }

    pub fn element_count(&self) -> usize {
        self.0.iter().product()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dim {
    Any,
    Fixed(usize),
    Bounded { min: usize, max: usize },
}

impl Dim {
    pub fn admits(&self, size: usize) -> bool {
        match *self {
            Dim::Any => true,
            Dim::Fixed(fixed) => fixed == size,
            Dim::Bounded { min, max } => (min..=max).contains(&size),
        }
    }
}

/// Test helper: one `Tensor` per image, for building batches from float literals.
#[cfg(all(test, any(feature = "ort", feature = "tract")))]
pub(crate) fn tensors(images: &[Vec<f32>]) -> Vec<Tensor> {
    images
        .iter()
        .map(|image| Tensor::from_f32(image, vec![1, image.len()]))
        .collect()
}

#[cfg(all(test, any(feature = "ort", feature = "tract")))]
pub(crate) fn resnet_tensors(images: &[Vec<f32>]) -> Vec<Tensor> {
    images
        .iter()
        .map(|image| Tensor::from_f32(image, vec![1, 3, 224, 224]))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::{DataType, Element, Shape, Tensor};
    use bytes::Bytes;

    const ALL: [(DataType, &str, usize); 13] = [
        (DataType::Bool, "BOOL", 1),
        (DataType::Uint8, "UINT8", 1),
        (DataType::Int8, "INT8", 1),
        (DataType::Uint16, "UINT16", 2),
        (DataType::Int16, "INT16", 2),
        (DataType::Uint32, "UINT32", 4),
        (DataType::Int32, "INT32", 4),
        (DataType::Uint64, "UINT64", 8),
        (DataType::Int64, "INT64", 8),
        (DataType::Fp16, "FP16", 2),
        (DataType::Fp32, "FP32", 4),
        (DataType::Fp64, "FP64", 8),
        (DataType::Bf16, "BF16", 2),
    ];

    #[test]
    fn every_datatype_parses_from_its_triton_name_and_back() {
        for (datatype, name, _) in ALL {
            assert_eq!(DataType::parse(name), Some(datatype), "{name}");
            assert_eq!(datatype.as_str(), name);
        }
    }

    #[test]
    fn every_datatype_has_its_triton_byte_size() {
        for (datatype, name, size) in ALL {
            assert_eq!(datatype.size(), size, "{name}");
        }
    }

    #[test]
    fn names_outside_the_supported_set_do_not_parse() {
        for name in ["BYTES", "fp16", "fp32", "INT128", ""] {
            assert_eq!(DataType::parse(name), None, "{name}");
        }
    }

    #[test]
    fn f32_values_survive_a_round_trip_bit_for_bit() {
        let values = [1.5, -0.0, f32::NAN, f32::INFINITY, f32::MIN_POSITIVE / 2.0];
        let back: Vec<f32> = Tensor::from_f32(&values, vec![1, values.len()])
            .f32s()
            .collect();
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&back), bits(&values));
    }

    #[test]
    fn bytes_are_read_as_little_endian() {
        let tensor = Tensor::from_bytes(
            Bytes::from_static(&[0, 0, 128, 63, 0, 0, 0, 192]),
            Shape::new(vec![1, 2]),
            DataType::Fp32,
        );
        assert_eq!(tensor.f32s().collect::<Vec<_>>(), [1.0, -2.0]);
    }

    #[test]
    fn as_bytes_returns_the_wrapped_bytes_untouched() {
        let raw = Bytes::from_static(&[1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(
            Tensor::from_bytes(raw.clone(), Shape::new(vec![1, 2]), DataType::Fp32).as_bytes(),
            &raw[..]
        );
    }

    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "tensor bytes must hold exactly [1, 2] FP32 values")]
    fn bytes_that_do_not_match_the_shape_are_a_bug() {
        Tensor::from_bytes(
            Bytes::from_static(&[0, 0, 128, 63]),
            Shape::new(vec![1, 2]),
            DataType::Fp32,
        );
    }

    #[test]
    fn batch_size_is_the_first_dimension() {
        let tensor = Tensor::from_f32(&[0.0; 6], vec![3, 2]);
        assert_eq!(tensor.batch_size(), 3);
    }

    fn round_trips<T: Element + PartialEq + std::fmt::Debug>(values: &[T]) {
        let bytes = T::write(values);
        assert_eq!(bytes.len(), size_of_val(values));
        let mut out = Vec::new();
        T::read(&bytes, &mut out);
        assert_eq!(out, values);
    }

    #[test]
    fn every_element_type_round_trips_its_extremes() {
        round_trips(&[u8::MIN, 1, u8::MAX]);
        round_trips(&[u16::MIN, 1, u16::MAX]);
        round_trips(&[u32::MIN, 1, u32::MAX]);
        round_trips(&[u64::MIN, 1, u64::MAX]);
        round_trips(&[i8::MIN, -1, 0, i8::MAX]);
        round_trips(&[i16::MIN, -1, 0, i16::MAX]);
        round_trips(&[i32::MIN, -1, 0, i32::MAX]);
        round_trips(&[i64::MIN, -1, 0, i64::MAX]);
        round_trips(&[f32::MIN, -1.5, 0.0, f32::MAX]);
        round_trips(&[f64::MIN, -1.5, 0.0, f64::MAX]);
        round_trips(&[
            half::f16::MIN,
            half::f16::NEG_ONE,
            half::f16::ZERO,
            half::f16::MAX,
        ]);
        round_trips(&[
            half::bf16::MIN,
            half::bf16::NEG_ONE,
            half::bf16::ZERO,
            half::bf16::MAX,
        ]);
        round_trips(&[true, false, true]);
    }

    #[test]
    fn elements_are_little_endian() {
        assert_eq!(&u16::write(&[0x0102])[..], [0x02, 0x01]);
        assert_eq!(
            &i64::write(&[-2])[..],
            [0xfe, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff]
        );
        let mut out = Vec::new();
        u32::read(&[0x04, 0x03, 0x02, 0x01], &mut out);
        assert_eq!(out, [0x0102_0304]);
    }

    #[test]
    fn read_appends_to_what_is_already_there() {
        let mut out = vec![7u16];
        u16::read(&[1, 0, 2, 0], &mut out);
        assert_eq!(out, [7, 1, 2]);
    }

    #[test]
    fn bool_is_one_byte_and_any_nonzero_byte_is_true() {
        assert_eq!(&bool::write(&[true, false])[..], [1, 0]);
        let mut out = Vec::new();
        bool::read(&[0, 1, 2, 255], &mut out);
        assert_eq!(out, [false, true, true, true]);
    }

    #[test]
    fn shape_splits_batch_and_item_dims() {
        let shape = Shape::new(vec![2, 3, 4]);
        assert_eq!(shape.batch(), 2);
        assert_eq!(shape.item(), &[3, 4]);
        assert_eq!(shape.element_count(), 24);
    }

    #[test]
    fn shape_with_only_a_batch_dim_has_no_item_dims() {
        let shape = Shape::new(vec![4]);
        assert_eq!(shape.item(), &[] as &[usize]);
        assert_eq!(shape.element_count(), 4);
    }

    #[test]
    fn shape_with_a_zero_dim_holds_no_elements() {
        assert_eq!(Shape::new(vec![1, 3, 0, 5]).element_count(), 0);
    }

    #[test]
    #[should_panic(expected = "batch dimension")]
    fn shape_without_a_batch_dim_is_refused() {
        Shape::new(vec![]);
    }
}
