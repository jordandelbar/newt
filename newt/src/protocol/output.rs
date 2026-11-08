use std::collections::BTreeMap;

use crate::{engine::InferError, model::ModelInfo};

pub(crate) fn select_outputs(
    model: &str,
    info: &ModelInfo,
    requested: &[&str],
) -> Result<Vec<usize>, InferError> {
    let mut selected = BTreeMap::new();
    if requested.is_empty() {
        for (index, output) in info.outputs.iter().enumerate() {
            selected.insert(output.name.as_str(), index);
        }
    } else {
        for name in requested {
            let index = info
                .outputs
                .iter()
                .position(|output| output.name == *name)
                .ok_or_else(|| {
                    InferError::BadRequest(format!(
                        "unexpected inference output '{name}' for model '{model}'"
                    ))
                })?;
            selected.insert(*name, index);
        }
    }
    Ok(selected.into_values().collect())
}

#[cfg(test)]
mod tests {
    use super::select_outputs;
    use crate::engine::InferError;
    use crate::model::ModelInfo;
    use rstest::rstest;

    #[rstest]
    #[case::empty_means_all_sorted_by_name(&[], vec![2, 0, 1])]
    #[case::single(&["probs"], vec![1])]
    #[case::sorted_by_name_not_request_order(&["probs", "embedding"], vec![2, 1])]
    #[case::sorted_by_name_not_config_order(&["probs", "logits", "embedding"], vec![2, 0, 1])]
    #[case::duplicates_collapse(&["probs", "probs"], vec![1])]
    fn selects_output_correctly(#[case] requested: &[&str], #[case] expected: Vec<usize>) {
        let selected =
            select_outputs("resnet_multi", &ModelInfo::resnet_multi(), requested).unwrap();

        assert_eq!(selected, expected);
    }

    #[rstest]
    #[case::alone(&["nope"])]
    #[case::mixed_with_valid(&["probs", "nope"])]
    fn rejects_unknown_output_like_triton(#[case] requested: &[&str]) {
        let error =
            select_outputs("resnet_multi", &ModelInfo::resnet_multi(), requested).unwrap_err();

        assert!(matches!(
            error,
            InferError::BadRequest(message)
                if message == "unexpected inference output 'nope' for model 'resnet_multi'"
        ));
    }
}
