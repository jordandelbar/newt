use prost_reflect::{DynamicMessage, Value};

const SUPPORTED: &[&str] = &[
    "name",
    "platform",
    "backend",
    "max_batch_size",
    "version_policy.latest.num_versions",
    "dynamic_batching.max_queue_delay_microseconds",
    "dynamic_batching.default_queue_policy.max_queue_size",
    "dynamic_batching.default_queue_policy.default_timeout_microseconds",
    // Only the first group is used, so `instance_group[1]` and up are reported.
    "instance_group[0].count",
    "cc_model_filenames",
];

const REFUSED: &[&str] = &[
    "sequence_batching",
    "ensemble_scheduling",
    "version_policy.all",
    "version_policy.specific",
];

pub(super) fn ignored_fields(config: &DynamicMessage) -> Result<Vec<String>, String> {
    let mut set = Vec::new();
    collect(config, "", &mut set);
    let mut ignored = Vec::new();
    for (path, value) in set {
        if let Some(reason) = refusal(&path, value) {
            return Err(reason);
        }
        if !SUPPORTED.iter().any(|entry| covers(entry, &path)) {
            ignored.push(path);
        }
    }
    Ok(ignored)
}

fn refusal(path: &str, value: &Value) -> Option<String> {
    if path == "version_policy.latest.num_versions" {
        let n = value.as_u32().unwrap_or(0);
        return (n > 1)
            .then(|| format!("{path} {n} is not supported, newt serves only the latest version"));
    }
    REFUSED
        .iter()
        .find(|entry| under(path, entry))
        .map(|entry| format!("{entry} is not supported"))
}

fn covers(entry: &str, path: &str) -> bool {
    under(path, entry) || under(entry, path)
}

fn under(path: &str, parent: &str) -> bool {
    path.strip_prefix(parent)
        .is_some_and(|rest| rest.is_empty() || rest.starts_with(['.', '[']))
}

fn collect<'a>(message: &'a DynamicMessage, prefix: &str, out: &mut Vec<(String, &'a Value)>) {
    for (field, value) in message.fields() {
        let path = format!("{prefix}{}", field.name());
        match value {
            Value::Message(inner) => collect_message(inner, path, value, out),
            Value::List(items) if items.iter().all(|v| v.as_message().is_some()) => {
                for (i, item) in items.iter().enumerate() {
                    let inner = item.as_message().expect("checked above");
                    collect_message(inner, format!("{path}[{i}]"), item, out);
                }
            }
            _ => out.push((path, value)),
        }
    }
}

fn collect_message<'a>(
    inner: &'a DynamicMessage,
    path: String,
    value: &'a Value,
    out: &mut Vec<(String, &'a Value)>,
) {
    if inner.fields().next().is_none() {
        out.push((path, value));
    } else {
        collect(inner, &format!("{path}."), out);
    }
}

#[cfg(test)]
mod tests {
    use prost_reflect::DescriptorPool;

    use super::*;

    fn check(text: &str) -> Result<Vec<String>, String> {
        let pool = DescriptorPool::decode(super::super::DESCRIPTOR).unwrap();
        let schema = pool.get_message_by_name("inference.ModelConfig").unwrap();
        ignored_fields(&DynamicMessage::parse_text_format(schema, text).unwrap())
    }

    #[test]
    fn supported_fields_pass_quietly() {
        let ignored = check(
            r#"
            name: "m" platform: "tensorrt_plan" max_batch_size: 8
            version_policy { latest { num_versions: 1 } }
            dynamic_batching {
              max_queue_delay_microseconds: 100
              default_queue_policy { max_queue_size: 4 default_timeout_microseconds: 50 }
            }
            instance_group: [ { count: 2 } ]
            cc_model_filenames { key: "7.5" value: "a.engine" }
            "#,
        );
        assert_eq!(ignored, Ok(vec![]));
    }

    #[test]
    fn empty_blocks_of_supported_fields_pass_quietly() {
        let ignored =
            check("dynamic_batching {} version_policy { latest {} } instance_group: [ {} ]");
        assert_eq!(ignored, Ok(vec![]));
    }

    #[test]
    fn ignored_fields_are_reported_with_their_path() {
        let ignored = check(
            r#"
            default_model_filename: "m.onnx"
            input: [ { name: "x" data_type: TYPE_FP32 dims: [3] } ]
            dynamic_batching { preferred_batch_size: [4] }
            optimization {}
            "#,
        )
        .unwrap();
        // In proto field-number order, not file order.
        assert_eq!(
            ignored,
            [
                "input[0].name",
                "input[0].data_type",
                "input[0].dims",
                "default_model_filename",
                "dynamic_batching.preferred_batch_size",
                "optimization",
            ]
        );
    }

    #[test]
    fn only_the_first_instance_group_is_supported() {
        let ignored =
            check("instance_group: [ { count: 1 }, { count: 2 kind: KIND_CPU } ]").unwrap();
        assert_eq!(
            ignored,
            ["instance_group[1].count", "instance_group[1].kind"]
        );
    }

    #[test]
    fn features_that_change_results_are_refused() {
        for (text, reason) in [
            (
                "sequence_batching { max_sequence_idle_microseconds: 5 }",
                "sequence_batching is not supported",
            ),
            (
                "ensemble_scheduling { step: [ { model_name: \"a\" } ] }",
                "ensemble_scheduling is not supported",
            ),
            (
                "version_policy { all {} }",
                "version_policy.all is not supported",
            ),
            (
                "version_policy { specific { versions: [1] } }",
                "version_policy.specific is not supported",
            ),
            (
                "version_policy { latest { num_versions: 2 } }",
                "version_policy.latest.num_versions 2 is not supported, \
                 newt serves only the latest version",
            ),
        ] {
            assert_eq!(check(text), Err(reason.to_string()), "{text}");
        }
    }
}
