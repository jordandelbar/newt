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
    "default_model_filename",
    "input[].name",
    "input[].data_type",
    "input[].dims",
    "output[].name",
    "output[].data_type",
    "output[].dims",
];

const REFUSED: &[&str] = &[
    "sequence_batching",
    "ensemble_scheduling",
    "version_policy.all",
    "version_policy.specific",
];

pub(super) fn ignored_fields(config: &DynamicMessage) -> Result<Vec<String>, String> {
    let mut set = Vec::new();
    collect(config, "", "", &mut set);
    let mut ignored = Vec::new();
    for field in set {
        if let Some(reason) = refusal(&field.path, field.value) {
            return Err(reason);
        }
        if !supported(SUPPORTED, &field) {
            ignored.push(field.path);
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

struct Field<'a> {
    path: String,
    pattern: String,
    value: &'a Value,
}

fn supported(entries: &[&str], field: &Field) -> bool {
    entries
        .iter()
        .any(|entry| covers(entry, &field.path) || covers(entry, &field.pattern))
}

fn covers(entry: &str, path: &str) -> bool {
    under(path, entry) || under(entry, path)
}

fn under(path: &str, parent: &str) -> bool {
    path.strip_prefix(parent)
        .is_some_and(|rest| rest.is_empty() || rest.starts_with(['.', '[']))
}

fn collect<'a>(message: &'a DynamicMessage, path: &str, pattern: &str, out: &mut Vec<Field<'a>>) {
    for (field, value) in message.fields() {
        let path = format!("{path}{}", field.name());
        let pattern = format!("{pattern}{}", field.name());
        match value {
            Value::Message(inner) => collect_message(inner, path, pattern, value, out),
            Value::List(items) if items.iter().all(|v| v.as_message().is_some()) => {
                for (i, item) in items.iter().enumerate() {
                    let inner = item.as_message().expect("checked above");
                    let (path, pattern) = (format!("{path}[{i}]"), format!("{pattern}[]"));
                    collect_message(inner, path, pattern, item, out);
                }
            }
            _ => out.push(Field {
                path,
                pattern,
                value,
            }),
        }
    }
}

fn collect_message<'a>(
    inner: &'a DynamicMessage,
    path: String,
    pattern: String,
    value: &'a Value,
    out: &mut Vec<Field<'a>>,
) {
    if inner.fields().next().is_none() {
        out.push(Field {
            path,
            pattern,
            value,
        });
    } else {
        collect(inner, &format!("{path}."), &format!("{pattern}."), out);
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
    fn a_blank_index_covers_every_item_and_a_number_only_that_one() {
        let pool = DescriptorPool::decode(super::super::DESCRIPTOR).unwrap();
        let schema = pool.get_message_by_name("inference.ModelConfig").unwrap();
        let config = DynamicMessage::parse_text_format(
            schema,
            r#"
            input: [ { dims: [3] }, { dims: [4] reshape { shape: [2, 2] } } ]
            instance_group: [ { count: 1 }, { count: 2 } ]
            "#,
        )
        .unwrap();
        let mut fields = Vec::new();
        collect(&config, "", "", &mut fields);

        let ignored: Vec<_> = fields
            .into_iter()
            .filter(|field| !supported(&["input[].dims", "instance_group[0].count"], field))
            .map(|field| field.path)
            .collect();

        assert_eq!(
            ignored,
            ["input[1].reshape.shape", "instance_group[1].count"]
        );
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
            default_model_filename: "a.plan"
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
            optimization {}
            input: [ { name: "x" data_type: TYPE_FP32 format: FORMAT_NCHW dims: [3] } ]
            dynamic_batching { preferred_batch_size: [4] }
            "#,
        )
        .unwrap();
        // In proto field-number order, not file order.
        assert_eq!(
            ignored,
            [
                "input[0].format",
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
