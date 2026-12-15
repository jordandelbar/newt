use std::path::{Component, Path, PathBuf};

use prost_reflect::{DescriptorPool, DynamicMessage};

use crate::engine::Error;
use crate::grpc::proto::ModelConfig;

mod effective;
mod settings;
mod support;

pub(crate) use effective::{effective_config, to_json};
pub(crate) use settings::Settings;

pub(crate) static DESCRIPTOR: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/inference_descriptor.bin"));

pub struct Repository {
    root: PathBuf,
}

pub(crate) type ModelFolder = (String, Result<ModelEntry, Error>);

pub struct ModelEntry {
    pub config: ModelConfig,
    pub ignored: Vec<String>,
    pub version: u64,
    pub version_dir: PathBuf,
    pub settings: Settings,
}

impl Repository {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    pub(crate) fn entry(&self, name: &str) -> Result<ModelEntry, Error> {
        let parts: Vec<_> = Path::new(name).components().collect();
        if !matches!(parts.as_slice(), [Component::Normal(_)]) {
            return Err(format!("\"{name}\" is not a model folder name"));
        }
        let path = self.root.join(name);
        if std::fs::symlink_metadata(&path).is_ok_and(|m| m.is_symlink()) {
            return Err(format!("\"{name}\" is a symlink, which is not allowed"));
        }
        ModelEntry::load(&self.root.join(name))
    }

    pub(crate) fn scan(&self) -> Result<Vec<ModelFolder>, Error> {
        let entries =
            std::fs::read_dir(&self.root).map_err(|e| format!("{}: {e}", self.root.display()))?;
        let mut models = Vec::new();
        for entry in entries {
            let entry = entry.map_err(|e| e.to_string())?;
            if !entry.file_type().map_err(|e| e.to_string())?.is_dir() {
                continue;
            }
            let name = entry.file_name().to_string_lossy().into_owned();
            models.push((name, ModelEntry::load(&entry.path())));
        }
        models.sort_by(|a, b| a.0.cmp(&b.0));
        Ok(models)
    }
}

impl ModelEntry {
    fn load(model_dir: &Path) -> Result<Self, Error> {
        let (config, ignored) = ModelConfig::read(model_dir)?;
        let version = std::fs::read_dir(model_dir)
            .map_err(|e| format!("{}: {e}", model_dir.display()))?
            .filter_map(|entry| entry.ok())
            .filter(|entry| entry.file_type().is_ok_and(|t| t.is_dir()))
            .filter_map(|entry| entry.file_name().to_str()?.parse::<u64>().ok())
            .max()
            .ok_or_else(|| format!("{}: no numbered version folder", model_dir.display()))?;
        let settings = Settings::resolve(&config);
        Ok(Self {
            config,
            ignored,
            version,
            version_dir: model_dir.join(version.to_string()),
            settings,
        })
    }
}

impl ModelConfig {
    pub fn read(model_dir: &Path) -> Result<(Self, Vec<String>), Error> {
        let path = model_dir.join("config.pbtxt");
        let raw = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;

        let mut text = String::with_capacity(raw.len());
        let mut prev_word = false;
        for ch in raw.chars() {
            if ch == '[' && prev_word {
                text.push(':');
            }
            if !ch.is_whitespace() {
                prev_word = ch.is_alphanumeric() || ch == '_';
            }
            text.push(ch);
        }

        let pool = DescriptorPool::decode(DESCRIPTOR).map_err(|e| e.to_string())?;
        let schema = pool
            .get_message_by_name("inference.ModelConfig")
            .ok_or("ModelConfig missing from descriptor")?;
        let message = DynamicMessage::parse_text_format(schema, &text)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        let folder = model_dir
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| format!("{}: not a model folder", model_dir.display()))?;
        let ignored =
            support::ignored_fields(&message).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut cfg: Self = message.transcode_to().map_err(|e| e.to_string())?;

        if cfg.name.is_empty() {
            cfg.name = folder.to_string();
        } else if cfg.name != folder {
            return Err(format!(
                "{}: name \"{}\" does not match its folder \"{folder}\"",
                path.display(),
                cfg.name
            ));
        }

        let from_backend = match cfg.backend.as_str() {
            "" => None,
            "onnxruntime" => Some("onnxruntime_onnx"),
            "tensorrt" => Some("tensorrt_plan"),
            other => {
                return Err(format!(
                    "{}: backend \"{other}\" is not supported",
                    path.display()
                ));
            }
        };
        if let Some(platform) = from_backend {
            if cfg.platform.is_empty() {
                cfg.platform = platform.to_string();
            } else if cfg.platform != platform {
                return Err(format!(
                    "{}: platform \"{}\" contradicts backend \"{}\"",
                    path.display(),
                    cfg.platform,
                    cfg.backend
                ));
            }
        }
        Ok((cfg, ignored))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        std::env::temp_dir()
            .join(format!("newt-tests-{}", std::process::id()))
            .join(name)
    }

    mod entry {
        use super::*;

        fn sandbox(name: &str) -> (PathBuf, PathBuf) {
            let sandbox = scratch("repository_entry").join(name);
            let _ = std::fs::remove_dir_all(&sandbox);
            let (repo, outside) = (sandbox.join("repo"), sandbox.join("outside"));
            valid_model(&repo);
            valid_model(&outside);
            (repo, outside)
        }

        fn valid_model(dir: &Path) {
            std::fs::create_dir_all(dir.join("1")).unwrap();
            std::fs::write(dir.join("config.pbtxt"), "max_batch_size: 8\n").unwrap();
        }

        #[test]
        fn loads_a_model_folder_in_the_repository() {
            let (repo, _) = sandbox("plain");
            valid_model(&repo.join("resnet"));

            let entry = Repository::new(&repo).entry("resnet");

            assert!(entry.is_ok(), "{:?}", entry.err());
        }

        #[test]
        fn refuses_a_parent_folder() {
            let (repo, _) = sandbox("parent");

            let entry = Repository::new(&repo).entry("../outside");

            assert!(entry.is_err());
        }

        #[test]
        fn refuses_an_absolute_path() {
            let (repo, outside) = sandbox("absolute");

            let entry = Repository::new(&repo).entry(outside.to_str().unwrap());

            assert!(entry.is_err());
        }

        #[test]
        fn refuses_a_nested_folder() {
            let (repo, _) = sandbox("nested");
            valid_model(&repo.join("group").join("resnet"));

            let entry = Repository::new(&repo).entry("group/resnet");

            assert!(entry.is_err());
        }

        #[test]
        fn refuses_an_empty_name() {
            let (repo, _) = sandbox("empty");

            let entry = Repository::new(&repo).entry("");

            assert!(entry.is_err());
        }

        #[test]
        fn refuses_the_repository_itself() {
            let (repo, _) = sandbox("dot");

            let entry = Repository::new(&repo).entry(".");

            assert!(entry.is_err());
        }

        #[test]
        fn refuses_a_symlink_to_a_folder_outside() {
            let (repo, outside) = sandbox("symlink_outside");
            std::os::unix::fs::symlink(&outside, repo.join("link")).unwrap();

            let entry = Repository::new(&repo).entry("link");

            assert!(entry.is_err());
        }

        #[test]
        fn refuses_a_symlink_to_a_folder_inside() {
            let (repo, _) = sandbox("symlink_inside");
            valid_model(&repo.join("resnet"));
            std::os::unix::fs::symlink(repo.join("resnet"), repo.join("latest")).unwrap();

            let entry = Repository::new(&repo).entry("latest");

            assert!(entry.is_err());
        }
    }

    mod config {
        use super::*;

        fn tmp_model(name: &str, config: &str) -> std::path::PathBuf {
            let dir = scratch("repository_config").join(name);
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join("config.pbtxt"), config).unwrap();
            dir
        }

        #[test]
        fn reads_a_triton_onnxruntime_config_as_is() {
            // The config.pbtxt Triton itself served this model with.
            let dir = tmp_model("image_classifier", TRITON_CONFIG);
            let (cfg, ignored) = ModelConfig::read(&dir).unwrap();
            assert!(
                ignored.contains(&"input[0].dims".to_string()),
                "{ignored:?}"
            );
            assert_eq!(cfg.name, "image_classifier");
            assert_eq!(cfg.platform, "onnxruntime_onnx", "taken from backend");
            assert_eq!(cfg.max_batch_size, 16);
            assert_eq!(cfg.input.len(), 1);
            assert_eq!(cfg.input[0].name, "image");
        }

        const TRITON_CONFIG: &str = r#"name: "image_classifier"
backend: "onnxruntime"
max_batch_size: 16

input [
  {
    name: "image"
    data_type: TYPE_FP32
    dims: [3, 224, 224]
  }
]

output [
  {
    name: "logits"
    data_type: TYPE_FP32
    dims: [1000]
  }
]

instance_group [
  {
    kind: KIND_GPU
    count: 1
  }
]
"#;

        #[test]
        fn reads_batching_instances_and_engines_per_arch() {
            let dir = tmp_model(
                "mobilenet",
                r#"
        name: "mobilenet"
        platform: "tensorrt_plan"
        max_batch_size: 8
        dynamic_batching { max_queue_delay_microseconds: 10000 }
        instance_group [ { count: 2 kind: KIND_GPU } ]
        cc_model_filenames [ { key: "7.5" value: "sm_75.fp16.engine" } ]
        "#,
            );
            let cfg = ModelConfig::read(&dir).unwrap().0;
            assert_eq!(cfg.platform, "tensorrt_plan");
            assert_eq!(cfg.max_batch_size, 8);
            assert_eq!(cfg.instance_group[0].count, 2);
            assert_eq!(
                cfg.cc_model_filenames.get("7.5").map(String::as_str),
                Some("sm_75.fp16.engine")
            );
        }

        #[test]
        fn a_typo_is_an_error_that_names_the_file() {
            let dir = tmp_model("typo", "name: \"x\"\nmax_batch_sise: 8\n");
            let err = ModelConfig::read(&dir).unwrap_err();
            assert!(
                err.contains("config.pbtxt"),
                "error should name the file: {err}"
            );
            assert!(
                err.contains("max_batch_sise"),
                "error should name the bad field: {err}"
            );
        }

        #[test]
        fn a_missing_config_is_an_error() {
            let dir = scratch("repository_config").join("none");
            std::fs::create_dir_all(&dir).unwrap();
            assert!(ModelConfig::read(&dir).is_err());
        }

        #[test]
        fn the_name_must_match_the_folder_or_be_left_out() {
            let wrong = tmp_model("folder_a", "name: \"folder_b\"\nmax_batch_size: 8\n");
            let err = ModelConfig::read(&wrong).unwrap_err();
            assert!(
                err.contains("folder_a") && err.contains("folder_b"),
                "error should name both: {err}"
            );

            let unnamed = tmp_model("folder_c", "max_batch_size: 8\n");
            assert_eq!(
                ModelConfig::read(&unnamed).unwrap().0.name,
                "folder_c",
                "an empty name takes the folder's name"
            );
        }

        #[test]
        fn backend_sets_the_platform_when_they_agree() {
            for (folder, config, platform) in [
                (
                    "backend_ort",
                    "backend: \"onnxruntime\"",
                    "onnxruntime_onnx",
                ),
                ("backend_trt", "backend: \"tensorrt\"", "tensorrt_plan"),
                (
                    "backend_both",
                    "backend: \"onnxruntime\" platform: \"onnxruntime_onnx\"",
                    "onnxruntime_onnx",
                ),
            ] {
                let dir = tmp_model(folder, config);
                assert_eq!(ModelConfig::read(&dir).unwrap().0.platform, platform);
            }
        }

        #[test]
        fn a_contradicting_or_unknown_backend_is_an_error() {
            let both = tmp_model(
                "backend_conflict",
                "backend: \"onnxruntime\" platform: \"tensorrt_plan\"",
            );
            let err = ModelConfig::read(&both).unwrap_err();
            assert!(err.contains("contradicts"), "{err}");

            let unknown = tmp_model("backend_python", "backend: \"python\"");
            let err = ModelConfig::read(&unknown).unwrap_err();
            assert!(err.contains("\"python\""), "{err}");
        }
    }

    mod scan {
        use super::*;

        fn tmp_repo(name: &str) -> PathBuf {
            let repo = scratch("repository_scan").join(name);
            let _ = std::fs::remove_dir_all(&repo);
            std::fs::create_dir_all(&repo).unwrap();
            repo
        }

        fn model(repo: &Path, name: &str, versions: &[&str]) {
            let dir = repo.join(name);
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join("config.pbtxt"), "max_batch_size: 8\n").unwrap();
            for v in versions {
                std::fs::create_dir_all(dir.join(v)).unwrap();
            }
        }

        #[test]
        fn picks_the_highest_version_as_a_number() {
            let repo = tmp_repo("versions");
            model(&repo, "resnet", &["1", "3", "10", "9", "notes"]);
            let models = Repository::new(&repo).scan().unwrap();
            assert_eq!(models.len(), 1);
            let (name, entry) = &models[0];
            let entry = entry.as_ref().unwrap();
            assert_eq!(name, "resnet");
            assert_eq!(
                entry.version, 10,
                "10 beats 9 as a number, and `notes` is not a version"
            );
            assert_eq!(entry.version_dir, repo.join("resnet/10"));
            assert_eq!(entry.config.name, "resnet");
        }

        #[test]
        fn a_broken_model_does_not_hide_the_others() {
            let repo = tmp_repo("broken");
            model(&repo, "good", &["1"]);
            model(&repo, "no_versions", &[]);
            std::fs::create_dir_all(repo.join("no_config/1")).unwrap();
            std::fs::write(repo.join("README.md"), "not a model").unwrap();

            let models = Repository::new(&repo).scan().unwrap();
            let names: Vec<&str> = models.iter().map(|(n, _)| n.as_str()).collect();
            assert_eq!(
                names,
                ["good", "no_config", "no_versions"],
                "folders only, sorted by name"
            );
            assert!(models[0].1.is_ok());
            let no_config = models[1]
                .1
                .as_ref()
                .err()
                .expect("missing config must be an error");
            assert!(no_config.contains("config.pbtxt"), "{no_config}");
            let no_versions = models[2]
                .1
                .as_ref()
                .err()
                .expect("no version folder must be an error");
            assert!(
                no_versions.contains("no_versions"),
                "error should name the model: {no_versions}"
            );
        }

        #[test]
        fn a_missing_repository_is_fatal() {
            assert!(
                Repository::new(Path::new("/no/such/repository"))
                    .scan()
                    .is_err()
            );
        }
    }
}
