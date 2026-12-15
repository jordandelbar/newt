use std::collections::HashMap;
use std::sync::RwLock;

use crate::engine::InferError;
use crate::model::{Model, Pipeline};
use crate::repository::Repository;

#[derive(serde::Serialize)]
pub(crate) struct IndexEntry {
    pub(crate) name: String,
    pub(crate) version: String,
    pub(crate) state: &'static str,
    pub(crate) reason: String,
}

struct LoadedModel {
    model: Model,
    pipeline: Pipeline,
}

pub(crate) struct Models {
    repository: Repository,
    loaded: RwLock<HashMap<String, LoadedModel>>,
}

impl Models {
    pub(crate) fn new(repository: Repository) -> Self {
        Self {
            repository,
            loaded: RwLock::default(),
        }
    }

    pub(crate) fn find(&self, name: &str, version: &str) -> Result<Model, InferError> {
        let model = self
            .loaded
            .read()
            .unwrap()
            .get(name)
            .map(|loaded| &loaded.model)
            .cloned()
            .ok_or_else(|| InferError::UnknownModel(name.to_string()))?;

        if version.is_empty() {
            Ok(model)
        } else {
            let requested = version.parse::<u64>().map_err(|_| {
                InferError::BadRequest(format!("model version {version:?} is not a number"))
            })?;
            if requested == model.version {
                Ok(model)
            } else {
                Err(InferError::UnknownModelVersion {
                    name: name.to_string(),
                    version: version.to_string(),
                })
            }
        }
    }

    /// Every model has finished loading, successfully or not.
    pub(crate) fn all_ready(&self) -> bool {
        self.loaded
            .read()
            .unwrap()
            .values()
            .all(|m| m.model.info.get().is_some())
    }

    pub(crate) fn repository(&self) -> &Repository {
        &self.repository
    }

    pub(crate) async fn load(&self, name: &str) -> Result<(), String> {
        let entry = self.repository.entry(name)?;
        if !entry.ignored.is_empty() {
            tracing::warn!(
                model = %name,
                fields = entry.ignored.join(", "),
                "config.pbtxt sets fields newt ignores"
            );
        }
        let (model, pipeline) = Model::start(entry);

        let info = model.info.clone();
        let outcome = tokio::task::spawn_blocking(move || info.wait().clone().map(|_| ()))
            .await
            .unwrap();
        match &outcome {
            Ok(()) => tracing::info!(model = %name, version = %model.version, "model loaded"),
            Err(error) => {
                tracing::error!(model = %name, version = %model.version, %error, "model not loaded")
            }
        }

        let new = LoadedModel { model, pipeline };
        let leftover: Option<LoadedModel> = {
            let mut loaded = self.loaded.write().unwrap();
            if outcome.is_err() && loaded.contains_key(name) {
                // reload failed and old version is serving
                Some(new)
            } else {
                loaded.insert(name.to_string(), new)
            }
        };

        if let Some(leftover) = leftover {
            drop(leftover.model);
            leftover.pipeline.join().await;
        }
        outcome
    }

    pub(crate) fn index(&self) -> Result<Vec<IndexEntry>, String> {
        let on_disk = self.repository.scan()?; // read the disk before taking the lock
        let loaded = self.loaded.read().unwrap();
        Ok(on_disk
            .into_iter()
            .map(|(name, entry)| {
                let (version, state, reason) = match loaded.get(&name) {
                    Some(LoadedModel { model, .. }) => {
                        let (state, reason) = match model.info.get() {
                            Some(Ok(_)) => ("READY", String::new()),
                            Some(Err(reason)) => ("UNAVAILABLE", reason.clone()),
                            None => ("LOADING", String::new()),
                        };
                        (model.version.to_string(), state, reason)
                    }
                    None => match entry {
                        Ok(entry) => (
                            entry.version.to_string(),
                            "UNAVAILABLE",
                            "unloaded".to_string(),
                        ),
                        Err(reason) => (String::new(), "UNAVAILABLE", reason),
                    },
                };
                IndexEntry {
                    name,
                    version,
                    state,
                    reason,
                }
            })
            .collect())
    }

    pub(crate) async fn unload(&self, name: &str) -> Result<(), String> {
        let loaded_model = self.loaded.write().unwrap().remove(name);
        match loaded_model {
            Some(loaded_model) => {
                let served = matches!(loaded_model.model.info.get(), Some(Ok(_)));
                drop(loaded_model.model);
                loaded_model.pipeline.join().await;
                if served {
                    tracing::info!(model = %name, "model unloaded");
                }
                Ok(())
            }
            _ => Err(format!("model {name} is not loaded")),
        }
    }

    pub(crate) async fn shutdown(&self) {
        let drained: Vec<_> = self.loaded.write().unwrap().drain().collect();
        for (name, loaded) in drained {
            // A model that failed to load stays in the map so index can report it; don't call that an unload.
            let served = matches!(loaded.model.info.get(), Some(Ok(_)));
            drop(loaded.model);
            loaded.pipeline.join().await;
            if served {
                tracing::info!(model = %name, "model unloaded");
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn with_running(models: Vec<Model>) -> Self {
        let this = Self::new(Repository::new("/nonexistent"));
        this.loaded
            .write()
            .unwrap()
            .extend(models.into_iter().map(|model| {
                let pipeline = Pipeline::stub();
                (model.name.clone(), LoadedModel { model, pipeline })
            }));
        this
    }
}

#[cfg(test)]
mod tests {
    use super::Models;
    use crate::engine::InferError;
    use crate::model::Model;
    use crate::test_util::Load;

    fn models() -> Models {
        let (resnet, _jobs) = Model::stub("resnet", Load::Loading);
        Models::with_running(vec![resnet])
    }

    #[tokio::test]
    async fn empty_version_finds_the_loaded_model() {
        assert_eq!(models().find("resnet", "").unwrap().version, 1);
    }

    #[tokio::test]
    async fn matching_version_finds_the_model() {
        assert_eq!(models().find("resnet", "1").unwrap().version, 1);
    }

    #[tokio::test]
    async fn version_is_compared_as_a_number() {
        assert_eq!(models().find("resnet", "01").unwrap().version, 1);
    }

    #[tokio::test]
    async fn unknown_name_is_reported_before_the_version() {
        let error = models().find("mobilenet", "1").err().unwrap();
        assert!(matches!(error, InferError::UnknownModel(_)), "{error:?}");
    }

    #[tokio::test]
    async fn other_version_is_unknown_and_named_in_the_message() {
        let error = models().find("resnet", "2").err().unwrap();
        assert!(
            matches!(error, InferError::UnknownModelVersion { .. }),
            "{error:?}"
        );
        let message = error.to_string();
        assert!(
            message.contains("resnet") && message.contains('2'),
            "message should name model and version: {message}"
        );
    }

    #[tokio::test]
    async fn non_numeric_version_is_a_bad_request() {
        let error = models().find("resnet", "abc").err().unwrap();
        assert!(matches!(error, InferError::BadRequest(_)), "{error:?}");
    }
}
