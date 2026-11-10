use std::collections::HashMap;
use std::sync::{Mutex, RwLock};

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

pub(crate) struct Models {
    repository: Repository,
    running: RwLock<HashMap<String, Model>>,
    pipelines: Mutex<HashMap<String, Pipeline>>,
}

impl Models {
    pub(crate) fn new(repository: Repository) -> Self {
        Self {
            repository,
            running: RwLock::default(),
            pipelines: Mutex::default(),
        }
    }

    pub(crate) fn find(&self, name: &str, version: &str) -> Result<Model, InferError> {
        let model = self
            .running
            .read()
            .unwrap()
            .get(name)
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
        self.running
            .read()
            .unwrap()
            .values()
            .all(|m| m.info.get().is_some())
    }

    pub(crate) fn repository(&self) -> &Repository {
        &self.repository
    }

    pub(crate) async fn load(&self, name: &str) -> Result<(), String> {
        let entry = self.repository.entry(name)?;
        let (model, pipeline) = Model::start(entry);
        let info = model.info.clone();
        let outcome = tokio::task::spawn_blocking(move || info.wait().clone().map(|_| ()))
            .await
            .unwrap();

        if outcome.is_err() && self.running.read().unwrap().contains_key(name) {
            drop(model);
            pipeline.join().await;
            return outcome;
        }
        self.running
            .write()
            .unwrap()
            .insert(name.to_string(), model);
        let old = self
            .pipelines
            .lock()
            .unwrap()
            .insert(name.to_string(), pipeline);
        if let Some(old) = old {
            old.join().await; // drains what the old version already accepted
        }
        outcome
    }

    pub(crate) fn index(&self) -> Result<Vec<IndexEntry>, String> {
        let on_disk = self.repository.scan()?; // read the disk before taking the lock
        let running = self.running.read().unwrap();
        Ok(on_disk
            .into_iter()
            .map(|(name, entry)| {
                let (version, state, reason) = match running.get(&name) {
                    Some(model) => {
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
        let model = self.running.write().unwrap().remove(name);
        let pipeline = self.pipelines.lock().unwrap().remove(name);
        match (model, pipeline) {
            (Some(model), Some(pipeline)) => {
                drop(model);
                pipeline.join().await;
                Ok(())
            }
            _ => Err(format!("model {name} is not loaded")),
        }
    }

    pub(crate) async fn shutdown(&self) {
        self.running.write().unwrap().clear();
        let pipelines: Vec<_> = self
            .pipelines
            .lock()
            .unwrap()
            .drain()
            .map(|(_, p)| p)
            .collect();
        for pipeline in pipelines {
            pipeline.join().await;
        }
    }

    #[cfg(test)]
    pub(crate) fn with_running(models: Vec<Model>) -> Self {
        let this = Self::new(Repository::new("/nonexistent"));
        this.running
            .write()
            .unwrap()
            .extend(models.into_iter().map(|m| (m.name.clone(), m)));
        this
    }
}

#[cfg(test)]
mod tests {
    use super::Models;
    use crate::engine::InferError;
    use crate::model::{Load, Model};

    fn models() -> Models {
        let (resnet, _jobs) = Model::stub("resnet", Load::Loading);
        Models::with_running(vec![resnet])
    }

    #[test]
    fn empty_version_finds_the_loaded_model() {
        assert_eq!(models().find("resnet", "").unwrap().version, 1);
    }

    #[test]
    fn matching_version_finds_the_model() {
        assert_eq!(models().find("resnet", "1").unwrap().version, 1);
    }

    #[test]
    fn version_is_compared_as_a_number() {
        assert_eq!(models().find("resnet", "01").unwrap().version, 1);
    }

    #[test]
    fn unknown_name_is_reported_before_the_version() {
        let error = models().find("mobilenet", "1").err().unwrap();
        assert!(matches!(error, InferError::UnknownModel(_)), "{error:?}");
    }

    #[test]
    fn other_version_is_unknown_and_named_in_the_message() {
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

    #[test]
    fn non_numeric_version_is_a_bad_request() {
        let error = models().find("resnet", "abc").err().unwrap();
        assert!(matches!(error, InferError::BadRequest(_)), "{error:?}");
    }
}
