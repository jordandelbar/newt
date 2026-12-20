use std::{
    collections::HashMap,
    sync::{
        Arc, RwLock,
        atomic::{AtomicBool, Ordering},
    },
};

use crate::{
    engine::InferError,
    model::{Model, Pipeline},
    repository::{ModelEntry, Repository},
};

type StartModel = Box<dyn Fn(ModelEntry) -> (Model, Pipeline) + Send + Sync>;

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
    start: StartModel,
    loaded: RwLock<HashMap<String, LoadedModel>>,
    ops: std::sync::Mutex<HashMap<String, Arc<tokio::sync::Mutex<()>>>>,
    closed: AtomicBool,
}

impl Models {
    pub(crate) fn new(repository: Repository) -> Self {
        Self {
            repository,
            start: Box::new(Model::start),
            loaded: RwLock::default(),
            ops: Default::default(),
            closed: Default::default(),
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

    pub(crate) async fn load(&self, name: &str) -> Result<(), InferError> {
        let lock = self.op_lock(name);
        let _guard = lock.lock().await;
        if self.closed.load(Ordering::SeqCst) {
            return Err(InferError::ShuttingDown);
        }
        let entry = self
            .repository
            .entry(name)
            .map_err(InferError::BadRequest)?;
        if !entry.ignored.is_empty() {
            tracing::warn!(
                model = %name,
                fields = entry.ignored.join(", "),
                "config.pbtxt sets fields newt ignores"
            );
        }
        let (model, pipeline) = (self.start)(entry);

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
        outcome.map_err(InferError::BadRequest)
    }

    fn op_lock(&self, name: &str) -> Arc<tokio::sync::Mutex<()>> {
        self.ops
            .lock()
            .unwrap()
            .entry(name.to_string())
            .or_default()
            .clone()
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
        let lock = self.op_lock(name);
        let _guard = lock.lock().await;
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
        self.closed.store(true, Ordering::SeqCst);
        let locks: Vec<_> = self.ops.lock().unwrap().values().cloned().collect();
        for lock in locks {
            let _ = lock.lock().await;
        }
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

    /// Loads go through `start` instead of `Model::start`, so a test controls when they finish.
    #[cfg(test)]
    pub(crate) fn with_start(repository: Repository, start: StartModel) -> Self {
        Self {
            start,
            ..Self::new(repository)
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
    use std::{
        sync::{Arc, Mutex, OnceLock},
        time::Duration,
    };

    use super::Models;
    use crate::{
        engine::InferError,
        model::{Model, ModelInfo, Pipeline},
        repository::Repository,
        test_util::Load,
    };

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

    type Pending = Arc<Mutex<Vec<Arc<OnceLock<Result<ModelInfo, String>>>>>>;

    /// A repository holding `resnet`, and models whose loads only finish when the
    /// test sets the load state the start pushed onto `pending`.
    fn held_loads(test: &str) -> (Arc<Models>, Pending) {
        let repo = std::env::temp_dir()
            .join(format!("newt-tests-{}", std::process::id()))
            .join("registry")
            .join(test);
        let _ = std::fs::remove_dir_all(&repo);
        std::fs::create_dir_all(repo.join("resnet/1")).unwrap();
        std::fs::write(repo.join("resnet/config.pbtxt"), "max_batch_size: 8\n").unwrap();

        let pending = Pending::default();
        let started = pending.clone();
        let models = Models::with_start(
            Repository::new(repo),
            Box::new(move |entry| {
                let (model, _jobs) = Model::stub(&entry.config.name, Load::Loading);
                started.lock().unwrap().push(model.info.clone());
                (model, Pipeline::stub())
            }),
        );
        (Arc::new(models), pending)
    }

    async fn started(pending: &Pending, count: usize) {
        while pending.lock().unwrap().len() < count {
            tokio::task::yield_now().await;
        }
    }

    fn finish(pending: &Pending, index: usize) {
        let _ = pending.lock().unwrap()[index].set(Ok(ModelInfo::resnet()));
    }

    /// #54: an unload sent while a reload is still loading must not be undone when
    /// that reload finishes.
    #[tokio::test]
    async fn an_unload_is_not_undone_by_a_reload_still_loading() {
        let (models, pending) = held_loads("unload_during_reload");
        let first = tokio::spawn({
            let models = models.clone();
            async move { models.load("resnet").await }
        });
        started(&pending, 1).await;
        finish(&pending, 0);
        first.await.unwrap().unwrap();

        let reload = tokio::spawn({
            let models = models.clone();
            async move { models.load("resnet").await }
        });
        started(&pending, 2).await;
        let mut unload = tokio::spawn({
            let models = models.clone();
            async move { models.unload("resnet").await }
        });
        // Give the unload its chance to overtake the reload (it may also wait for it).
        let early = tokio::time::timeout(Duration::from_millis(100), &mut unload).await;
        finish(&pending, 1);
        reload.await.unwrap().unwrap();
        match early {
            Ok(unloaded) => unloaded.unwrap().unwrap(),
            Err(_) => unload.await.unwrap().unwrap(),
        }

        let error = models.find("resnet", "").err();
        assert!(
            matches!(error, Some(InferError::UnknownModel(_))),
            "resnet should stay unloaded, got {error:?}"
        );
    }

    /// A load that started before shutdown finishes first, then shutdown drains it.
    #[tokio::test]
    async fn shutdown_waits_for_a_load_still_loading() {
        let (models, pending) = held_loads("shutdown_during_load");
        let load = tokio::spawn({
            let models = models.clone();
            async move { models.load("resnet").await }
        });
        started(&pending, 1).await;
        let mut shutdown = tokio::spawn({
            let models = models.clone();
            async move { models.shutdown().await }
        });
        // Give shutdown its chance to finish before the load does (it should wait).
        let early = tokio::time::timeout(Duration::from_millis(100), &mut shutdown).await;
        finish(&pending, 0);
        load.await.unwrap().unwrap();
        if early.is_err() {
            shutdown.await.unwrap();
        }

        let error = models.find("resnet", "").err();
        assert!(
            matches!(error, Some(InferError::UnknownModel(_))),
            "shutdown should leave nothing loaded, got {error:?}"
        );
    }

    #[tokio::test]
    async fn a_load_after_shutdown_is_refused() {
        let (models, pending) = held_loads("load_after_shutdown");
        models.shutdown().await;

        let mut load = tokio::spawn({
            let models = models.clone();
            async move { models.load("resnet").await }
        });
        let refused = tokio::time::timeout(Duration::from_millis(100), &mut load).await;
        if refused.is_err() {
            // Release the stub load so the test runtime can stop, then fail.
            finish(&pending, 0);
            let _ = load.await;
            panic!("a load after shutdown should be refused, not started");
        }
        let error = refused.unwrap().unwrap().err();
        assert!(
            matches!(error, Some(InferError::ShuttingDown)),
            "got {error:?}"
        );
        assert!(pending.lock().unwrap().is_empty(), "nothing should start");
        assert!(models.find("resnet", "").is_err());
    }
}
