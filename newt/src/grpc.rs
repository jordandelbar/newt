use crate::engine::{InferError, Tensor, submit};
use crate::kserve::{check_input, decode_image, single_input};
use crate::model::TensorInfo;
use crate::{AppState, EXTENSIONS, SERVER_NAME, SERVER_VERSION};

pub mod proto {
    tonic::include_proto!("inference");
}

pub struct Service {
    pub state: AppState,
}

#[tonic::async_trait]
impl proto::grpc_inference_service_server::GrpcInferenceService for Service {
    async fn server_live(
        &self,
        _request: tonic::Request<proto::ServerLiveRequest>,
    ) -> Result<tonic::Response<proto::ServerLiveResponse>, tonic::Status> {
        Ok(tonic::Response::new(proto::ServerLiveResponse {
            live: true,
        }))
    }

    async fn server_ready(
        &self,
        _request: tonic::Request<proto::ServerReadyRequest>,
    ) -> Result<tonic::Response<proto::ServerReadyResponse>, tonic::Status> {
        Ok(tonic::Response::new(proto::ServerReadyResponse {
            ready: self.state.models.all_ready(),
        }))
    }

    async fn model_ready(
        &self,
        request: tonic::Request<proto::ModelReadyRequest>,
    ) -> Result<tonic::Response<proto::ModelReadyResponse>, tonic::Status> {
        let model = self.state.models.find(&request.get_ref().name)?;
        Ok(tonic::Response::new(proto::ModelReadyResponse {
            ready: model.ready_info().is_ok(),
        }))
    }

    async fn server_metadata(
        &self,
        _request: tonic::Request<proto::ServerMetadataRequest>,
    ) -> Result<tonic::Response<proto::ServerMetadataResponse>, tonic::Status> {
        Ok(tonic::Response::new(proto::ServerMetadataResponse {
            name: SERVER_NAME.to_string(),
            version: SERVER_VERSION.to_string(),
            extensions: EXTENSIONS.iter().map(|e| e.to_string()).collect(),
        }))
    }

    async fn model_metadata(
        &self,
        request: tonic::Request<proto::ModelMetadataRequest>,
    ) -> Result<tonic::Response<proto::ModelMetadataResponse>, tonic::Status> {
        let model = self.state.models.find(&request.get_ref().name)?;
        let info = model.ready_info()?;
        Ok(tonic::Response::new(proto::ModelMetadataResponse {
            name: model.name.clone(),
            versions: vec![model.version.to_string()],
            platform: model.platform.clone(),
            inputs: vec![(&info.input).into()],
            outputs: vec![(&info.output).into()],
            properties: Default::default(),
        }))
    }

    async fn model_infer(
        &self,
        request: tonic::Request<proto::ModelInferRequest>,
    ) -> Result<tonic::Response<proto::ModelInferResponse>, tonic::Status> {
        let model = self.state.models.find(&request.get_ref().model_name)?;
        let info = model.ready_info()?;
        let (id, image) = decode(&info.input, request.into_inner())?;
        let logits = submit(&model.job_tx, image).await?;
        let bytes = logits.iter().flat_map(|f| f.to_le_bytes()).collect();
        Ok(tonic::Response::new(proto::ModelInferResponse {
            model_name: model.name.clone(),
            model_version: model.version.to_string(),
            id,
            parameters: Default::default(),
            outputs: vec![proto::model_infer_response::InferOutputTensor {
                name: info.output.name.clone(),
                datatype: info.output.datatype.clone(),
                shape: info.output.item_shape(),
                parameters: Default::default(),
                contents: None,
            }],
            raw_output_contents: vec![bytes],
        }))
    }
}

impl From<InferError> for tonic::Status {
    fn from(error: InferError) -> Self {
        let message = error.to_string();
        match error {
            InferError::BadRequest(_) => tonic::Status::invalid_argument(message),
            InferError::UnknownModel(_) => tonic::Status::not_found(message),
            InferError::QueueFull => tonic::Status::resource_exhausted(message),
            InferError::WorkerUnavailable => tonic::Status::unavailable(message),
            InferError::Timeout => tonic::Status::deadline_exceeded(message),
            InferError::Worker(_) => tonic::Status::internal(message),
            InferError::ModelNotReady(_) | InferError::ModelFailed { .. } => {
                tonic::Status::unavailable(message)
            }
        }
    }
}

impl From<&TensorInfo> for proto::model_metadata_response::TensorMetadata {
    fn from(spec: &TensorInfo) -> Self {
        Self {
            name: spec.name.to_string(),
            datatype: spec.datatype.to_string(),
            shape: spec.shape.to_vec(),
        }
    }
}

fn decode(
    expected: &TensorInfo,
    request: proto::ModelInferRequest,
) -> Result<(String, Tensor), InferError> {
    let input = single_input(request.inputs)?;
    check_input(expected, &input.name, &input.datatype, &input.shape)?;
    let raw = request.raw_input_contents.first().ok_or_else(|| {
        InferError::BadRequest("send the image in raw_input_contents".to_string())
    })?;
    let image = decode_image(expected, raw)?;
    Ok((request.id, image))
}

#[cfg(test)]
mod tests {

    mod service {
        use crate::grpc::Service;
        use crate::grpc::proto::{
            self, grpc_inference_service_client::GrpcInferenceServiceClient,
            grpc_inference_service_server::GrpcInferenceServiceServer,
        };
        use tokio::sync::mpsc;
        use tonic::Code;
        use tonic::transport::Channel;

        const IMAGE: usize = 3 * 224 * 224;
        const MODEL: &str = "image_classifier";

        async fn client(
            job_tx: mpsc::Sender<crate::engine::Job>,
        ) -> GrpcInferenceServiceClient<Channel> {
            client_with(crate::test_support::state(job_tx, true)).await
        }

        async fn client_with(state: crate::AppState) -> GrpcInferenceServiceClient<Channel> {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let address = listener.local_addr().unwrap();
            tokio::spawn(async move {
                tonic::transport::Server::builder()
                    .add_service(GrpcInferenceServiceServer::new(Service { state }))
                    .serve_with_incoming(tonic::transport::server::TcpIncoming::from(listener))
                    .await
                    .unwrap();
            });
            GrpcInferenceServiceClient::connect(format!("http://{address}"))
                .await
                .unwrap()
        }

        async fn idle_client() -> GrpcInferenceServiceClient<Channel> {
            let (sender, jobs) = mpsc::channel(1);
            std::mem::forget(jobs); // keep the queue open, nobody answers
            client_with(crate::test_support::state(sender, false)).await
        }

        fn image_bytes() -> Vec<u8> {
            let mut floats = vec![0.0f32; IMAGE];
            floats[0] = 1.5;
            floats[IMAGE - 1] = -7.25;
            floats.iter().flat_map(|f| f.to_le_bytes()).collect()
        }

        fn input(
            name: &str,
            datatype: &str,
            shape: Vec<i64>,
        ) -> proto::model_infer_request::InferInputTensor {
            proto::model_infer_request::InferInputTensor {
                name: name.to_string(),
                datatype: datatype.to_string(),
                shape,
                ..Default::default()
            }
        }

        fn request(id: &str, raw: Vec<Vec<u8>>) -> proto::ModelInferRequest {
            proto::ModelInferRequest {
                model_name: MODEL.to_string(),
                id: id.to_string(),
                inputs: vec![input("image", "FP32", vec![1, 3, 224, 224])],
                raw_input_contents: raw,
                ..Default::default()
            }
        }

        fn valid(id: &str) -> proto::ModelInferRequest {
            request(id, vec![image_bytes()])
        }

        fn queued_job() -> crate::engine::Job {
            let (reply, _rx) = tokio::sync::oneshot::channel();
            let now = std::time::Instant::now();
            crate::engine::Job {
                reply,
                tensor: vec![],
                deadline: now + std::time::Duration::from_secs(30),
                admission_timestamp: now,
            }
        }

        // ---- health and metadata ----

        #[tokio::test]
        async fn server_live_is_true() {
            let mut c = idle_client().await;
            let live = c.server_live(proto::ServerLiveRequest {}).await.unwrap();
            assert!(live.into_inner().live);
        }

        #[tokio::test]
        async fn server_and_model_ready_follow_the_flag() {
            let model = || proto::ModelReadyRequest {
                name: MODEL.to_string(),
                version: String::new(),
            };
            for flag in [false, true] {
                let (sender, jobs) = mpsc::channel(1);
                std::mem::forget(jobs);
                let mut c = client_with(crate::test_support::state(sender, flag)).await;
                let server = c.server_ready(proto::ServerReadyRequest {}).await.unwrap();
                assert_eq!(server.into_inner().ready, flag);
                let ready = c.model_ready(model()).await.unwrap();
                assert_eq!(ready.into_inner().ready, flag);
            }
        }

        #[tokio::test]
        async fn server_metadata_matches_rest() {
            let mut c = idle_client().await;
            let meta = c
                .server_metadata(proto::ServerMetadataRequest {})
                .await
                .unwrap()
                .into_inner();
            assert_eq!(meta.name, "newt");
            assert!(!meta.version.is_empty());
            assert!(
                meta.extensions.iter().any(|e| e == "binary_tensor_data"),
                "{:?}",
                meta.extensions
            );
        }

        async fn ready_client(
            info: crate::model::ModelInfo,
        ) -> GrpcInferenceServiceClient<Channel> {
            let (sender, jobs) = mpsc::channel(1);
            std::mem::forget(jobs);
            let state =
                crate::test_support::single_model_state(sender, std::sync::OnceLock::from(info));
            client_with(state).await
        }

        fn metadata_request() -> proto::ModelMetadataRequest {
            proto::ModelMetadataRequest {
                name: MODEL.to_string(),
                version: String::new(),
            }
        }

        #[tokio::test]
        async fn model_metadata_before_load_is_unavailable() {
            let status = idle_client()
                .await
                .model_metadata(metadata_request())
                .await
                .unwrap_err();
            assert_eq!(status.code(), Code::Unavailable, "{status:?}");
            assert!(
                status.message().contains("not ready"),
                "{}",
                status.message()
            );
        }

        #[tokio::test]
        async fn model_metadata_reports_the_loaded_signature_not_constants() {
            let mut info = crate::test_support::resnet_info();
            info.input.name = "pixels".to_string();
            info.output.shape = vec![-1, 10];
            let meta = ready_client(info)
                .await
                .model_metadata(metadata_request())
                .await
                .unwrap()
                .into_inner();
            assert_eq!(meta.inputs[0].name, "pixels");
            assert_eq!(meta.outputs[0].shape, vec![-1, 10]);
        }

        #[tokio::test]
        async fn model_metadata_describes_image_classifier() {
            let mut c = ready_client(crate::test_support::resnet_info()).await;
            let meta = c
                .model_metadata(proto::ModelMetadataRequest {
                    name: MODEL.to_string(),
                    version: String::new(),
                })
                .await
                .unwrap()
                .into_inner();
            assert_eq!(meta.name, MODEL);
            assert_eq!(meta.versions, vec!["1".to_string()]);
            assert_eq!(meta.inputs.len(), 1);
            assert_eq!(meta.inputs[0].name, "image");
            assert_eq!(meta.inputs[0].datatype, "FP32");
            assert_eq!(meta.inputs[0].shape, vec![-1, 3, 224, 224]);
            assert_eq!(meta.outputs[0].name, "logits");
            assert_eq!(meta.outputs[0].shape, vec![-1, 1000]);
        }

        #[tokio::test]
        async fn unknown_model_is_not_found_on_ready_and_metadata() {
            let mut c = idle_client().await;
            let ready = c
                .model_ready(proto::ModelReadyRequest {
                    name: "typo".to_string(),
                    version: String::new(),
                })
                .await
                .unwrap_err();
            assert_eq!(ready.code(), Code::NotFound);
            let meta = c
                .model_metadata(proto::ModelMetadataRequest {
                    name: "typo".to_string(),
                    version: String::new(),
                })
                .await
                .unwrap_err();
            assert_eq!(meta.code(), Code::NotFound);
            assert!(meta.message().contains("typo"), "{}", meta.message());
        }

        // ---- ModelInfer ----

        #[tokio::test]
        async fn model_infer_decodes_raw_input_and_returns_raw_output() {
            let (sender, mut jobs) = mpsc::channel::<crate::engine::Job>(1);
            let worker = tokio::spawn(async move {
                let job = jobs.recv().await.expect("valid request was not queued");
                assert_eq!(job.tensor.len(), IMAGE);
                assert_eq!(
                    job.tensor[0], 1.5,
                    "first float wrong: offset or byte order"
                );
                assert_eq!(job.tensor[IMAGE - 1], -7.25, "last float wrong");
                job.reply
                    .send(Ok((0..1000).map(|i| i as f32).collect()))
                    .unwrap();
            });
            let mut c = client(sender).await;
            let response = c.model_infer(valid("grpc-7")).await.unwrap().into_inner();
            worker.await.unwrap();

            assert_eq!(response.model_name, MODEL);
            assert_eq!(response.id, "grpc-7");
            assert_eq!(response.outputs.len(), 1);
            let output = &response.outputs[0];
            assert_eq!(output.name, "logits");
            assert_eq!(output.datatype, "FP32");
            assert_eq!(output.shape, vec![1, 1000]);
            assert_eq!(
                response.raw_output_contents.len(),
                1,
                "one raw blob per output"
            );
            let raw = &response.raw_output_contents[0];
            assert_eq!(raw.len(), 4000);
            let floats: Vec<f32> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            assert_eq!(floats[1], 1.0, "byte order or offset wrong");
            assert_eq!(floats[999], 999.0);
        }

        #[tokio::test]
        async fn invalid_infer_requests_are_invalid_argument_and_never_queue() {
            let (sender, mut jobs) = mpsc::channel::<crate::engine::Job>(8);
            let mut c = client(sender).await;
            let mut two_inputs = valid("x");
            two_inputs
                .inputs
                .push(input("image", "FP32", vec![1, 3, 224, 224]));
            let cases = [
                ("no raw_input_contents", request("x", vec![])),
                (
                    "short raw bytes",
                    request("x", vec![image_bytes()[..IMAGE * 4 - 4].to_vec()]),
                ),
                (
                    "wrong input name",
                    proto::ModelInferRequest {
                        inputs: vec![input("pixels", "FP32", vec![1, 3, 224, 224])],
                        ..valid("x")
                    },
                ),
                (
                    "wrong datatype",
                    proto::ModelInferRequest {
                        inputs: vec![input("image", "INT8", vec![1, 3, 224, 224])],
                        ..valid("x")
                    },
                ),
                (
                    "wrong shape",
                    proto::ModelInferRequest {
                        inputs: vec![input("image", "FP32", vec![1, 3, 32, 32])],
                        ..valid("x")
                    },
                ),
                ("two inputs", two_inputs),
            ];
            for (label, case) in cases {
                let status = c.model_infer(case).await.expect_err(label);
                assert_eq!(status.code(), Code::InvalidArgument, "{label}: {status:?}");
                assert!(!status.message().is_empty(), "{label}: empty message");
            }
            assert!(jobs.try_recv().is_err(), "an invalid request was queued");
        }

        #[tokio::test]
        async fn model_infer_on_unknown_model_is_not_found() {
            let mut c = idle_client().await;
            let status = c
                .model_infer(proto::ModelInferRequest {
                    model_name: "typo".to_string(),
                    ..valid("x")
                })
                .await
                .unwrap_err();
            assert_eq!(status.code(), Code::NotFound);
        }

        #[tokio::test]
        async fn admission_and_worker_failures_map_to_grpc_codes() {
            let (sender, _jobs) = mpsc::channel(1);
            sender.try_send(queued_job()).unwrap();
            let status = client(sender)
                .await
                .model_infer(valid("x"))
                .await
                .unwrap_err();
            assert_eq!(status.code(), Code::ResourceExhausted, "{status:?}");

            // Closed queue: Unavailable (REST 503).
            let (sender, jobs) = mpsc::channel(1);
            drop(jobs);
            let status = client(sender)
                .await
                .model_infer(valid("x"))
                .await
                .unwrap_err();
            assert_eq!(status.code(), Code::Unavailable, "{status:?}");

            // Worker error: Internal with its message (REST 500).
            let (sender, mut jobs) = mpsc::channel::<crate::engine::Job>(1);
            let worker = tokio::spawn(async move {
                let job = jobs.recv().await.unwrap();
                job.reply.send(Err("inference failed".to_string())).unwrap();
            });
            let status = client(sender)
                .await
                .model_infer(valid("x"))
                .await
                .unwrap_err();
            worker.await.unwrap();
            assert_eq!(status.code(), Code::Internal, "{status:?}");
            assert_eq!(status.message(), "inference failed");

            // Reply sender dropped: Unavailable (REST 503).
            let (sender, mut jobs) = mpsc::channel::<crate::engine::Job>(1);
            let worker = tokio::spawn(async move { drop(jobs.recv().await.unwrap()) });
            let status = client(sender)
                .await
                .model_infer(valid("x"))
                .await
                .unwrap_err();
            worker.await.unwrap();
            assert_eq!(status.code(), Code::Unavailable, "{status:?}");
        }

        #[tokio::test]
        async fn stalled_worker_is_deadline_exceeded() {
            let (sender, mut jobs) = mpsc::channel::<crate::engine::Job>(1);
            let worker = tokio::spawn(async move { jobs.recv().await.unwrap() });
            let status = client(sender)
                .await
                .model_infer(valid("x"))
                .await
                .unwrap_err();
            let job = worker.await.unwrap();
            assert_eq!(status.code(), Code::DeadlineExceeded, "{status:?}");
            assert!(job.reply.is_closed(), "timed-out receiver must be dropped");
        }
    }
}
