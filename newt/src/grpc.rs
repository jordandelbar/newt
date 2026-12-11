use crate::engine::{InferError, submit};
use crate::model::{Model, TensorInfo};
use crate::protocol::{RequestInput, check_raw_input, select_outputs};
use crate::tensor::Tensor;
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
        let model = self
            .state
            .models
            .find(&request.get_ref().name, &request.get_ref().version)?;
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

    async fn model_config(
        &self,
        request: tonic::Request<proto::ModelConfigRequest>,
    ) -> Result<tonic::Response<proto::ModelConfigResponse>, tonic::Status> {
        let model = self
            .state
            .models
            .find(&request.get_ref().name, &request.get_ref().version)?;
        let info = model.ready_info()?;
        Ok(tonic::Response::new(proto::ModelConfigResponse {
            config: Some(crate::repository::effective_config(&model.config, info)),
        }))
    }

    async fn model_metadata(
        &self,
        request: tonic::Request<proto::ModelMetadataRequest>,
    ) -> Result<tonic::Response<proto::ModelMetadataResponse>, tonic::Status> {
        let model = self
            .state
            .models
            .find(&request.get_ref().name, &request.get_ref().version)?;
        let info = model.ready_info()?;
        Ok(tonic::Response::new(proto::ModelMetadataResponse {
            name: model.name.clone(),
            versions: vec![model.version.to_string()],
            platform: model.platform.clone(),
            inputs: info
                .inputs
                .iter()
                .map(|spec| (spec, info.batched).into())
                .collect(),
            outputs: info
                .outputs
                .iter()
                .map(|spec| (spec, info.batched).into())
                .collect(),
        }))
    }

    async fn model_infer(
        &self,
        request: tonic::Request<proto::ModelInferRequest>,
    ) -> Result<tonic::Response<proto::ModelInferResponse>, tonic::Status> {
        let request = request.into_inner();
        let name = request.model_name.clone();
        use tracing::Instrument as _;
        let span = tracing::info_span!("infer", model = %name);
        self.infer(request)
            .instrument(span.clone())
            .await
            .map(tonic::Response::new)
            .map_err(|error| {
                span.in_scope(|| error.log(&name));
                error.into()
            })
    }
}

impl Service {
    async fn infer(
        &self,
        request: proto::ModelInferRequest,
    ) -> Result<proto::ModelInferResponse, InferError> {
        let model = self
            .state
            .models
            .find(&request.model_name, &request.model_version)?;
        let info = model.ready_info()?;
        let names: Vec<&str> = request
            .outputs
            .iter()
            .map(|output| output.name.as_str())
            .collect();
        let selected = select_outputs(&model.name, info, &names)?;
        let (id, inputs, batch_size) = decode(&model, request)?;
        let result = submit(&model.queue, inputs, batch_size, model.timeout).await?;
        if result.tensors.len() != info.outputs.len() {
            return Err(InferError::Worker(
                "inference output count does not match model metadata".to_string(),
            ));
        }
        let raw_output_contents = selected
            .iter()
            .map(|&index| &result.tensors[index])
            .map(|tensor| tensor.bytes())
            .collect();
        Ok(proto::ModelInferResponse {
            model_name: model.name.clone(),
            model_version: model.version.to_string(),
            id,
            parameters: Default::default(),
            outputs: selected
                .iter()
                .map(|&index| {
                    let output_info = &info.outputs[index];
                    let tensor = &result.tensors[index];
                    proto::model_infer_response::InferOutputTensor {
                        name: output_info.name.clone(),
                        datatype: output_info.datatype.as_str().to_string(),
                        shape: tensor
                            .shape()
                            .dims()
                            .iter()
                            .map(|&dim| dim as i64)
                            .collect(),
                        parameters: Default::default(),
                        contents: None,
                    }
                })
                .collect(),
            raw_output_contents,
        })
    }
}

impl From<InferError> for tonic::Status {
    fn from(error: InferError) -> Self {
        let message = error.to_string();
        match error {
            InferError::BadRequest(_) => tonic::Status::invalid_argument(message),
            InferError::UnknownModel(_) | InferError::UnknownModelVersion { .. } => {
                tonic::Status::not_found(message)
            }
            InferError::QueueFull => tonic::Status::unavailable(message),
            InferError::WorkerUnavailable => tonic::Status::unavailable(message),
            InferError::Timeout => tonic::Status::deadline_exceeded(message),
            InferError::Worker(_) => tonic::Status::internal(message),
            InferError::ModelNotReady(_) | InferError::ModelFailed { .. } => {
                tonic::Status::unavailable(message)
            }
        }
    }
}

impl From<(&TensorInfo, bool)> for proto::model_metadata_response::TensorMetadata {
    fn from((spec, batched): (&TensorInfo, bool)) -> Self {
        Self {
            name: spec.name.to_string(),
            datatype: spec.datatype.as_str().to_string(),
            shape: spec.declared(batched),
        }
    }
}

impl RequestInput for proto::model_infer_request::InferInputTensor {
    fn name(&self) -> &str {
        &self.name
    }
    fn datatype(&self) -> &str {
        &self.datatype
    }
    fn shape(&self) -> &[i64] {
        &self.shape
    }
}

fn decode(
    model: &Model,
    request: proto::ModelInferRequest,
) -> Result<(String, Vec<Tensor>, usize), InferError> {
    if let Some(input) = request.inputs.get(request.raw_input_contents.len()) {
        return Err(InferError::BadRequest(format!(
            "unable to find data for input tensor '{}' for model '{}' in request.",
            input.name, model.name
        )));
    }
    if request.inputs.len() != request.raw_input_contents.len() {
        return Err(InferError::BadRequest(format!(
            "expected {} raw_input_contents, one per input, got {}",
            request.inputs.len(),
            request.raw_input_contents.len()
        )));
    }
    let pairs: Vec<_> = request
        .inputs
        .into_iter()
        .zip(request.raw_input_contents)
        .collect();
    let (tensors, batch_size) = model.validate_inputs(pairs, |expected, (_, raw), shape| {
        check_raw_input(&model.name, expected, raw, shape)
    })?;
    Ok((request.id, tensors, batch_size))
}

#[derive(Default)]
pub struct InferCodec<T, U>(std::marker::PhantomData<(T, U)>);

impl<T, U> tonic::codec::Codec for InferCodec<T, U>
where
    T: prost::Message + Send + 'static,
    U: prost::Message + Default + Send + 'static,
{
    type Encode = T;
    type Decode = U;
    type Encoder = SizedEncoder<T>;
    type Decoder = <tonic_prost::ProstCodec<T, U> as tonic::codec::Codec>::Decoder;

    fn encoder(&mut self) -> Self::Encoder {
        SizedEncoder(std::marker::PhantomData)
    }

    fn decoder(&mut self) -> Self::Decoder {
        tonic::codec::Codec::decoder(&mut tonic_prost::ProstCodec::<T, U>::default())
    }
}

pub struct SizedEncoder<T>(std::marker::PhantomData<T>);

impl<T: prost::Message> tonic::codec::Encoder for SizedEncoder<T> {
    type Item = T;
    type Error = tonic::Status;

    fn encode(
        &mut self,
        item: Self::Item,
        buf: &mut tonic::codec::EncodeBuf<'_>,
    ) -> Result<(), Self::Error> {
        buf.reserve(item.encoded_len());
        item.encode(buf)
            .expect("Message only errors if not enough space");
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::Service;
    use super::proto::model_infer_request::InferInputTensor;
    use super::proto::{ModelInferRequest, ModelMetadataRequest, ModelReadyRequest};
    use crate::AppState;
    use crate::model::Model;

    const IMAGE: usize = 3 * 224 * 224;

    fn service(models: Vec<Model>) -> Service {
        Service {
            state: AppState::with(models),
        }
    }

    fn le_bytes(floats: &[f32]) -> Vec<u8> {
        floats.iter().flat_map(|f| f.to_le_bytes()).collect()
    }

    fn tensor(name: &str, datatype: &str, shape: &[i64]) -> InferInputTensor {
        InferInputTensor {
            name: name.to_string(),
            datatype: datatype.to_string(),
            shape: shape.to_vec(),
            ..Default::default()
        }
    }

    fn valid_request() -> ModelInferRequest {
        ModelInferRequest {
            model_name: "resnet".to_string(),
            inputs: vec![tensor("image", "FP32", &[1, 3, 224, 224])],
            raw_input_contents: vec![vec![0; 4 * IMAGE].into()],
            ..Default::default()
        }
    }

    fn ready_request(name: &str) -> ModelReadyRequest {
        ModelReadyRequest {
            name: name.to_string(),
            version: String::new(),
        }
    }

    fn metadata_request(name: &str) -> ModelMetadataRequest {
        ModelMetadataRequest {
            name: name.to_string(),
            version: String::new(),
        }
    }

    mod server_live {
        use super::service;
        use crate::grpc::proto::ServerLiveRequest;
        use crate::grpc::proto::grpc_inference_service_server::GrpcInferenceService;
        use crate::model::{Load, Model};
        use tonic::Request;

        #[tokio::test]
        async fn is_live_while_the_model_is_still_loading() {
            let (model, _jobs) = Model::stub("resnet", Load::Loading);
            let service = service(vec![model]);

            let response = service
                .server_live(Request::new(ServerLiveRequest {}))
                .await;

            assert!(response.unwrap().into_inner().live);
        }
    }

    mod server_ready {
        use super::service;
        use crate::grpc::proto::ServerReadyRequest;
        use crate::grpc::proto::grpc_inference_service_server::GrpcInferenceService;
        use crate::model::{Load, Model, ModelInfo};
        use rstest::rstest;
        use tonic::Request;

        #[rstest]
        // Deliberate: an empty repository has nothing left to load, so it is ready.
        #[case::no_models(vec![], true)]
        #[case::all_loaded(
            vec![Load::Loaded(ModelInfo::resnet()), Load::Loaded(ModelInfo::resnet())],
            true
        )]
        #[case::one_still_loading(vec![Load::Loaded(ModelInfo::resnet()), Load::Loading], false)]
        #[case::one_failed(vec![Load::Loaded(ModelInfo::resnet()), Load::Failed("bad onnx")], true)]
        #[tokio::test]
        async fn waits_until_every_model_has_settled(
            #[case] loads: Vec<Load>,
            #[case] expected: bool,
        ) {
            let (models, _jobs): (Vec<_>, Vec<_>) = loads
                .into_iter()
                .enumerate()
                .map(|(i, load)| Model::stub(&format!("model_{i}"), load))
                .unzip();
            let service = service(models);

            let response = service
                .server_ready(Request::new(ServerReadyRequest {}))
                .await;

            assert_eq!(response.unwrap().into_inner().ready, expected);
        }
    }

    mod model_ready {
        use super::{ready_request, service};
        use crate::grpc::proto::grpc_inference_service_server::GrpcInferenceService;
        use crate::model::{Load, Model, ModelInfo};
        use rstest::rstest;
        use tonic::{Code, Request};

        #[rstest]
        #[case::loaded(Load::Loaded(ModelInfo::resnet()), true)]
        #[case::loading(Load::Loading, false)]
        #[case::failed(Load::Failed("bad onnx"), false)]
        #[tokio::test]
        async fn follows_the_model_load(#[case] load: Load, #[case] expected: bool) {
            let (model, _jobs) = Model::stub("resnet", load);
            let service = service(vec![model]);

            let response = service
                .model_ready(Request::new(ready_request("resnet")))
                .await;

            assert_eq!(response.unwrap().into_inner().ready, expected);
        }

        #[tokio::test]
        async fn unknown_model_is_not_found() {
            let (model, _jobs) = Model::stub("resnet", Load::Loaded(ModelInfo::resnet()));
            let service = service(vec![model]);

            let response = service
                .model_ready(Request::new(ready_request("mobilenet")))
                .await;

            let status = response.unwrap_err();
            assert_eq!(status.code(), Code::NotFound);
            assert_eq!(
                status.message(),
                "Request for unknown model: 'mobilenet' is not found"
            );
        }
    }

    mod server_metadata {
        use super::service;
        use crate::grpc::proto::grpc_inference_service_server::GrpcInferenceService;
        use crate::grpc::proto::{ServerMetadataRequest, ServerMetadataResponse};
        use tonic::Request;

        #[tokio::test]
        async fn names_the_server_and_advertises_binary_tensor_data() {
            let service = service(vec![]);

            let response = service
                .server_metadata(Request::new(ServerMetadataRequest {}))
                .await;

            assert_eq!(
                response.unwrap().into_inner(),
                ServerMetadataResponse {
                    name: "newt".to_string(),
                    version: env!("CARGO_PKG_VERSION").to_string(),
                    extensions: vec!["binary_tensor_data".to_string()],
                }
            );
        }
    }

    #[tokio::test]
    async fn an_rpc_newt_does_not_serve_is_unimplemented() {
        use crate::grpc::proto::ModelStatisticsRequest;
        use crate::grpc::proto::grpc_inference_service_server::GrpcInferenceService;

        let status = service(vec![])
            .model_statistics(tonic::Request::new(ModelStatisticsRequest::default()))
            .await
            .unwrap_err();

        assert_eq!(status.code(), tonic::Code::Unimplemented);
    }

    mod model_config {
        use super::service;
        use crate::grpc::proto::ModelConfigRequest;
        use crate::grpc::proto::grpc_inference_service_server::GrpcInferenceService;
        use crate::model::{Load, Model, ModelInfo};
        use crate::repository::effective_config;
        use tonic::{Code, Request};

        fn request(name: &str) -> Request<ModelConfigRequest> {
            Request::new(ModelConfigRequest {
                name: name.to_string(),
                version: String::new(),
            })
        }

        #[tokio::test]
        async fn sends_the_same_config_as_http() {
            let (model, _jobs) = Model::stub("resnet", Load::Loaded(ModelInfo::resnet()));
            let expected = effective_config(&model.config, &ModelInfo::resnet());
            let service = service(vec![model]);

            let response = service.model_config(request("resnet")).await.unwrap();

            assert_eq!(response.into_inner().config, Some(expected));
        }

        #[tokio::test]
        async fn an_unknown_model_is_not_found() {
            let (model, _jobs) = Model::stub("resnet", Load::Loaded(ModelInfo::resnet()));
            let service = service(vec![model]);

            let status = service
                .model_config(request("mobilenet"))
                .await
                .unwrap_err();

            assert_eq!(status.code(), Code::NotFound);
        }
    }

    mod model_metadata {
        use super::{metadata_request, service};
        use crate::grpc::proto::ModelMetadataResponse;
        use crate::grpc::proto::grpc_inference_service_server::GrpcInferenceService;
        use crate::grpc::proto::model_metadata_response::TensorMetadata;
        use crate::model::{Load, Model, ModelInfo};
        use rstest::rstest;
        use tonic::{Code, Request};

        #[tokio::test]
        async fn describes_the_signature_the_model_loaded_with() {
            let mut info = ModelInfo::resnet();
            info.inputs[0].name = "pixels".to_string();
            info.outputs[0].item = vec![crate::tensor::Dim::Fixed(10)];
            let (model, _jobs) = Model::stub("resnet", Load::Loaded(info));
            let service = service(vec![model]);

            let response = service
                .model_metadata(Request::new(metadata_request("resnet")))
                .await;

            assert_eq!(
                response.unwrap().into_inner(),
                ModelMetadataResponse {
                    name: "resnet".to_string(),
                    versions: vec!["1".to_string()],
                    platform: "onnxruntime_onnx".to_string(),
                    inputs: vec![TensorMetadata {
                        name: "pixels".to_string(),
                        datatype: "FP32".to_string(),
                        shape: vec![-1, 3, 224, 224],
                    }],
                    outputs: vec![TensorMetadata {
                        name: "logits".to_string(),
                        datatype: "FP32".to_string(),
                        shape: vec![-1, 10],
                    }],
                }
            );
        }

        #[rstest]
        #[case::loading(
            Load::Loading,
            "resnet",
            Code::Unavailable,
            "model resnet is not ready"
        )]
        #[case::failed(
            Load::Failed("bad onnx"),
            "resnet",
            Code::Unavailable,
            "model resnet failed to load: bad onnx"
        )]
        #[case::unknown(
            Load::Loaded(ModelInfo::resnet()),
            "mobilenet",
            Code::NotFound,
            "Request for unknown model: 'mobilenet' is not found"
        )]
        #[tokio::test]
        async fn errors_carry_a_code_and_a_reason(
            #[case] load: Load,
            #[case] name: &str,
            #[case] expected_code: Code,
            #[case] expected_message: &str,
        ) {
            let (model, _jobs) = Model::stub("resnet", load);
            let service = service(vec![model]);

            let response = service
                .model_metadata(Request::new(metadata_request(name)))
                .await;

            let status = response.unwrap_err();
            assert_eq!(status.code(), expected_code);
            assert_eq!(status.message(), expected_message);
        }
    }

    mod model_infer {
        use super::{IMAGE, le_bytes, service, tensor, valid_request};
        use crate::grpc::proto::grpc_inference_service_server::GrpcInferenceService;
        use crate::grpc::proto::model_infer_request::InferRequestedOutputTensor;
        use crate::grpc::proto::model_infer_response::InferOutputTensor;
        use crate::grpc::proto::{ModelInferRequest, ModelInferResponse};
        use crate::model::{Load, Model, ModelInfo, Worker};
        use rstest::rstest;
        use tonic::{Code, Request};

        #[tokio::test]
        async fn decodes_raw_input_and_returns_raw_output() {
            // Distinct first and last values catch offset and byte-order mistakes.
            let mut image = vec![0.0f32; IMAGE];
            image[0] = 1.5;
            image[IMAGE - 1] = -7.25;
            let logits: Vec<f32> = (0..1000).map(|i| i as f32).collect();
            let (model, mut jobs) = Model::stub("resnet", Load::Loaded(ModelInfo::resnet()));
            let service = service(vec![model]);
            let (expected, reply) = (image.clone(), logits.clone());
            let worker = tokio::spawn(async move {
                let job = jobs.recv().await.unwrap();
                assert_eq!(job.tensors[0].f32s().collect::<Vec<_>>(), expected);
                job.reply
                    .send(Ok(crate::engine::InferenceOutput::from_f32s(vec![reply])))
                    .unwrap();
            });
            let request = ModelInferRequest {
                id: "grpc-7".to_string(),
                raw_input_contents: vec![le_bytes(&image).into()],
                ..valid_request()
            };

            let response = service.model_infer(Request::new(request)).await;

            worker.await.unwrap();
            assert_eq!(
                response.unwrap().into_inner(),
                ModelInferResponse {
                    model_name: "resnet".to_string(),
                    model_version: "1".to_string(),
                    id: "grpc-7".to_string(),
                    parameters: Default::default(),
                    outputs: vec![InferOutputTensor {
                        name: "logits".to_string(),
                        datatype: "FP32".to_string(),
                        shape: vec![1, 1000],
                        parameters: Default::default(),
                        contents: None,
                    }],
                    raw_output_contents: vec![le_bytes(&logits).into()],
                }
            );
        }

        #[tokio::test]
        async fn an_output_shape_comes_from_the_tensor_the_backend_returns() {
            let mut info = ModelInfo::mnist();
            info.outputs[0].item = vec![crate::tensor::Dim::Any, crate::tensor::Dim::Fixed(6)];
            let (model, mut jobs) = Model::stub("mnist", Load::Loaded(info));
            let service = service(vec![model]);
            let worker = tokio::spawn(async move {
                let job = jobs.recv().await.unwrap();
                job.reply
                    .send(Ok(crate::engine::InferenceOutput {
                        tensors: vec![crate::tensor::Tensor::from_f32(&[0.0; 12], vec![1, 2, 6])],
                    }))
                    .unwrap();
            });
            let request = ModelInferRequest {
                model_name: "mnist".to_string(),
                inputs: vec![tensor("pixels", "FP32", &[1, 784])],
                raw_input_contents: vec![le_bytes(&[0.0; 784]).into()],
                ..Default::default()
            };

            let response = service.model_infer(Request::new(request)).await;

            worker.await.unwrap();
            assert_eq!(
                response.unwrap().into_inner().outputs[0].shape,
                vec![1, 2, 6]
            );
        }

        #[tokio::test]
        async fn a_request_of_two_rows_gets_both_rows_back_in_order() {
            let pixels: Vec<f32> = (0..2 * 784).map(|i| i as f32).collect();
            let probs: Vec<f32> = (0..2 * 10).map(|i| i as f32).collect();
            let (model, mut jobs) = Model::stub("mnist", Load::Loaded(ModelInfo::mnist()));
            let service = service(vec![model]);
            let (expected, reply) = (pixels.clone(), probs.clone());
            let worker = tokio::spawn(async move {
                let job = jobs.recv().await.unwrap();
                assert_eq!(job.tensors[0].shape().dims()[0], 2);
                assert_eq!(job.tensors[0].f32s().collect::<Vec<_>>(), expected);
                job.reply
                    .send(Ok(crate::engine::InferenceOutput {
                        tensors: vec![crate::tensor::Tensor::from_f32(&reply, vec![2, 10])],
                    }))
                    .unwrap();
            });
            let request = ModelInferRequest {
                model_name: "mnist".to_string(),
                inputs: vec![tensor("pixels", "FP32", &[2, 784])],
                raw_input_contents: vec![le_bytes(&pixels).into()],
                ..Default::default()
            };

            let response = service.model_infer(Request::new(request)).await;

            worker.await.unwrap();
            let response = response.unwrap().into_inner();
            assert_eq!(response.outputs[0].shape, vec![2, 10]);
            assert_eq!(response.raw_output_contents, vec![le_bytes(&probs)]);
        }

        #[rstest]
        #[case::all_when_none_requested(&[], &["embedding", "logits", "probs"])]
        #[case::subset(&["probs"], &["probs"])]
        #[case::subset_sorted_by_name(&["probs", "embedding"], &["embedding", "probs"])]
        #[tokio::test]
        async fn pairs_each_requested_output_with_its_own_bytes(
            #[case] requested: &[&str],
            #[case] expected: &[&str],
        ) {
            let marker = |name: &str| match name {
                "logits" => vec![1.0f32; 1000],
                "probs" => vec![2.0f32; 1000],
                "embedding" => vec![3.0f32; 512],
                other => panic!("no output {other}"),
            };
            let (model, mut jobs) = Model::stub("resnet", Load::Loaded(ModelInfo::resnet_multi()));
            let service = service(vec![model]);
            let worker = tokio::spawn(async move {
                let job = jobs.recv().await.unwrap();
                job.reply
                    .send(Ok(crate::engine::InferenceOutput::from_f32s(vec![
                        marker("logits"),
                        marker("probs"),
                        marker("embedding"),
                    ])))
                    .unwrap();
            });
            let request = ModelInferRequest {
                outputs: requested
                    .iter()
                    .map(|name| InferRequestedOutputTensor {
                        name: name.to_string(),
                        ..Default::default()
                    })
                    .collect(),
                ..valid_request()
            };

            let response = service
                .model_infer(Request::new(request))
                .await
                .unwrap()
                .into_inner();

            worker.await.unwrap();
            let names: Vec<&str> = response.outputs.iter().map(|o| o.name.as_str()).collect();
            assert_eq!(names, expected);
            let raw: Vec<Vec<u8>> = expected
                .iter()
                .map(|name| le_bytes(&marker(name)))
                .collect();
            assert_eq!(
                response.raw_output_contents, raw,
                "bytes do not match their names"
            );
        }

        #[rstest]
        #[case::unknown_model(
            Load::Loaded(ModelInfo::resnet()),
            "mobilenet",
            Code::NotFound,
            "Request for unknown model: 'mobilenet' is not found"
        )]
        #[case::model_loading(
            Load::Loading,
            "resnet",
            Code::Unavailable,
            "model resnet is not ready"
        )]
        #[case::model_failed(
            Load::Failed("bad onnx"),
            "resnet",
            Code::Unavailable,
            "model resnet failed to load: bad onnx"
        )]
        #[tokio::test]
        async fn a_model_that_cannot_serve_is_refused_before_queueing(
            #[case] load: Load,
            #[case] model_name: &str,
            #[case] expected_code: Code,
            #[case] expected_message: &str,
        ) {
            let (model, mut jobs) = Model::stub("resnet", load);
            let service = service(vec![model]);
            let request = ModelInferRequest {
                model_name: model_name.to_string(),
                ..valid_request()
            };

            let response = service.model_infer(Request::new(request)).await;

            let status = response.unwrap_err();
            assert_eq!(status.code(), expected_code);
            assert_eq!(status.message(), expected_message);
            assert!(jobs.try_recv().is_err(), "the request was queued");
        }

        #[rstest]
        #[case::other_version(
            "2",
            Code::NotFound,
            "Request for unknown model: 'resnet' version 2 is not found"
        )]
        #[case::non_numeric_version(
            "abc",
            Code::InvalidArgument,
            "model version \"abc\" is not a number"
        )]
        #[tokio::test]
        async fn a_version_that_is_not_loaded_is_refused_before_queueing(
            #[case] model_version: &str,
            #[case] expected_code: Code,
            #[case] expected_message: &str,
        ) {
            let (model, mut jobs) = Model::stub("resnet", Load::Loaded(ModelInfo::resnet()));
            let service = service(vec![model]);
            let request = ModelInferRequest {
                model_version: model_version.to_string(),
                ..valid_request()
            };

            let status = service
                .model_infer(Request::new(request))
                .await
                .unwrap_err();

            assert_eq!(status.code(), expected_code);
            assert_eq!(status.message(), expected_message);
            assert!(jobs.try_recv().is_err(), "the request was queued");
        }

        #[tokio::test]
        async fn inputs_with_different_batches_are_refused_before_the_batch_limit() {
            let (model, mut jobs) = Model::stub("pair", Load::Loaded(ModelInfo::two_inputs()));
            let service = service(vec![model]);
            let request = ModelInferRequest {
                model_name: "pair".to_string(),
                inputs: vec![
                    tensor("ids", "INT64", &[2, 4]),
                    tensor("scale", "FP32", &[9, 1]),
                ],
                raw_input_contents: vec![vec![0; 8 * 2 * 4].into(), vec![0; 4 * 9].into()],
                ..Default::default()
            };

            let status = service
                .model_infer(Request::new(request))
                .await
                .unwrap_err();

            assert_eq!(status.code(), Code::InvalidArgument);
            assert_eq!(
                status.message(),
                "input 'scale' batch size does not match other inputs for 'pair'"
            );
            assert!(jobs.try_recv().is_err(), "the request was queued");
        }

        #[rstest]
        #[case::no_raw_input_contents(
            ModelInferRequest { raw_input_contents: vec![], ..valid_request() },
            "unable to find data for input tensor 'image' for model 'resnet' in request."
        )]
        #[case::short_raw_bytes(
            ModelInferRequest { raw_input_contents: vec![vec![0; 4 * IMAGE - 4].into()], ..valid_request() },
            "input byte size mismatch for input 'image' for model 'resnet'. Expected 602112, got 602108"
        )]
        #[case::too_many_raw_bytes(
            ModelInferRequest { raw_input_contents: vec![vec![0; 4 * IMAGE + 4].into()], ..valid_request() },
            "input byte size mismatch for input 'image' for model 'resnet'. Expected 602112, got 602116"
        )]
        #[case::wrong_input_name(
            ModelInferRequest { inputs: vec![tensor("pixels", "FP32", &[1, 3, 224, 224])], ..valid_request() },
            "unexpected inference input"
        )]
        #[case::wrong_datatype(
            ModelInferRequest { inputs: vec![tensor("image", "INT8", &[1, 3, 224, 224])], ..valid_request() },
            "inference input 'image' data-type is 'INT8', but model 'resnet' expects 'FP32'"
        )]
        #[case::wrong_shape(
            ModelInferRequest { inputs: vec![tensor("image", "FP32", &[1, 3, 32, 32])], ..valid_request() },
            "unexpected shape for input 'image'"
        )]
        #[case::two_inputs(
            ModelInferRequest {
                inputs: vec![
                    tensor("image", "FP32", &[1, 3, 224, 224]),
                    tensor("extra", "FP32", &[1, 3, 224, 224]),
                ],
                raw_input_contents: vec![vec![0; 4 * IMAGE].into(), vec![0; 4 * IMAGE].into()],
                ..valid_request()
            },
            "expected 1 inputs but got 2 inputs"
        )]
        #[case::duplicate_input(
            ModelInferRequest {
                inputs: vec![
                    tensor("image", "FP32", &[1, 3, 224, 224]),
                    tensor("image", "FP32", &[1, 3, 224, 224]),
                ],
                raw_input_contents: vec![vec![0; 4 * IMAGE].into(), vec![0; 4 * IMAGE].into()],
                ..valid_request()
            },
            "input 'image' already exists in request"
        )]
        #[case::fewer_raw_contents_than_inputs(
            ModelInferRequest {
                inputs: vec![
                    tensor("image", "FP32", &[1, 3, 224, 224]),
                    tensor("extra", "FP32", &[1, 3, 224, 224]),
                ],
                ..valid_request()
            },
            "unable to find data for input tensor 'extra' for model 'resnet' in request."
        )]
        #[case::more_raw_contents_than_inputs(
            ModelInferRequest {
                raw_input_contents: vec![vec![0; 4 * IMAGE].into(), vec![0; 4].into()],
                ..valid_request()
            },
            "expected 1 raw_input_contents, one per input, got 2"
        )]
        #[case::no_inputs(
            ModelInferRequest { inputs: vec![], raw_input_contents: vec![], ..valid_request() },
            "expected 1 inputs but got 0 inputs"
        )]
        #[tokio::test]
        async fn a_malformed_request_is_invalid_argument_and_never_queued(
            #[case] request: ModelInferRequest,
            #[case] message_contains: &str,
        ) {
            let (model, mut jobs) = Model::stub("resnet", Load::Loaded(ModelInfo::resnet()));
            let service = service(vec![model]);

            let response = service.model_infer(Request::new(request)).await;

            let status = response.unwrap_err();
            assert_eq!(status.code(), Code::InvalidArgument);
            assert!(
                status.message().contains(message_contains),
                "{}",
                status.message()
            );
            assert!(jobs.try_recv().is_err(), "the request was queued");
        }

        #[rstest]
        #[case::worker_is_gone(Worker::IsGone, Code::Unavailable, "worker unavailable")]
        #[case::queue_is_full(Worker::IsBusy, Code::Unavailable, "queue is full")]
        #[case::inference_fails(
            Worker::Fails("inference failed"),
            Code::Internal,
            "inference failed"
        )]
        #[case::reply_dropped(Worker::DropsTheReply, Code::Unavailable, "worker unavailable")]
        #[case::worker_stalls(Worker::Stalls, Code::DeadlineExceeded, "request timed out")]
        // Paused: the stalled case would otherwise wait out the real 500 ms deadline.
        #[tokio::test(start_paused = true)]
        async fn a_worker_failure_maps_to_a_code(
            #[case] worker: Worker,
            #[case] expected_code: Code,
            #[case] expected_message: &str,
        ) {
            let (model, jobs) = Model::stub("resnet", Load::Loaded(ModelInfo::resnet()));
            let _worker = worker.start(&model, jobs);
            let service = service(vec![model]);

            let response = service.model_infer(Request::new(valid_request())).await;

            let status = response.unwrap_err();
            assert_eq!(status.code(), expected_code);
            assert_eq!(status.message(), expected_message);
        }
    }

    /// The service must follow the loaded signature, not ResNet's constants.
    mod another_signature {
        use super::{IMAGE, le_bytes, service, tensor};
        use crate::grpc::proto::grpc_inference_service_server::GrpcInferenceService;
        use crate::grpc::proto::model_infer_response::InferOutputTensor;
        use crate::grpc::proto::{ModelInferRequest, ModelInferResponse};
        use crate::model::{Load, Model, ModelInfo};
        use rstest::rstest;
        use tonic::{Code, Request};

        #[tokio::test]
        async fn infer_uses_the_model_tensors() {
            let probs: Vec<f32> = (0..10).map(|i| i as f32).collect();
            let (model, mut jobs) = Model::stub("mnist", Load::Loaded(ModelInfo::mnist()));
            let service = service(vec![model]);
            let reply = probs.clone();
            let worker = tokio::spawn(async move {
                let job = jobs.recv().await.unwrap();
                assert_eq!(job.tensors[0].f32s().count(), 784);
                job.reply
                    .send(Ok(crate::engine::InferenceOutput::from_f32s(vec![reply])))
                    .unwrap();
            });
            let request = ModelInferRequest {
                model_name: "mnist".to_string(),
                inputs: vec![tensor("pixels", "FP32", &[1, 784])],
                raw_input_contents: vec![vec![0; 4 * 784].into()],
                ..Default::default()
            };

            let response = service.model_infer(Request::new(request)).await;

            worker.await.unwrap();
            assert_eq!(
                response.unwrap().into_inner(),
                ModelInferResponse {
                    model_name: "mnist".to_string(),
                    model_version: "1".to_string(),
                    id: String::new(),
                    parameters: Default::default(),
                    outputs: vec![InferOutputTensor {
                        name: "probs".to_string(),
                        datatype: "FP32".to_string(),
                        shape: vec![1, 10],
                        parameters: Default::default(),
                        contents: None,
                    }],
                    raw_output_contents: vec![le_bytes(&probs).into()],
                }
            );
        }

        #[rstest]
        #[case::resnet_request(tensor("image", "FP32", &[1, 3, 224, 224]), vec![0; 4 * IMAGE])]
        #[case::short_bytes(tensor("pixels", "FP32", &[1, 784]), vec![0; 4 * 783])]
        #[tokio::test]
        async fn a_request_shaped_for_another_model_is_invalid_argument_and_never_queued(
            #[case] input: crate::grpc::proto::model_infer_request::InferInputTensor,
            #[case] raw: Vec<u8>,
        ) {
            let (model, mut jobs) = Model::stub("mnist", Load::Loaded(ModelInfo::mnist()));
            let service = service(vec![model]);
            let request = ModelInferRequest {
                model_name: "mnist".to_string(),
                inputs: vec![input],
                raw_input_contents: vec![raw.into()],
                ..Default::default()
            };

            let response = service.model_infer(Request::new(request)).await;

            assert_eq!(response.unwrap_err().code(), Code::InvalidArgument);
            assert!(jobs.try_recv().is_err(), "the request was queued");
        }
    }
}
