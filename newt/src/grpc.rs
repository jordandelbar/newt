use std::marker::PhantomData;

use prost::Message;
use tonic::{
    Request, Response, Status,
    codec::{Codec, EncodeBuf, Encoder},
};

use crate::{
    AppState, EXTENSIONS, SERVER_NAME, SERVER_VERSION,
    engine::{InferError, submit},
    model::{Model, TensorInfo},
    protocol::{RequestInput, check_raw_input, select_outputs},
    repository::effective_config,
    tensor::Tensor,
};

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
        _request: Request<proto::ServerLiveRequest>,
    ) -> Result<Response<proto::ServerLiveResponse>, Status> {
        Ok(Response::new(proto::ServerLiveResponse { live: true }))
    }

    async fn server_ready(
        &self,
        _request: Request<proto::ServerReadyRequest>,
    ) -> Result<Response<proto::ServerReadyResponse>, Status> {
        Ok(Response::new(proto::ServerReadyResponse {
            ready: self.state.models.all_ready(),
        }))
    }

    async fn model_ready(
        &self,
        request: Request<proto::ModelReadyRequest>,
    ) -> Result<Response<proto::ModelReadyResponse>, Status> {
        let model = self
            .state
            .models
            .find(&request.get_ref().name, &request.get_ref().version)?;
        Ok(Response::new(proto::ModelReadyResponse {
            ready: model.ready_info().is_ok(),
        }))
    }

    async fn server_metadata(
        &self,
        _request: Request<proto::ServerMetadataRequest>,
    ) -> Result<Response<proto::ServerMetadataResponse>, Status> {
        Ok(Response::new(proto::ServerMetadataResponse {
            name: SERVER_NAME.to_string(),
            version: SERVER_VERSION.to_string(),
            extensions: EXTENSIONS.iter().map(|e| e.to_string()).collect(),
        }))
    }

    async fn model_config(
        &self,
        request: Request<proto::ModelConfigRequest>,
    ) -> Result<Response<proto::ModelConfigResponse>, Status> {
        let model = self
            .state
            .models
            .find(&request.get_ref().name, &request.get_ref().version)?;
        let info = model.ready_info()?;
        Ok(Response::new(proto::ModelConfigResponse {
            config: Some(effective_config(&model.config, &model.settings, info)),
        }))
    }

    async fn model_metadata(
        &self,
        request: Request<proto::ModelMetadataRequest>,
    ) -> Result<Response<proto::ModelMetadataResponse>, Status> {
        let model = self
            .state
            .models
            .find(&request.get_ref().name, &request.get_ref().version)?;
        let info = model.ready_info()?;
        Ok(Response::new(proto::ModelMetadataResponse {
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
        request: Request<proto::ModelInferRequest>,
    ) -> Result<Response<proto::ModelInferResponse>, Status> {
        let request = request.into_inner();
        let name = request.model_name.clone();
        use tracing::Instrument as _;
        let span = tracing::info_span!("infer", model = %name);
        self.infer(request)
            .instrument(span.clone())
            .await
            .map(Response::new)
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
        let result = submit(&model.queue, inputs, batch_size, model.settings.timeout).await?;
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

impl From<InferError> for Status {
    fn from(error: InferError) -> Self {
        let message = error.to_string();
        match error {
            InferError::BadRequest(_) => Status::invalid_argument(message),
            InferError::UnknownModel(_) | InferError::UnknownModelVersion { .. } => {
                Status::not_found(message)
            }
            InferError::QueueFull => Status::unavailable(message),
            InferError::WorkerUnavailable => Status::unavailable(message),
            InferError::ShuttingDown => Status::unavailable(message),
            InferError::Timeout => Status::deadline_exceeded(message),
            InferError::Worker(_) => Status::internal(message),
            InferError::ModelNotReady(_) | InferError::ModelFailed { .. } => {
                Status::unavailable(message)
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
pub struct InferCodec<T, U>(PhantomData<(T, U)>);

impl<T, U> Codec for InferCodec<T, U>
where
    T: Message + Send + 'static,
    U: Message + Default + Send + 'static,
{
    type Encode = T;
    type Decode = U;
    type Encoder = SizedEncoder<T>;
    type Decoder = <tonic_prost::ProstCodec<T, U> as Codec>::Decoder;

    fn encoder(&mut self) -> Self::Encoder {
        SizedEncoder(PhantomData)
    }

    fn decoder(&mut self) -> Self::Decoder {
        Codec::decoder(&mut tonic_prost::ProstCodec::<T, U>::default())
    }
}

pub struct SizedEncoder<T>(PhantomData<T>);

impl<T: Message> Encoder for SizedEncoder<T> {
    type Item = T;
    type Error = Status;

    fn encode(&mut self, item: Self::Item, buf: &mut EncodeBuf<'_>) -> Result<(), Self::Error> {
        buf.reserve(item.encoded_len());
        item.encode(buf)
            .expect("Message only errors if not enough space");
        Ok(())
    }
}

#[cfg(test)]
mod tests;
