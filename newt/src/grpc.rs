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
            config: Some(crate::repository::effective_config(
                &model.config,
                &model.settings,
                info,
            )),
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
mod tests;
