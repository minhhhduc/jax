//! gRPC/REST request validation for the model-server example.

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

pub const DEFAULT_PREDICTION_SERVICE_ADDR: &str = "localhost:8500";
pub const DEFAULT_SERVING_BATCH_SIZE: usize = 1;
pub const DEFAULT_COUNT_IMAGES: usize = 16;
pub const DEFAULT_SIGNATURE_NAME: &str = "serving_default";

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Transport {
    Grpc,
    Http,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ServingRequest {
    pub transport: Transport,
    pub model_spec_name: String,
    pub prediction_service_addr: String,
    pub serving_batch_size: usize,
    pub count_images: usize,
}

pub fn validate_request(count_images: usize, serving_batch_size: usize) -> Result<(), CoreIrError> {
    if serving_batch_size == 0 || count_images == 0 || count_images % serving_batch_size != 0 {
        return Err(value_error(format!(
            "The count_images ({count_images}) must be a multiple of serving_batch_size ({serving_batch_size})"
        )));
    }
    Ok(())
}

pub fn request(
    transport: Transport,
    model_spec_name: impl Into<String>,
    prediction_service_addr: impl Into<String>,
    serving_batch_size: usize,
    count_images: usize,
) -> Result<ServingRequest, CoreIrError> {
    validate_request(count_images, serving_batch_size)?;
    Ok(ServingRequest {
        transport,
        model_spec_name: model_spec_name.into(),
        prediction_service_addr: prediction_service_addr.into(),
        serving_batch_size,
        count_images,
    })
}

pub fn serving_call_mnist(_request: &ServingRequest) -> Result<(), CoreIrError> {
    Err(CoreIrError::UnsupportedProvider { operation: "jax2tf.examples model-server RPC/REST runtime" })
}

pub fn http_error_message(status: u16, response_text: &str) -> String {
    format!("Received error response {status} from model server: {response_text}")
}
