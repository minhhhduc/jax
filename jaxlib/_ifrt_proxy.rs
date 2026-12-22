//! Contract layer for `jaxlib._ifrt_proxy`.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

pub type ConnectionCallback = Arc<dyn Fn(&str) + Send + Sync + 'static>;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum InitializationValue {
    Bytes(Vec<u8>),
    Bool(bool),
    Int(i64),
}

#[derive(Clone, Default)]
pub struct ClientConnectionOptions {
    on_disconnect: Option<ConnectionCallback>,
    on_connection_update: Option<ConnectionCallback>,
    connection_timeout_in_seconds: Option<i64>,
    initialization_data: Option<BTreeMap<String, InitializationValue>>,
}

impl fmt::Debug for ClientConnectionOptions {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ClientConnectionOptions")
            .field("on_disconnect", &self.on_disconnect.is_some())
            .field("on_connection_update", &self.on_connection_update.is_some())
            .field(
                "connection_timeout_in_seconds",
                &self.connection_timeout_in_seconds,
            )
            .field("initialization_data", &self.initialization_data)
            .finish()
    }
}

impl ClientConnectionOptions {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn on_disconnect(&self) -> Option<&ConnectionCallback> {
        self.on_disconnect.as_ref()
    }

    pub fn set_on_disconnect(&mut self, callback: Option<ConnectionCallback>) {
        self.on_disconnect = callback;
    }

    pub fn on_connection_update(&self) -> Option<&ConnectionCallback> {
        self.on_connection_update.as_ref()
    }

    pub fn set_on_connection_update(&mut self, callback: Option<ConnectionCallback>) {
        self.on_connection_update = callback;
    }

    pub fn connection_timeout_in_seconds(&self) -> Option<i64> {
        self.connection_timeout_in_seconds
    }

    pub fn set_connection_timeout_in_seconds(&mut self, timeout: Option<i64>) {
        self.connection_timeout_in_seconds = timeout;
    }

    pub fn initialization_data(&self) -> Option<&BTreeMap<String, InitializationValue>> {
        self.initialization_data.as_ref()
    }

    pub fn set_initialization_data(
        &mut self,
        data: Option<BTreeMap<String, InitializationValue>>,
    ) {
        self.initialization_data = data;
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProxyClientError {
    EmptyProxyServerAddress,
}

impl fmt::Display for ProxyClientError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyProxyServerAddress => {
                formatter.write_str("proxy server address must not be empty")
            }
        }
    }
}

impl std::error::Error for ProxyClientError {}

/// Validated request handed to the native IFRT proxy boundary.
#[derive(Clone, Debug)]
pub struct Client {
    proxy_server_address: String,
    options: ClientConnectionOptions,
}

impl Client {
    pub fn proxy_server_address(&self) -> &str {
        &self.proxy_server_address
    }

    pub fn options(&self) -> &ClientConnectionOptions {
        &self.options
    }
}

pub fn get_client(
    proxy_server_address: &str,
    options: &ClientConnectionOptions,
) -> Result<Client, ProxyClientError> {
    if proxy_server_address.is_empty() {
        return Err(ProxyClientError::EmptyProxyServerAddress);
    }
    Ok(Client {
        proxy_server_address: proxy_server_address.to_owned(),
        options: options.clone(),
    })
}
