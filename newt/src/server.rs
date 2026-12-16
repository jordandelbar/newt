use std::{net::SocketAddr, sync::Arc};

use axum::serve::ListenerExt;
use tokio::{net::TcpListener, sync::watch, task::JoinHandle};
use tonic::transport::{Server as GrpcServer, server::TcpIncoming};

use crate::{
    AppState, Config,
    grpc::{Service, proto::grpc_inference_service_server::GrpcInferenceServiceServer},
    http::app,
    registry::Models,
};

pub struct Server {
    http_addr: SocketAddr,
    grpc_addr: SocketAddr,
    shutdown: watch::Sender<bool>,
    serving: JoinHandle<()>,
}

impl Server {
    pub async fn start(config: Config) -> Result<Server, String> {
        let models = Arc::new(Models::new(config.repository));
        let state = AppState {
            models: models.clone(),
        };

        let http = TcpListener::bind(config.http_addr)
            .await
            .map_err(|e| format!("{}: {e}", config.http_addr))?;
        let grpc = TcpListener::bind(config.grpc_addr)
            .await
            .map_err(|e| format!("{}: {e}", config.grpc_addr))?;
        let http_addr = http.local_addr().map_err(|e| e.to_string())?;
        let grpc_addr = grpc.local_addr().map_err(|e| e.to_string())?;
        start_models(&models, config.exit_on_error).await?;
        tracing::info!(http = %http_addr, grpc = %grpc_addr, "listening");

        let (shutdown, signal) = watch::channel(false);
        let stopped = |mut signal: watch::Receiver<bool>| async move {
            let _ = signal.wait_for(|stop| *stop).await;
        };
        let http = axum::serve(
            ListenerExt::tap_io(http, |tcp| {
                let _ = tcp.set_nodelay(true);
            }),
            app(state.clone(), config.http_max_request_bytes),
        )
        .with_graceful_shutdown(stopped(signal.clone()));
        let grpc = GrpcServer::builder()
            .layer(crate::metrics::CountGrpcLayer)
            .add_service(
                GrpcInferenceServiceServer::new(Service { state })
                    .max_decoding_message_size(config.grpc_max_request_bytes),
            )
            .serve_with_incoming_shutdown(
                TcpIncoming::from(grpc).with_nodelay(Some(true)),
                stopped(signal),
            );

        let serving = tokio::spawn(async move {
            let (http, grpc) = tokio::join!(http.into_future(), grpc);
            if let Err(e) = http {
                tracing::error!(error = %e, "http server failed");
            }
            if let Err(e) = grpc {
                tracing::error!(error = %e, "grpc server failed");
            }
            models.shutdown().await;
        });
        Ok(Server {
            http_addr,
            grpc_addr,
            shutdown,
            serving,
        })
    }

    pub fn http_addr(&self) -> SocketAddr {
        self.http_addr
    }

    pub fn grpc_addr(&self) -> SocketAddr {
        self.grpc_addr
    }

    pub async fn shutdown(self) {
        let _ = self.shutdown.send(true);
        let _ = self.serving.await;
    }
}

async fn start_models(models: &Models, exit_on_error: bool) -> Result<(), String> {
    let mut failed = false;
    for (name, entry) in models.repository().scan()? {
        match entry {
            Ok(_) => failed |= models.load(&name).await.is_err(),
            Err(error) => {
                tracing::error!(model = %name, %error, "model not loaded");
                failed = true;
            }
        }
    }
    if failed && exit_on_error {
        models.shutdown().await;
        return Err("a model failed to load and EXIT_ON_ERROR is not false".to_string());
    }
    Ok(())
}
