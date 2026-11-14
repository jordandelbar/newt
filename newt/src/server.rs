use std::net::SocketAddr;

use crate::grpc::{Service, proto::grpc_inference_service_server::GrpcInferenceServiceServer};
use crate::http::app;
use crate::models::Models;
use crate::{AppState, Config};

pub struct Server {
    http_addr: SocketAddr,
    grpc_addr: SocketAddr,
    shutdown: tokio::sync::watch::Sender<bool>,
    serving: tokio::task::JoinHandle<()>,
}

impl Server {
    pub async fn start(config: Config) -> Result<Server, String> {
        let models = std::sync::Arc::new(Models::new(config.repository));
        start_models(&models, config.exit_on_error).await?;
        let state = AppState {
            models: models.clone(),
        };

        let http = tokio::net::TcpListener::bind(config.http_addr)
            .await
            .map_err(|e| format!("{}: {e}", config.http_addr))?;
        let grpc = tokio::net::TcpListener::bind(config.grpc_addr)
            .await
            .map_err(|e| format!("{}: {e}", config.grpc_addr))?;
        let http_addr = http.local_addr().map_err(|e| e.to_string())?;
        let grpc_addr = grpc.local_addr().map_err(|e| e.to_string())?;
        tracing::info!(http = %http_addr, grpc = %grpc_addr, "listening");

        let (shutdown, signal) = tokio::sync::watch::channel(false);
        let stopped = |mut signal: tokio::sync::watch::Receiver<bool>| async move {
            let _ = signal.wait_for(|stop| *stop).await;
        };
        let http = axum::serve(
            axum::serve::ListenerExt::tap_io(http, |tcp| {
                let _ = tcp.set_nodelay(true);
            }),
            app(state.clone()),
        )
        .with_graceful_shutdown(stopped(signal.clone()));
        let grpc = tonic::transport::Server::builder()
            .add_service(GrpcInferenceServiceServer::new(Service { state }))
            .serve_with_incoming_shutdown(
                // tonic only sets TCP_NODELAY on listeners it binds itself; without it, Nagle plus
                // delayed ACKs add about 40 ms to every small response.
                tonic::transport::server::TcpIncoming::from(grpc).with_nodelay(Some(true)),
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
            // The front doors are closed: unload every model, draining what is in flight.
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
