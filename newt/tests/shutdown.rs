#![cfg(all(any(feature = "ort-cpu", feature = "tract"), not(feature = "ort-cuda")))]

mod common;

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::Path;
use std::process::{Child, Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

use common::onnx_repo;
use rstest::rstest;

const STARTUP_LIMIT: Duration = Duration::from_secs(30);
const EXIT_LIMIT: Duration = Duration::from_secs(10);

struct Newt {
    process: Child,
    http_addr: SocketAddr,
}

impl Drop for Newt {
    fn drop(&mut self) {
        let _ = self.process.kill();
        let _ = self.process.wait();
    }
}

fn free_addr() -> SocketAddr {
    TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
}

fn newt_command(repository: &Path, http_addr: SocketAddr) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_newt"));
    command
        .env("MODEL_REPOSITORY", repository)
        .env("HTTP_ADDR", http_addr.to_string())
        .env("GRPC_ADDR", free_addr().to_string());
    command
}

fn spawn_newt(name: &str) -> Newt {
    let http_addr = free_addr();
    let process = newt_command(&onnx_repo(name, false), http_addr)
        .spawn()
        .unwrap();
    Newt { process, http_addr }
}

fn ready_status(addr: SocketAddr) -> Option<u16> {
    let mut stream = TcpStream::connect(addr).ok()?;
    stream
        .write_all(b"GET /v2/health/ready HTTP/1.1\r\nHost: test\r\nConnection: close\r\n\r\n")
        .ok()?;
    let mut raw = String::new();
    stream.read_to_string(&mut raw).ok()?;
    raw.get(9..12)?.parse().ok()
}

fn wait_until_ready(newt: &Newt) {
    let deadline = Instant::now() + STARTUP_LIMIT;
    while ready_status(newt.http_addr) != Some(200) {
        assert!(
            Instant::now() < deadline,
            "newt was not ready within {STARTUP_LIMIT:?}"
        );
        std::thread::sleep(Duration::from_millis(50));
    }
}

fn send(newt: &Newt, signal: &str) {
    let sent = Command::new("kill")
        .args([signal, &newt.process.id().to_string()])
        .status()
        .unwrap();
    assert!(sent.success(), "kill {signal} failed");
}

fn wait_for_exit(newt: &mut Newt) -> ExitStatus {
    let deadline = Instant::now() + EXIT_LIMIT;
    loop {
        if let Some(status) = newt.process.try_wait().unwrap() {
            return status;
        }
        assert!(
            Instant::now() < deadline,
            "newt did not exit within {EXIT_LIMIT:?}"
        );
        std::thread::sleep(Duration::from_millis(50));
    }
}

#[rstest]
#[case::sigterm("-TERM")]
#[case::sigint("-INT")]
fn newt_drains_and_exits_cleanly_on(#[case] signal: &str) {
    let mut newt = spawn_newt(&format!("shutdown_on{signal}"));
    wait_until_ready(&newt);

    send(&newt, signal);
    let status = wait_for_exit(&mut newt);

    assert!(status.success(), "newt exited with {status} after {signal}");
}

#[test]
fn json_logs_and_an_unreachable_trace_collector_do_not_stop_a_clean_run() {
    let http_addr = free_addr();
    let process = newt_command(&onnx_repo("json_and_otel", false), http_addr)
        .env("LOG_FORMAT", "json")
        // Nothing listens there: exporting fails, serving should still work.
        .env(
            "OTEL_EXPORTER_OTLP_ENDPOINT",
            format!("http://{}", free_addr()),
        )
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut newt = Newt { process, http_addr };
    wait_until_ready(&newt);

    send(&newt, "-TERM");
    let status = wait_for_exit(&mut newt);
    let mut stdout = String::new();
    newt.process
        .stdout
        .take()
        .unwrap()
        .read_to_string(&mut stdout)
        .unwrap();

    assert!(status.success(), "newt exited with {status}");
    let lines: Vec<serde_json::Value> = stdout
        .lines()
        .map(|line| serde_json::from_str(line).unwrap_or_else(|_| panic!("not JSON: {line}")))
        .collect();
    assert!(
        lines
            .iter()
            .any(|line| line["fields"]["message"] == "listening"),
        "no listening line in {stdout}"
    );
}

#[test]
fn newt_exits_with_an_error_when_the_model_repository_is_missing() {
    let output = newt_command(Path::new("/nonexistent/newt-repository"), free_addr())
        .output()
        .unwrap();

    assert_eq!(output.status.code(), Some(1));
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("failed to start"), "stdout: {stdout}");
}
