fn main() -> Result<(), Box<dyn std::error::Error>> {
    let out = std::path::PathBuf::from(std::env::var("OUT_DIR")?);
    tonic_prost_build::configure()
        // Triton's service has RPCs newt does not serve: they answer Unimplemented.
        .generate_default_stubs(true)
        .codec_path("crate::grpc::InferCodec")
        .bytes(".inference.ModelInferRequest.raw_input_contents")
        .bytes(".inference.ModelInferResponse.raw_output_contents")
        .file_descriptor_set_path(out.join("inference_descriptor.bin"))
        .compile_protos(
            &[
                "proto/model_config.proto",
                "proto/onnx.proto",
                "proto/grpc_service.proto",
            ],
            &["proto"],
        )?;
    #[cfg(feature = "tensorrt")]
    tensorrt();

    Ok(())
}

#[cfg(feature = "tensorrt")]
fn tensorrt() {
    let trt = std::env::var("TENSORRT_ROOT").unwrap_or("/usr/local/tensorrt".into());
    let cuda =
        std::env::var("CUDA_ROOT").unwrap_or("/usr/local/cuda-13.1/targets/x86_64-linux".into());

    cxx_build::bridge("src/backend/tensorrt.rs")
        .file("trt/shim.cpp")
        .include(".")
        .flag("-isystem")
        .flag(format!("{trt}/include"))
        .include(format!("{cuda}/include"))
        .std("c++17")
        .compile("trt_shim");

    println!("cargo:rustc-link-search=native={trt}/lib");
    println!("cargo:rustc-link-search=native={cuda}/lib");
    let runtime = if cfg!(feature = "tensorrt-full") {
        "nvinfer"
    } else {
        "nvinfer_lean"
    };
    println!("cargo:rustc-link-lib={runtime}");
    println!("cargo:rustc-link-lib=static=cudart_static");
    println!("cargo:rustc-link-lib=dl");
    println!("cargo:rustc-link-lib=rt");
    println!("cargo:rerun-if-changed=trt/shim.cpp");
    println!("cargo:rerun-if-changed=trt/shim.h");
    println!("cargo:rerun-if-env-changed=TENSORRT_ROOT");
}
