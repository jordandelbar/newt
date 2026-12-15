run:
  cargo run -p newt --locked

test:
  cargo test --workspace --locked
  cargo test -p newt --locked --no-default-features --features tract

coverage:
  cargo llvm-cov --workspace --locked --html
  cargo llvm-cov report --lcov --output-path target/llvm-cov/lcov.info
  cargo llvm-cov report

docs:
  mdbook serve docs --port 4000 --open

fmt-imports:
  cargo fmt --all -- --config imports_granularity=Crate,group_imports=StdExternalCrate
