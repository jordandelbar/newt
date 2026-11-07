run:
  cargo run -p newt --locked

test:
  cargo test --workspace --locked
  # The integration tests need a CPU backend; tract needs no native library.
  cargo test -p newt --locked --no-default-features --features tract

coverage:
  cargo llvm-cov --workspace --locked --html
  cargo llvm-cov report --lcov --output-path target/llvm-cov/lcov.info
  cargo llvm-cov report
