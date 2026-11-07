run:
  cargo run -p newt --locked

test:
  cargo test --workspace --locked

coverage:
  cargo llvm-cov --workspace --locked --html
  cargo llvm-cov report --lcov --output-path target/llvm-cov/lcov.info
  cargo llvm-cov report
