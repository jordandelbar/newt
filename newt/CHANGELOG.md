# Changelog

## [0.1.0](https://github.com/jordandelbar/newt/compare/v0.0.0...v0.1.0) (2026-12-25)


### Features

* accept fp16, bf16 and fp64 tensors ([#53](https://github.com/jordandelbar/newt/issues/53)) ([1353c01](https://github.com/jordandelbar/newt/commit/1353c01387f3c0c863c5fc0a847493aff2204b4a))
* accept integer and bool tensors ([#48](https://github.com/jordandelbar/newt/issues/48)) ([c1a5585](https://github.com/jordandelbar/newt/commit/c1a55850746bed9922bc3f1c31e638c920f64501))
* add logging and tracing ([#27](https://github.com/jordandelbar/newt/issues/27)) ([fb28a0d](https://github.com/jordandelbar/newt/commit/fb28a0dba8f638e197b7380eecf13f00d4546557))
* add versioned model routes to the http api ([#44](https://github.com/jordandelbar/newt/issues/44)) ([f73a238](https://github.com/jordandelbar/newt/commit/f73a2388e18d3122f0ce9455d1975c4ccf6491df))
* batch jobs by shape ([#67](https://github.com/jordandelbar/newt/issues/67)) ([faf8bea](https://github.com/jordandelbar/newt/commit/faf8bea85e360402d1819a641760835bc456acaf))
* bind every input on tensorrt ([#56](https://github.com/jordandelbar/newt/issues/56)) ([13466cf](https://github.com/jordandelbar/newt/commit/13466cfd0bcf9839cd1d4f6a4114e3af56b864f8))
* check config input and output against the model ([#99](https://github.com/jordandelbar/newt/issues/99)) ([90e2738](https://github.com/jordandelbar/newt/commit/90e2738f9da84c1d5d825bf8cb942bab933a9992))
* dynamic dimensions on tensorrt ([#69](https://github.com/jordandelbar/newt/issues/69)) ([8b5a38a](https://github.com/jordandelbar/newt/commit/8b5a38a86e1d5701afb271c92a8befed8fc2acd5))
* dynamic item dimensions on ORT and tract ([#65](https://github.com/jordandelbar/newt/issues/65)) ([3e6ce6e](https://github.com/jordandelbar/newt/commit/3e6ce6edb707851a7c69d8ff45b58bca1e390f05))
* handling multiple outputs for onnx path ([#3](https://github.com/jordandelbar/newt/issues/3)) ([62975c0](https://github.com/jordandelbar/newt/commit/62975c0d529a09c2ac8bdeca0d8abac2de2f2be7))
* handling multiple outputs with tensorrt ([#4](https://github.com/jordandelbar/newt/issues/4)) ([4920ba3](https://github.com/jordandelbar/newt/commit/4920ba335546105e2e3ea85a1d281c753df0aabe))
* import inference server from poc repo ([77fde7a](https://github.com/jordandelbar/newt/commit/77fde7a61bc464bcf74076bcc5e052f503b26011))
* make the grpc request size limit configurable ([#32](https://github.com/jordandelbar/newt/issues/32)) ([b939791](https://github.com/jordandelbar/newt/commit/b93979162f9f7ccb62a1fb5ce8d0caf0ce11ef69))
* make the http request size limit configurable ([#34](https://github.com/jordandelbar/newt/issues/34)) ([6cae08f](https://github.com/jordandelbar/newt/commit/6cae08f1962568648b91f288c3ae8ff1646624cc))
* match request inputs by name and bind every input on ort and tract ([#55](https://github.com/jordandelbar/newt/issues/55)) ([5fb5333](https://github.com/jordandelbar/newt/commit/5fb5333ea55eb4b56d84551f707f47b35dcb7a92))
* multi row requests ([#22](https://github.com/jordandelbar/newt/issues/22)) ([fecddf4](https://github.com/jordandelbar/newt/commit/fecddf49f2066cc3e1305fbb02a04ca990e9d58a))
* read the queue size from the model config ([#33](https://github.com/jordandelbar/newt/issues/33)) ([b0cc910](https://github.com/jordandelbar/newt/commit/b0cc91019942a3449d9537a6f3151f79a7363304))
* read the request timeout from the model config ([#35](https://github.com/jordandelbar/newt/issues/35)) ([8ba009f](https://github.com/jordandelbar/newt/commit/8ba009f9d248f68665c5e8efa5abeec78b4b8e51))
* serve multiple inputs ([#58](https://github.com/jordandelbar/newt/issues/58)) ([ac9030a](https://github.com/jordandelbar/newt/commit/ac9030a4b0b2a00cfc89dc054fdbc333d6065a10))
* serve the model config ([#77](https://github.com/jordandelbar/newt/issues/77)) ([23c0eb7](https://github.com/jordandelbar/newt/commit/23c0eb742bc07f1b2f78caa02cf261bba686fd90))
* support default_model_filename and the model.plan default ([#98](https://github.com/jordandelbar/newt/issues/98)) ([5c55418](https://github.com/jordandelbar/newt/commit/5c5541805295d50835216fd273c42e2fed662bec))
* support models without batching ([#73](https://github.com/jordandelbar/newt/issues/73)) ([b8cdb9c](https://github.com/jordandelbar/newt/commit/b8cdb9c0e2e9d1f9086a2670ec00778f793d363d))


### Bug Fixes

* batch configs without a scheduler ([#76](https://github.com/jordandelbar/newt/issues/76)) ([320763b](https://github.com/jordandelbar/newt/commit/320763b2c2a2bce4915513d426f013463699f80c))
* bind listeners before loading models ([#29](https://github.com/jordandelbar/newt/issues/29)) ([1db1990](https://github.com/jordandelbar/newt/commit/1db1990fcf8f6a111489f7aec2b51fa51d296b4b))
* count grpc inference in requests_total ([#97](https://github.com/jordandelbar/newt/issues/97)) ([950ebc0](https://github.com/jordandelbar/newt/commit/950ebc07f511192aea98efcae9af98fc9ba0fbcb))
* drain on sigterm with a bounded shutdown ([#12](https://github.com/jordandelbar/newt/issues/12)) ([7706c70](https://github.com/jordandelbar/newt/commit/7706c7092149831fc6323c43e8d79c3b06a2cf33))
* grow the ort arena by powers of two for batched models ([#105](https://github.com/jordandelbar/newt/issues/105)) ([ea2af31](https://github.com/jordandelbar/newt/commit/ea2af318d5fcc021ea3f72aa42ab97b6c8c931c1))
* keep each model and its pipeline under one lock ([#19](https://github.com/jordandelbar/newt/issues/19)) ([7586466](https://github.com/jordandelbar/newt/commit/758646691faceed48af17ef1becb0b9ac71335d1))
* model version in grpc lookups ([#18](https://github.com/jordandelbar/newt/issues/18)) ([44feb42](https://github.com/jordandelbar/newt/commit/44feb42ec8ff5504e9070011da88ec5e04e87262))
* per-output binary_data overrides binary_data_output ([#16](https://github.com/jordandelbar/newt/issues/16)) ([fe18330](https://github.com/jordandelbar/newt/commit/fe18330586eac06ed15c723424d7f2840630952f))
* refuse input shapes whose byte size overflows ([#72](https://github.com/jordandelbar/newt/issues/72)) ([7e31ba6](https://github.com/jordandelbar/newt/commit/7e31ba66825cec09df5c7e97c6b6b9febdeb85f8))
* refuse model names that leave the repository ([#42](https://github.com/jordandelbar/newt/issues/42)) ([64a315e](https://github.com/jordandelbar/newt/commit/64a315eef104e766b97f30a0aa14e2f958bf74dc))
* refuse or warn on config fields newt does not handle ([#43](https://github.com/jordandelbar/newt/issues/43)) ([0c9dfb3](https://github.com/jordandelbar/newt/commit/0c9dfb3f8b548581ffc79eaffb425891373787dd))
* run loads and unloads of a model in order ([#100](https://github.com/jordandelbar/newt/issues/100)) ([6888a67](https://github.com/jordandelbar/newt/commit/6888a67f5cf670b498ac5dbb7cee63c4903d10cc))
* run one request per batch without dynamic_batching ([#75](https://github.com/jordandelbar/newt/issues/75)) ([75c66c0](https://github.com/jordandelbar/newt/commit/75c66c073c1c65a51893e036c4936ee1e719b7bf))
* say which tensorrt version an engine must be built with ([#101](https://github.com/jordandelbar/newt/issues/101)) ([8782acb](https://github.com/jordandelbar/newt/commit/8782acb8e3e6837927c08e57aa16be4425b18a38))
* stop holding batches one ms past max_queue_delay ([#46](https://github.com/jordandelbar/newt/issues/46)) ([46a563b](https://github.com/jordandelbar/newt/commit/46a563bd482117a62a548d5dd53e2b4e3e2e30eb))


### Performance

* cut ram under load ([#5](https://github.com/jordandelbar/newt/issues/5)) ([91e5a94](https://github.com/jordandelbar/newt/commit/91e5a94e1ef2a5469bd480f8b4b9f9e7df2cd430))
* four malloc arenas instead of two ([#63](https://github.com/jordandelbar/newt/issues/63)) ([07a1ad2](https://github.com/jordandelbar/newt/commit/07a1ad2342785d7e2e6fa91655b117b3f06910bf))
* gpu worker spins before polling ([#60](https://github.com/jordandelbar/newt/issues/60)) ([4335d20](https://github.com/jordandelbar/newt/commit/4335d20d6010d599877b4713eda80532f173eadf))
* grow the ort arena by powers of two for dynamic models ([#70](https://github.com/jordandelbar/newt/issues/70)) ([d81e3eb](https://github.com/jordandelbar/newt/commit/d81e3eb3249ad105412734f5647bc40a6758c1c5))
* grow the ort cuda arena by the requested size ([6729f7b](https://github.com/jordandelbar/newt/commit/6729f7b2f9c91625981bd13bb6d5270a2eeca615))
* grpc encoder reserves the exact response size ([#62](https://github.com/jordandelbar/newt/issues/62)) ([5abaaf6](https://github.com/jordandelbar/newt/commit/5abaaf6844830309a2819cd70908c54541753a48))
* grpc outputs sent as bytes, no copy per response ([#61](https://github.com/jordandelbar/newt/issues/61)) ([31c9897](https://github.com/jordandelbar/newt/commit/31c989704a2f035175b036ead8fad74d4e3905c7))
* keep onnxruntime tf32 default on cuda ([#94](https://github.com/jordandelbar/newt/issues/94)) ([6747b5a](https://github.com/jordandelbar/newt/commit/6747b5a09ac55f43148b15739a8df4a42d6f1341))
* keep two tensorrt batches in flight per instance ([#6](https://github.com/jordandelbar/newt/issues/6)) ([30e47df](https://github.com/jordandelbar/newt/commit/30e47df6e26e36396eb07b81d1551eb15defb4ea))
* one compute stream per tensorrt instance and fat lto ([#7](https://github.com/jordandelbar/newt/issues/7)) ([0b03dcc](https://github.com/jordandelbar/newt/commit/0b03dcce1e674501de8b155683c88de2609da33a))


### Refactor

* add a new datatype for tensor ([#47](https://github.com/jordandelbar/newt/issues/47)) ([2aa31c5](https://github.com/jordandelbar/newt/commit/2aa31c56c7c08717e3e189eece686551622bee73))
* import paths instead of writing them out ([#90](https://github.com/jordandelbar/newt/issues/90)) ([3a65749](https://github.com/jordandelbar/newt/commit/3a65749c470d62dade2b8c968c97517c37442424))
* move from_f32s test helper to test_util ([e0b4328](https://github.com/jordandelbar/newt/commit/e0b4328bedbdd8d1e20dff6411053800ae95b09b))
* one input validation path for http and grpc ([#71](https://github.com/jordandelbar/newt/issues/71)) ([226bec3](https://github.com/jordandelbar/newt/commit/226bec360ccc55e3b795cc8f55bab6a73666fca9))
* rename kserve to http ([d8f5c7b](https://github.com/jordandelbar/newt/commit/d8f5c7b7a1d18a3052575b78bc5d13a19087f00e))
* rename skipped jobs and the job request span ([#87](https://github.com/jordandelbar/newt/issues/87)) ([5c9cf6f](https://github.com/jordandelbar/newt/commit/5c9cf6f1e30dbcc39efa602cf92234d55b8d8ac5))
* resolve the model config once at load ([#89](https://github.com/jordandelbar/newt/issues/89)) ([6f21da6](https://github.com/jordandelbar/newt/commit/6f21da668eb885fc4f17c6911cd849181554a2b4))
* shape types for declared and request shapes ([#64](https://github.com/jordandelbar/newt/issues/64)) ([eb2e271](https://github.com/jordandelbar/newt/commit/eb2e2712aab117a4036f5291a84420fcccfa185c))
* tidy the module layout ([#88](https://github.com/jordandelbar/newt/issues/88)) ([b721c73](https://github.com/jordandelbar/newt/commit/b721c739f34976b8f5cf4621051a79807951973e))
* use triton grpc service proto ([#78](https://github.com/jordandelbar/newt/issues/78)) ([daeaff8](https://github.com/jordandelbar/newt/commit/daeaff8ad6459f34fac59154993e31c37cad01fd))
