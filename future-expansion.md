# Future Expansion - CAI

CAI is a minimal C inference runtime for TensorFlow models.

## Phase 1 - Better runtime
- Add batch inference support.
- Add memory pooling and tensor reuse.

## Phase 2 - Model zoo
- Support multiple model formats: ONNX, TFLite, GGML.
- Provide model conversion examples.

## Phase 3 - Server
- Wrap the runtime in a FastCGI or HTTP server.
- Add grpc endpoints for low-latency model serving.

## Phase 4 - Embedded
- Port to bare-metal ARM and ESP32 boards.
- Quantize models for edge devices.
