# Inference-Practice

https://app.notion.com/p/LLM-Inference-Engine-C-CUDA-Project-Specification-42af95b4fcb981e2b5b7f120dac58df9#42af95b4fcb981b78ccac385cd32d4f7

## Build the matmul benchmark

```sh
c++ -std=c++17 -O3 src/main.cpp src/tensor/tensor.cpp src/tensor/matmul.cpp \
    src/model/embedding.cpp src/model/attention.cpp -o /tmp/inference-benchmark
/tmp/inference-benchmark
```

## Run the tensor and single-head attention correctness tests

```sh
c++ -std=c++17 tests/tensor_test.cpp src/tensor/tensor.cpp src/tensor/matmul.cpp \
    src/model/embedding.cpp src/model/attention.cpp -o /tmp/inference-tensor-test
/tmp/inference-tensor-test
```

## Build the transpose benchmark

```sh
c++ -std=c++17 -O3 tests/transpose_benchmark.cpp src/tensor/tensor.cpp \
    -o /tmp/inference-transpose-benchmark
/tmp/inference-transpose-benchmark
```
