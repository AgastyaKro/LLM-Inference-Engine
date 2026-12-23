#pragma once

#include <vector>

#include "tensor.h"

using Matrix = std::vector<float>;

Matrix matmul_naive(const Matrix& A, const Matrix& B, int M, int K, int N);
Matrix matmul_reordered(const Matrix& A, const Matrix& B, int M, int K, int N);
Matrix matmul_tiled_reuse_a(const Matrix& A, const Matrix& B, int M, int K, int N, int block_size);
Matrix matmul_tiled_accumulate_output(const Matrix& A, const Matrix& B, int M, int K, int N,
                                      int block_size);
Matrix matmul_multirow(const Matrix& A, const Matrix& B, int M, int K, int N, int row_count);

Tensor matmul(const Tensor& A, const Tensor& B);
