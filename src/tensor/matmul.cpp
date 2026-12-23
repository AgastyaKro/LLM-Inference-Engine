#include "matmul.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

// Matrices are stored in row-major order.
// A: M x K
// B: K x N
// C: M x N

Matrix matmul_naive(
    const Matrix& A,
    const Matrix& B,
    int M, int K, int N
) {
    Matrix C(M * N, 0.0f);

    // TODO: Implement standard matrix multiplication.
    // Loop order: i -> j -> k
    //
    // For each C[i,j], calculate the dot product
    // of row i of A and column j of B.

    for (int r = 0; r < M; r++){
        for (int c = 0; c < N; c++){
            for (int k = 0; k < K; k++){
                C[r * N + c] += A[r * K + k] * B[k * N + c];
            }
        }
    }

    return C;
}

Matrix matmul_reordered(
    const Matrix& A,
    const Matrix& B,
    int M, int K, int N
) {
    Matrix C(M * N, 0.0f);

    // TODO: Implement cache-friendly multiplication.
    // Loop order: i -> k -> j
    //
    // Hint:
    // - Load A[i,k] once.
    // - Iterate across row k of B.
    // - Accumulate results into row i of C.

    for (int r = 0; r < M; r++){
        for (int k = 0; k < K; k++){
            float aVal = A[r * K + k];
            for (int c = 0; c < N; c++){
                C[r * N + c] += aVal * B[k * N + c];
            }
        }
    }

    return C;
}

// Matrices are stored in row-major order.
// A: M x K
// B: K x N
// C: M x N

// Keep the A tile at (i, k) fixed while visiting column tiles j.
Matrix matmul_tiled_reuse_a(
    const Matrix& A,
    const Matrix& B,
    int M, int K, int N,
    int block_size
) {
    Matrix C(M * N, 0.0f);

    // TODO: Implement tiled matrix multiplication.
    //
    // Divide the output into blocks.
    // For each block, accumulate contributions
    // from corresponding blocks of A and B.
    //
    // Use std::min() to handle matrix dimensions
    // that aren't multiples of block_size.


    for (int rS = 0; rS < M; rS += block_size){
        for (int kS = 0; kS < K; kS += block_size){
            for (int cS = 0; cS < N; cS += block_size){

                int rEnd = std::min(rS + block_size, M);
                int kEnd = std::min(kS + block_size, K);
                int cEnd = std::min(cS + block_size, N);

                for (int r = rS; r < rEnd; r++){
                    for (int k = kS; k < kEnd; k++){
                        float aVal = A[r * K + k];

                        for (int c = cS; c < cEnd; c++){
                            C[r * N + c] += aVal * B[k * N + c];
                        }
                    }
                }
            }
        }
    }

    return C;
}

// Matrices are stored in row-major order.
// A: M x K
// B: K x N
// C: M x N
// Accumulate into the output tile at (i, j) across all shared-dimension tiles k.
Matrix matmul_tiled_accumulate_output(
    const Matrix& A,
    const Matrix& B,
    int M, int K, int N,
    int block_size
) {

    Matrix C(M * N, 0.0);
    for (int rS = 0; rS < M; rS += block_size){
        for (int cS = 0; cS < N; cS += block_size){
            for (int kS = 0; kS < K; kS += block_size){

                int rEnd = std::min(rS + block_size, M);
                int kEnd = std::min(kS + block_size, K);
                int cEnd = std::min(cS + block_size, N);

                for (int r = rS; r < rEnd; r++){
                    for (int k = kS; k < kEnd; k++){
                        float aVal = A[r * K + k];
                        for (int c = cS; c < cEnd; c++){
                            C[r * N + c] += aVal * B[k * N + c];
                        }
                    }
                }
            }
        }
    }

    return C;
}

namespace {

template <std::size_t... RowOffsets>
Matrix matmul_multirow_fixed(
    const Matrix& A,
    const Matrix& B,
    int M, int K, int N,
    std::index_sequence<RowOffsets...>
) {
    constexpr int row_count = sizeof...(RowOffsets);
    const int full_rows = M - M % row_count;
    Matrix C(M * N, 0.0f);

    for (int r = 0; r < full_rows; r += row_count) {
        for (int k = 0; k < K; k++) {
            const float a_values[] = {A[(r + RowOffsets) * K + k]...};
            for (int c = 0; c < N; c++) {
                const float b = B[k * N + c];
                // Expand one update per output row while walking columns in order.
                ((C[(r + RowOffsets) * N + c] += a_values[RowOffsets] * b), ...);
            }
        }
    }

    for (int r = full_rows; r < M; r++) {
        for (int k = 0; k < K; k++) {
            const float a = A[r * K + k];
            for (int c = 0; c < N; c++) {
                C[r * N + c] += a * B[k * N + c];
            }
        }
    }

    return C;
}

} // namespace

Matrix matmul_multirow(
    const Matrix& A,
    const Matrix& B,
    int M, int K, int N,
    int row_count
) {


    switch (row_count) {
        case 1:
            return matmul_reordered(A, B, M, K, N);
        case 2:
            return matmul_multirow_fixed(A, B, M, K, N, std::make_index_sequence<2>{});
        case 4:
            return matmul_multirow_fixed(A, B, M, K, N, std::make_index_sequence<4>{});
        case 8:
            return matmul_multirow_fixed(A, B, M, K, N, std::make_index_sequence<8>{});
        case 16:
            return matmul_multirow_fixed(A, B, M, K, N, std::make_index_sequence<16>{});
        default:
            throw std::invalid_argument("Row count must be 1, 2, 4, 8, or 16");
    }
}

Tensor matmul(const Tensor& A, const Tensor& B) {
    if (A.shape.size() != 2 || B.shape.size() != 2) {
        throw std::invalid_argument("Tensor shapes are not size 2");
    }
    if (A.shape[1] != B.shape[0]) {
        throw std::invalid_argument("Tensor shapes dont have the same K");
    }

    const Tensor A_contiguous = A.contiguous();
    const Tensor B_contiguous = B.contiguous();
    const std::size_t aM = A.shape[0];
    const std::size_t aK = A.shape[1];
    const std::size_t bN = B.shape[1];
    return Tensor(::matmul_multirow(A_contiguous.data, B_contiguous.data, aM, aK, bN, 4), aM, bN);
}
