#include "tensor/matmul.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>

namespace {

class Linear{
public:
    Linear(std::size_t in_features, std::size_t out_features) :
        weight({in_features, out_features}),
        bias({out_features})
        {}

    Tensor forward(const Tensor& X) const{
        if (X.shape.size() != 2
        || weight.shape.size() != 2
        || bias.shape.size() != 1
        || X.shape[1] != weight.shape[0]
        || weight.shape[1] != bias.shape[0])
            {
                throw std::invalid_argument("Not valid X tensor shape or Linear layer not appropretly created");
            }

        Tensor C = matmul(X, weight);

        Tensor res = add_bias(std::move(C), bias);

        return res;

    }

    Tensor weight;
    Tensor bias;

private:

};

class MLP{
private:
    Linear fc1;
    Linear fc2;

public:
    MLP(std::size_t in_features, std::size_t hidden_features, std::size_t out_features) :
        fc1(in_features, hidden_features), fc2(hidden_features, out_features)
        {}

    Tensor forward(Tensor& X){

        Tensor afterFc1 = fc1.forward(X);
        Tensor afterRelu = afterFc1.relu(afterFc1);
        Tensor afterFc2 = fc2.forward(afterRelu);

        return afterFc2;

    }

};

Matrix random_matrix(int rows, int cols, int seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    Matrix A(rows * cols);

    for (float& value : A) {
        value = dist(rng);
    }

    return A;
}

float check_correctness(
    const Matrix& expected,
    const Matrix& actual
) {
    if (expected.size() != actual.size()) {
        throw std::runtime_error("Matrix size mismatch");
    }

    float max_error = 0.0f;

    for (std::size_t i = 0; i < expected.size(); i++) {
        max_error = std::max(
            max_error,
            std::abs(expected[i] - actual[i])
        );
    }

    if (max_error > 1e-3f) {
        throw std::runtime_error(
            "Correctness check failed. Max absolute difference: "
            + std::to_string(max_error)
        );
    }

    return max_error;
}

template <typename Func>
double benchmark(Func fn, int iterations = 5) {
    // Warm up before measuring.
    Matrix warmup = fn();

    [[maybe_unused]] volatile float sink = warmup[warmup.size() / 2];

    double total_ms = 0.0;

    for (int iteration = 0; iteration < iterations; iteration++) {
        auto start = std::chrono::steady_clock::now();

        Matrix result = fn();

        auto end = std::chrono::steady_clock::now();

        [[maybe_unused]] volatile float value = result[result.size() / 2];

        total_ms +=
            std::chrono::duration<double, std::milli>(
                end - start
            ).count();
    }

    return total_ms / iterations;
}

void print_result(
    const std::string& name,
    double milliseconds,
    int M, int K, int N
) {
    double flops = 2.0 * M * K * N;
    double gflops = flops / (milliseconds * 1e6);

    std::cout << std::left << std::setw(52) << name
              << std::right << std::setw(12)
              << std::fixed << std::setprecision(3)
              << milliseconds << " ms"
              << std::setw(12) << std::setprecision(2)
              << gflops << " GFLOP/s\n";
}

} // namespace

int main() {
    constexpr int matrix_sizes[] = {512, 1024};
    constexpr int block_sizes[] = {8, 16, 32, 64, 128, 256};
    constexpr int row_counts[] = {2, 4, 8, 16};

    for (int size : matrix_sizes) {
        const Matrix A = random_matrix(size, size, 42);
        const Matrix B = random_matrix(size, size, 123);

        const auto naive = [&]() {
            return matmul_naive(A, B, size, size, size);
        };
        const auto reordered = [&]() {
            return matmul_reordered(A, B, size, size, size);
        };
        const Matrix reference = naive();
        float max_error = check_correctness(reference, reordered());

        std::cout << "\nMatrix size: " << size << " x " << size << '\n';
        print_result("Naive (i-j-k)", benchmark(naive), size, size, size);
        print_result("Reordered (i-k-j)", benchmark(reordered), size, size, size);
        for (int row_count : row_counts) {
            const auto multirow = [&]() {
                return matmul_multirow(A, B, size, size, size, row_count);
            };
            max_error = std::max(max_error, check_correctness(reference, multirow()));
            print_result(
                "Multirow (" + std::to_string(row_count) + "-row B reuse)",
                benchmark(multirow), size, size, size
            );
        }

        for (int block_size : block_sizes) {
            const auto reuse_a_tile = [&]() {
                return matmul_tiled_reuse_a(
                    A, B, size, size, size, block_size
                );
            };
            const auto accumulate_output_tile = [&]() {
                return matmul_tiled_accumulate_output(
                    A, B, size, size, size, block_size
                );
            };

            max_error = std::max({
                max_error,
                check_correctness(reference, reuse_a_tile()),
                check_correctness(reference, accumulate_output_tile())
            });

            const std::string block = std::to_string(block_size);
            print_result(
                "A-tile reuse (tiles i-k-j), block " + block,
                benchmark(reuse_a_tile), size, size, size
            );
            print_result(
                "Output-tile accumulation (tiles i-j-k), block " + block,
                benchmark(accumulate_output_tile), size, size, size
            );
        }

        std::cout << "Max absolute difference vs. naive: "
                  << std::scientific << max_error << '\n';
    }

    return 0;
}
