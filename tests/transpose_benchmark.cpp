#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "../neural-network-inference-engine.cpp"

namespace {
using Clock = std::chrono::steady_clock;
constexpr size_t trials = 7;
constexpr size_t swaps_per_trial = 500000;

std::string dimensions(const std::vector<size_t>& shape) {
    std::string result = std::to_string(shape.front());
    for (size_t axis = 1; axis < shape.size(); ++axis) {
        result += "x" + std::to_string(shape[axis]);
    }
    return result;
}

Tensor initialized(const std::vector<size_t>& shape) {
    Tensor input(shape);
    for (size_t i = 0; i < input.data.size(); ++i) {
        input.data[i] = static_cast<float>(i % 251);
    }
    return input;
}

void check_transposes(const Tensor& input, size_t first, size_t second) {
    auto expected_shape = input.shape;
    auto expected_strides = input.strides;
    std::swap(expected_shape[first], expected_shape[second]);
    std::swap(expected_strides[first], expected_strides[second]);
    const Tensor expected(expected_shape);

    Tensor logical = input;
    const auto* storage = logical.data.data();
    logicalTranspose(logical, first, second);
    const Tensor physical = physicalTranspose(input, first, second);
    if (logical.shape != expected_shape || logical.strides != expected_strides ||
        logical.data != input.data || logical.data.data() != storage ||
        physical.shape != expected.shape || physical.strides != expected.strides ||
        physical.data.size() != input.data.size()) {
        throw std::runtime_error("Transpose metadata mismatch for " + dimensions(input.shape));
    }

    std::vector<size_t> indices(input.shape.size());
    for (size_t flat = 0; flat < physical.data.size(); ++flat) {
        size_t remaining = flat;
        for (size_t axis = indices.size(); axis > 0; --axis) {
            indices[axis - 1] = remaining % expected_shape[axis - 1];
            remaining /= expected_shape[axis - 1];
        }
        std::swap(indices[first], indices[second]);
        const float value = input.at(indices);
        std::swap(indices[first], indices[second]);
        if (physical.data[flat] != value || logical.at(indices) != value) {
            throw std::runtime_error("Transpose value mismatch for " + dimensions(input.shape));
        }
    }
}

void check_correctness() {
    const std::vector<std::vector<size_t>> shapes{
        {1}, {7}, {1, 7}, {7, 1}, {2, 3}, {3, 2}, {4, 4},
        {0, 5}, {5, 0}, {2, 0, 3}, {2, 3, 4}, {3, 1, 5},
        {2, 3, 4, 5}, {2, 1, 3, 4, 2}, {2, 3, 1, 2, 3, 2},
        {7, 65}, {65, 7}, {2, 3, 17, 33},
    };
    size_t cases = 0;
    for (const auto& shape : shapes) {
        Tensor input(shape);
        std::iota(input.data.begin(), input.data.end(), 0.0f);
        for (size_t first = 0; first < shape.size(); ++first) {
            for (size_t second = 0; second < shape.size(); ++second) {
                check_transposes(input, first, second);
                ++cases;
            }
        }
    }

    Tensor input = initialized({2, 3});
    const Tensor original = input;
    logicalTranspose(input, 0, 1);
    check_transposes(input, 0, 1);
    const Tensor restored = physicalTranspose(input, 0, 1);
    if (restored.shape != original.shape || restored.data != original.data ||
        restored.strides != original.strides) {
        throw std::runtime_error("Logical then physical transpose failed to restore the 2x3 tensor");
    }
    std::cout << "Correctness: " << cases << " contiguous-input cases and the mixed round trip passed.\n\n";
}

void observe(const void* pointer) {
    // Keep measured memory accesses from being optimized away or moved across the timer.
    asm volatile("" : : "r"(pointer) : "memory");
}

double elapsed_ns(Clock::time_point start) {
    return std::chrono::duration<double, std::nano>(Clock::now() - start).count();
}

double median(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

template <typename Measure>
double measure_median(Measure measure) {
    measure();
    std::vector<double> samples;
    for (size_t trial = 0; trial < trials; ++trial) {
        samples.push_back(measure());
    }
    return median(samples);
}

void benchmark_transposes(Tensor input, size_t first, size_t second, const char* layout) {
    const double physical_ns = measure_median([&] {
        const auto start = Clock::now();
        const Tensor output = physicalTranspose(input, first, second);
        observe(output.data.data());
        return elapsed_ns(start);
    });
    const double logical_ns = measure_median([&] {
        const auto start = Clock::now();
        for (size_t i = 0; i < swaps_per_trial; ++i) {
            logicalTranspose(input, first, second);
            observe(&input);
        }
        return elapsed_ns(start) / swaps_per_trial;
    });
    const double copy_ns = measure_median([&] {
        const auto start = Clock::now();
        const std::vector<float> output(input.data);
        observe(output.data());
        return elapsed_ns(start);
    });

    const double bytes = 2.0 * sizeof(float) * input.data.size();
    const std::string axes = std::to_string(first) + "," + std::to_string(second);
    std::cout << std::left << std::setw(12) << layout << std::setw(15) << dimensions(input.shape)
              << std::setw(8) << axes << std::right << std::fixed
              << std::setprecision(6) << std::setw(14) << physical_ns / 1e6
              << std::setprecision(3) << std::setw(14) << logical_ns
              << std::setprecision(6) << std::setw(14) << copy_ns / 1e6
              << std::setprecision(3) << std::setw(17) << bytes / physical_ns
              << std::setw(14) << bytes / copy_ns << '\n';
}

double scan_rows(const Tensor& input) {
    double sum = 0;
    const size_t rows = input.shape[0];
    const size_t columns = input.shape[1];
    const size_t row_stride = input.strides[0];
    const size_t column_stride = input.strides[1];
    for (size_t row = 0; row < rows; ++row) {
        const auto* row_start = input.data.data() + row * row_stride;
        for (size_t column = 0; column < columns; ++column) {
            sum += row_start[column * column_stride];
        }
    }
    return sum;
}

void benchmark_scans() {
    std::cout << "\nRow-wise scan of the transposed tensor\n"
              << "The scan times exclude the transpose. Both scans use the tensor's strides.\n\n"
              << std::left << std::setw(15) << "Shape" << std::right
              << std::setw(16) << "Logical ms" << std::setw(16) << "Physical ms" << '\n';
    for (size_t side : {1024u, 2048u}) {
        Tensor logical = initialized({side, side});
        const Tensor physical = physicalTranspose(logical, 0, 1);
        logicalTranspose(logical, 0, 1);
        const double expected = scan_rows(logical);
        auto time_scan = [expected](const Tensor& input) {
            observe(input.data.data());
            const auto start = Clock::now();
            const double sum = scan_rows(input);
            observe(&sum);
            const double time = elapsed_ns(start);
            if (sum != expected) {
                throw std::runtime_error("Transposed scan sums differ");
            }
            return time;
        };

        time_scan(physical);
        std::vector<double> logical_samples;
        std::vector<double> physical_samples;
        for (size_t trial = 0; trial < trials; ++trial) {
            if (trial % 2 == 0) {
                logical_samples.push_back(time_scan(logical));
                physical_samples.push_back(time_scan(physical));
            } else {
                physical_samples.push_back(time_scan(physical));
                logical_samples.push_back(time_scan(logical));
            }
        }
        std::cout << std::left << std::setw(15) << dimensions(logical.shape) << std::right
                  << std::setw(16) << median(logical_samples) / 1e6
                  << std::setw(16) << median(physical_samples) / 1e6 << '\n';
    }
}
} // namespace

int main() {
    std::cout << "Tensor transpose benchmark\n\n"
              << "Build: c++ -std=c++17 -O3 tests/transpose_benchmark.cpp -o /tmp/transpose_benchmark\n"
              << "Run: /tmp/transpose_benchmark\n"
              << "Compiler: " << __VERSION__ << "\n\n";
    check_correctness();
    std::cout << "Medians of " << trials << " trials after warmup. Logical timings average "
              << swaps_per_trial << " swaps per trial.\n"
              << "Physical and copy timings include output allocation. Copy duplicates the backing vector.\n"
              << "Effective GB/s counts one FP32 read and one FP32 write per element.\n\n"
              << std::left << std::setw(12) << "Input" << std::setw(15) << "Shape"
              << std::setw(8) << "Axes" << std::right << std::setw(14) << "Physical ms"
              << std::setw(14) << "Logical ns" << std::setw(14) << "Copy ms"
              << std::setw(17) << "Physical GB/s" << std::setw(14) << "Copy GB/s" << '\n';
    for (size_t side : {64u, 128u, 256u, 512u, 1024u, 2048u, 4096u}) {
        benchmark_transposes(initialized({side, side}), 0, 1, "Contiguous");
    }
    benchmark_transposes(initialized({1023, 1023}), 0, 1, "Contiguous");
    benchmark_transposes(initialized({256, 4096}), 0, 1, "Contiguous");
    benchmark_transposes(initialized({4096, 256}), 0, 1, "Contiguous");
    benchmark_transposes(initialized({32, 32, 1024}), 0, 1, "Contiguous");
    benchmark_transposes(initialized({32, 32, 1024}), 0, 2, "Contiguous");
    benchmark_transposes(initialized({32, 32, 1024}), 1, 2, "Contiguous");
    Tensor strided = initialized({256, 4096});
    logicalTranspose(strided, 0, 1);
    benchmark_transposes(std::move(strided), 0, 1, "Strided");
    benchmark_scans();
}
