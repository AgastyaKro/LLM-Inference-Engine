#pragma once

#include <cstddef>
#include <vector>

struct Tensor {
    std::vector<float> data;
    std::vector<std::size_t> shape;
    std::vector<std::size_t> strides;

    explicit Tensor(const std::vector<std::size_t>& dimensions);

    std::size_t offset(const std::vector<std::size_t>& indices) const;
    void reshape(const std::vector<std::size_t>& new_shape);
    const float& at(const std::vector<std::size_t>& indices) const;
    float& at(const std::vector<std::size_t>& indices);

    Tensor add(const Tensor& A, const Tensor& B);
    Tensor relu(const Tensor& X);
    bool is_contigous() const;
    Tensor contiguous() const;

private:
    friend Tensor matmul(const Tensor& A, const Tensor& B);

    Tensor(std::vector<float> values, std::size_t rows, std::size_t columns);
};

Tensor add_bias(const Tensor& X, const Tensor& bias);
Tensor physicalTranspose(const Tensor& X, std::size_t firstLayerIndex, std::size_t secondLayerIndex);
void logicalTranspose(Tensor& X, std::size_t firstLayerIndex, std::size_t secondLayerIndex);
