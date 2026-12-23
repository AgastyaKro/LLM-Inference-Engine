#include "tensor.h"

#include <stdexcept>
#include <utility>

Tensor::Tensor(
    const std::vector<std::size_t>& dimensions
) {
    // TODO 1: Store dimensions in shape.
    shape = dimensions;


    // TODO 2: Calculate the total number
    // of elements and allocate data.
    std::size_t totalNum = 1;
    for (auto dim : shape){
        totalNum *= dim;
    }

    data.resize(totalNum);

    // TODO 3: Calculate contiguous strides
    // by working backward through shape.

    strides.resize(shape.size());
    std::size_t stride = 1;
    for (std::size_t i = shape.size(); i > 0; i--){
        std::size_t axis = i - 1;
        strides[axis] = stride;
        stride *= shape[axis];
    }

}

Tensor::Tensor(std::vector<float> values, std::size_t rows, std::size_t columns)
    : data(std::move(values)), shape{rows, columns}, strides{columns, 1} {}

std::size_t Tensor::offset(
    const std::vector<std::size_t>& indices
) const {
    if (indices.size() != shape.size()) {
        throw std::invalid_argument("Tensor index count must match rank");
    }

    std::size_t index = 0;
    for (std::size_t i = 0; i < indices.size(); ++i) {
        if (indices[i] >= shape[i]) {
            throw std::out_of_range("Tensor index exceeds dimension bounds");
        }
        index += indices[i] * strides[i];
    }

    return index;
}

void Tensor::reshape(
    const std::vector<std::size_t>& new_shape
) {
    // TODO 1:
    // Calculate the product of new_shape.


    std::size_t totalEl = 1;
    for (auto shape : new_shape){
        totalEl *= shape;
    }

    // TODO 2:
    // Verify it equals data.size().
    // Throw std::invalid_argument otherwise.

    if (totalEl != data.size())
        throw std::invalid_argument("Not a valid shape");

    if (!is_contigous()){
        *this = contiguous();
    }

    shape = new_shape;


    // TODO 4:
    // Recalculate contiguous strides.

    std::size_t stride = 1;
    strides.resize(shape.size());
    for (std::size_t i = shape.size(); i > 0; i--){
        std::size_t axis = i - 1;
        strides[axis] = stride;
        stride *= shape[axis];
    }
}

const float& Tensor::at(
    const std::vector<std::size_t>& indices
) const {
    return data[offset(indices)];
}

float& Tensor::at(const std::vector<std::size_t>& indices){
    return const_cast<float&>(static_cast<const Tensor&>(*this).at(indices));
}

Tensor Tensor::add(
    const Tensor& A,
    const Tensor& B
) {
    // TODO 1:
    // Verify A.shape == B.shape.
    // Throw std::invalid_argument if not.
    if (A.shape.size() != B.shape.size()){
        throw std::invalid_argument("Shape sizes are not equal");
    }

    for (std::size_t i = 0; i < A.shape.size(); i++){
        if (A.shape[i] != B.shape[i]){
            throw std::invalid_argument("Dimension not equal");
        }
    }

    // TODO 2:
    // Create an output tensor with the same shape.
    Tensor A_contigious = A.contiguous();
    Tensor B_contigious = B.contiguous();

    Tensor C(A.shape);

    for (std::size_t i = 0; i < A.data.size(); ++i) {
        C.data[i] = A_contigious.data[i] + B_contigious.data[i];
    }

    // TODO 4:
    // Return the output tensor.

    return C;
}

Tensor Tensor::relu(const Tensor& X) {
    // TODO 1:
    // Create an output tensor with the same shape as X.
    Tensor C(X.shape);
    C.strides = X.strides;

    // TODO 2:
    // Iterate over every element of X.
    for (std::size_t i = 0; i < X.data.size(); i++){
        if (X.data[i] <= 0.0f){
            C.data[i] = 0.0;
        }
        else{
            C.data[i] = X.data[i];
        }
    }

    return C;

    // TODO 3:
    // If the element is negative, output 0.
    // Otherwise, preserve the original value.

    // TODO 4:
    // Return the output tensor.
}

bool Tensor::is_contigous() const{
    if (data.empty())
        return true;

    std::size_t expectedStride = 1;

    for (std::size_t i = strides.size(); i > 0; i--){
        std::size_t axis = i - 1;
        if (shape[axis] != 1 && strides[axis] != expectedStride){
            return false;
        }
        expectedStride *= shape[axis];
    }
    return true;
}

Tensor Tensor::contiguous() const{
    if (is_contigous())
        return *this;
    Tensor X(shape);
    std::vector<std::size_t> indices(shape.size());


    for (std::size_t i = 0; i < data.size(); i++){
        for (std::size_t j = 0; j < shape.size(); j++){
            indices[j] = (i / strides[j]) % shape[j];
        }

        X.at(indices) = data[i];
    }

    return X;
}

Tensor add_bias(const Tensor& X, const Tensor& bias) {
    // TODO 1:
    // Verify X is rank 2.

    if (X.shape.size() != 2){
        throw std::invalid_argument("X rank is not 2");
    }

    // TODO 2:
    // Verify bias is rank 1.

    if (bias.shape.size() != 1){
        throw std::invalid_argument("Bias rank is not 1");
    }

    // TODO 3:
    // Verify bias.shape[0] == X.shape[1].

    if (bias.shape[0] != X.shape[1]){
        throw std::invalid_argument("Bias shape at index 0 does not match X shape at index 1");
    }

    // TODO 4:
    // Create an output tensor with X.shape.

    Tensor C{X.shape};

    // TODO 5:
    // For each row and column:
    // output[r, c] = X[r, c] + bias[c]

    for (std::size_t r = 0; r < C.shape[0]; r++){
        for (std::size_t c = 0; c < C.shape[1]; c++){
            std::size_t cIndex = C.offset({r,c});
            std::size_t xIndex = X.offset({r,c});
            std::size_t biasIndex = bias.offset({c});
            C.data[cIndex] = X.data[xIndex] + bias.data[biasIndex];
        }
    }

    return C;

    // TODO 6:
    // Return the output tensor.
}

Tensor physicalTranspose(const Tensor& X, std::size_t firstLayerIndex, std::size_t secondLayerIndex){
    // flip the layers shape
    // calculate the new stride

    // phsically change underlying data position accordingly
    // shape: 6,3,4 -> stride: 12,4,1
    // shape: 3,6,4 -> stride: 24,4,1

    // we can use the stride to figure out the new index location
    // we can go over the X tensor with as many loops as shape dimensions then we can just update to the new locaiton (using new stride)
    // but how would i make amount of loops depend on shape.size()

    std::vector<std::size_t> underlyingShape = X.shape;
    std::swap(underlyingShape[firstLayerIndex], underlyingShape[secondLayerIndex]);
    Tensor Y(underlyingShape);

    std::vector<std::size_t> currentValues;
    currentValues.resize(underlyingShape.size());
    std::vector<std::size_t> newIndex = currentValues;

    for (std::size_t i = 0; i < X.data.size(); i++){
        const float& data = X.data[i];

        // get the old index
        for (std::size_t j = 0; j < newIndex.size(); j++){
            newIndex[j] = (i / X.strides[j]) % X.shape[j];
        }
        std::swap(newIndex[firstLayerIndex], newIndex[secondLayerIndex]);
        // data inserted at new location
        Y.at(newIndex) = data;
    }

    return Y;

}

void logicalTranspose(Tensor& X, std::size_t firstLayerIndex, std::size_t secondLayerIndex){

    std::swap(X.shape[firstLayerIndex], X.shape[secondLayerIndex]);
    std::swap(X.strides[firstLayerIndex], X.strides[secondLayerIndex]);
}
