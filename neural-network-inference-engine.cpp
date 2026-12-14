
#include <vector>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <algorithm>
#define MATMUL_NO_BENCHMARK_MAIN
#include "matmul.cpp"
#undef MATMUL_NO_BENCHMARK_MAIN

struct Tensor {
    std::vector<float> data;
    std::vector<size_t> shape;
    std::vector<size_t> strides;

    friend Tensor matmul(const Tensor& A, const Tensor& B);
    friend Tensor add_bias(const Tensor& X,const Tensor& bias);

    explicit Tensor(
        const std::vector<size_t>& dimensions
    ) {
        // TODO 1: Store dimensions in shape.
        shape = dimensions;


        // TODO 2: Calculate the total number
        // of elements and allocate data.
        size_t totalNum = 1;
        for (auto dim : shape){
            totalNum *= dim;
        }

        data.resize(totalNum);

        // TODO 3: Calculate contiguous strides
        // by working backward through shape.

        strides.resize(shape.size());
        size_t stride = 1;
        for (size_t i = shape.size(); i > 0; i--){
            size_t axis = i - 1;
            strides[axis] = stride;
            stride *= shape[axis];
        }

    }

    size_t offset(
        const std::vector<size_t>& indices
    ) const {
        if (indices.size() != shape.size()) {
            throw std::invalid_argument("Tensor index count must match rank");
        }

        size_t index = 0;
        for (size_t i = 0; i < indices.size(); ++i) {
            if (indices[i] >= shape[i]) {
                throw std::out_of_range("Tensor index exceeds dimension bounds");
            }
            index += indices[i] * strides[i];
        }

        return index;
    }

    void reshape(
        const std::vector<size_t>& new_shape
    ) {
        // TODO 1:
        // Calculate the product of new_shape.


        size_t totalEl = 1;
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
        
        size_t stride = 1;
        strides.resize(shape.size());
        for (size_t i = shape.size(); i > 0; i--){
            size_t axis = i - 1;
            strides[axis] = stride;
            stride *= shape[axis];
        }
    }


    const float& at(
        const std::vector<size_t>& indices
    ) const {
        return data[offset(indices)];
    }

    float& at(const std::vector<size_t>& indices){
        return const_cast<float&>(static_cast<const Tensor&>(*this).at(indices));
    }


    Tensor add(
        const Tensor& A,
        const Tensor& B
    ) {
        // TODO 1:
        // Verify A.shape == B.shape.
        // Throw std::invalid_argument if not.
        if (A.shape.size() != B.shape.size()){
            throw std::invalid_argument("Shape sizes are not equal");
        }

        for (size_t i = 0; i < A.shape.size(); i++){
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


    Tensor relu(const Tensor& X) {
        // TODO 1:
        // Create an output tensor with the same shape as X.
        Tensor C(X.shape);
        C.strides = X.strides;

        // TODO 2:
        // Iterate over every element of X.
        for (size_t i = 0; i < X.data.size(); i++){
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

    bool is_contigous() const{
        if (data.empty())
            return true;

        size_t expectedStride = 1;

        for (size_t i = strides.size(); i > 0; i--){
            size_t axis = i - 1;
            if (shape[axis] != 1 && strides[axis] != expectedStride){
                return false;
            }
            expectedStride *= shape[axis];
        }
        return true;
    }

    Tensor contiguous() const{
        if (is_contigous())
            return *this;
        Tensor X(shape);
        vector<size_t> indices(shape.size());


        for (size_t i = 0; i < data.size(); i++){
            for (size_t j = 0; j < shape.size(); j++){
                indices[j] = (i / strides[j]) % shape[j];
            }

            X.at(indices) = data[i];
        }

        return X;
    }

private:
    Tensor(std::vector<float> values, size_t rows, size_t columns)
        : data(std::move(values)), shape{rows, columns}, strides{columns, 1} {}
};

Tensor matmul(
        const Tensor& A,
        const Tensor& B
    ) {

        if (A.shape.size() != 2 || B.shape.size() != 2) {
            throw std::invalid_argument("Tensor shapes are not size 2");
        }
        if (A.shape[1] != B.shape[0]) {
            throw std::invalid_argument("Tensor shapes dont have the same K");
        }

        const Tensor A_contiguous = A.contiguous();
        const Tensor B_contiguous = B.contiguous();
        const size_t aM = A.shape[0];
        const size_t aK = A.shape[1];
        const size_t bN = B.shape[1];
        return Tensor(::matmul_multirow(A_contiguous.data, B_contiguous.data, aM, aK, bN, 4), aM, bN);
    }

Tensor add_bias(
        const Tensor& X,
        const Tensor& bias
    ) {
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

        for (size_t r = 0; r < C.shape[0]; r++){
            for (size_t c = 0; c < C.shape[1]; c++){
                size_t cIndex = C.offset({r,c});
                size_t xIndex = X.offset({r,c});
                size_t biasIndex = bias.offset({c});
                C.data[cIndex] = X.data[xIndex] + bias.data[biasIndex];
            }
        }

        return C;

        // TODO 6:
        // Return the output tensor.
    }

// token_ids by weights[1]
Tensor embedding(
    const Tensor& weights,
    const std::vector<size_t>& token_ids
) { 
    if (weights.shape.size() != 2){
        throw std::invalid_argument("weights not size 2 for embedding");
    }
    std::vector<size_t> embeddingDimensions;
    embeddingDimensions.push_back(token_ids.size());
    embeddingDimensions.push_back(weights.shape[1]);

    Tensor embedded(embeddingDimensions);
    for (size_t i = 0; i < token_ids.size(); i++){
        size_t index = token_ids[i];
        for (size_t j = 0; j < weights.shape[1]; j++){
            embedded.at({i,j}) = weights.at({index, j});
        }
    }

    return embedded;
}

Tensor physicalTranspose(const Tensor& X, size_t firstLayerIndex, size_t secondLayerIndex){
    // flip the layers shape
    // calculate the new stride

    // phsically change underlying data position accordingly 
    // shape: 6,3,4 -> stride: 12,4,1
    // shape: 3,6,4 -> stride: 24,4,1

    // we can use the stride to figure out the new index location
    // we can go over the X tensor with as many loops as shape dimensions then we can just update to the new locaiton (using new stride)
    // but how would i make amount of loops depend on shape.size() 

    std::vector<size_t> underlyingShape = X.shape;
    swap(underlyingShape[firstLayerIndex], underlyingShape[secondLayerIndex]);
    Tensor Y(underlyingShape);

    vector<size_t> currentValues;
    currentValues.resize(underlyingShape.size());
    vector<size_t> newIndex = currentValues;

    for (size_t i = 0; i < X.data.size(); i++){
        const float& data = X.data[i];

        // get the old index
        for (size_t j = 0; j < newIndex.size(); j++){
            newIndex[j] = (i / X.strides[j]) % X.shape[j];
        }
        swap(newIndex[firstLayerIndex], newIndex[secondLayerIndex]);
        // data inserted at new location
        Y.at(newIndex) = data;
    }

    return Y;

}

void logicalTranspose(Tensor& X, size_t firstLayerIndex, size_t secondLayerIndex){

    swap(X.shape[firstLayerIndex], X.shape[secondLayerIndex]);
    swap(X.strides[firstLayerIndex], X.strides[secondLayerIndex]);
}


class Linear{
public:
    Linear(size_t in_features, size_t out_features) : 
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
    MLP(size_t in_features, size_t hidden_features, size_t out_features) : 
        fc1(in_features, hidden_features), fc2(hidden_features, out_features)
        {}

    Tensor forward(Tensor& X){

        Tensor afterFc1 = fc1.forward(X);
        Tensor afterRelu = afterFc1.relu(afterFc1);
        Tensor afterFc2 = fc2.forward(afterRelu);

        return afterFc2;
        
    }

};
