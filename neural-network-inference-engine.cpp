
#include <vector>
#include <cstddef>
#include <stdexcept>
#include <utility>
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
        int totalNum = 1;
        for (auto dim : shape){
            totalNum *= dim;
        }

        data.resize(totalNum);

        // TODO 3: Calculate contiguous strides
        // by working backward through shape.

        strides.resize(shape.size());
        int stride = 1;
        for (int i = shape.size(); i > 0; i--){
            int axis = i - 1;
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

        int totalEl = 1;
        for (auto shape : new_shape){
            totalEl *= shape;
        }

        // TODO 2:
        // Verify it equals data.size().
        // Throw std::invalid_argument otherwise.

        if (totalEl != data.size())
            throw std::invalid_argument("Not a valid shape");

        // TODO 3:
        // Update shape.
        
        shape = new_shape;


        // TODO 4:
        // Recalculate contiguous strides.
        
        int stride = 1;
        strides.resize(shape.size());
        for (int i = shape.size(); i > 0; i--){
            int axis = i - 1;
            strides[axis] = stride;
            stride *= shape[axis];
        }
    }


    float& at(
        const std::vector<size_t>& indices
    ) {
        return data[offset(indices)];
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

        for (int i = 0; i < A.shape.size(); i++){
            if (A.shape[i] != B.shape[i]){
                throw std::invalid_argument("Dimension not equal");
            }
        }

        // TODO 2:
        // Create an output tensor with the same shape.

        Tensor C(A.shape);

        for (std::size_t i = 0; i < A.data.size(); ++i) {
            C.data[i] = A.data[i] + B.data[i];
        }

        // TODO 4:
        // Return the output tensor.

        return C;
    }


    Tensor relu(const Tensor& X) {
        // TODO 1:
        // Create an output tensor with the same shape as X.
        Tensor C(X.shape);

        // TODO 2:
        // Iterate over every element of X.
        for (int i = 0; i < X.data.size(); i++){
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

        const size_t aM = A.shape[0];
        const size_t aK = A.shape[1];
        const size_t bN = B.shape[1];
        return Tensor(::matmul_multirow(A.data, B.data, aM, aK, bN, 4), aM, bN);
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
                int cIndex = C.offset({r,c});
                int xIndex = X.offset({r,c});
                int biasIndex = bias.offset({c});
                C.data[cIndex] = X.data[xIndex] + bias.data[biasIndex];
            }
        }

        return C;

        // TODO 6:
        // Return the output tensor.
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