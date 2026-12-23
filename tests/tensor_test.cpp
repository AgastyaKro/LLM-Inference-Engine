#include <algorithm>
#include <cmath>
#include <exception>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

#include "../src/model/attention.h"
#include "../src/model/embedding.h"
#include "../src/tensor/matmul.h"
#include "../src/tensor/tensor.h"

namespace {
int failures = 0;

void check(bool passed, const std::string& message) {
    if (!passed) {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}

void checkInvalidOffset(const Tensor& tensor, const std::vector<size_t>& indices,
                        const char* message) {
    try {
        tensor.offset(indices);
    } catch (const std::exception&) {
        return;
    }
    check(false, message);
}

Tensor makeTensor(const std::vector<size_t>& shape, const std::vector<float>& values) {
    Tensor tensor(shape);
    tensor.data = values;
    return tensor;
}

void checkTensorValues(const Tensor& tensor, const std::vector<size_t>& shape,
                       const std::vector<float>& expected, const std::string& name,
                       float tolerance = 0.0f) {
    check(tensor.shape == shape, name + " shape");
    check(tensor.data.size() == expected.size(), name + " element count");
    if (tensor.shape != shape || tensor.data.size() != expected.size()) {
        return;
    }

    std::vector<size_t> indices(shape.size());
    std::vector<float> values;
    for (size_t flat = 0; flat < expected.size(); ++flat) {
        size_t remaining = flat;
        for (size_t axis = shape.size(); axis > 0; --axis) {
            indices[axis - 1] = remaining % shape[axis - 1];
            remaining /= shape[axis - 1];
        }
        values.push_back(tensor.data.at(tensor.offset(indices)));
    }
    check(std::equal(values.begin(), values.end(), expected.begin(),
                     [tolerance](float value, float reference) {
                         return value == reference || std::abs(value - reference) <= tolerance;
                     }), name + " values in logical order");
}

// Expected shapes and logical values were checked with PyTorch float32 tensors.
void checkContiguity(const Tensor& input, const Tensor& transposed) {
    check(input.is_contigous(), "row-major matrix is contiguous");
    check(!transposed.is_contigous(), "transposed matrix is non-contiguous");

    Tensor singleton = input;
    singleton.reshape({2, 1, 3});
    logicalTranspose(singleton, 0, 1);
    check(singleton.strides == std::vector<size_t>{3, 3, 1}, "singleton transpose strides");
    check(singleton.is_contigous(), "ignore the stride of a size-one dimension");

    Tensor rankThreeTranspose = input;
    rankThreeTranspose.reshape({2, 1, 3});
    logicalTranspose(rankThreeTranspose, 0, 2);
    check(!rankThreeTranspose.is_contigous(), "rank-three transpose is non-contiguous");

    Tensor empty({2, 0, 4});
    logicalTranspose(empty, 0, 2);
    check(empty.is_contigous(), "empty tensor stays contiguous after transpose");

    const Tensor copied = input.contiguous();
    check(copied.strides == std::vector<size_t>{3, 1}, "contiguous copy strides");
    checkTensorValues(copied, {2, 3}, {-1, 2, 0, 4, -5, 6}, "contiguous copy");

    const Tensor materialized = transposed.contiguous();
    check(materialized.strides == std::vector<size_t>{2, 1}, "materialized matrix strides");
    checkTensorValues(materialized, {3, 2}, {-1, 4, 2, -5, 0, 6}, "materialized matrix");
    check(transposed.strides == std::vector<size_t>{1, 3}, "preserve source strides after contiguous()");
    check(transposed.data == input.data, "preserve source storage order after contiguous()");

    const Tensor materializedRankThree = rankThreeTranspose.contiguous();
    check(materializedRankThree.strides == std::vector<size_t>{2, 2, 1},
          "materialized rank-three tensor strides");
    checkTensorValues(materializedRankThree, {3, 1, 2}, {-1, 4, 2, -5, 0, 6},
                      "materialized rank-three tensor");
}

void checkReshape() {
    Tensor tensor({2, 3});
    const std::vector<float> values{1, 2, 3, 4, 5, 6};
    std::copy(values.begin(), values.end(), tensor.data.begin());
    const float* const storage = tensor.data.data();

    tensor.reshape({3, 2});
    check(tensor.shape == std::vector<size_t>{3, 2}, "update the shape at the same rank");
    check(tensor.strides == std::vector<size_t>{2, 1}, "recompute strides at the same rank");
    check(tensor.at({1, 0}) == 3.0f, "index values in row-major order after reshape");
    check(tensor.data.data() == storage, "keep storage when rank stays the same");

    tensor.reshape({1, 2, 3});
    check(tensor.shape == std::vector<size_t>{1, 2, 3}, "grow the shape to rank three");
    check(tensor.strides == std::vector<size_t>{6, 3, 1}, "grow strides to rank three");
    check(tensor.at({0, 1, 0}) == 4.0f, "index values after growing rank");
    check(tensor.data.data() == storage, "keep storage when growing rank");

    tensor.reshape({6});
    check(tensor.shape == std::vector<size_t>{6}, "flatten the shape to rank one");
    check(tensor.strides == std::vector<size_t>{1}, "shrink strides to rank one");
    check(tensor.at({5}) == 6.0f, "index values after shrinking rank");
    check(tensor.data == values, "preserve every value in flat order");
    check(tensor.data.data() == storage, "keep storage when shrinking rank");

    try {
        tensor.reshape({4, 2});
        check(false, "reshape with a different element count should throw std::invalid_argument");
    } catch (const std::invalid_argument&) {
        check(tensor.shape == std::vector<size_t>{6}, "preserve shape after rejected reshape");
        check(tensor.strides == std::vector<size_t>{1}, "preserve strides after rejected reshape");
        check(tensor.data == values, "preserve values after rejected reshape");
        check(tensor.data.data() == storage, "keep storage after rejected reshape");
    }
}

void checkTransposedReshape(Tensor transposed) {
    try {
        transposed.reshape({4, 2});
        check(false, "reshape a transposed matrix to an invalid size should throw");
    } catch (const std::invalid_argument&) {
        check(transposed.strides == std::vector<size_t>{1, 3},
              "preserve transposed strides after rejected reshape");
        checkTensorValues(transposed, {3, 2}, {-1, 4, 2, -5, 0, 6}, "rejected transposed reshape");
    }

    transposed.reshape({2, 3});
    check(transposed.strides == std::vector<size_t>{3, 1}, "reshaped transpose strides");
    checkTensorValues(transposed, {2, 3}, {-1, 4, 2, -5, 0, 6}, "reshaped transpose");
}

void checkMatmul() {
    const Tensor left = makeTensor({2, 3}, {1, 2, 3, 4, 5, 6});
    const Tensor right = makeTensor({3, 2}, {7, 8, 9, 10, 11, 12});
    Tensor transposedLeft = makeTensor({3, 2}, {1, 4, 2, 5, 3, 6});
    Tensor transposedRight = makeTensor({2, 3}, {7, 9, 11, 8, 10, 12});
    logicalTranspose(transposedLeft, 0, 1);
    logicalTranspose(transposedRight, 0, 1);

    const std::vector<float> expected{58, 64, 139, 154};
    checkTensorValues(matmul(left, right), {2, 2}, expected, "matmul with contiguous operands");
    checkTensorValues(matmul(transposedLeft, right), {2, 2}, expected, "matmul with transposed left operand");
    checkTensorValues(matmul(left, transposedRight), {2, 2}, expected, "matmul with transposed right operand");
    checkTensorValues(matmul(transposedLeft, transposedRight), {2, 2}, expected,
                      "matmul with both operands transposed");
}

void checkQkvProjection() {
    const Tensor input = makeTensor({2, 3}, {1, -2, 3, 4, 0, -1});
    const Tensor queryWeights = makeTensor({3, 2}, {1, 0, 0, 1, 1, -1});
    const Tensor keyWeights = makeTensor({3, 2}, {2, -1, -1, 0, 0, 1});
    const Tensor valueWeights = makeTensor({3, 2}, {0, 2, 1, -1, -1, 2});

    const QKV projected = qkv_projection(input, queryWeights, keyWeights, valueWeights);
    checkTensorValues(projected.Q, {2, 2}, {4, -5, 3, 1}, "query projection");
    checkTensorValues(projected.K, {2, 2}, {4, 2, 8, -5}, "key projection");
    checkTensorValues(projected.V, {2, 2}, {-5, 10, 1, 6}, "value projection");

    Tensor transposedValueWeights = makeTensor({2, 3}, {0, 1, -1, 2, -1, 2});
    logicalTranspose(transposedValueWeights, 0, 1);
    const QKV mixedLayouts = qkv_projection(input, queryWeights, keyWeights, transposedValueWeights);
    checkTensorValues(mixedLayouts.V, {2, 2}, {-5, 10, 1, 6}, "projection with transposed value weights");
}

void checkSingleHeadAttention() {
    constexpr float tolerance = 1e-5f;
    const float masked = -std::numeric_limits<float>::infinity();
    const Tensor embeddingWeights = makeTensor({4, 3}, {0, 1, 1, -1, 2, 0, 1, 0, 1, 1, 1, 0});
    const Tensor queryWeights = makeTensor({3, 2}, {1, 0, 0, 1, 1, -1});
    const Tensor keyWeights = makeTensor({3, 2}, {0, 2, 1, 0, -1, 1});
    const Tensor valueWeights = makeTensor({3, 3}, {1, 0, 2, 0, -1, 0, 0, 1, 1});

    const Tensor input = embedding(embeddingWeights, {2, 0, 3});
    checkTensorValues(input, {3, 3}, {1, 0, 1, 0, 1, 1, 1, 1, 0}, "attention input embeddings");

    const QKV projected = qkv_projection(input, queryWeights, keyWeights, valueWeights);
    checkTensorValues(projected.Q, {3, 2}, {2, -1, 1, 0, 1, 1}, "attention queries");
    checkTensorValues(projected.K, {3, 2}, {-1, 3, 0, 1, 1, 2}, "attention keys");
    checkTensorValues(projected.V, {3, 3}, {1, 1, 3, 0, 0, 1, 1, -1, 2}, "attention values");

    // Float32 reference values from PyTorch, including scaled_dot_product_attention with is_causal=True.
    Tensor scores = attention_scores(projected.Q, projected.K);
    checkTensorValues(scores, {3, 3}, {-3.5355339f, -0.7071068f, 0.0f,
                                       -0.7071068f, 0.0f, 0.7071068f,
                                       1.4142135f, 0.7071068f, 2.1213205f},
                      "scaled attention scores", tolerance);

    causal_mask(scores);
    checkTensorValues(scores, {3, 3}, {-3.5355339f, masked, masked,
                                       -0.7071068f, 0.0f, masked,
                                       1.4142135f, 0.7071068f, 2.1213205f},
                      "causal attention scores", tolerance);

    softmax_rows(scores);
    checkTensorValues(scores, {3, 3}, {1.0f, 0.0f, 0.0f,
                                       0.3302385f, 0.6697615f, 0.0f,
                                       0.2839954f, 0.1400292f, 0.5759754f},
                      "attention probabilities", tolerance);
    check(scores.at({0, 1}) == 0.0f && scores.at({0, 2}) == 0.0f && scores.at({1, 2}) == 0.0f,
          "future tokens have exactly zero attention probability");

    const Tensor output = scaled_dot_product_attention(projected.Q, projected.K, projected.V);
    checkTensorValues(output, {3, 3}, {1.0f, 1.0f, 3.0f,
                                       0.3302384f, 0.3302384f, 1.6604768f,
                                       0.8599707f, -0.2919800f, 2.1439662f},
                      "end-to-end causal single-head attention", tolerance);

    const Tensor prefix = embedding(embeddingWeights, {2, 0});
    const QKV prefixQkv = qkv_projection(prefix, queryWeights, keyWeights, valueWeights);
    const Tensor prefixOutput = scaled_dot_product_attention(prefixQkv.Q, prefixQkv.K, prefixQkv.V);
    checkTensorValues(prefixOutput, {2, 3}, {1.0f, 1.0f, 3.0f,
                                             0.3302384f, 0.3302384f, 1.6604768f},
                      "adding a future token preserves earlier attention outputs", tolerance);

    const Tensor firstToken = embedding(embeddingWeights, {2});
    const QKV firstQkv = qkv_projection(firstToken, queryWeights, keyWeights, valueWeights);
    checkTensorValues(scaled_dot_product_attention(firstQkv.Q, firstQkv.K, firstQkv.V),
                      {1, 3}, {1, 1, 3}, "single-token attention returns its projected value");

    try {
        scaled_dot_product_attention(projected.Q, prefixQkv.K, prefixQkv.V);
        check(false, "causal attention rejects different query and key token counts");
    } catch (const std::invalid_argument&) {
        // Causal self-attention requires matching sequence lengths.
    }
}

void checkStableSoftmax() {
    Tensor scores = makeTensor({2, 3}, {1000, 1001, 1002, -1000, -1001, -1002});
    softmax_rows(scores);
    checkTensorValues(scores, {2, 3}, {0.0900306f, 0.2447285f, 0.6652409f,
                                       0.6652409f, 0.2447285f, 0.0900306f},
                      "softmax with very large positive and negative logits", 1e-5f);
}

void checkAdd(const Tensor& transposed) {
    Tensor left = makeTensor({3, 2}, {-1, 4, 2, -5, 0, 6});
    const Tensor right = makeTensor({3, 2}, {10, 20, 30, 40, 50, 60});
    Tensor transposedRight = makeTensor({2, 3}, {10, 30, 50, 20, 40, 60});
    logicalTranspose(transposedRight, 0, 1);

    const std::vector<float> expected{9, 24, 32, 35, 50, 66};
    checkTensorValues(left.add(left, right), {3, 2}, expected, "add with contiguous operands");
    checkTensorValues(left.add(transposed, right), {3, 2}, expected, "add with transposed left operand");
    checkTensorValues(left.add(left, transposedRight), {3, 2}, expected, "add with transposed right operand");
    checkTensorValues(left.add(transposed, transposedRight), {3, 2}, expected,
                      "add with both operands transposed");
}

void checkRelu(Tensor input, const Tensor& transposed) {
    const Tensor contiguousResult = input.relu(input);
    check(contiguousResult.strides == std::vector<size_t>{3, 1}, "ReLU preserves contiguous strides");
    checkTensorValues(contiguousResult, {2, 3}, {0, 2, 0, 4, 0, 6}, "contiguous ReLU");

    const Tensor transposedResult = input.relu(transposed);
    check(transposedResult.strides == std::vector<size_t>{1, 3}, "ReLU preserves transposed strides");
    checkTensorValues(transposedResult, {3, 2}, {0, 4, 2, 0, 0, 6}, "transposed ReLU");
    checkTensorValues(transposed, {3, 2}, {-1, 4, 2, -5, 0, 6}, "ReLU leaves input values intact");
}
}

int main() {
    Tensor tensor({2, 3, 4});
    check(tensor.shape == std::vector<size_t>{2, 3, 4}, "store the 3D shape");
    check(tensor.strides == std::vector<size_t>{12, 4, 1}, "compute 3D strides");
    check(tensor.data.size() == 24, "allocate 24 floats");
    check(std::all_of(tensor.data.begin(), tensor.data.end(),
                      [](float value) { return value == 0.0f; }),
          "initialize data to zero");
    const size_t offset = tensor.offset({1, 2, 3});
    check(offset == 23, "map {1, 2, 3} to offset 23");
    if (offset == 23 && offset < tensor.data.size()) {
        tensor.at({1, 2, 3}) = 42.0f;
        check(tensor.data[23] == 42.0f, "write to data[23] through at()");
    }

    Tensor vector({4});
    check(vector.strides == std::vector<size_t>{1}, "compute the 1D stride");
    check(vector.data.size() == 4, "allocate four floats for a 1D tensor");
    check(vector.offset({3}) == 3, "map {3} to offset 3");

    Tensor empty({2, 0, 4});
    check(empty.data.empty(), "allocate no floats for a zero-sized dimension");
    check(empty.strides == std::vector<size_t>{0, 4, 1}, "compute strides with a zero-sized dimension");

    checkInvalidOffset(tensor, {1, 2}, "wrong index count should throw");
    checkInvalidOffset(tensor, {0, 3, 0}, "index equal to a dimension size should throw");
    checkInvalidOffset(empty, {0, 0, 0}, "index into a zero-sized dimension should throw");

    checkReshape();

    const Tensor input = makeTensor({2, 3}, {-1, 2, 0, 4, -5, 6});
    Tensor transposed = input;
    logicalTranspose(transposed, 0, 1);
    checkContiguity(input, transposed);
    checkTransposedReshape(transposed);
    checkMatmul();
    checkQkvProjection();
    checkSingleHeadAttention();
    checkStableSoftmax();
    checkAdd(transposed);
    checkRelu(input, transposed);

    if (failures != 0) {
        std::cerr << failures << " tensor checks failed.\n";
        return 1;
    }
    std::cout << "All tensor checks passed.\n";
    return 0;
}
