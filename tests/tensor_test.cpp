#include <algorithm>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>

#include "../neural-network-inference-engine.cpp"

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
                       const std::vector<float>& expected, const std::string& name) {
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
    check(values == expected, name + " values in logical order");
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
    checkAdd(transposed);
    checkRelu(input, transposed);

    if (failures != 0) {
        std::cerr << failures << " tensor checks failed.\n";
        return 1;
    }
    std::cout << "All tensor checks passed.\n";
    return 0;
}
