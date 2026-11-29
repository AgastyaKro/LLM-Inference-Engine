#include <algorithm>
#include <exception>
#include <iostream>
#include <stdexcept>

#include "../neural-network-inference-engine.cpp"

namespace {
int failures = 0;

void check(bool passed, const char* message) {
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

    if (failures != 0) {
        std::cerr << failures << " tensor checks failed.\n";
        return 1;
    }
    std::cout << "All tensor checks passed.\n";
    return 0;
}
