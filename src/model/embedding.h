#pragma once

#include <cstddef>
#include <vector>

#include "../tensor/tensor.h"

Tensor embedding(const Tensor& weights, const std::vector<std::size_t>& token_ids);
