#pragma once

#include "../tensor/tensor.h"

struct QKV {
    Tensor Q;
    Tensor K;
    Tensor V;
};

QKV qkv_projection(
    const Tensor& X,
    const Tensor& W_Q,
    const Tensor& W_K,
    const Tensor& W_V
);

Tensor attention_scores(
    const Tensor& Q,
    Tensor K
);

void causal_mask(
    Tensor& scores
);

void softmax_rows(
    Tensor& scores
);

Tensor scaled_dot_product_attention(
    const Tensor& Q,
    const Tensor& K,
    const Tensor& V
);

Tensor split_heads(
    const Tensor& heads,
    size_t num_heads
);

Tensor extract_heads(
    const Tensor& X,
    size_t head_index
);
