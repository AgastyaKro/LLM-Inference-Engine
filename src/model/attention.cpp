#include "attention.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "../tensor/matmul.h"

QKV qkv_projection(
    const Tensor& X,
    const Tensor& W_Q,
    const Tensor& W_K,
    const Tensor& W_V
) {
    // X = amount of embeddings by embedding size
    return QKV{
        matmul(X, W_Q),
        matmul(X, W_K),
        matmul(X, W_V)
    };
}


Tensor attention_scores(
    const Tensor& Q,
    Tensor K
){
    // is it garunteed its always shape == 2?
    if (Q.shape.size() != 2 
    || K.shape.size() != 2 
    || Q.shape[1] != K.shape[1]){
        throw std::invalid_argument("Q and/or K paramters are not correct");
    }

    logicalTranspose(K, 0, 1);

    Tensor res = matmul(Q,K);

    Matrix& data = res.data;
    const float scale = 1.0f/std::sqrt(static_cast<float>(Q.shape[1]));
    for (size_t i = 0; i < data.size(); i++){
        data[i] *= scale;
    }

    return res;
}

void causal_mask(Tensor& scores){
    if (
        scores.shape.size() != 2
        || scores.shape[0] != scores.shape[1]){
        throw std::invalid_argument("scores is the wrong size");
    }

    auto& shape = scores.shape;
    for (size_t i = 0; i < shape[0]; i++){
        for (size_t j = i + 1; j < shape[1]; j++){
            if (i < j){
                scores.at({i, j}) = -std::numeric_limits<float>::infinity();
            }
        }
    }
}

// i think this has to be 2D right?
void softmax_rows(Tensor& scores){
    // find max value
    
    // exponsize_tate and accumulate deniomeneter

    // calculate the new spread for every row (normalize)

    if (scores.shape.size() != 2 
        || scores.shape[1] == 0){
        throw std::invalid_argument("scores is the wrong size");
    }

    auto& shape = scores.shape;
    for (size_t i = 0; i < shape[0]; i++){
        float maxVal = -std::numeric_limits<float>::infinity();
        for (size_t j = 0; j < shape[1]; j++){
            maxVal = std::max(maxVal, scores.at({i, j}));
        }

        if (!std::isfinite(maxVal)) {
            throw std::invalid_argument("Invalid row maximum");
        }

        float den = 0.0;
        for (size_t j = 0; j < shape[1]; j++){
            float& val = scores.at({i, j});
            val = std::exp(val - maxVal);
            den += val;
        }

        for (size_t j = 0; j < shape[1]; j++){
            float& val = scores.at({i, j});
            val /= den;
        }
    }
}


Tensor scaled_dot_product_attention(
    const Tensor& Q,
    const Tensor& K,
    const Tensor& V
) {
    if (Q.shape.size() != 2 || K.shape.size() != 2 || Q.shape[0] != K.shape[0]) {
        throw std::invalid_argument("Causal attention requires rank-two Q and K with matching token counts");
    }

    auto attentionMatrix = attention_scores(Q, K);
    causal_mask(attentionMatrix);
    softmax_rows(attentionMatrix);

    return matmul(attentionMatrix, V);
}


Tensor split_heads(const Tensor& X, size_t num_heads){
    if (X.shape.size() != 2){
        throw std::invalid_argument("X shape size needs to be 2");
    }

    size_t N = X.shape[0];
    size_t D = X.shape[1];

    if (D % num_heads != 0 || num_heads == 0 || D == 0){
        throw std::invalid_argument("num_heads and/or features is not correct");
    }

    size_t head_dim = D / num_heads;

    Tensor result = X;

    result.reshape({N, num_heads, head_dim});
    logicalTranspose(result, 0, 1);

    return result;
}

Tensor extract_heads(const Tensor& X, size_t head_index){
    if (X.shape.size() != 3){
        throw std::invalid_argument("Expected a 3D tensor");
    }

    if (head_index >= X.shape[0]){
        throw std::invalid_argument("head_index out of bounds");
    }

    size_t N = X.shape[1];
    size_t head_dim = X.shape[2];
    
    Tensor result({N, head_dim});

    for (size_t i = 0; i < N; i++){
        for (size_t j = 0; j < head_dim; j++){
            result.at({i, j}) = X.at({head_index, i, j});
        }
    }

    return result;
}