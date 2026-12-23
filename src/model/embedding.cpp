#include "embedding.h"

#include <stdexcept>

// token_ids by weights[1]
Tensor embedding(
    const Tensor& weights,
    const std::vector<std::size_t>& token_ids
) {
    if (weights.shape.size() != 2){
        throw std::invalid_argument("weights not size 2 for embedding");
    }
    std::vector<std::size_t> embeddingDimensions;
    embeddingDimensions.push_back(token_ids.size());
    embeddingDimensions.push_back(weights.shape[1]);

    Tensor embedded(embeddingDimensions);
    for (std::size_t i = 0; i < token_ids.size(); i++){
        std::size_t index = token_ids[i];
        for (std::size_t j = 0; j < weights.shape[1]; j++){
            embedded.at({i,j}) = weights.at({index, j});
        }
    }

    return embedded;
}
