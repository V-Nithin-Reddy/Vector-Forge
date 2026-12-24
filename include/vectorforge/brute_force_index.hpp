#pragma once

#include "vectorforge/metrics.hpp"
#include "vectorforge/vector_storage.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace vectorforge {

struct SearchResult {
    std::uint64_t id;
    float score; // Actual metric value: L2 distance (lower is better), Cosine/Dot (higher is better).
};

// Exact brute-force nearest-neighbour index over a VectorStorage.
// Time complexity per query: O(N * D + N * log K), extra space: O(K).
class BruteForceIndex {
public:
    explicit BruteForceIndex(const VectorStorage& store);

    // Returns up to k nearest neighbours ordered from best match to worst match.
    // Throws std::invalid_argument if query.size() != Store.dimension().
    // Returns an empty vector if k == 0 or the store is empty.
    std::vector<SearchResult> search(const std::vector<float>& query,
                                     std::size_t k,
                                     Metric metric = Metric::L2) const;

private:
    const VectorStorage& Store;
};

} // namespace vectorforge
