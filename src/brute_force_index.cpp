#include "vectorforge/brute_force_index.hpp"

#include <algorithm>
#include <queue>
#include <stdexcept>

namespace vectorforge {

namespace {

struct Candidate {
    float distance;     // Smaller is always better.
    std::uint64_t id;
    std::size_t index;
};

// Orders better candidates before worse candidates so std::priority_queue keeps
// the worst candidate of the current Top-K at top().
struct Compare {
    bool operator()(const Candidate& a, const Candidate& b) const noexcept {
        if (a.distance != b.distance) {
            return a.distance < b.distance;
        }
        return a.id < b.id;
    }
};

} // namespace

BruteForceIndex::BruteForceIndex(const VectorStorage& store) : Store(store) {}

std::vector<SearchResult> BruteForceIndex::search(const std::vector<float>& query,
                                                  std::size_t k,
                                                  Metric metric) const {
    const std::size_t dimensions = Store.dimension();
    if (query.size() != dimensions) {
        throw std::invalid_argument("Query dimension mismatch");
    }

    const std::size_t count = Store.size();
    if (k == 0 || count == 0) {
        return {};
    }

    const std::size_t effective_k = std::min(k, count);
    const float* query_ptr = query.data();
    const float* raw_data = Store.raw_data();

    Compare is_better;
    std::priority_queue<Candidate, std::vector<Candidate>, Compare> max_heap(is_better);

    for (std::size_t i = 0; i < count; ++i) {
        const float* vec_ptr = raw_data + (i * dimensions);
        const float dist = compute_distance(query_ptr, vec_ptr, dimensions, metric);
        const std::uint64_t id = Store.id_at(i);
        const Candidate candidate{dist, id, i};

        if (max_heap.size() < effective_k) {
            max_heap.push(candidate);
        } else if (is_better(candidate, max_heap.top())) {
            max_heap.pop();
            max_heap.push(candidate);
        }
    }

    std::vector<SearchResult> results;
    results.reserve(max_heap.size());

    while (!max_heap.empty()) {
        const Candidate top = max_heap.top();
        max_heap.pop();
        const float* vec_ptr = raw_data + (top.index * dimensions);
        results.push_back(SearchResult{
            top.id,
            compute_score(query_ptr, vec_ptr, dimensions, metric)
        });
    }

    // Popping from the max-heap yields worst -> best; reverse to return best -> worst.
    std::reverse(results.begin(), results.end());
    return results;
}

} // namespace vectorforge
