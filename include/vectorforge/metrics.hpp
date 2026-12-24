#pragma once

#include <cstddef>
#include <vector>

namespace vectorforge {

enum class Metric {
    L2,
    Cosine,
    DotProduct
};

// Raw similarity / distance primitives operating on contiguous float arrays.
float dot_product(const float* a, const float* b, std::size_t dimensions) noexcept;
float L2_normal(const float* a, std::size_t dimensions) noexcept;
float L2_distance_squared(const float* a, const float* b, std::size_t dimensions) noexcept;
float L2_distance(const float* a, const float* b, std::size_t dimensions) noexcept;

// Returns cosine similarity in [-1, 1]. Returns 0.0f if either vector has zero norm.
float cosine_similarity(const float* a, const float* b, std::size_t dimensions) noexcept;

// Normalizes a vector in-place to unit L2 length. Leaves zero vectors unchanged.
void L2_normalize(std::vector<float>& vec) noexcept;

// Returns a unified "smaller is closer" value for internal Top-K ranking:
//   L2         -> squared Euclidean distance (skips sqrt during scanning)
//   Cosine     -> 1.0f - cosine_similarity
//   DotProduct -> -dot_product
float compute_distance(const float* a, const float* b, std::size_t dimensions, Metric metric) noexcept;

// Returns the human-intuitive metric value reported in SearchResult:
//   L2         -> Euclidean distance (lower is better)
//   Cosine     -> cosine similarity  (higher is better)
//   DotProduct -> dot product        (higher is better)
float compute_score(const float* a, const float* b, std::size_t dimensions, Metric metric) noexcept;

} // namespace vectorforge
