#include "vectorforge/metrics.hpp"

#include <algorithm>
#include <cmath>

namespace vectorforge {

float dot_product(const float* a, const float* b, std::size_t dimensions) noexcept {
    float sum = 0.0f;
    for (std::size_t i = 0; i < dimensions; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

float L2_normal(const float* a, std::size_t dimensions) noexcept {
    float sum_sq = 0.0f;
    for (std::size_t i = 0; i < dimensions; ++i) {
        sum_sq += a[i] * a[i];
    }
    return std::sqrt(sum_sq);
}

float L2_distance_squared(const float* a, const float* b, std::size_t dimensions) noexcept {
    float sum_sq = 0.0f;
    for (std::size_t i = 0; i < dimensions; ++i) {
        const float diff = a[i] - b[i];
        sum_sq += diff * diff;
    }
    return sum_sq;
}

float L2_distance(const float* a, const float* b, std::size_t dimensions) noexcept {
    return std::sqrt(std::max(0.0f, L2_distance_squared(a, b, dimensions)));
}

float cosine_similarity(const float* a, const float* b, std::size_t dimensions) noexcept {
    float dot = 0.0f;
    float norm_a_sq = 0.0f;
    float norm_b_sq = 0.0f;

    // Single pass keeps both vectors warm in cache and cuts memory traffic.
    for (std::size_t i = 0; i < dimensions; ++i) {
        const float ai = a[i];
        const float bi = b[i];
        dot += ai * bi;
        norm_a_sq += ai * ai;
        norm_b_sq += bi * bi;
    }

    if (norm_a_sq == 0.0f || norm_b_sq == 0.0f) {
        return 0.0f;
    }

    const float denom = std::sqrt(norm_a_sq) * std::sqrt(norm_b_sq);
    if (denom == 0.0f) {
        return 0.0f;
    }

    // Clamp against tiny floating-point overshoot beyond [-1, 1].
    return std::clamp(dot / denom, -1.0f, 1.0f);
}

void L2_normalize(std::vector<float>& vec) noexcept {
    const float norm = L2_normal(vec.data(), vec.size());
    if (norm == 0.0f) {
        return;
    }
    const float inv_norm = 1.0f / norm;
    for (float& v : vec) {
        v *= inv_norm;
    }
}

float compute_distance(const float* a, const float* b, std::size_t dimensions, Metric metric) noexcept {
    switch (metric) {
        case Metric::L2:
            return L2_distance_squared(a, b, dimensions);
        case Metric::Cosine:
            return 1.0f - cosine_similarity(a, b, dimensions);
        case Metric::DotProduct:
            return -dot_product(a, b, dimensions);
    }
    return 0.0f;
}

float compute_score(const float* a, const float* b, std::size_t dimensions, Metric metric) noexcept {
    switch (metric) {
        case Metric::L2:
            return L2_distance(a, b, dimensions);
        case Metric::Cosine:
            return cosine_similarity(a, b, dimensions);
        case Metric::DotProduct:
            return dot_product(a, b, dimensions);
    }
    return 0.0f;
}

} // namespace vectorforge
