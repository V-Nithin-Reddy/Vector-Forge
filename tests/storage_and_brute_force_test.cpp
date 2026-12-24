#include "vectorforge/brute_force_index.hpp"
#include "vectorforge/metrics.hpp"
#include "vectorforge/vector_storage.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::cerr << "CHECK failed at " << __FILE__ << ":" << __LINE__ << ": " #cond "\n";     \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

namespace {

using namespace vectorforge;

bool approx_equal(float a, float b, float eps = 1e-5f) {
    return std::fabs(a - b) <= eps;
}

template <typename ExceptionType, typename Fn>
void expect_throw(Fn&& fn) {
    bool caught = false;
    try {
        fn();
    } catch (const ExceptionType&) {
        caught = true;
    }
    CHECK(caught);
}

void test_metrics() {
    const std::vector<float> a{1.0f, 2.0f, 3.0f};
    const std::vector<float> b{4.0f, -5.0f, 6.0f};
    const std::vector<float> zero{0.0f, 0.0f, 0.0f};

    // Dot product: 1*4 + 2*(-5) + 3*6 = 12
    CHECK(approx_equal(dot_product(a.data(), b.data(), 3), 12.0f));
    CHECK(approx_equal(dot_product(a.data(), zero.data(), 3), 0.0f));

    // L2 distance: sqrt((3)^2 + (-7)^2 + (3)^2) = sqrt(67)
    CHECK(approx_equal(L2_distance_squared(a.data(), b.data(), 3), 67.0f));
    CHECK(approx_equal(L2_distance(a.data(), b.data(), 3), std::sqrt(67.0f)));
    CHECK(approx_equal(L2_distance(a.data(), a.data(), 3), 0.0f));

    // Cosine similarity edge cases
    const std::vector<float> u{1.0f, 0.0f, 0.0f};
    const std::vector<float> scaled_u{5.0f, 0.0f, 0.0f};
    const std::vector<float> v{0.0f, 1.0f, 0.0f};
    const std::vector<float> neg_u{-3.0f, 0.0f, 0.0f};

    CHECK(approx_equal(cosine_similarity(u.data(), scaled_u.data(), 3), 1.0f));
    CHECK(approx_equal(cosine_similarity(u.data(), v.data(), 3), 0.0f));
    CHECK(approx_equal(cosine_similarity(u.data(), neg_u.data(), 3), -1.0f));

    // Zero vectors must not produce NaN
    const float cos_zero = cosine_similarity(u.data(), zero.data(), 3);
    CHECK(!std::isnan(cos_zero) && approx_equal(cos_zero, 0.0f));

    // Cosine similarity == dot product of L2-normalized vectors
    std::vector<float> na = a;
    std::vector<float> nb = b;
    L2_normalize(na);
    L2_normalize(nb);
    CHECK(approx_equal(L2_normal(na.data(), na.size()), 1.0f));
    CHECK(approx_equal(L2_normal(nb.data(), nb.size()), 1.0f));
    CHECK(approx_equal(cosine_similarity(a.data(), b.data(), 3),
                        dot_product(na.data(), nb.data(), 3)));

    // Normalizing zero vector keeps it zero
    std::vector<float> nz = zero;
    L2_normalize(nz);
    CHECK(nz[0] == 0.0f && nz[1] == 0.0f && nz[2] == 0.0f);

    std::cout << "[PASS] test_metrics\n";
}

void test_vector_storage() {
    expect_throw<std::invalid_argument>([] { VectorStorage bad(0); });

    VectorStorage store(3);
    store.reserve(10);
    CHECK(store.size() == 0);
    CHECK(store.dimension() == 3);
    CHECK(store.vector_bytes() == 0);

    store.add(100, {1.0f, 2.0f, 3.0f});
    store.add(200, {4.0f, 5.0f, 6.0f});
    CHECK(store.size() == 2);
    CHECK(store.contains(100));
    CHECK(store.contains(200));
    CHECK(!store.contains(999));
    CHECK(store.vector_bytes() == 2 * 3 * sizeof(float));
    CHECK(store.memory_bytes() >= store.vector_bytes());

    const std::vector<float> v100 = store.get(100);
    CHECK(v100.size() == 3 && v100[0] == 1.0f && v100[1] == 2.0f && v100[2] == 3.0f);
    CHECK(store.id_at(1) == 200);
    CHECK(store.vector_data(1)[2] == 6.0f);

    // Validation errors
    expect_throw<std::invalid_argument>([&] { store.add(100, {0.0f, 0.0f, 0.0f}); }); // duplicate
    expect_throw<std::invalid_argument>([&] { store.add(300, {1.0f, 2.0f}); });       // wrong dimensions
    expect_throw<std::out_of_range>([&] { (void)store.get(999); });
    expect_throw<std::out_of_range>([&] { (void)store.vector_data(2); });
    expect_throw<std::out_of_range>([&] { (void)store.id_at(2); });

    // Bulk insert with strong exception guarantee
    expect_throw<std::invalid_argument>([&] {
        store.add_batch({300, 400}, {1.0f, 2.0f, 3.0f}); // wrong flat size
    });
    expect_throw<std::invalid_argument>([&] {
        store.add_batch({300, 200}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}); // collides with 200
    });
    expect_throw<std::invalid_argument>([&] {
        store.add_batch({300, 300}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}); // dup within batch
    });
    CHECK(store.size() == 2);
    CHECK(!store.contains(300));

    // Valid bulk insert
    store.add_batch({300, 400}, {7.0f, 8.0f, 9.0f, -1.0f, -2.0f, -3.0f});
    CHECK(store.size() == 4);
    CHECK(store.contains(300) && store.contains(400));
    CHECK(store.get(400)[1] == -2.0f);

    // Contiguity check: vector 3 starts exactly 3 * dimensions floats after vector 0.
    const float* base = store.raw_data();
    CHECK(store.vector_data(3) == base + 3 * 3);

    std::cout << "[PASS] test_vector_storage\n";
}

void test_brute_force_index_exact_and_edges() {
    VectorStorage empty(2);
    BruteForceIndex empty_idx(empty);
    CHECK(empty_idx.search({1.0f, 0.0f}, 5, Metric::L2).empty());
    expect_throw<std::invalid_argument>([&] {
        (void)empty_idx.search({1.0f, 0.0f, 0.0f}, 1, Metric::L2);
    });

    VectorStorage store(2);
    store.add(10, {1.0f, 0.0f});    // exact direction match, L2=0 from {1,0}
    store.add(20, {10.0f, 0.0f});   // same direction, huge dot, larger L2
    store.add(30, {1.1f, 0.0f});    // very close in L2
    store.add(40, {0.0f, 1.0f});    // orthogonal
    store.add(50, {-1.0f, 0.0f});   // opposite

    BruteForceIndex index(store);
    const std::vector<float> q{1.0f, 0.0f};

    // k == 0 and k > N
    CHECK(index.search(q, 0, Metric::L2).empty());
    CHECK(index.search(q, 100, Metric::L2).size() == 5);

    // L2: 10 (0.0), 30 (0.1), 40 (sqrt(2)), 50 (2.0), 20 (9.0)
    const auto L2 = index.search(q, 3, Metric::L2);
    CHECK(L2.size() == 3);
    CHECK(L2[0].id == 10 && approx_equal(L2[0].score, 0.0f));
    CHECK(L2[1].id == 30 && approx_equal(L2[1].score, 0.1f));
    CHECK(L2[2].id == 40 && approx_equal(L2[2].score, std::sqrt(2.0f)));

    // DotProduct: 20 (10.0), 30 (1.1), 10 (1.0)
    const auto dot = index.search(q, 3, Metric::DotProduct);
    CHECK(dot.size() == 3);
    CHECK(dot[0].id == 20 && approx_equal(dot[0].score, 10.0f));
    CHECK(dot[1].id == 30 && approx_equal(dot[1].score, 1.1f));
    CHECK(dot[2].id == 10 && approx_equal(dot[2].score, 1.0f));

    // Cosine tie-breaking: 10, 20, 30 all have cosine == 1.0 -> smaller IDs win first
    const auto cos = index.search(q, 3, Metric::Cosine);
    CHECK(cos.size() == 3);
    CHECK(cos[0].id == 10 && approx_equal(cos[0].score, 1.0f));
    CHECK(cos[1].id == 20 && approx_equal(cos[1].score, 1.0f));
    CHECK(cos[2].id == 30 && approx_equal(cos[2].score, 1.0f));

    std::cout << "[PASS] test_brute_force_index_exact_and_edges\n";
}

void test_heap_matches_full_sort_128d() {
    constexpr std::size_t kNumVectors = 1000;
    constexpr std::size_t kDim = 128;
    constexpr std::size_t kTopK = 15;

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<std::uint64_t> ids(kNumVectors);
    std::vector<float> flat(kNumVectors * kDim);
    for (std::size_t i = 0; i < kNumVectors; ++i) {
        ids[i] = 1000 + i;
        for (std::size_t d = 0; d < kDim; ++d) {
            flat[i * kDim + d] = dist(rng);
        }
    }

    VectorStorage store(kDim);
    store.add_batch(ids, flat);
    BruteForceIndex index(store);

    std::vector<float> query(kDim);
    for (std::size_t d = 0; d < kDim; ++d) {
        query[d] = dist(rng);
    }

    for (Metric metric : {Metric::L2, Metric::Cosine, Metric::DotProduct}) {
        const auto heap_results = index.search(query, kTopK, metric);
        CHECK(heap_results.size() == kTopK);

        // Reference full-sort computation
        std::vector<std::pair<float, std::uint64_t>> all;
        all.reserve(kNumVectors);
        for (std::size_t i = 0; i < kNumVectors; ++i) {
            const float dval = compute_distance(query.data(), store.vector_data(i), kDim, metric);
            all.emplace_back(dval, store.id_at(i));
        }
        std::sort(all.begin(), all.end());

        for (std::size_t i = 0; i < kTopK; ++i) {
            CHECK(heap_results[i].id == all[i].second);
            const float expected_score = compute_score(
                query.data(),
                store.get(all[i].second).data(),
                kDim,
                metric
            );
            CHECK(approx_equal(heap_results[i].score, expected_score));
        }
    }

    std::cout << "[PASS] test_heap_matches_full_sort_128d\n";
}

} // namespace

int main() {
    test_metrics();
    test_vector_storage();
    test_brute_force_index_exact_and_edges();
    test_heap_matches_full_sort_128d();
    std::cout << "All storage, metrics, and brute-force tests passed!\n";
    return 0;
}
