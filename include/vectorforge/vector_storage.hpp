#pragma once

#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace vectorforge {

// Contiguous row-major storage for fixed-dimension float vectors with unique IDs.
// Vector at internal index i occupies data_[i * dimensions .. (i + 1) * dimensions).
class VectorStorage {
public:
    explicit VectorStorage(std::size_t dimension);

    // Pre-allocates storage for at least num_vectors vectors to avoid reallocations.
    void reserve(std::size_t num_vectors);

    // Inserts a single vector with a unique external ID.
    // Throws std::invalid_argument on wrong dimension or duplicate ID.
    void add(std::uint64_t id, const std::vector<float>& vec);

    // Bulk inserts vectors packed flat in row-major order (size == ids.size() * dimension).
    // Validates the entire batch before mutating state (strong exception guarantee).
    void add_batch(const std::vector<std::uint64_t>& ids, const std::vector<float>& flat_vectors);

    // Returns a copy of the vector associated with external ID.
    // Throws std::out_of_range if the ID is not present.
    std::vector<float> get(std::uint64_t id) const;

    // Returns a zero-copy pointer to internal slot `index`.
    // Throws std::out_of_range if index >= size().
    const float* vector_data(std::size_t index) const;

    // Returns a pointer to the beginning of the contiguous vector buffer.
    const float* raw_data() const noexcept { return data_.data(); }

    // Returns the external ID stored at internal slot `index`.
    // Throws std::out_of_range if index >= size().
    std::uint64_t id_at(std::size_t index) const;

    bool contains(std::uint64_t id) const noexcept;
    std::size_t size() const noexcept { return ids_.size(); }
    std::size_t dimension() const noexcept { return dimensions_; }

    // Exact raw float payload bytes (size() * dimension() * sizeof(float)).
    std::size_t vector_bytes() const noexcept { return data_.size() * sizeof(float); }

    // Estimated total memory used by vector data, ID list, and hash map.
    std::size_t memory_bytes() const noexcept;

private:
    std::size_t dimensions_;
    std::vector<float> data_;
    std::vector<std::uint64_t> ids_;
    std::unordered_map<std::uint64_t, std::size_t> id_to_index_;
};

} // namespace vectorforge
