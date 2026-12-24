#include "vectorforge/vector_storage.hpp"

#include <limits>
#include <stdexcept>
#include <unordered_set>

namespace vectorforge {

VectorStorage::VectorStorage(std::size_t dimension) : dimensions_(dimension) {
    if (dimensions_ == 0) {
        throw std::invalid_argument("Vector dimension must be greater than zero");
    }
}

void VectorStorage::reserve(std::size_t num_vectors) {
    if (num_vectors > std::numeric_limits<std::size_t>::max() / dimensions_) {
        throw std::overflow_error("Requested reservation exceeds addressable size");
    }
    data_.reserve(num_vectors * dimensions_);
    ids_.reserve(num_vectors);
    id_to_index_.reserve(num_vectors);
}

void VectorStorage::add(std::uint64_t id, const std::vector<float>& vec) {
    if (vec.size() != dimensions_) {
        throw std::invalid_argument("Vector dimension mismatch");
    }
    if (id_to_index_.find(id) != id_to_index_.end()) {
        throw std::invalid_argument("Duplicate vector ID");
    }

    const std::size_t index = ids_.size();
    data_.insert(data_.end(), vec.begin(), vec.end());
    ids_.push_back(id);
    id_to_index_.emplace(id, index);
}

void VectorStorage::add_batch(const std::vector<std::uint64_t>& ids,
                            const std::vector<float>& flat_vectors) {
    const std::size_t count = ids.size();
    if (count > std::numeric_limits<std::size_t>::max() / dimensions_) {
        throw std::overflow_error("Batch size exceeds addressable size");
    }
    if (flat_vectors.size() != count * dimensions_) {
        throw std::invalid_argument("Flat vector buffer size must equal ids.size() * dimension");
    }
    if (count == 0) {
        return;
    }

    // Validate all IDs (against existing store and within this batch) before mutating.
    std::unordered_set<std::uint64_t> seen;
    seen.reserve(count);
    for (std::uint64_t id : ids) {
        if (id_to_index_.find(id) != id_to_index_.end() || !seen.insert(id).second) {
            throw std::invalid_argument("Duplicate vector ID in batch");
        }
    }

    const std::size_t base_index = ids_.size();
    const std::size_t new_total = base_index + count;
    reserve(new_total);

    data_.insert(data_.end(), flat_vectors.begin(), flat_vectors.end());
    ids_.insert(ids_.end(), ids.begin(), ids.end());
    for (std::size_t i = 0; i < count; ++i) {
        id_to_index_.emplace(ids[i], base_index + i);
    }
}

std::vector<float> VectorStorage::get(std::uint64_t id) const {
    const auto it = id_to_index_.find(id);
    if (it == id_to_index_.end()) {
        throw std::out_of_range("Vector ID not found");
    }
    const std::size_t offset = it->second * dimensions_;
    return std::vector<float>(data_.begin() + static_cast<std::ptrdiff_t>(offset),
                              data_.begin() + static_cast<std::ptrdiff_t>(offset + dimensions_));
}

const float* VectorStorage::vector_data(std::size_t index) const {
    if (index >= ids_.size()) {
        throw std::out_of_range("Vector index out of range");
    }
    return data_.data() + (index * dimensions_);
}

std::uint64_t VectorStorage::id_at(std::size_t index) const {
    if (index >= ids_.size()) {
        throw std::out_of_range("Vector index out of range");
    }
    return ids_[index];
}

bool VectorStorage::contains(std::uint64_t id) const noexcept {
    return id_to_index_.find(id) != id_to_index_.end();
}

std::size_t VectorStorage::memory_bytes() const noexcept {
    const std::size_t data_bytes = data_.size() * sizeof(float);
    const std::size_t id_bytes = ids_.size() * sizeof(std::uint64_t);
    // Node-based std::unordered_map estimate: entry payload + next pointer + bucket pointer.
    const std::size_t map_entry_bytes =
        id_to_index_.size() * (sizeof(std::pair<const std::uint64_t, std::size_t>) + sizeof(void*));
    const std::size_t bucket_bytes = id_to_index_.bucket_count() * sizeof(void*);
    return data_bytes + id_bytes + map_entry_bytes + bucket_bytes;
}

} // namespace vectorforge
