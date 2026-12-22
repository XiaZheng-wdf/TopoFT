#include <algorithm>
#include <atomic>
#include <cstdint>
#include <new>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

std::int64_t find_root(std::vector<std::atomic<std::int64_t>>& parent,
                       std::int64_t node) {
    std::int64_t root = node;
    while (true) {
        const std::int64_t next = parent[static_cast<std::size_t>(root)].load(
            std::memory_order_relaxed);
        if (next == root) break;
        root = next;
    }
    while (node != root) {
        std::int64_t next = parent[static_cast<std::size_t>(node)].load(
            std::memory_order_relaxed);
        parent[static_cast<std::size_t>(node)].compare_exchange_weak(
            next, root, std::memory_order_relaxed);
        node = next;
    }
    return root;
}

void unite(std::vector<std::atomic<std::int64_t>>& parent,
           std::int64_t first, std::int64_t second) {
    while (true) {
        first = find_root(parent, first);
        second = find_root(parent, second);
        if (first == second) return;
        const std::int64_t low = std::min(first, second);
        const std::int64_t high = std::max(first, second);
        std::int64_t expected = high;
        if (parent[static_cast<std::size_t>(high)].compare_exchange_weak(
                expected, low, std::memory_order_relaxed)) {
            return;
        }
    }
}

std::int64_t corner_for_vertex(const std::int64_t* faces, std::int64_t position,
                               std::int64_t vertex) {
    const std::int64_t face = position / 3;
    const std::int64_t edge = position % 3;
    const std::int64_t first = face * 3 + edge;
    const std::int64_t second = face * 3 + (edge + 1) % 3;
    return faces[first] == vertex ? first : second;
}

}  // namespace

extern "C" int topoft_nonmanifold_vertex_flags(
    const std::int64_t* faces,
    const std::int64_t* inverse,
    const std::int64_t* edge_counts,
    std::int64_t face_count,
    std::int64_t unique_edge_count,
    std::int64_t vertex_count,
    std::uint8_t* output,
    int thread_count) {
    if (!faces || !inverse || !edge_counts || !output || face_count < 0 ||
        unique_edge_count < 0 || vertex_count <= 0 || thread_count <= 0) {
        return -1;
    }
    try {
#ifdef _OPENMP
        omp_set_dynamic(0);
        omp_set_num_threads(thread_count);
#endif
        const std::int64_t corner_count = face_count * 3;
        std::vector<std::int64_t> starts(static_cast<std::size_t>(unique_edge_count + 1), 0);
        for (std::int64_t edge = 0; edge < unique_edge_count; ++edge) {
            starts[static_cast<std::size_t>(edge + 1)] =
                starts[static_cast<std::size_t>(edge)] + edge_counts[edge];
        }
        if (starts.back() != corner_count) return -3;
        std::vector<std::int64_t> cursor(starts.begin(), starts.end() - 1);
        std::vector<std::int64_t> order(static_cast<std::size_t>(corner_count));
        for (std::int64_t position = 0; position < corner_count; ++position) {
            const std::int64_t edge = inverse[position];
            if (edge < 0 || edge >= unique_edge_count) return -4;
            order[static_cast<std::size_t>(cursor[static_cast<std::size_t>(edge)]++)] = position;
        }

        std::vector<std::atomic<std::int64_t>> parent(static_cast<std::size_t>(corner_count));
#pragma omp parallel for schedule(static)
        for (std::int64_t corner = 0; corner < corner_count; ++corner) {
            parent[static_cast<std::size_t>(corner)].store(corner, std::memory_order_relaxed);
        }

#pragma omp parallel for schedule(dynamic, 256)
        for (std::int64_t edge = 0; edge < unique_edge_count; ++edge) {
            const std::int64_t begin = starts[static_cast<std::size_t>(edge)];
            const std::int64_t end = starts[static_cast<std::size_t>(edge + 1)];
            if (end - begin < 2) continue;
            const std::int64_t anchor_position = order[static_cast<std::size_t>(begin)];
            const std::int64_t anchor_face = anchor_position / 3;
            const std::int64_t anchor_edge = anchor_position % 3;
            const std::int64_t first_corner = anchor_face * 3 + anchor_edge;
            const std::int64_t second_corner = anchor_face * 3 + (anchor_edge + 1) % 3;
            const std::int64_t first_vertex = faces[first_corner];
            const std::int64_t second_vertex = faces[second_corner];
            for (std::int64_t offset = begin + 1; offset < end; ++offset) {
                const std::int64_t position = order[static_cast<std::size_t>(offset)];
                unite(parent, first_corner, corner_for_vertex(faces, position, first_vertex));
                unite(parent, second_corner, corner_for_vertex(faces, position, second_vertex));
            }
        }

        std::vector<std::atomic<std::int64_t>> first_root(static_cast<std::size_t>(vertex_count));
        std::vector<std::atomic<std::uint8_t>> bad(static_cast<std::size_t>(vertex_count));
#pragma omp parallel for schedule(static)
        for (std::int64_t vertex = 0; vertex < vertex_count; ++vertex) {
            first_root[static_cast<std::size_t>(vertex)].store(-1, std::memory_order_relaxed);
            bad[static_cast<std::size_t>(vertex)].store(0, std::memory_order_relaxed);
        }
#pragma omp parallel for schedule(static)
        for (std::int64_t corner = 0; corner < corner_count; ++corner) {
            const std::int64_t vertex = faces[corner];
            if (vertex < 0 || vertex >= vertex_count) continue;
            const std::int64_t root = find_root(parent, corner);
            std::int64_t expected = -1;
            if (!first_root[static_cast<std::size_t>(vertex)].compare_exchange_strong(
                    expected, root, std::memory_order_relaxed) && expected != root) {
                bad[static_cast<std::size_t>(vertex)].store(1, std::memory_order_relaxed);
            }
        }
#pragma omp parallel for schedule(static)
        for (std::int64_t vertex = 0; vertex < vertex_count; ++vertex) {
            output[vertex] = bad[static_cast<std::size_t>(vertex)].load(std::memory_order_relaxed);
        }
        return 0;
    } catch (const std::bad_alloc&) {
        return -2;
    } catch (...) {
        return -5;
    }
}
