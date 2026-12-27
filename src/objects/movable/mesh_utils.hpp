#ifndef MESH_UTILS_HPP
#define MESH_UTILS_HPP

#include "../../tools.hpp"

#ifdef THREEDIM

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <queue>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// tinyply's implementation is compiled once in save_data.cpp; only pull in declarations here.
#pragma push_macro("TINYPLY_IMPLEMENTATION")
#undef TINYPLY_IMPLEMENTATION
#include "../../../deps/tinyply.h"
#pragma pop_macro("TINYPLY_IMPLEMENTATION")

namespace mesh {

using Triangle = std::array<int, 3>;

struct TriMesh {
    std::vector<TV> vertices;
    std::vector<Triangle> triangles;

    void bounds(TV& bound_min, TV& bound_max) const {
        bound_min = TV::Constant(std::numeric_limits<T>::max());
        bound_max = TV::Constant(std::numeric_limits<T>::lowest());
        for (const TV& vertex : vertices) {
            bound_min = bound_min.cwiseMin(vertex);
            bound_max = bound_max.cwiseMax(vertex);
        }
    }

    T surface_area() const {
        T area = 0;
        for (const Triangle& triangle : triangles)
            area += (T)0.5 * (vertices[triangle[1]] - vertices[triangle[0]]).cross(vertices[triangle[2]] - vertices[triangle[0]]).norm();
        return area;
    }
};

// Loading

// Wavefront OBJ loader: "v"/"f" only; fan-triangulate polygons; support a/b/c and negatives.
inline TriMesh load_obj(const std::string& filename) {
    std::ifstream in(filename);
    if (!in)
        throw std::runtime_error("Could not open mesh file: " + filename);

    TriMesh mesh;
    std::string line;
    std::vector<int> polygon;
    while (std::getline(in, line)) {
        const char* s = line.c_str();
        while (*s == ' ' || *s == '\t') ++s;

        if (s[0] == 'v' && (s[1] == ' ' || s[1] == '\t')) {
            char* end = nullptr;
            TV v;
            v(0) = std::strtod(s + 2, &end);
            v(1) = std::strtod(end, &end);
            v(2) = std::strtod(end, &end);
            mesh.vertices.push_back(v);
        }
        else if (s[0] == 'f' && (s[1] == ' ' || s[1] == '\t')) {
            polygon.clear();
            const char* p = s + 2;
            while (*p) {
                while (*p == ' ' || *p == '\t') ++p;
                if (!*p || *p == '\r' || *p == '\n') break;
                char* end = nullptr;
                long idx = std::strtol(p, &end, 10);
                if (end == p)
                    throw std::runtime_error("Malformed face in " + filename + ": " + line);
                int n = (int)mesh.vertices.size();
                polygon.push_back(idx > 0 ? (int)idx - 1 : n + (int)idx);
                p = end;
                while (*p && *p != ' ' && *p != '\t') ++p; // skip "/vt/vn"
            }
            for (size_t k = 1; k + 1 < polygon.size(); ++k)
                mesh.triangles.push_back({polygon[0], polygon[k], polygon[k + 1]});
        }
    }

    for (const Triangle& t : mesh.triangles)
        for (int i : t)
            if (i < 0 || i >= (int)mesh.vertices.size())
                throw std::runtime_error("Face index out of range in " + filename);
    return mesh;
}

namespace detail {
inline double ply_value(const uint8_t* data, tinyply::Type type, size_t i) {
    switch (type) {
        case tinyply::Type::INT8:    return (double)reinterpret_cast<const int8_t*>(data)[i];
        case tinyply::Type::UINT8:   return (double)reinterpret_cast<const uint8_t*>(data)[i];
        case tinyply::Type::INT16:   return (double)reinterpret_cast<const int16_t*>(data)[i];
        case tinyply::Type::UINT16:  return (double)reinterpret_cast<const uint16_t*>(data)[i];
        case tinyply::Type::INT32:   return (double)reinterpret_cast<const int32_t*>(data)[i];
        case tinyply::Type::UINT32:  return (double)reinterpret_cast<const uint32_t*>(data)[i];
        case tinyply::Type::FLOAT32: return (double)reinterpret_cast<const float*>(data)[i];
        case tinyply::Type::FLOAT64: return reinterpret_cast<const double*>(data)[i];
        default: throw std::runtime_error("Unsupported PLY property type");
    }
}
} // namespace detail

// PLY (ascii or binary) via tinyply. Faces must be all triangles or all quads.
inline TriMesh load_ply(const std::string& filename) {
    std::ifstream in(filename, std::ios::binary);
    if (!in)
        throw std::runtime_error("Could not open mesh file: " + filename);

    tinyply::PlyFile file;
    file.parse_header(in);

    std::shared_ptr<tinyply::PlyData> verts, faces;
    verts = file.request_properties_from_element("vertex", {"x", "y", "z"});
    try {
        faces = file.request_properties_from_element("face", {"vertex_indices"}, 0);
    } catch (const std::exception&) {
        faces = file.request_properties_from_element("face", {"vertex_index"}, 0);
    }
    file.read(in);

    TriMesh mesh;
    const uint8_t* vdata = verts->buffer.get();
    mesh.vertices.resize(verts->count);
    for (size_t i = 0; i < verts->count; ++i)
        for (int d = 0; d < 3; ++d)
            mesh.vertices[i](d) = (T)detail::ply_value(vdata, verts->t, 3 * i + d);

    const size_t stride = tinyply::PropertyTable[faces->t].stride;
    const size_t n_indices = faces->buffer.size_bytes() / stride;
    const uint8_t* fdata = faces->buffer.get();
    size_t per_face = faces->count ? n_indices / faces->count : 0;
    if (per_face * faces->count != n_indices || (per_face != 3 && per_face != 4))
        throw std::runtime_error("PLY faces must be all triangles or all quads: " + filename);

    for (size_t f = 0; f < faces->count; ++f) {
        int idx[4];
        for (size_t k = 0; k < per_face; ++k)
            idx[k] = (int)detail::ply_value(fdata, faces->t, per_face * f + k);
        mesh.triangles.push_back({idx[0], idx[1], idx[2]});
        if (per_face == 4)
            mesh.triangles.push_back({idx[0], idx[2], idx[3]});
    }
    return mesh;
}

inline TriMesh load_mesh(const std::string& filename) {
    std::string ext = filename.substr(filename.find_last_of('.') + 1);
    std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
    if (ext == "obj") return load_obj(filename);
    if (ext == "ply") return load_ply(filename);
    throw std::runtime_error("Unsupported mesh format (use .obj or .ply): " + filename);
}

// Clean-up and decimation

namespace detail {
struct CellKey {
    int64_t i, j, k;
    bool operator==(const CellKey& o) const { return i == o.i && j == o.j && k == o.k; }
};
struct CellKeyHash {
    size_t operator()(const CellKey& c) const {
        return (size_t)(c.i * 73856093LL) ^ (size_t)(c.j * 19349663LL) ^ (size_t)(c.k * 83492791LL);
    }
};
struct TriKeyHash {
    size_t operator()(const Triangle& t) const {
        return (size_t)t[0] * 73856093u ^ (size_t)t[1] * 19349663u ^ (size_t)t[2] * 83492791u;
    }
};

// Merge vertices that fall in the same cell; drop degenerate and duplicate triangles.
inline void cluster_vertices(TriMesh& mesh, T cell) {
    std::unordered_map<CellKey, int, CellKeyHash> cell_to_new;
    std::vector<int> remap(mesh.vertices.size());
    std::vector<TV> sum;
    std::vector<int> count;

    for (size_t v = 0; v < mesh.vertices.size(); ++v) {
        const TV& p = mesh.vertices[v];
        CellKey key{(int64_t)std::floor(p(0) / cell), (int64_t)std::floor(p(1) / cell), (int64_t)std::floor(p(2) / cell)};
        auto it = cell_to_new.find(key);
        if (it == cell_to_new.end()) {
            it = cell_to_new.emplace(key, (int)sum.size()).first;
            sum.push_back(TV::Zero());
            count.push_back(0);
        }
        remap[v] = it->second;
        sum[it->second] += p;
        count[it->second]++;
    }

    std::vector<TV> new_vertices(sum.size());
    for (size_t i = 0; i < sum.size(); ++i)
        new_vertices[i] = sum[i] / (T)count[i];

    std::vector<Triangle> new_triangles;
    std::unordered_set<Triangle, TriKeyHash> seen;
    new_triangles.reserve(mesh.triangles.size());
    for (const Triangle& t : mesh.triangles) {
        Triangle n{remap[t[0]], remap[t[1]], remap[t[2]]};
        if (n[0] == n[1] || n[1] == n[2] || n[0] == n[2])
            continue;
        // Orientation-preserving canonical form (smallest index first)
        int m = (n[0] < n[1]) ? (n[0] < n[2] ? 0 : 2) : (n[1] < n[2] ? 1 : 2);
        Triangle key{n[m], n[(m + 1) % 3], n[(m + 2) % 3]};
        if (!seen.insert(key).second)
            continue;
        new_triangles.push_back(n);
    }

    // Drop unreferenced vertices
    std::vector<int> used(new_vertices.size(), -1);
    TriMesh out;
    for (Triangle& t : new_triangles) {
        for (int& i : t) {
            if (used[i] < 0) {
                used[i] = (int)out.vertices.size();
                out.vertices.push_back(new_vertices[i]);
            }
            i = used[i];
        }
    }
    out.triangles = std::move(new_triangles);
    mesh = std::move(out);
}
} // namespace detail

// Merge coincident vertices (OBJ exporters often split along normal/UV seams).
inline void weld_vertices(TriMesh& mesh, T relative_tolerance = (T)1e-7) {
    TV bound_min, bound_max;
    mesh.bounds(bound_min, bound_max);
    T diagonal = (bound_max - bound_min).norm();
    detail::cluster_vertices(mesh, std::max(diagonal * relative_tolerance, std::numeric_limits<T>::min()));
}

// Fast vertex-clustering decimation; fallback when edge collapse cannot reach the budget.
inline void decimate_clustering(TriMesh& mesh, size_t max_triangles) {
    if (max_triangles == 0 || mesh.triangles.size() <= max_triangles)
        return;
    auto cluster = [&](T cell) {
        TriMesh trial = mesh;
        detail::cluster_vertices(trial, cell);
        return trial;
    };

    // Bracket cell size between too many triangles (lo) and few enough (hi)
    T guess = std::sqrt((T)2 * mesh.surface_area() / (T)max_triangles);
    T lo = 0, hi = guess;
    TriMesh best = cluster(hi);
    for (int iter = 0; best.triangles.size() > max_triangles; ++iter) {
        if (iter > 60)
            throw std::runtime_error("Mesh decimation did not reach the requested triangle count");
        lo = hi;
        hi *= 2;
        best = cluster(hi);
    }
    if (lo == 0) {
        lo = hi;
        for (int iter = 0; iter < 20; ++iter) {
            lo *= (T)0.5;
            TriMesh trial = cluster(lo);
            if (trial.triangles.size() > max_triangles) break;
            hi = lo;
            best = std::move(trial);
        }
    }

    // Bisect towards the finest cell that still meets the budget
    for (int iter = 0; iter < 8; ++iter) {
        T mid = (T)0.5 * (lo + hi);
        TriMesh trial = cluster(mid);
        if (trial.triangles.size() <= max_triangles) {
            hi = mid;
            best = std::move(trial);
        } else {
            lo = mid;
        }
    }
    mesh = std::move(best);
}


// Quadric-error edge collapse (Garland & Heckbert). Keeps topology/orientation; holds boundaries.
// Returns false if the triangle budget could not be reached (mesh still valid).
inline bool simplify_qem(TriMesh& mesh, size_t max_triangles) {
    using Quadric = Eigen::Matrix<T, 4, 4>;
    using Vec4 = Eigen::Matrix<T, 4, 1>;

    max_triangles = std::max<size_t>(max_triangles, 8);
    if (mesh.triangles.size() <= max_triangles)
        return true;

    const size_t vertex_count = mesh.vertices.size();
    std::vector<TV>& positions = mesh.vertices;
    std::vector<Triangle>& triangles = mesh.triangles;
    std::vector<char> triangle_alive(triangles.size(), 1), vertex_alive(vertex_count, 1);
    std::vector<unsigned> version(vertex_count, 0);
    std::vector<std::vector<int>> vertex_triangles(vertex_count);

    for (size_t triangle_index = 0; triangle_index < triangles.size(); ++triangle_index)
        for (int vertex_index : triangles[triangle_index])
            vertex_triangles[vertex_index].push_back((int)triangle_index);

    // ---- Quadrics ----
    std::vector<Quadric> quadrics(vertex_count, Quadric::Zero());
    std::unordered_map<uint64_t, std::pair<int, int>> edge_use; // key -> (count, first triangle)
    auto edge_key = [](int a, int b) {
        return ((uint64_t)std::min(a, b) << 32) | (uint32_t)std::max(a, b);
    };

    for (size_t triangle_index = 0; triangle_index < triangles.size(); ++triangle_index) {
        const Triangle& triangle = triangles[triangle_index];
        TV normal = (positions[triangle[1]] - positions[triangle[0]]).cross(
            positions[triangle[2]] - positions[triangle[0]]);
        T twice_area = normal.norm();

        if (twice_area > (T)0) {
            normal /= twice_area;
            Vec4 plane;
            plane << normal, -normal.dot(positions[triangle[0]]);
            Quadric quadric = (T)0.5 * twice_area * plane * plane.transpose();
            for (int vertex_index : triangle)
                quadrics[vertex_index] += quadric;
        }

        for (int edge = 0; edge < 3; ++edge) {
            auto& use = edge_use[edge_key(triangle[edge], triangle[(edge + 1) % 3])];
            if (use.first++ == 0)
                use.second = (int)triangle_index;
        }
    }

    // Penalty planes through boundary edges, perpendicular to their face
    const T boundary_weight = 100;
    for (const auto& entry : edge_use) {
        if (entry.second.first != 1)
            continue;

        int vertex_a = (int)(entry.first >> 32);
        int vertex_b = (int)(entry.first & 0xffffffffu);
        const Triangle& triangle = triangles[entry.second.second];
        TV face_normal = (positions[triangle[1]] - positions[triangle[0]]).cross(
            positions[triangle[2]] - positions[triangle[0]]);
        TV edge = positions[vertex_b] - positions[vertex_a];
        T length = edge.norm();
        TV plane_normal = edge.cross(face_normal);

        if (length <= (T)0 || plane_normal.norm() <= (T)0)
            continue;

        plane_normal.normalize();
        Vec4 plane;
        plane << plane_normal, -plane_normal.dot(positions[vertex_a]);
        Quadric quadric = boundary_weight * length * length * plane * plane.transpose();
        quadrics[vertex_a] += quadric;
        quadrics[vertex_b] += quadric;
    }
    edge_use.clear();

    // ---- Collapse candidates ----
    struct Candidate {
        T cost;
        int vertex_a, vertex_b;
        unsigned version_a, version_b;
        TV position;
        bool operator<(const Candidate& other) const { return cost > other.cost; } // min-heap
    };
    std::priority_queue<Candidate> heap;

    auto cost_at = [](const Quadric& quadric, const TV& point) {
        Vec4 homogeneous;
        homogeneous << point, (T)1;
        return homogeneous.dot(quadric * homogeneous);
    };

    auto make_candidate = [&](int vertex_a, int vertex_b) {
        Candidate candidate;
        candidate.vertex_a = vertex_a;
        candidate.vertex_b = vertex_b;
        candidate.version_a = version[vertex_a];
        candidate.version_b = version[vertex_b];

        Quadric quadric = quadrics[vertex_a] + quadrics[vertex_b];
        TV midpoint = (T)0.5 * (positions[vertex_a] + positions[vertex_b]);
        T length = (positions[vertex_a] - positions[vertex_b]).norm();
        candidate.position = midpoint;
        candidate.cost = cost_at(quadric, midpoint);

        for (const TV* candidate_position : {&positions[vertex_a], &positions[vertex_b]}) {
            T cost = cost_at(quadric, *candidate_position);
            if (cost < candidate.cost) {
                candidate.cost = cost;
                candidate.position = *candidate_position;
            }
        }

        // Prefer the quadric minimiser when it is well defined and near the edge
        Eigen::Matrix<T, 3, 3> A = quadric.template topLeftCorner<3, 3>();
        T scale = A.trace() / (T)3;
        T determinant = A.determinant();
        if (scale > (T)0 && std::abs(determinant) > (T)1e-9 * scale * scale * scale) {
            TV optimum = A.inverse() * (-quadric.template topRightCorner<3, 1>());
            if (optimum.allFinite() && (optimum - midpoint).norm() <= (T)1.5 * length) {
                T cost = cost_at(quadric, optimum);
                if (cost <= candidate.cost) {
                    candidate.cost = cost;
                    candidate.position = optimum;
                }
            }
        }

        candidate.cost = std::max(candidate.cost, (T)0);
        return candidate;
    };

    {
        std::unordered_set<uint64_t> seen;
        for (const Triangle& triangle : triangles) {
            for (int edge = 0; edge < 3; ++edge) {
                if (seen.insert(edge_key(triangle[edge], triangle[(edge + 1) % 3])).second)
                    heap.push(make_candidate(triangle[edge], triangle[(edge + 1) % 3]));
            }
        }
    }

    auto contains = [](const Triangle& triangle, int vertex_index) {
        return triangle[0] == vertex_index || triangle[1] == vertex_index || triangle[2] == vertex_index;
    };

    // Link condition: common neighbours of a and b must be exactly the shared apexes.
    auto link_condition = [&](int vertex_a, int vertex_b) {
        std::vector<int> neighbours_a, neighbours_b;
        int shared = 0;

        for (int triangle_index : vertex_triangles[vertex_a]) {
            if (contains(triangles[triangle_index], vertex_b))
                shared++;
            for (int vertex_index : triangles[triangle_index]) {
                if (vertex_index != vertex_a)
                    neighbours_a.push_back(vertex_index);
            }
        }

        for (int triangle_index : vertex_triangles[vertex_b]) {
            for (int vertex_index : triangles[triangle_index]) {
                if (vertex_index != vertex_b)
                    neighbours_b.push_back(vertex_index);
            }
        }

        std::sort(neighbours_a.begin(), neighbours_a.end());
        neighbours_a.erase(std::unique(neighbours_a.begin(), neighbours_a.end()), neighbours_a.end());
        std::sort(neighbours_b.begin(), neighbours_b.end());
        neighbours_b.erase(std::unique(neighbours_b.begin(), neighbours_b.end()), neighbours_b.end());

        int common = 0;
        for (size_t i = 0, j = 0; i < neighbours_a.size() && j < neighbours_b.size();) {
            if (neighbours_a[i] < neighbours_b[j]) ++i;
            else if (neighbours_a[i] > neighbours_b[j]) ++j;
            else { ++common; ++i; ++j; }
        }
        return common == shared;
    };

    // Reject collapses that would flip or crush a neighbouring triangle
    auto keeps_triangles_valid = [&](int vertex_a, int vertex_b, const TV& new_position) {
        for (int endpoint : {vertex_a, vertex_b}) {
            for (int triangle_index : vertex_triangles[endpoint]) {
                const Triangle& triangle = triangles[triangle_index];
                if (contains(triangle, vertex_a) && contains(triangle, vertex_b))
                    continue; // triangle removed by the collapse

                TV corners[3];
                for (int corner = 0; corner < 3; ++corner)
                    corners[corner] = (triangle[corner] == vertex_a || triangle[corner] == vertex_b)
                                          ? new_position
                                          : positions[triangle[corner]];

                TV old_normal = (positions[triangle[1]] - positions[triangle[0]]).cross(
                    positions[triangle[2]] - positions[triangle[0]]);
                TV new_normal = (corners[1] - corners[0]).cross(corners[2] - corners[0]);
                T old_norm = old_normal.norm();
                T new_norm = new_normal.norm();

                if (old_norm <= (T)0)
                    continue;
                if (new_norm < (T)1e-6 * old_norm)
                    return false;
                if (new_normal.dot(old_normal) < (T)0.1 * new_norm * old_norm)
                    return false;
            }
        }
        return true;
    };

    size_t alive_triangle_count = triangles.size();
    while (alive_triangle_count > max_triangles && !heap.empty()) {
        Candidate candidate = heap.top();
        heap.pop();

        const int vertex_a = candidate.vertex_a;
        const int vertex_b = candidate.vertex_b;

        if (!vertex_alive[vertex_a] || !vertex_alive[vertex_b]
            || version[vertex_a] != candidate.version_a
            || version[vertex_b] != candidate.version_b)
            continue;
        if (!link_condition(vertex_a, vertex_b)
            || !keeps_triangles_valid(vertex_a, vertex_b, candidate.position))
            continue;

        // Collapse vertex_b into vertex_a
        positions[vertex_a] = candidate.position;
        quadrics[vertex_a] += quadrics[vertex_b];
        vertex_alive[vertex_b] = 0;

        for (int triangle_index : vertex_triangles[vertex_b]) {
            Triangle& triangle = triangles[triangle_index];
            if (!triangle_alive[triangle_index])
                continue;

            if (contains(triangle, vertex_a)) {
                triangle_alive[triangle_index] = 0;
                alive_triangle_count--;
                for (int vertex_index : triangle) {
                    if (vertex_index == vertex_b)
                        continue;
                    auto& list = vertex_triangles[vertex_index];
                    list.erase(std::remove(list.begin(), list.end(), triangle_index), list.end());
                }
            } else {
                for (int& vertex_index : triangle) {
                    if (vertex_index == vertex_b)
                        vertex_index = vertex_a;
                }
                vertex_triangles[vertex_a].push_back(triangle_index);
            }
        }

        vertex_triangles[vertex_b].clear();
        version[vertex_a]++;

        // Re-queue every edge around the moved vertex
        std::vector<int> neighbours;
        for (int triangle_index : vertex_triangles[vertex_a])
            for (int vertex_index : triangles[triangle_index])
                if (vertex_index != vertex_a)
                    neighbours.push_back(vertex_index);

        std::sort(neighbours.begin(), neighbours.end());
        neighbours.erase(std::unique(neighbours.begin(), neighbours.end()), neighbours.end());
        for (int neighbour : neighbours)
            heap.push(make_candidate(vertex_a, neighbour));
    }

    // Compact surviving triangles and remapped vertices
    TriMesh out;
    std::vector<int> remap(vertex_count, -1);
    for (size_t triangle_index = 0; triangle_index < triangles.size(); ++triangle_index) {
        if (!triangle_alive[triangle_index])
            continue;

        Triangle triangle = triangles[triangle_index];
        for (int& vertex_index : triangle) {
            if (remap[vertex_index] < 0) {
                remap[vertex_index] = (int)out.vertices.size();
                out.vertices.push_back(positions[vertex_index]);
            }
            vertex_index = remap[vertex_index];
        }
        out.triangles.push_back(triangle);
    }

    mesh = std::move(out);
    return mesh.triangles.size() <= max_triangles;
}

// Reduce to at most max_triangles (0 = keep all): QEM collapse, clustering as fallback.
inline void decimate(TriMesh& mesh, size_t max_triangles) {
    if (max_triangles == 0 || mesh.triangles.size() <= max_triangles)
        return;
    if (!simplify_qem(mesh, max_triangles))
        decimate_clustering(mesh, max_triangles);
}

// Topology

struct EdgeReport {
    size_t boundary_edges = 0;     // used by one triangle
    size_t nonmanifold_edges = 0;  // used by more than two triangles
    size_t inconsistent_edges = 0; // two triangles traverse the edge in the same direction
    bool watertight() const { return boundary_edges == 0 && nonmanifold_edges == 0 && inconsistent_edges == 0; }
};

inline EdgeReport check_edges(const TriMesh& mesh) {
    // key = (min, max) vertex pair; value = (uses, signed direction sum)
    std::unordered_map<uint64_t, std::pair<int, int>> edges;
    edges.reserve(mesh.triangles.size() * 2);
    for (const Triangle& t : mesh.triangles) {
        for (int e = 0; e < 3; ++e) {
            int a = t[e], b = t[(e + 1) % 3];
            uint64_t key = ((uint64_t)std::min(a, b) << 32) | (uint32_t)std::max(a, b);
            auto& entry = edges[key];
            entry.first++;
            entry.second += (a < b) ? 1 : -1;
        }
    }
    EdgeReport report;
    for (const auto& kv : edges) {
        int uses = kv.second.first;
        if (uses == 1) report.boundary_edges++;
        else if (uses > 2) report.nonmanifold_edges++;
        else if (kv.second.second != 0) report.inconsistent_edges++;
    }
    return report;
}

// Mass properties (unit density) from signed tetrahedra against the origin

struct MassProperties {
    T volume = 0;
    TV centroid = TV::Zero();
    TM second_moment = TM::Zero(); // integral of (x - c)(x - c)^T dV about the centroid

    // Inertia tensor about the centroid for a given mass
    TM inertia(T mass) const {
        if (volume <= 0) return TM::Zero();
        TM C = (mass / volume) * second_moment;
        return C.trace() * TM::Identity() - C;
    }
};

inline MassProperties tetrahedra_mass_properties(const TriMesh& mesh) {
    // Tet (0, a, b, c): covariance = det/120 * (aa^T + bb^T + cc^T + ss^T), s = a + b + c
    MassProperties mass_properties;
    TV first = TV::Zero();
    TM second = TM::Zero();
    for (const Triangle& t : mesh.triangles) {
        const TV& a = mesh.vertices[t[0]];
        const TV& b = mesh.vertices[t[1]];
        const TV& c = mesh.vertices[t[2]];
        T det = a.dot(b.cross(c));
        TV s = a + b + c;
        mass_properties.volume += det / (T)6;
        first += det / (T)24 * s;
        second += det / (T)120 * (a * a.transpose() + b * b.transpose() + c * c.transpose() + s * s.transpose());
    }
    if (std::abs(mass_properties.volume) > (T)0) {
        mass_properties.centroid = first / mass_properties.volume;
        mass_properties.second_moment = second - mass_properties.volume * mass_properties.centroid * mass_properties.centroid.transpose();
    }
    return mass_properties;
}

// Contact samples

// Pick up to max_count surface points: support extremes, then farthest-point sampling
// over vertices, edge midpoints and face centroids.
inline std::vector<TV> select_contact_samples(const TriMesh& mesh, size_t max_count) {
    std::vector<TV> candidate_points = mesh.vertices;
    {
        std::unordered_set<uint64_t> seen;
        for (const Triangle& t : mesh.triangles) {
            for (int e = 0; e < 3; ++e) {
                int a = t[e], b = t[(e + 1) % 3];
                uint64_t key = ((uint64_t)std::min(a, b) << 32) | (uint32_t)std::max(a, b);
                if (seen.insert(key).second)
                    candidate_points.push_back((T)0.5 * (mesh.vertices[a] + mesh.vertices[b]));
            }
            candidate_points.push_back((mesh.vertices[t[0]] + mesh.vertices[t[1]] + mesh.vertices[t[2]]) / (T)3);
        }
    }
    if (candidate_points.size() <= max_count)
        return candidate_points;

    std::vector<T> distance(candidate_points.size(), std::numeric_limits<T>::max());
    std::vector<TV> samples;
    auto add = [&](size_t idx) {
        samples.push_back(candidate_points[idx]);
        for (size_t i = 0; i < candidate_points.size(); ++i)
            distance[i] = std::min(distance[i], (candidate_points[i] - candidate_points[idx]).squaredNorm());
    };

    for (int dx = -1; dx <= 1 && samples.size() < max_count; ++dx)
    for (int dy = -1; dy <= 1 && samples.size() < max_count; ++dy)
    for (int dz = -1; dz <= 1 && samples.size() < max_count; ++dz) {
        if (dx == 0 && dy == 0 && dz == 0) continue;
        TV dir((T)dx, (T)dy, (T)dz);
        size_t best = 0;
        T best_dot = std::numeric_limits<T>::lowest();
        for (size_t i = 0; i < candidate_points.size(); ++i) {
            T d = candidate_points[i].dot(dir);
            if (d > best_dot) { best_dot = d; best = i; }
        }
        if (distance[best] > (T)0)
            add(best);
    }

    while (samples.size() < max_count) {
        size_t far = (size_t)(std::max_element(distance.begin(), distance.end()) - distance.begin());
        if (distance[far] <= (T)0) break;
        add(far);
    }
    return samples;
}

} // namespace mesh

#endif // THREEDIM
#endif // MESH_UTILS_HPP
