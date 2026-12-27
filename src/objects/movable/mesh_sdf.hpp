#ifndef MESH_SDF_HPP
#define MESH_SDF_HPP

#include "mesh_utils.hpp"

#ifdef THREEDIM

namespace mesh {

// Bounding volume hierarchy for closest-point queries (build time only).

class TriangleBVH {
public:
    explicit TriangleBVH(const TriMesh& mesh_in) : mesh(mesh_in) {
        size_t triangle_count = mesh.triangles.size();
        order.resize(triangle_count);
        centroids.resize(triangle_count);
        for (size_t i = 0; i < triangle_count; ++i) {
            order[i] = (int)i;
            const Triangle& triangle = mesh.triangles[i];
            centroids[i] = (mesh.vertices[triangle[0]] + mesh.vertices[triangle[1]] + mesh.vertices[triangle[2]]) / (T)3;
        }
        nodes.reserve(2 * triangle_count / leaf_size + 1);
        if (triangle_count > 0)
            build(0, (int)triangle_count);
    }

    // Unsigned distance from p to the closest triangle
    T distance(const TV& point) const {
        T best = std::numeric_limits<T>::max();
        if (nodes.empty()) return best;
        int stack[64];
        int top = 0;
        stack[top++] = 0;
        while (top > 0) {
            const Node& node = nodes[stack[--top]];
            if (box_distance_sq(point, node.bound_min, node.bound_max) >= best)
                continue;
            if (node.count > 0) {
                for (int i = node.start; i < node.start + node.count; ++i) {
                    const Triangle& triangle = mesh.triangles[order[i]];
                    T distance_squared = (closest_point_on_triangle(point, mesh.vertices[triangle[0]], mesh.vertices[triangle[1]], mesh.vertices[triangle[2]]) - point).squaredNorm();
                    best = std::min(best, distance_squared);
                }
            } else {
                // Visit the nearer child first so its result prunes the farther one
                T distance_left = box_distance_sq(point, nodes[node.left].bound_min, nodes[node.left].bound_max);
                T distance_right = box_distance_sq(point, nodes[node.right].bound_min, nodes[node.right].bound_max);
                if (distance_left < distance_right) { stack[top++] = node.right; stack[top++] = node.left; }
                else                                { stack[top++] = node.left;  stack[top++] = node.right; }
            }
        }
        return std::sqrt(best);
    }

    // Ericson, Real-Time Collision Detection, 5.1.5
    static TV closest_point_on_triangle(const TV& p, const TV& a, const TV& b, const TV& c) {
        TV ab = b - a, ac = c - a, ap = p - a;
        T d1 = ab.dot(ap), d2 = ac.dot(ap);
        if (d1 <= 0 && d2 <= 0) return a;
        TV bp = p - b;
        T d3 = ab.dot(bp), d4 = ac.dot(bp);
        if (d3 >= 0 && d4 <= d3) return b;
        T vc = d1 * d4 - d3 * d2;
        if (vc <= 0 && d1 >= 0 && d3 <= 0) return a + (d1 / (d1 - d3)) * ab;
        TV cp = p - c;
        T d5 = ab.dot(cp), d6 = ac.dot(cp);
        if (d6 >= 0 && d5 <= d6) return c;
        T vb = d5 * d2 - d1 * d6;
        if (vb <= 0 && d2 >= 0 && d6 <= 0) return a + (d2 / (d2 - d6)) * ac;
        T va = d3 * d6 - d5 * d4;
        if (va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0)
            return b + ((d4 - d3) / ((d4 - d3) + (d5 - d6))) * (c - b);
        T denom = (T)1 / (va + vb + vc);
        return a + ab * (vb * denom) + ac * (vc * denom);
    }

private:
    struct Node {
        TV bound_min, bound_max;
        int left = -1, right = -1;
        int start = 0, count = 0; // count > 0 marks a leaf
    };
    static constexpr int leaf_size = 4;

    const TriMesh& mesh;
    std::vector<int> order;
    std::vector<TV> centroids;
    std::vector<Node> nodes;

    static T box_distance_sq(const TV& point, const TV& bound_min, const TV& bound_max) {
        TV delta = (bound_min - point).cwiseMax(point - bound_max).cwiseMax(TV::Zero());
        return delta.squaredNorm();
    }

    int build(int start, int end) {
        int index = (int)nodes.size();
        nodes.emplace_back();
        TV bound_min = TV::Constant(std::numeric_limits<T>::max());
        TV bound_max = TV::Constant(std::numeric_limits<T>::lowest());
        TV centroid_min = bound_min, centroid_max = bound_max;
        for (int i = start; i < end; ++i) {
            const Triangle& t = mesh.triangles[order[i]];
            for (int v : t) {
                bound_min = bound_min.cwiseMin(mesh.vertices[v]);
                bound_max = bound_max.cwiseMax(mesh.vertices[v]);
            }
            centroid_min = centroid_min.cwiseMin(centroids[order[i]]);
            centroid_max = centroid_max.cwiseMax(centroids[order[i]]);
        }
        nodes[index].bound_min = bound_min;
        nodes[index].bound_max = bound_max;

        int axis;
        (centroid_max - centroid_min).maxCoeff(&axis);
        if (end - start <= leaf_size || centroid_max(axis) - centroid_min(axis) <= (T)0) {
            nodes[index].start = start;
            nodes[index].count = end - start;
            return index;
        }
        int mid = (start + end) / 2;
        std::nth_element(order.begin() + start, order.begin() + mid, order.begin() + end,
                         [&](int a, int b) { return centroids[a](axis) < centroids[b](axis); });
        int left = build(start, mid);
        int right = build(mid, end);
        nodes[index].left = left;
        nodes[index].right = right;
        return index;
    }
};

// Dense signed distance field on a regular grid (negative inside).

class MeshSDF {
public:
    TV origin = TV::Zero(); // position of node (0,0,0)
    T voxel_size = 1;
    int node_count[3] = {0, 0, 0};
    std::vector<float> signed_distances;

    MeshSDF() {}

    MeshSDF(const TriMesh& mesh, T voxel_size, T hole_fill_radius = 0) {
        build(mesh, voxel_size, hole_fill_radius);
    }

    TV grid_min() const { return origin; }
    TV grid_max() const { return origin + voxel_size * TV((T)(node_count[0] - 1), (T)(node_count[1] - 1), (T)(node_count[2] - 1)); }

    // Trilinear interpolation; outside the grid, extend by distance to the boundary.
    T sample(const TV& point) const {
        TV grid_coord = (point - origin) / voxel_size;
        TV clamped;
        T outside_sq = 0;
        for (int d = 0; d < 3; ++d) {
            T last_node = (T)(node_count[d] - 1);
            clamped(d) = std::min(std::max(grid_coord(d), (T)0), last_node);
            T diff = (grid_coord(d) - clamped(d)) * voxel_size;
            outside_sq += diff * diff;
        }
        T value = interpolate(clamped);
        return outside_sq > 0 ? value + std::sqrt(outside_sq) : value;
    }

    bool inside(const TV& point) const {
        TV grid_coord = (point - origin) / voxel_size;
        for (int d = 0; d < 3; ++d)
            if (!(grid_coord(d) >= (T)0 && grid_coord(d) <= (T)(node_count[d] - 1)))
                return false;
        return interpolate(grid_coord) <= (T)0;
    }

    // Central-difference gradient of the interpolated field
    TV gradient(const TV& point) const {
        TV grad;
        for (int d = 0; d < 3; ++d) {
            TV e = TV::Zero();
            e(d) = voxel_size;
            grad(d) = (sample(point + e) - sample(point - e)) / ((T)2 * voxel_size);
        }
        return grad;
    }

    // Mass properties (unit density) from voxel occupancy estimated via signed distance.
    MassProperties voxel_mass_properties() const {
        MassProperties mass_properties;
        T cell_volume = voxel_size * voxel_size * voxel_size;
        TV first = TV::Zero();
        TM second = TM::Zero();
        for (int k = 0; k < node_count[2]; ++k)
        for (int j = 0; j < node_count[1]; ++j)
        for (int i = 0; i < node_count[0]; ++i) {
            T occupancy = std::min(std::max((T)0.5 - (T)signed_distances[index(i, j, k)] / voxel_size, (T)0), (T)1);
            if (occupancy <= 0) continue;
            T vol = occupancy * cell_volume;
            TV position = origin + voxel_size * TV((T)i, (T)j, (T)k);
            mass_properties.volume += vol;
            first += vol * position;
            second += vol * (position * position.transpose() + (voxel_size * voxel_size / (T)12) * TM::Identity());
        }
        if (mass_properties.volume > 0) {
            mass_properties.centroid = first / mass_properties.volume;
            mass_properties.second_moment = second - mass_properties.volume * mass_properties.centroid * mass_properties.centroid.transpose();
        }
        return mass_properties;
    }

    void translate(const TV& offset) { origin += offset; }

private:
    size_t index(int i, int j, int k) const {
        return (size_t)i + (size_t)node_count[0] * ((size_t)j + (size_t)node_count[1] * (size_t)k);
    }

    T interpolate(const TV& grid_coord) const {
        int i = std::min((int)grid_coord(0), node_count[0] - 2);
        int j = std::min((int)grid_coord(1), node_count[1] - 2);
        int k = std::min((int)grid_coord(2), node_count[2] - 2);
        T fx = grid_coord(0) - i, fy = grid_coord(1) - j, fz = grid_coord(2) - k;
        size_t stride_x = 1, stride_y = (size_t)node_count[0], stride_z = (size_t)node_count[0] * node_count[1];
        size_t base = index(i, j, k);
        T c00 = signed_distances[base]                    * (1 - fx) + signed_distances[base + stride_x]                    * fx;
        T c10 = signed_distances[base + stride_y]           * (1 - fx) + signed_distances[base + stride_y + stride_x]           * fx;
        T c01 = signed_distances[base + stride_z]           * (1 - fx) + signed_distances[base + stride_z + stride_x]           * fx;
        T c11 = signed_distances[base + stride_z + stride_y] * (1 - fx) + signed_distances[base + stride_z + stride_y + stride_x] * fx;
        T c0 = c00 * (1 - fy) + c10 * fy;
        T c1 = c01 * (1 - fy) + c11 * fy;
        return c0 * (1 - fz) + c1 * fz;
    }

    void build(const TriMesh& mesh, T voxel_size, T hole_fill_radius) {
        if (mesh.triangles.empty())
            throw std::runtime_error("Cannot build an SDF from a mesh without triangles");
        this->voxel_size = voxel_size;
        const int padding = 3 + (int)std::ceil(std::max(hole_fill_radius, (T)0) / this->voxel_size);
        TV bound_min, bound_max;
        mesh.bounds(bound_min, bound_max);
        origin = bound_min - (T)padding * this->voxel_size * TV::Ones();
        for (int d = 0; d < 3; ++d)
            node_count[d] = std::max(2, (int)std::ceil((bound_max(d) - bound_min(d)) / this->voxel_size) + 2 * padding + 1);

        size_t total = (size_t)node_count[0] * node_count[1] * node_count[2];
        std::vector<uint8_t> votes(total, 0);
        for (int axis = 0; axis < 3; ++axis)
            cast_axis_rays(mesh, axis, votes);

        TriangleBVH bvh(mesh);
        signed_distances.resize(total);
        #pragma omp parallel for schedule(dynamic, 1)
        for (int k = 0; k < node_count[2]; ++k)
            for (int j = 0; j < node_count[1]; ++j)
                for (int i = 0; i < node_count[0]; ++i) {
                    size_t id = index(i, j, k);
                    T dist = bvh.distance(origin + this->voxel_size * TV((T)i, (T)j, (T)k));
                    // Majority of 6 ray votes (>= 3) marks interior; sheets stay outside.
                    signed_distances[id] = (float)(votes[id] >= 3 ? -dist : dist);
                }

        fill_holes(hole_fill_radius);
    }

    // Morphological closing: flood outside from the boundary, then grow back by radius.
    // Unreached outside (voids / narrow openings) becomes solid.
    void fill_holes(T radius) {
        const size_t total = signed_distances.size();
        auto coords = [&](size_t id, int& i, int& j, int& k) {
            i = (int)(id % node_count[0]); j = (int)((id / node_count[0]) % node_count[1]); k = (int)(id / ((size_t)node_count[0] * node_count[1]));
        };
        auto for_neighbours = [&](size_t id, auto&& visit) {
            int i, j, k;
            coords(id, i, j, k);
            if (i > 0) visit(index(i - 1, j, k));
            if (i < node_count[0] - 1) visit(index(i + 1, j, k));
            if (j > 0) visit(index(i, j - 1, k));
            if (j < node_count[1] - 1) visit(index(i, j + 1, k));
            if (k > 0) visit(index(i, j, k - 1));
            if (k < node_count[2] - 1) visit(index(i, j, k + 1));
        };

        // Flood from the boundary through nodes farther than radius from the surface
        std::vector<uint8_t> outside(total, 0);
        std::vector<size_t> stack;
        auto flood = [&](size_t id) {
            if (!outside[id] && signed_distances[id] > (float)radius) {
                outside[id] = 1;
                stack.push_back(id);
            }
        };
        for (size_t id = 0; id < total; ++id) {
            int i, j, k;
            coords(id, i, j, k);
            if (i == 0 || j == 0 || k == 0 || i == node_count[0] - 1 || j == node_count[1] - 1 || k == node_count[2] - 1)
                flood(id);
        }
        while (!stack.empty()) {
            size_t id = stack.back();
            stack.pop_back();
            for_neighbours(id, flood);
        }

        // Grow the flooded region back by radius
        if (radius > 0) {
            std::vector<size_t> source(total, total);
            std::vector<size_t> front, next;
            for (size_t id = 0; id < total; ++id)
                if (outside[id]) { source[id] = id; front.push_back(id); }
            auto position = [&](size_t id) -> TV {
                int i, j, k;
                coords(id, i, j, k);
                return TV((T)i, (T)j, (T)k) * voxel_size;
            };
            const T reach = radius + (T)0.5 * voxel_size;
            while (!front.empty()) {
                next.clear();
                for (size_t id : front) {
                    TV src = position(source[id]);
                    for_neighbours(id, [&](size_t nb) {
                        if (outside[nb] || signed_distances[nb] <= 0) return;
                        if ((position(nb) - src).norm() > reach) return;
                        outside[nb] = 1;
                        source[nb] = source[id];
                        next.push_back(nb);
                    });
                }
                front.swap(next);
            }
        }

        for (size_t id = 0; id < total; ++id)
            if (!outside[id] && signed_distances[id] > 0)
                signed_distances[id] = -signed_distances[id];
    }

    // Cast rays along `axis`; each node votes inside if winding != 0 or odd crossings.
    void cast_axis_rays(const TriMesh& mesh, int axis, std::vector<uint8_t>& votes) const {
        const int a1 = (axis + 1) % 3, a2 = (axis + 2) % 3;
        const int count1 = node_count[a1], count2 = node_count[a2];
        // Irrational shift keeps rays off vertices/edges of grid-aligned meshes
        const T shift1 = (T)1.234567e-4 * voxel_size, shift2 = (T)2.718281e-4 * voxel_size;

        struct Crossing { T t; int sign; };
        std::vector<std::vector<Crossing>> columns((size_t)count1 * count2);

        for (const Triangle& tri : mesh.triangles) {
            const TV& A = mesh.vertices[tri[0]];
            const TV& B = mesh.vertices[tri[1]];
            const TV& C = mesh.vertices[tri[2]];
            TV nrm = (B - A).cross(C - A);
            if (nrm(axis) == 0) continue; // parallel to the rays

            T lo1 = std::min({A(a1), B(a1), C(a1)}), hi1 = std::max({A(a1), B(a1), C(a1)});
            T lo2 = std::min({A(a2), B(a2), C(a2)}), hi2 = std::max({A(a2), B(a2), C(a2)});
            int j0 = std::max(0, (int)std::ceil((lo1 - origin(a1) - shift1) / voxel_size));
            int j1 = std::min(count1 - 1, (int)std::floor((hi1 - origin(a1) - shift1) / voxel_size));
            int k0 = std::max(0, (int)std::ceil((lo2 - origin(a2) - shift2) / voxel_size));
            int k1 = std::min(count2 - 1, (int)std::floor((hi2 - origin(a2) - shift2) / voxel_size));

            for (int k = k0; k <= k1; ++k)
            for (int j = j0; j <= j1; ++j) {
                T p1 = origin(a1) + voxel_size * j + shift1;
                T p2 = origin(a2) + voxel_size * k + shift2;
                // Barycentric coordinates in the (a1, a2) plane
                T e0 = (B(a1) - p1) * (C(a2) - p2) - (B(a2) - p2) * (C(a1) - p1);
                T e1 = (C(a1) - p1) * (A(a2) - p2) - (C(a2) - p2) * (A(a1) - p1);
                T e2 = (A(a1) - p1) * (B(a2) - p2) - (A(a2) - p2) * (B(a1) - p1);
                bool all_pos = e0 >= 0 && e1 >= 0 && e2 >= 0;
                bool all_neg = e0 <= 0 && e1 <= 0 && e2 <= 0;
                if (!(all_pos || all_neg)) continue;
                T sum = e0 + e1 + e2;
                if (sum == 0) continue;
                T t = (e0 * A(axis) + e1 * B(axis) + e2 * C(axis)) / sum;
                columns[(size_t)j + (size_t)count1 * k].push_back({t, nrm(axis) > 0 ? 1 : -1});
            }
        }

        #pragma omp parallel for schedule(dynamic, 16)
        for (int col = 0; col < count1 * count2; ++col) {
            auto& crossings = columns[col];
            if (crossings.empty()) continue;
            std::sort(crossings.begin(), crossings.end(), [](const Crossing& x, const Crossing& y) { return x.t < y.t; });
            int total_winding = 0;
            for (const Crossing& c : crossings) total_winding += c.sign;
            const int total_count = (int)crossings.size();

            int j = col % count1, k = col / count1;
            int idx[3];
            idx[a1] = j;
            idx[a2] = k;
            size_t c = 0;
            int winding_before = 0, count_before = 0;
            for (int i = 0; i < node_count[axis]; ++i) {
                T x = origin(axis) + voxel_size * i;
                while (c < crossings.size() && crossings[c].t < x) {
                    winding_before += crossings[c].sign;
                    count_before++;
                    c++;
                }
                int winding_after = total_winding - winding_before;
                int count_after = total_count - count_before;
                idx[axis] = i;
                size_t id = index(idx[0], idx[1], idx[2]);
                votes[id] += (winding_before != 0 || (count_before & 1)) ? 1 : 0;
                votes[id] += (winding_after  != 0 || (count_after  & 1)) ? 1 : 0;
            }
        }
    }
};

} // namespace mesh

#endif // THREEDIM
#endif // MESH_SDF_HPP
