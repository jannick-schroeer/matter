#ifndef MOVABLEMESH_HPP
#define MOVABLEMESH_HPP

#include "movable_general.hpp"

#ifdef THREEDIM

#include "mesh_sdf.hpp"

#include <chrono>
#include <memory>

// Dynamic rigid body with triangle-mesh geometry (3D only).
// Load-time: scale/weld/simplify, build body-frame SDF, mass properties, re-centre on CoM.
class MovableMesh : public MovableGeneral {
public:
    std::string source_file; // empty if built from arrays
    T scale = 1;
    std::vector<TV> vertices; // body frame (centre of mass at the origin)
    std::vector<mesh::Triangle> triangles;
    std::vector<TV> contact_samples; // body-frame surface points for contact tests
    std::shared_ptr<const mesh::MeshSDF> signed_distance_field;

    TV local_min = TV::Zero(); // body-frame AABB of the vertices
    TV local_max = TV::Zero();
    TV center_of_mass_offset = TV::Zero(); // centre of mass in the scaled source-mesh frame
    T volume = 0;
    bool watertight = false;

    // Apply plate impulses at the centroid of near-deepest samples (stable face resting).
    bool use_contact_patch = true;
    T contact_patch_tolerance = 0;

    // If true, penetration_depth ray-casts along exit_dir; else use closest-surface depth.
    bool ray_cast_penetration = true;

    ~MovableMesh() {}

    MovableMesh(const std::string& filename,
                BC boundary_conditions_in = BC::NoSlip,
                T friction_in = 0.0,
                std::string name_in = "movable_mesh",
                bool force_calc_in = true,
                TV center_of_mass_in = TV::Zero(),
                T mass_in = -1,
                T density_in = -1,
                T scale_in = 1,
                unsigned int max_triangles = 0,
                T sdf_voxel_size = -1,
                T hole_fill_radius = 0,
                unsigned int max_contact_samples = 128,
                TM rotation_in = TM::Identity(),
                TV linear_velocity_in = TV::Zero(),
                TV angular_velocity_in = TV::Zero())
        : MovableGeneral(boundary_conditions_in, friction_in, name_in, force_calc_in,
                         center_of_mass_in, 1, TM::Identity(), linear_velocity_in, angular_velocity_in),
          source_file(filename) {
        setup(mesh::load_mesh(filename), mass_in, density_in, scale_in, max_triangles,
              sdf_voxel_size, hole_fill_radius, max_contact_samples, rotation_in);
    }

    MovableMesh(const std::vector<TV>& vertices_in,
                const std::vector<mesh::Triangle>& triangles_in,
                BC boundary_conditions_in = BC::NoSlip,
                T friction_in = 0.0,
                std::string name_in = "movable_mesh",
                bool force_calc_in = true,
                TV center_of_mass_in = TV::Zero(),
                T mass_in = -1,
                T density_in = -1,
                T scale_in = 1,
                unsigned int max_triangles = 0,
                T sdf_voxel_size = -1,
                T hole_fill_radius = 0,
                unsigned int max_contact_samples = 128,
                TM rotation_in = TM::Identity(),
                TV linear_velocity_in = TV::Zero(),
                TV angular_velocity_in = TV::Zero())
        : MovableGeneral(boundary_conditions_in, friction_in, name_in, force_calc_in,
                         center_of_mass_in, 1, TM::Identity(), linear_velocity_in, angular_velocity_in) {
        mesh::TriMesh triangle_mesh;
        triangle_mesh.vertices = vertices_in;
        triangle_mesh.triangles = triangles_in;

        for (const mesh::Triangle& triangle : triangle_mesh.triangles) {
            for (int vertex_index : triangle) {
                if (vertex_index < 0 || vertex_index >= (int)triangle_mesh.vertices.size()) {
                    throw std::invalid_argument("MovableMesh: triangle index out of range");
                }
            }
        }

        setup(std::move(triangle_mesh), mass_in, density_in, scale_in, max_triangles,
              sdf_voxel_size, hole_fill_radius, max_contact_samples, rotation_in);
    }

    // Body-frame transforms: local = R^T (x - c), world = R local + c
    TV world_to_local(const TV& world_point) const {
        return rotation.transpose() * (world_point - center_of_mass);
    }

    TV local_to_world(const TV& local_point) const {
        return rotation * local_point + center_of_mass;
    }

    T signed_distance(const TV& world_point) const override {
        return signed_distance_field->sample(world_to_local(world_point));
    }

    bool inside(const TV& world_point) const override {
        return signed_distance_field->inside(world_to_local(world_point));
    }

    TV normal(const TV& world_point) const override {
        TV local_normal = rotation * signed_distance_field->gradient(world_to_local(world_point));
        T normal_length = local_normal.norm();
        return normal_length > (T)0 ? TV(local_normal / normal_length) : TV::Zero();
    }

    // Sphere-trace along exit_dir through the SDF; fall back to closest-surface depth.
    T penetration_depth(const TV& world_point, const TV& exit_dir) const override {
        TV local_point = world_to_local(world_point);
        T distance = signed_distance_field->sample(local_point);

        if (distance >= (T)0) {
            return (T)0;
        }

        T direction_length = exit_dir.norm();
        if (!ray_cast_penetration || direction_length < (T)1e-14) {
            return -distance;
        }

        TV local_direction = rotation.transpose() * exit_dir / direction_length;
        T distance_along_ray = 0;
        const T tolerance = (T)0.05 * signed_distance_field->voxel_size;

        for (int iteration = 0; iteration < 64 && distance < -tolerance; ++iteration) {
            distance_along_ray += std::max(-distance, tolerance);
            distance = signed_distance_field->sample(local_point + distance_along_ray * local_direction);
        }

        return distance_along_ray;
    }

    TV aabb_half_extents() const override {
        // Symmetric about CoM, hence conservative for off-centre meshes
        TV half = local_min.cwiseAbs().cwiseMax(local_max.cwiseAbs());
        TV extents;

        for (int axis = 0; axis < 3; ++axis) {
            extents[axis] = rotation.row(axis).cwiseAbs().dot(half);
        }

        return extents;
    }

    std::vector<TV> get_all_corners() const override {
        std::vector<TV> world_samples;
        world_samples.reserve(contact_samples.size());

        for (const TV& sample : contact_samples) {
            world_samples.push_back(local_to_world(sample));
        }

        return world_samples;
    }

    TV compute_contact_point(int normal_axis, int normal_sign) const override {
        TV best = center_of_mass;
        T best_projection = std::numeric_limits<T>::max();

        for (const TV& sample : contact_samples) {
            TV world_point = local_to_world(sample);
            T projection = (T)normal_sign * world_point[normal_axis];

            if (projection < best_projection) {
                best_projection = projection;
                best = world_point;
            }
        }

        return best;
    }

    TV compute_contact_patch_center(int normal_axis, int normal_sign) const override {
        if (!use_contact_patch || contact_samples.empty()) {
            return compute_contact_point(normal_axis, normal_sign);
        }

        std::vector<TV> world_samples = get_all_corners();
        T lowest = std::numeric_limits<T>::max();

        for (const TV& world_point : world_samples) {
            lowest = std::min(lowest, (T)normal_sign * world_point[normal_axis]);
        }

        TV sum = TV::Zero();
        int count = 0;

        for (const TV& world_point : world_samples) {
            if ((T)normal_sign * world_point[normal_axis] <= lowest + contact_patch_tolerance) {
                sum += world_point;
                count++;
            }
        }

        // Keep the patch centre on the deepest level for a correct lever arm
        TV center = sum / (T)count;
        center[normal_axis] = (T)normal_sign * lowest;
        return center;
    }

    T geometry_resolution() const override {
        return signed_distance_field ? signed_distance_field->voxel_size : (T)0;
    }

    void write_manifest_entry(std::ostream& out) const override {
        out << "    {\n"
            << "      \"name\": \"" << name << "\",\n"
            << "      \"type\": \"mesh\",\n"
            << "      \"file\": \"" << body_mesh_filename() << "\",\n"
            << "      \"source\": \"" << source_file << "\",\n"
            << "      \"scale\": " << scale << ",\n"
            << "      \"center_of_mass_offset\": ["
            << center_of_mass_offset(0) << ", "
            << center_of_mass_offset(1) << ", "
            << center_of_mass_offset(2) << "],\n"
            << "      \"volume\": " << volume << ",\n"
            << "      \"mass\": " << mass << ",\n"
            << "      \"watertight\": " << (watertight ? "true" : "false") << "\n"
            << "    }";
    }

    // Body-frame mesh (CoM at origin); instance with the CSV pose.
    void write_static_geometry(const std::string& output_directory) const override {
        const std::string path = output_directory + "/" + body_mesh_filename();
        std::ofstream out(path);

        if (!out) {
            std::cerr << "Could not write body mesh: " << path << std::endl;
            return;
        }

        out << std::setprecision(10) << "o " << name << "\n";

        for (const TV& vertex : vertices) {
            out << "v " << vertex(0) << " " << vertex(1) << " " << vertex(2) << "\n";
        }

        for (const mesh::Triangle& triangle : triangles) {
            out << "f " << triangle[0] + 1 << " " << triangle[1] + 1 << " " << triangle[2] + 1 << "\n";
        }
    }

    void write_obj_geometry(std::ostream& out, int& vertex_offset) const override {
        out << "g " << name << "\n";

        for (const TV& vertex : vertices) {
            TV world = local_to_world(vertex);
            out << "v " << world(0) << " " << world(1) << " " << world(2) << "\n";
        }

        const int base = vertex_offset + 1;

        for (const mesh::Triangle& triangle : triangles) {
            out << "f " << base + triangle[0] << " " << base + triangle[1] << " " << base + triangle[2] << "\n";
        }

        vertex_offset += (int)vertices.size();
    }

private:
    std::string body_mesh_filename() const {
        return "mesh_" + name + ".obj";
    }

    void setup(mesh::TriMesh triangle_mesh,
               T mass_in,
               T density_in,
               T scale_in,
               unsigned int max_triangles,
               T sdf_voxel_size,
               T hole_fill_radius,
               unsigned int max_contact_samples,
               const TM& rotation_in) {
        auto start_time = std::chrono::steady_clock::now();

        if (!(mass_in > 0) && !(density_in > 0)) {
            throw std::invalid_argument("MovableMesh '" + name + "': give a positive mass or density");
        }
        if (!(scale_in > 0)) {
            throw std::invalid_argument("MovableMesh '" + name + "': scale must be positive");
        }
        if (triangle_mesh.triangles.empty()) {
            throw std::invalid_argument("MovableMesh '" + name + "': mesh has no triangles");
        }

        scale = scale_in;
        rotation = rotation_in;

        for (TV& vertex : triangle_mesh.vertices) {
            vertex *= scale;
        }

        const size_t original_triangle_count = triangle_mesh.triangles.size();
        mesh::weld_vertices(triangle_mesh);
        mesh::decimate(triangle_mesh, max_triangles);

        mesh::EdgeReport edge_report = mesh::check_edges(triangle_mesh);
        watertight = edge_report.watertight();

        TV bound_min, bound_max;
        triangle_mesh.bounds(bound_min, bound_max);

        T voxel_size = sdf_voxel_size > 0
                           ? sdf_voxel_size
                           : (bound_max - bound_min).maxCoeff() / (T)64;
        auto distance_field = std::make_shared<mesh::MeshSDF>(triangle_mesh, voxel_size, hole_fill_radius);

        mesh::MassProperties mass_properties;
        if (watertight) {
            mass_properties = mesh::tetrahedra_mass_properties(triangle_mesh);

            if (mass_properties.volume < 0) { // inward-facing: flip winding
                for (mesh::Triangle& triangle : triangle_mesh.triangles) {
                    std::swap(triangle[1], triangle[2]);
                }
                mass_properties = mesh::tetrahedra_mass_properties(triangle_mesh);
            }
        }

        if (!watertight || !(mass_properties.volume > 0)) {
            std::cerr << "WARNING: MovableMesh '" << name << "' is not watertight ("
                      << edge_report.boundary_edges << " boundary, "
                      << edge_report.nonmanifold_edges << " non-manifold, "
                      << edge_report.inconsistent_edges << " inconsistently oriented edges). "
                      << "Using voxelised mass properties from the SDF." << std::endl;
            mass_properties = distance_field->voxel_mass_properties();

            if (!(mass_properties.volume > 0)) {
                throw std::runtime_error("MovableMesh '" + name + "': mesh encloses no volume at voxel size "
                                         + std::to_string(voxel_size));
            }
        }

        volume = mass_properties.volume;
        mass = mass_in > 0 ? mass_in : density_in * volume;
        inertia_tensor = mass_properties.inertia(mass);
        center_of_mass_offset = mass_properties.centroid;

        // Re-centre everything on the centre of mass
        for (TV& vertex : triangle_mesh.vertices) {
            vertex -= center_of_mass_offset;
        }
        distance_field->translate(-center_of_mass_offset);
        signed_distance_field = distance_field;

        vertices = std::move(triangle_mesh.vertices);
        triangles = std::move(triangle_mesh.triangles);
        local_min = bound_min - center_of_mass_offset;
        local_max = bound_max - center_of_mass_offset;

        mesh::TriMesh recentred_mesh;
        recentred_mesh.vertices = vertices;
        recentred_mesh.triangles = triangles;
        contact_samples = mesh::select_contact_samples(recentred_mesh, max_contact_samples);
        contact_patch_tolerance = (T)0.01 * (local_max - local_min).maxCoeff();

        T elapsed_seconds = std::chrono::duration<T>(std::chrono::steady_clock::now() - start_time).count();
        std::cout << "MovableMesh '" << name << "': " << original_triangle_count << " -> " << triangles.size()
                  << " triangles, volume " << volume << ", mass " << mass
                  << ", SDF " << signed_distance_field->node_count[0]
                  << "x" << signed_distance_field->node_count[1]
                  << "x" << signed_distance_field->node_count[2]
                  << " @ " << voxel_size
                  << ", " << contact_samples.size() << " contact samples (" << elapsed_seconds << " s)"
                  << std::endl;
    }
};

#endif // THREEDIM
#endif // MOVABLEMESH_HPP
