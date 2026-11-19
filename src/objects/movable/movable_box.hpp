#ifndef MOVABLEBOX_HPP
#define MOVABLEBOX_HPP

#include "movable_general.hpp"

// Dynamic rigid box. Pose lives on MovableGeneral (center_of_mass, orientation, ...).
// In 2D, inside/normal use the current orientation. In 3D, the box is axis-aligned
// until MovableGeneral stores a full orientation.
class MovableBox : public MovableGeneral {
public:
    TV size; // full side lengths

    ~MovableBox() {}

    MovableBox(BC boundary_conditions_in = BC::NoSlip,
               T friction_in = 0.0,
               std::string name_in = "movable_box",
               bool force_calc_in = true,
               TV size_in = TV::Ones(),
               TV center_of_mass_in = TV::Zero(),
               T mass_in = 1,
#ifdef THREEDIM
               TM inertia_tensor_in = TM::Zero(),
               TV linear_velocity_in = TV::Zero(),
               TV angular_velocity_in = TV::Zero()
#else
               T moment_of_inertia_in = -1,
               TV linear_velocity_in = TV::Zero(),
               T angular_velocity_in = 0,
               T orientation_in = 0
#endif
               )
        : MovableGeneral(boundary_conditions_in,
                         friction_in,
                         name_in,
                         force_calc_in,
                         center_of_mass_in,
                         mass_in,
#ifdef THREEDIM
                         (inertia_tensor_in.isZero()
                              ? default_inertia_tensor(mass_in, size_in)
                              : inertia_tensor_in),
                         linear_velocity_in,
                         angular_velocity_in
#else
                         (moment_of_inertia_in < 0
                              ? default_moment_of_inertia(mass_in, size_in)
                              : moment_of_inertia_in),
                         linear_velocity_in,
                         angular_velocity_in,
                         orientation_in
#endif
                         ),
          size(size_in) {}

    bool inside(const TV& world_point) const override {
        TV local_point = world_to_local(world_point - center_of_mass);
        TV half = (T)0.5 * size;

        for (int i = 0; i < TV::RowsAtCompileTime; ++i) {
            if (std::abs(local_point[i]) > half[i]) {
                return false;
            }
        }
        return true;
    }

    TV normal(const TV& world_point) const override {
        TV local_point = world_to_local(world_point - center_of_mass);
        TV half = (T)0.5 * size;

        TV n_local = TV::Zero();
        int axis = 0;
        T max_dist = std::abs(local_point[0] / half[0]);

        for (int i = 1; i < TV::RowsAtCompileTime; ++i) {
            T dist = std::abs(local_point[i] / half[i]);
            if (dist > max_dist) {
                max_dist = dist;
                axis = i;
            }
        }

        n_local[axis] = (local_point[axis] >= 0) ? (T)1 : (T)-1;
        return local_to_world(n_local);
    }

    TV aabb_half_extents() const override {
        TV h = (T)0.5 * size;
#ifdef THREEDIM
        return h; // axis-aligned until 3D orientation exists
#else
        // World AABB of a 2D box rotated by orientation
        T ct = std::abs(std::cos(orientation));
        T st = std::abs(std::sin(orientation));
        TV ext;
        ext(0) = ct * h(0) + st * h(1);
        ext(1) = st * h(0) + ct * h(1);
        return ext;
#endif
    }

    void write_rigid_csv_header(std::ostream& out) const override {
#ifdef THREEDIM
        out << "frame,time,cx,cy,cz,vx,vy,vz,ox,oy,oz,sx,sy,sz\n";
#else
        out << "frame,time,cx,cy,vx,vy,orientation,omega,sx,sy\n";
#endif
    }

    void write_rigid_csv_row(std::ostream& out, int frame, T time) const override {
        out << frame << "," << time << ","
            << std::fixed << std::setprecision(10)
            << center_of_mass(0) << "," << center_of_mass(1)
#ifdef THREEDIM
            << "," << center_of_mass(2)
#endif
            << "," << linear_velocity(0) << "," << linear_velocity(1)
#ifdef THREEDIM
            << "," << linear_velocity(2)
            << "," << angular_velocity(0) << "," << angular_velocity(1) << "," << angular_velocity(2)
#else
            << "," << orientation << "," << angular_velocity
#endif
            << "," << size(0) << "," << size(1)
#ifdef THREEDIM
            << "," << size(2)
#endif
            << "\n";
    }

    void write_obj_geometry(std::ostream& out, int& vertex_offset) const override {
        out << "g " << name << "\n";
#ifdef THREEDIM
        const TV half = (T)0.5 * size;
        const TV corners[] = {
            TV(-half(0), -half(1), -half(2)),
            TV( half(0), -half(1), -half(2)),
            TV( half(0),  half(1), -half(2)),
            TV(-half(0),  half(1), -half(2)),
            TV(-half(0), -half(1),  half(2)),
            TV( half(0), -half(1),  half(2)),
            TV( half(0),  half(1),  half(2)),
            TV(-half(0),  half(1),  half(2))
        };
        for (const TV& corner : corners) {
            const TV world = center_of_mass + corner;
            out << "v " << world(0) << " " << world(1) << " " << world(2) << "\n";
        }
        const int base = vertex_offset + 1;
        out << "f " << base     << " " << base + 3 << " " << base + 2 << " " << base + 1 << "\n"
            << "f " << base + 4 << " " << base + 5 << " " << base + 6 << " " << base + 7 << "\n"
            << "f " << base     << " " << base + 1 << " " << base + 5 << " " << base + 4 << "\n"
            << "f " << base + 1 << " " << base + 2 << " " << base + 6 << " " << base + 5 << "\n"
            << "f " << base + 2 << " " << base + 3 << " " << base + 7 << " " << base + 6 << "\n"
            << "f " << base + 3 << " " << base     << " " << base + 4 << " " << base + 7 << "\n";
        vertex_offset += 8;
#else
        const T cosine = std::cos(orientation);
        const T sine = std::sin(orientation);
        const T half_x = (T)0.5 * size(0);
        const T half_y = (T)0.5 * size(1);
        const T local_x[] = {-half_x, half_x, half_x, -half_x};
        const T local_y[] = {-half_y, -half_y, half_y, half_y};
        for (int i = 0; i < 4; ++i) {
            const T x = center_of_mass(0) + cosine * local_x[i] - sine * local_y[i];
            const T y = center_of_mass(1) + sine * local_x[i] + cosine * local_y[i];
            out << "v " << x << " " << y << " 0\n";
        }
        const int base = vertex_offset + 1;
        out << "f " << base << " " << base + 1 << " " << base + 2 << " " << base + 3 << "\n";
        vertex_offset += 4;
#endif
    }

private:
    static T default_moment_of_inertia(T mass_in, const TV& size_in) {
        // Rectangle about center of mass: I_z = m (Lx^2 + Ly^2) / 12
        return mass_in * (size_in[0] * size_in[0] + size_in[1] * size_in[1]) / (T)12;
    }

#ifdef THREEDIM
    static TM default_inertia_tensor(T mass_in, const TV& size_in) {
        // Axis-aligned box about center of mass (principal moments).
        T length_x_squared = size_in[0] * size_in[0];
        T length_y_squared = size_in[1] * size_in[1];
        T length_z_squared = size_in[2] * size_in[2];
        TM I = TM::Zero();
        I(0, 0) = mass_in * (length_y_squared + length_z_squared) / (T)12;
        I(1, 1) = mass_in * (length_x_squared + length_z_squared) / (T)12;
        I(2, 2) = mass_in * (length_x_squared + length_y_squared) / (T)12;
        return I;
    }
#endif

    // d = world_point - center_of_mass (already relative to CoM)
    TV world_to_local(const TV& d) const {
#ifdef THREEDIM
        // Axis-aligned until 3D orientation exists on MovableGeneral.
        return d;
#else
        T cos_orientation = std::cos(orientation);
        T sin_orientation = std::sin(orientation);
        TV local_point;
        local_point[0] =  cos_orientation * d[0] + sin_orientation * d[1];
        local_point[1] = -sin_orientation * d[0] + cos_orientation * d[1];
        return local_point;
#endif
    }

    TV local_to_world(const TV& local_point) const {
#ifdef THREEDIM
        return local_point;
#else
        T cos_orientation = std::cos(orientation);
        T sin_orientation = std::sin(orientation);
        TV world_point;
        world_point[0] = cos_orientation * local_point[0] - sin_orientation * local_point[1];
        world_point[1] = sin_orientation * local_point[0] + cos_orientation * local_point[1];
        return world_point;
#endif
    }
};

#endif // MOVABLEBOX_HPP
