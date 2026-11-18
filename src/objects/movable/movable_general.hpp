#ifndef MOVABLEGENERAL_HPP
#define MOVABLEGENERAL_HPP

#include "../object_general.hpp"
#include "../object_plate.hpp"
#include <memory>
#include <vector>

// Intermediate base for dynamic rigid bodies.
// Geometry (inside / normal) stays on concrete leaves (e.g. MovableBox).
// This is the same as ObjectGeneral, but with additional properties for motion.

class MovableGeneral : public ObjectGeneral {
public:
    TV center_of_mass;
    TV linear_velocity;
    T mass;

#ifdef THREEDIM // In 3D we use a vector for the angular velocity and a tensor for the inertia tensor about the center of mass
    TV angular_velocity = TV::Zero();
    TV angular_torque = TV::Zero();
    TM inertia_tensor = TM::Identity(); // inertia tensor about the center of mass
#else // In 2D we use a scalar for the angular velocity and a scalar for the moment of inertia about the center of mass
    T orientation = 0; // orientation (rad)
    T angular_velocity = 0;
    T angular_torque = 0;
    T moment_of_inertia = 1; // moment of inertia about the center of mass
#endif

    MovableGeneral(
        BC boundary_conditions_in,
        T friction_in,
        std::string name_in,
        bool force_calc_in,
        TV center_of_mass_in,
        T mass_in,
#ifdef THREEDIM
        TM inertia_tensor_in = TM::Identity(),
        TV linear_velocity_in = TV::Zero(),
        TV angular_velocity_in = TV::Zero()
#else
        T moment_of_inertia_in = 1,
        TV linear_velocity_in = TV::Zero(),
        T angular_velocity_in = 0,
        T orientation_in = 0
#endif
        ): ObjectGeneral(
            boundary_conditions_in, friction_in, name_in, force_calc_in),
            center_of_mass(center_of_mass_in),
            linear_velocity(linear_velocity_in),
            mass(mass_in),
#ifdef THREEDIM
            angular_velocity(angular_velocity_in),
            inertia_tensor(inertia_tensor_in)
#else
            orientation(orientation_in),
            angular_velocity(angular_velocity_in),
            moment_of_inertia(moment_of_inertia_in)
#endif
    {}

    virtual ~MovableGeneral() {}

    // World-space rigid velocity at X in world frame: velocity of the center of mass + angular velocity x (X - center of mass)
    TV v_object(T /*time*/, const TV& world_point) const override {
#ifdef THREEDIM
        return linear_velocity + angular_velocity.cross(world_point - center_of_mass);
#else
        TV r = world_point - center_of_mass;
        // 2D: omega * r = omega * (r_y, -r_x)
        return linear_velocity + TV(-angular_velocity * r(1), angular_velocity * r(0));
#endif
    }

    // Prefer advance(dt, gravity) from the simulation loop; absolute-time kinematic move is unused.
    void move(T /*time*/) override {}

    void clear_forces() override {
        force.setZero();
#ifdef THREEDIM
        angular_torque.setZero();
#else
        angular_torque = 0;
#endif
    }

    void advance(T delta_time, const TV& gravity_vector) override {
        apply_gravity(gravity_vector);
        integrate(delta_time);
    }

    void add_force(const TV& f) {
        force += f;
    }

    // Force at world point X -> force at center of mass + torque = force at center of mass + (X - center of mass) x f
    void add_force_at(const TV& force_vector, const TV& world_point) {
        force += force_vector;
        TV r = world_point - center_of_mass;
#ifdef THREEDIM
        angular_torque += r.cross(force_vector);
#else
        angular_torque += r(0) * force_vector(1) - r(1) * force_vector(0); // (r x f) * z-hat = r_x * f_y - r_y * f_x
#endif
    }

    void apply_gravity(const TV& gravity_vector) {
        force += mass * gravity_vector; // force at center of mass + gravity = force at center of mass + mass * gravity
    }

    void apply_impulse(const TV& impulse_vector, const TV& world_point) {
        linear_velocity += impulse_vector / mass;
        TV r = world_point - center_of_mass;
#ifdef THREEDIM
        angular_impulse_to_angular_velocity(r.cross(impulse_vector));
#else
        angular_velocity += (r(0) * impulse_vector(1) - r(1) * impulse_vector(0)) / moment_of_inertia;
#endif
    }

    void integrate_velocities(T delta_time) {
        linear_velocity += (delta_time / mass) * force;
#ifdef THREEDIM
        // Assumes inertia_tensor is the world-frame inertia (or body ~ world if not rotating the tensor yet).
        angular_velocity += delta_time * inertia_tensor.ldlt().solve(angular_torque);
#else
        angular_velocity += delta_time * angular_torque / moment_of_inertia;
#endif
    }

    void integrate_pose(T delta_time) {
        center_of_mass += delta_time * linear_velocity;
#ifdef THREEDIM
        // First-order angular update; sufficient until a proper quaternion/R is introduced.
        T angular_velocity_magnitude = angular_velocity.norm();
        if (angular_velocity_magnitude > 0) {
            // Leaf classes that store orientation should override / extend this.
            (void)angular_velocity_magnitude;
        }
#else
        orientation += delta_time * angular_velocity;
#endif
    }

    void integrate(T delta_time) {
        integrate_velocities(delta_time);
        integrate_pose(delta_time);
    }

    // World-space AABB half-extents for plate collisions. Leaves override.
    virtual TV aabb_half_extents() const {
        return TV::Zero();
    }

    // Project out of plates and kill inward normal velocity (like particle BC).
    void resolve_plate_collisions(const std::vector<std::unique_ptr<ObjectPlate>>& plates) {
        TV half = aabb_half_extents();
        if (half.isZero())
            return;

        for (const auto& plate_ptr : plates) {
            const ObjectPlate& plate = *plate_ptr;

            if (plate.plate_type == PlateType::bottom) {
                T min_y = center_of_mass(1) - half(1);
                if (min_y >= plate.pos_object)
                    continue;
                center_of_mass(1) += plate.pos_object - min_y;
                if (linear_velocity(1) < plate.vy_object) {
                    apply_plate_contact(plate, /*normal_axis=*/1, /*normal_sign=*/+1);
                }
            }
            else if (plate.plate_type == PlateType::top) {
                T max_y = center_of_mass(1) + half(1);
                if (max_y <= plate.pos_object)
                    continue;
                center_of_mass(1) -= max_y - plate.pos_object;
                if (linear_velocity(1) > plate.vy_object) {
                    apply_plate_contact(plate, /*normal_axis=*/1, /*normal_sign=*/-1);
                }
            }
            else if (plate.plate_type == PlateType::left) {
                T min_x = center_of_mass(0) - half(0);
                if (min_x >= plate.pos_object)
                    continue;
                center_of_mass(0) += plate.pos_object - min_x;
                if (linear_velocity(0) < plate.vx_object) {
                    apply_plate_contact(plate, /*normal_axis=*/0, /*normal_sign=*/+1);
                }
            }
            else if (plate.plate_type == PlateType::right) {
                T max_x = center_of_mass(0) + half(0);
                if (max_x <= plate.pos_object)
                    continue;
                center_of_mass(0) -= max_x - plate.pos_object;
                if (linear_velocity(0) > plate.vx_object) {
                    apply_plate_contact(plate, /*normal_axis=*/0, /*normal_sign=*/-1);
                }
            }
#ifdef THREEDIM
            else if (plate.plate_type == PlateType::back) {
                T min_z = center_of_mass(2) - half(2);
                if (min_z >= plate.pos_object)
                    continue;
                center_of_mass(2) += plate.pos_object - min_z;
                if (linear_velocity(2) < plate.vz_object) {
                    apply_plate_contact(plate, /*normal_axis=*/2, /*normal_sign=*/+1);
                }
            }
            else if (plate.plate_type == PlateType::front) {
                T max_z = center_of_mass(2) + half(2);
                if (max_z <= plate.pos_object)
                    continue;
                center_of_mass(2) -= max_z - plate.pos_object;
                if (linear_velocity(2) > plate.vz_object) {
                    apply_plate_contact(plate, /*normal_axis=*/2, /*normal_sign=*/-1);
                }
            }
#endif
        }
    }

    T inv_mass() const {
        return (T)1 / mass;
    }

#ifndef THREEDIM
    T inv_inertia() const {
        return (T)1 / moment_of_inertia;
    }
#endif

    // JSON manifest entry written once at frame 0 for identifying movable objects in blender
    virtual void write_manifest_entry(std::ostream& out) const {
        out << "    {\n"
            << "      \"name\": \"" << name << "\",\n"
            << "      \"type\": \"general\"\n"
            << "    }";
    }

    // CSV export for Houdini / postprocess (pose only; leaves may append geometry).
    virtual void write_rigid_csv_header(std::ostream& out) const {
#ifdef THREEDIM
        out << "frame,time,cx,cy,cz,vx,vy,vz,ox,oy,oz\n";
#else
        out << "frame,time,cx,cy,vx,vy,orientation,omega\n";
#endif
    }

    virtual void write_rigid_csv_row(std::ostream& out, int frame, T time) const {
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
            << "\n";
    }

private:
    void apply_plate_contact(const ObjectPlate& plate, int normal_axis, int normal_sign) {
        TV v_plate = TV::Zero();
        v_plate(0) = plate.vx_object;
        v_plate(1) = plate.vy_object;
#ifdef THREEDIM
        v_plate(2) = plate.vz_object;
#endif

        if (plate.bc == BC::NoSlip) {
            linear_velocity = v_plate;
#ifdef THREEDIM
            angular_velocity.setZero();
#else
            angular_velocity = 0;
#endif
            return;
        }

        // SlipFree / SlipStick: remove inward normal speed; damp tangential with friction.
        linear_velocity(normal_axis) = v_plate(normal_axis);
        TV v_tang = linear_velocity - v_plate;
        v_tang(normal_axis) = 0;
        T vt = v_tang.norm();
        if (plate.friction > 0 && vt > 0) {
            T reduce = std::min(vt, plate.friction * vt); // simple Coulomb-like damping
            linear_velocity -= (reduce / vt) * v_tang;
        }
        (void)normal_sign;
    }

#ifdef THREEDIM
    void angular_impulse_to_angular_velocity(const TV& angular_impulse) {
        angular_velocity += inertia_tensor.ldlt().solve(angular_impulse);
    }
#endif
};

#endif // MOVABLEGENERAL_HPP
