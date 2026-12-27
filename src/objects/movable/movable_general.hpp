#ifndef MOVABLEGENERAL_HPP
#define MOVABLEGENERAL_HPP

#include "../object_general.hpp"
#include "../object_plate.hpp"
#include <memory>
#include <vector>

// Intermediate base for dynamic rigid bodies (ObjectGeneral + rigid motion).
// Geometry (inside / normal) stays on concrete leaves (e.g. MovableBox).

class MovableGeneral : public ObjectGeneral {
public:
    TV center_of_mass;
    TV linear_velocity;
    T mass;

    // 0 no damping; 1 moderate; 5 heavy.
    T linear_damping  = 0; // Linear damping coefficient
    T angular_damping = 0; // Angular damping coefficient

    T linear_threshold  = 0; // m/s threshold for linear velocity
    T angular_threshold = 0; // rad/s threshold for angular velocity

#ifdef THREEDIM // In 3D we use a vector for the angular velocity and a tensor for the inertia tensor about the center of mass
    TV angular_velocity = TV::Zero();
    TV angular_torque = TV::Zero();
    TM inertia_tensor = TM::Identity(); // inertia tensor in the body frame
    TM rotation = TM::Identity();       // body-to-world rotation matrix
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
        TM I_world = rotation * inertia_tensor * rotation.transpose();
        angular_velocity += delta_time * I_world.ldlt().solve(angular_torque);
#else
        angular_velocity += delta_time * angular_torque / moment_of_inertia;
#endif

        // Exponential velocity damping
        if (linear_damping  > (T)0) linear_velocity  *= std::exp(-linear_damping  * delta_time);
        if (angular_damping > (T)0) angular_velocity *= std::exp(-angular_damping * delta_time);

        // Zero out velocities below threshold
        if (linear_threshold  > (T)0 && linear_velocity.norm()  < linear_threshold)
            linear_velocity.setZero();
#ifdef THREEDIM
        if (angular_threshold > (T)0 && angular_velocity.norm() < angular_threshold)
            angular_velocity.setZero();
#else
        if (angular_threshold > (T)0 && std::abs(angular_velocity) < angular_threshold)
            angular_velocity = (T)0;
#endif
    }

    void integrate_pose(T delta_time) {
        center_of_mass += delta_time * linear_velocity;
#ifdef THREEDIM
        // Incremental rotation, based on Rodrigues formula
        T theta = angular_velocity.norm() * delta_time;
        if (theta > (T)1e-14) {
            // Axis of rotation
            TV rotation_axis = angular_velocity.normalized();
            T cos_theta = std::cos(theta), sin_theta = std::sin(theta);

            // Skew-symmetric matrix for the cross product
            TM SkewMatrix;
            SkewMatrix << (T)0, -rotation_axis(2), rotation_axis(1),
                          rotation_axis(2), (T)0, -rotation_axis(0),
                          -rotation_axis(1), rotation_axis(0), (T)0;
            
            rotation = (TM::Identity() + sin_theta * SkewMatrix + (1 - cos_theta) * (SkewMatrix * SkewMatrix)) * rotation;
        }
#else
        orientation += delta_time * angular_velocity;
#endif
    }

    void integrate(T delta_time) {
        integrate_velocities(delta_time);
        integrate_pose(delta_time);
    }

    // World-space AABB half-extents for broad-phase plate detection. Should be overridden
    virtual TV aabb_half_extents() const {
        return TV::Zero();
    }

    // World-space contact point for a plate with given normal. Should be overridden
    // Defaults centre of the AABB face
    virtual TV compute_contact_point(int normal_axis, int normal_sign) const {
        TV half = aabb_half_extents();

        // Centre of the AABB face
        TV center_of_face = center_of_mass;

        // Move the centre of the AABB face in the direction of the normal
        center_of_face[normal_axis] -= (T)normal_sign * half[normal_axis];
        return center_of_face;
    }

    // Plate impulse point; default deepest contact. Override for a resting-face patch.
    virtual TV compute_contact_patch_center(int normal_axis, int normal_sign) const {
        return compute_contact_point(normal_axis, normal_sign);
    }

    // Depth of world_point inside this shape along exit_dir
    virtual T penetration_depth(const TV& /*world_point*/, const TV& /*exit_dir*/) const {
        return (T)0;
    }

    virtual std::vector<TV> get_all_corners() const { return {}; }

    // Collision geometry resolution (e.g. SDF voxel size); 0 if analytic
    virtual T geometry_resolution() const { return (T)0; }

    // Resolve plate collisions at the contact point (position + velocity, with torque arm).
    void resolve_plate_collisions(const std::vector<std::unique_ptr<ObjectPlate>>& plates) {
        if (aabb_half_extents().isZero()) {
            return;
        }

        for (const auto& plate_ptr : plates) {
            const ObjectPlate& plate = *plate_ptr;

            int normal_axis;
            int normal_sign;
            T plate_pos;
            T plate_vel; // plate velocity component along normal_axis

            // Determine the normal axis and sign based on the plate type
            if (plate.plate_type == PlateType::bottom) { 
                normal_axis=1; 
                normal_sign=1; 
                plate_pos=plate.pos_object; 
                plate_vel=plate.vy_object;
            } else if (plate.plate_type == PlateType::top) {
                normal_axis=1;
                normal_sign=-1;
                plate_pos=plate.pos_object;
                plate_vel=plate.vy_object;
            } else if (plate.plate_type == PlateType::left) {
                normal_axis=0;
                normal_sign=1;
                plate_pos=plate.pos_object;
                plate_vel=plate.vx_object;
            } else if (plate.plate_type == PlateType::right) {
                normal_axis=0;
                normal_sign=-1;
                plate_pos=plate.pos_object;
                plate_vel=plate.vx_object;
            }
#ifdef THREEDIM
            else if (plate.plate_type == PlateType::back) {
                normal_axis=2;
                normal_sign=1;
                plate_pos=plate.pos_object;
                plate_vel=plate.vz_object;
            } else if (plate.plate_type == PlateType::front) {
                normal_axis=2;
                normal_sign=-1;
                plate_pos=plate.pos_object;
                plate_vel=plate.vz_object;
            }
#endif
            else {
                continue;
            }

            // Find the actual contact corner/point
            TV contact_pt = compute_contact_point(normal_axis, normal_sign);

            // Penetration depth: positive means the corner is inside the plate.
            T penetration = (T)normal_sign * (plate_pos - contact_pt[normal_axis]);
            if (penetration <= (T)0) {
                continue;
            }

            // Position correction: push Center of Mass so the contact corner sits on the plate.
            center_of_mass[normal_axis] += (T)normal_sign * penetration;

            // Apply the plate contact impulse
            apply_plate_contact(plate, normal_axis, normal_sign);
        }
    }

    // Resolve contacts with fixed level-set objects (e.g. ObjectVdb) using accumulated sequential
    // impulses at every penetrating corner. delta_time > 0 also corrects the pose, avoiding creep.
    void resolve_static_collisions(const std::vector<std::unique_ptr<ObjectGeneral>>& objects,
                                   T delta_time = 0, int iterations = 10) {
        for (const auto& object_ptr : objects) {
            const ObjectGeneral& object = *object_ptr;
            if (!object.has_signed_distance() || dynamic_cast<const MovableGeneral*>(&object)) {
                continue;
            }

            std::vector<TV> contact_points, contact_normals;

            for (const TV& corner : get_all_corners()) {
                if (object.signed_distance(corner) >= (T)0) {
                    continue;
                }

                TV corner_normal = object.normal(corner);
                if (corner_normal.squaredNorm() < (T)1e-20) {
                    continue;
                }

                contact_points.push_back(corner);
                contact_normals.push_back(corner_normal);
            }

            if (contact_points.empty()) {
                continue;
            }

            const TV linear_velocity_before = linear_velocity;
            const auto angular_velocity_before = angular_velocity;

            const T contact_friction = std::max(friction, object.friction);
            const bool is_no_slip = object.bc == BC::NoSlip;
            std::vector<T> accumulated_normal_impulses(contact_points.size(), (T)0);
            std::vector<TV> accumulated_tangential_impulses(contact_points.size(), TV::Zero());

            for (int iteration = 0; iteration < iterations; ++iteration) {
                for (std::size_t contact_index = 0; contact_index < contact_points.size(); ++contact_index) {
                    const TV& contact_point = contact_points[contact_index];
                    const TV& contact_normal = contact_normals[contact_index];
                    TV lever_arm = contact_point - center_of_mass;

                    // Normal: stop approach; the accumulated impulse may only push unless NoSlip
                    T normal_velocity = v_object((T)0, contact_point).dot(contact_normal);
                    T new_normal_impulse = accumulated_normal_impulses[contact_index]
                                         - normal_velocity / effective_inv_mass(lever_arm, contact_normal);
                    if (!is_no_slip) {
                        new_normal_impulse = std::max(new_normal_impulse, (T)0);
                    }
                    apply_impulse((new_normal_impulse - accumulated_normal_impulses[contact_index]) * contact_normal, contact_point);
                    accumulated_normal_impulses[contact_index] = new_normal_impulse;

                    if (object.bc == BC::SlipFree) {
                        continue;
                    }

                    // Tangential: stop slip, within the Coulomb cone for SlipStick
                    TV contact_velocity = v_object((T)0, contact_point);
                    TV slip_velocity = contact_velocity - contact_velocity.dot(contact_normal) * contact_normal;
                    T slip_speed = slip_velocity.norm();
                    if (slip_speed < (T)1e-14) {
                        continue;
                    }
                    TV slip_direction = slip_velocity / slip_speed;
                    TV new_tangential_impulse = accumulated_tangential_impulses[contact_index]
                                              - (slip_speed / effective_inv_mass(lever_arm, slip_direction)) * slip_direction;
                    T coulomb_limit = contact_friction * std::abs(accumulated_normal_impulses[contact_index]);
                    if (!is_no_slip && new_tangential_impulse.norm() > coulomb_limit) {
                        new_tangential_impulse *= coulomb_limit / new_tangential_impulse.norm();
                    }
                    apply_impulse(new_tangential_impulse - accumulated_tangential_impulses[contact_index], contact_point);
                    accumulated_tangential_impulses[contact_index] = new_tangential_impulse;
                }
            }

            if (delta_time > (T)0) {
                const TV linear_velocity_after = linear_velocity;
                const auto angular_velocity_after = angular_velocity;
                linear_velocity = linear_velocity_after - linear_velocity_before;
                angular_velocity = angular_velocity_after - angular_velocity_before;
                integrate_pose(delta_time);
                linear_velocity = linear_velocity_after;
                angular_velocity = angular_velocity_after;
            }

            // Move along the averaged normal until the deepest corner is out
            T deepest_penetration = 0;
            TV deepest_normal = TV::Zero();
            TV normal_sum = TV::Zero();
            for (const TV& corner : get_all_corners()) {
                T corner_distance = object.signed_distance(corner);
                if (corner_distance >= (T)0) {
                    continue;
                }
                TV corner_normal = object.normal(corner);
                normal_sum += corner_normal;
                if (-corner_distance > deepest_penetration) {
                    deepest_penetration = -corner_distance;
                    deepest_normal = corner_normal;
                }
            }
            if (deepest_penetration > (T)0 && deepest_normal.squaredNorm() > (T)1e-20) {
                TV push_direction = normal_sum.norm() > (T)1e-10 ? TV(normal_sum.normalized()) : deepest_normal;
                center_of_mass += deepest_penetration / std::max(deepest_normal.dot(push_direction), (T)0.5) * push_direction;
            }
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


    // Object-Object Collision Seperating Axis Theorem (SAT), Contact Points, and Impulse Formula from Baraff D.
    bool collide_with(MovableGeneral& other, T restitution = (T)0.3, T correction_percent = (T)0.8, T slop = (T)0.0005) {
        static constexpr int DIMENSIONS = TV::RowsAtCompileTime;

        // Check for AABB overlap on every axis using the Separating Axis Theorem (SAT)
        TV half_extents_object_a = aabb_half_extents();
        TV half_extents_object_b = other.aabb_half_extents();
        TV delta_center_of_mass = other.center_of_mass - center_of_mass;

        TV overlap_dimensions;
        for (int i = 0; i < DIMENSIONS; ++i) {
            // Calculate the overlap on each axis
            overlap_dimensions[i] = half_extents_object_a[i] + half_extents_object_b[i] - std::abs(delta_center_of_mass[i]);

            // If the overlap is less than 0, there is no collision, so return false
            if (overlap_dimensions[i] <= (T)0) {
                return false;
            }
        }

        // Calculate the collision normal, which is the axis of minimum penetration
        int axis = 0;
        for (int i = 1; i < DIMENSIONS; ++i)
            if (overlap_dimensions[i] < overlap_dimensions[axis]) axis = i;

        TV sat_normal = TV::Zero();
        sat_normal[axis] = (delta_center_of_mass[axis] >= (T)0) ? (T)1 : (T)-1;

        // Deepest corner of either box inside the other
        TV best_corner = TV::Zero();
        T best_depth = (T)-1;
        bool best_from_a = true;

        auto consider = [&](const TV& corner, bool from_a) {
            if (from_a) {
                if (!other.inside(corner)) {
                    return;
                }

                T d = other.penetration_depth(corner, -sat_normal);

                if (d > best_depth) {
                    best_depth = d; best_corner = corner; best_from_a = true;
                }
            } else {
                if (!inside(corner)) {
                    return;
                }

                T d = penetration_depth(corner, sat_normal);

                if (d > best_depth) {
                    best_depth = d; best_corner = corner; best_from_a = false;
                }
            }
        };

        std::vector<TV> corners_a = get_all_corners();
        std::vector<TV> corners_b = other.get_all_corners();

        if (corners_a.empty() || corners_b.empty()) {
            int contact_sign_a = (sat_normal[axis] > (T)0) ? -1 : +1;

            consider(compute_contact_point(axis, contact_sign_a), true);
            consider(other.compute_contact_point(axis, -contact_sign_a), false);
        } else {
            for (const TV& c : corners_a) {
                consider(c, true);
            }

            for (const TV& c : corners_b) {
                consider(c, false);
            }
        }
        if (best_depth < (T)0) {
            return false;
        }

        // Face normal of the containing box
        TV contact_point = best_corner;
        TV normal;
        T penetration;

        if (best_from_a) {
            normal = -other.normal(contact_point);

            if (normal.squaredNorm() < (T)1e-20) {
                normal = sat_normal;
            }
            else {
                normal.normalize();
            }

            penetration = other.penetration_depth(contact_point, -normal);
        } else {
            normal = this->normal(contact_point);
            if (normal.squaredNorm() < (T)1e-20) {
                normal = sat_normal;
            }
            else {
                normal.normalize();
            }
            penetration = penetration_depth(contact_point, normal);
        }
        if (penetration <= (T)0) {
            penetration = overlap_dimensions[axis];
        }

        T inv_mass_sum = (T)1 / mass + (T)1 / other.mass;

        // Relative velocity at the contact point with angular velocity contribution
        TV velocity_a = v_object((T)0, contact_point);
        TV velocity_b = other.v_object((T)0, contact_point);
        T velocity_relative = (velocity_b - velocity_a).dot(normal);

        // Impulse only while approaching. Run Baumgarte while overlapping
        if (velocity_relative < (T)0) {
            TV lever_arm_a = contact_point - center_of_mass;
            TV lever_arm_b = contact_point - other.center_of_mass;

#ifdef THREEDIM
            TM I_world_a = rotation * inertia_tensor * rotation.transpose();
            TM I_world_b = other.rotation * other.inertia_tensor * other.rotation.transpose();
            TV angular_contribution_a = lever_arm_a.cross(normal);
            TV angular_contribution_b = lever_arm_b.cross(normal);
            T angular_effective_mass = angular_contribution_a.dot(I_world_a.ldlt().solve(angular_contribution_a))
                       + angular_contribution_b.dot(I_world_b.ldlt().solve(angular_contribution_b));
#else
            T angular_contribution_a = lever_arm_a(0) * normal(1) - lever_arm_a(1) * normal(0);
            T angular_contribution_b = lever_arm_b(0) * normal(1) - lever_arm_b(1) * normal(0);
            T angular_effective_mass = angular_contribution_a * angular_contribution_a / moment_of_inertia
                       + angular_contribution_b * angular_contribution_b / other.moment_of_inertia;
#endif

            T impulse_magnitude = -(T(1) + restitution) * velocity_relative / (inv_mass_sum + angular_effective_mass);

            linear_velocity -= (impulse_magnitude / mass) * normal;
            other.linear_velocity += (impulse_magnitude / other.mass) * normal;

#ifdef THREEDIM
            angular_velocity -= I_world_a.ldlt().solve(impulse_magnitude * angular_contribution_a);
            other.angular_velocity += I_world_b.ldlt().solve(impulse_magnitude * angular_contribution_b);
#else
            angular_velocity -= angular_contribution_a * impulse_magnitude / moment_of_inertia;
            other.angular_velocity += angular_contribution_b * impulse_magnitude / other.moment_of_inertia;
#endif
        }

        // Baumgarte position correction: push objects apart
        T correction_magnitude = std::max(penetration - slop, (T)0) * correction_percent / inv_mass_sum;
        center_of_mass -= (correction_magnitude / mass) * normal;
        other.center_of_mass += (correction_magnitude / other.mass) * normal;

        return true;
    }

    // JSON manifest entry written once at frame 0
    virtual void write_manifest_entry(std::ostream& out) const {
        out << "    {\n"
            << "      \"name\": \"" << name << "\",\n"
            << "      \"type\": \"general\"\n"
            << "    }";
    }

    // CSV export for Houdini / postprocess (pose only; leaves may append geometry).
    virtual void write_rigid_csv_header(std::ostream& out) const {
#ifdef THREEDIM
        out << "frame,time,cx,cy,cz,vx,vy,vz,ox,oy,oz,r00,r01,r02,r10,r11,r12,r20,r21,r22\n";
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
            << "," << rotation(0,0) << "," << rotation(0,1) << "," << rotation(0,2)
            << "," << rotation(1,0) << "," << rotation(1,1) << "," << rotation(1,2)
            << "," << rotation(2,0) << "," << rotation(2,1) << "," << rotation(2,2)
#else
            << "," << orientation << "," << angular_velocity
#endif
            << "\n";
    }

    // Append world-space surface to a per-frame OBJ; vertex_offset is the running index.
    virtual void write_obj_geometry(std::ostream& /*out*/, int& /*vertex_offset*/) const {}

    // Write static body-frame geometry once for posing from the CSV.
    virtual void write_static_geometry(const std::string& /*output_directory*/) const {}

private:
#ifdef THREEDIM
    void angular_impulse_to_angular_velocity(const TV& angular_impulse) {
        TM I_world = rotation * inertia_tensor * rotation.transpose();
        angular_velocity += I_world.ldlt().solve(angular_impulse);
    }
#endif

    // Effective inverse mass for an impulse applied at lever arm
    T effective_inv_mass(const TV& lever_arm, const TV& direction) const {
#ifdef THREEDIM
        TV angular_contribution = lever_arm.cross(direction);
        TM I_world = rotation * inertia_tensor * rotation.transpose();
        return (T)1 / mass + angular_contribution.dot(I_world.ldlt().solve(angular_contribution));
#else
        T angular_contribution = lever_arm(0) * direction(1) - lever_arm(1) * direction(0);
        return (T)1 / mass + angular_contribution * angular_contribution / moment_of_inertia;
#endif
    }

    // Impulse-based plate contact
    void apply_plate_contact(const ObjectPlate& plate, int normal_axis, int normal_sign) {
        // Plate velocity
        TV plate_velocity = TV::Zero();
        plate_velocity(0) = plate.vx_object;
        plate_velocity(1) = plate.vy_object;
#ifdef THREEDIM
        plate_velocity(2) = plate.vz_object;
#endif

        // Contact normal, which ispointing away from plate surface into the body
        TV normal = TV::Zero();
        normal[normal_axis] = (T)normal_sign;

        // Actual contact point, which is the corner for MovableBox, AABB face centre for base class.
        TV contact_point = compute_contact_patch_center(normal_axis, normal_sign);
        apply_contact(normal, contact_point, plate_velocity, plate.bc, plate.friction);
    }

    // Impulse-based contact with a surface moving at surface_velocity; normal points into the body
    void apply_contact(const TV& normal, const TV& contact_point, const TV& surface_velocity, BC bc, T contact_friction) {
        TV lever_arm = contact_point - center_of_mass;

        // Relative velocity of contact point w.r.t. the surface (includes omega x r_c)
        TV contact_velocity = v_object((T)0, contact_point);
        TV velocity_relative = contact_velocity - surface_velocity;
        T velocity_relative_normal = velocity_relative.dot(normal);

        // For NoSlip we always zero the normal component; for Slip* only if inward
        T normal_impulse = (T)0;
        if (bc == BC::NoSlip || velocity_relative_normal < (T)0) {
            normal_impulse = -velocity_relative_normal / effective_inv_mass(lever_arm, normal);
            apply_impulse(normal_impulse * normal, contact_point);
            // Recompute contact velocity after normal impulse
            contact_velocity = v_object((T)0, contact_point);
            velocity_relative = contact_velocity - surface_velocity;
        }

        // Tangential impulse
        TV tangential_velocity_vector = velocity_relative - velocity_relative.dot(normal) * normal;
        T tangential_velocity = tangential_velocity_vector.norm();
        if (tangential_velocity > (T)1e-14) {
            TV tangential_direction = tangential_velocity_vector / tangential_velocity;
            T effective_inv_mass_tangential = effective_inv_mass(lever_arm, tangential_direction);

            if (bc == BC::NoSlip) {
                // Zero all tangential slip
                apply_impulse((-tangential_velocity / effective_inv_mass_tangential) * tangential_direction, contact_point);
            } else if (bc == BC::SlipStick && contact_friction > (T)0) {
                // Coulomb friction
                T unclamped_tangential_impulse = -tangential_velocity / effective_inv_mass_tangential; // would fully stop slip
                T tangential_impulse = std::max(unclamped_tangential_impulse, // choose less-negative
                                 -contact_friction * std::abs(normal_impulse)); // Coulomb limit
                apply_impulse(tangential_impulse * tangential_direction, contact_point);
            }
            // SlipFree: no tangential impulse
        }
    }
};

#endif // MOVABLEGENERAL_HPP
