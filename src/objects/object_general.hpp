// Copyright (C) 2024 Lars Blatny. Released under GPL-3.0 license.

#ifndef OBJECTGENERAL_HPP
#define OBJECTGENERAL_HPP

#include "../tools.hpp"

class ObjectGeneral{
public:

    BC bc;
    T friction;
    std::string name;
    bool force_calc;

    TV force = TV::Zero();

    ObjectGeneral(BC bc, T friction, std::string name, bool force_calc, TV v_object = TV::Zero()) : bc(bc), friction(friction), name(name), force_calc(force_calc) {}

    virtual ~ObjectGeneral(){}

    virtual bool inside(const TV& X_in) const = 0;

    virtual TV normal(const TV& X_in) const = 0;

    // Signed distance (negative inside) used for rigid-body contact; only level-set objects have one.
    virtual bool has_signed_distance() const {
        return false;
    }

    virtual T signed_distance(const TV& X_in) const {
        return std::numeric_limits<T>::max();
    }

    virtual void move(T time) {
        // do nothing by default
    }

    // Called at the start of each time step before contact forces are accumulated.
    virtual void clear_forces() {
        force.setZero();
    }

    // Dynamic rigid bodies override this to integrate with dt and gravity.
    // Kinematic ObjectGeneral subclasses leave it as a no-op and use move(time).
    virtual void advance(T delta_time, const TV& gravity) {
        (void)delta_time;
        (void)gravity;
    }

    virtual TV v_object(T time, const TV& X_in) const {
        return TV::Zero(); // return zero by default
    }

};

#endif  // OBJECTGENERAL_HPP
