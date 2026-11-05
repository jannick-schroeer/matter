// Copyright (C) 2024 Lars Blatny. Released under GPL-3.0 license.

#ifndef OBJECTBUMP_HPP
#define OBJECTBUMP_HPP

#include "object_general.hpp"

class ObjectBump : public ObjectGeneral {
public:

    T height;
    T steepness;
    T center_x;

    ~ObjectBump(){}

    ObjectBump(BC bc_in, T friction_in, std::string name_in = "bump", bool force_calc_in = false,
               T height_in = 0.0475, T steepness_in = 25.0, T center_x_in = 0.43)
        : ObjectGeneral(bc_in, friction_in, name_in, force_calc_in),
          height(height_in), steepness(steepness_in), center_x(center_x_in) {}

    bool inside(const TV& X_in) const override {

        T x = X_in(0);
        T y = X_in(1);

        T y_limit = height / std::cosh(steepness*(x-center_x));

        if (y < y_limit)
            return true;
        else
            return false;

    }

    TV normal(const TV& X_in) const override {

        T x = X_in(0);
        TV n = TV::Zero();

        T arg = steepness*(x-center_x);
        T b_der = -steepness * height * std::tanh(arg) / std::cosh(arg);
        n(0) = -b_der;
        n(1) = 1;

        return n.normalized();
    }

};

#endif  // OBJECTBUMP_HPP
