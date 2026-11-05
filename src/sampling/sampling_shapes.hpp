// Copyright (C) 2026 Lars Blatny. Released under GPL-3.0 license.

#ifndef SAMPLING_SHAPES_HPP
#define SAMPLING_SHAPES_HPP

#include "../tools.hpp"

template <typename Position>
bool insideMound(const Position& position, T Lx, T Ly, T Lz) {
    const T x = (position[0] - Lx / 2.0) / (Lx / 2.0);
    const T y = position[1];
    T radius_squared = x * x;

#ifdef THREEDIM
    const T z = (position[2] - Lz / 2.0) / (Lz / 2.0);
    radius_squared += z * z;
#else
    (void)Lz;
#endif

    return radius_squared <= 1.0 && y <= Ly * (1.0 - radius_squared);
}

#endif  // SAMPLING_SHAPES_HPP
