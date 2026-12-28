#pragma once
#include <cstdint>
#include <cstddef>
struct Transform {
    const float* ptr;
    int32_t dx,dy,dz,sign;
};
static_assert(sizeof(Transform)==24);
