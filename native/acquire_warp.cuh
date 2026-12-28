#pragma once

// D admits 17..63 slots. Each lane owns at most two directory entries.
// Use signed REDUX twice for victims so INT_MAX ages and ties stay exact.
template<bool hit_shortcut>
__global__ void acquire_warp(const long long *ids, int cap, int *state) {
    constexpr unsigned full = 0xffffffffu;
    const int lane = threadIdx.x;
    const int hi = lane + 32;
    const int stamp = state[272];
    const int count = state[273];
    const int id = lane < 8 ? int(ids[lane]) : -1;
    const int owner0 = lane < cap ? state[lane] : -1;
    const int owner1 = hi < cap ? state[hi] : -1;
    int *age = state + 128;
    int age0 = 0, age1 = 0;
    if constexpr (!hit_shortcut) {
        age0 = age[lane];
        age1 = age[hi];
    }

    // Search only the original owners. Keep the final timestamp for each hit.
    int hit0 = 0, hit1 = 0, slot = -1;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        int key = __shfl_sync(full, id, r);
        int found = __reduce_min_sync(full, owner0 == key ? lane : owner1 == key ? hi : 128);
        if (lane == r) slot = found;
        if (found == lane) hit0 = r + 1;
        if (found == hi) hit1 = r + 1;
    }
    unsigned misses = __ballot_sync(full, slot == 128);
    if (lane < 8) state[264 + lane] = slot == 128;
    if (lane == 0) state[272] = stamp + 8;
    if constexpr (hit_shortcut) {
        if (!misses) {
            if (lane < 8) state[256 + lane] = slot;
            if (hit0) age[lane] = stamp + hit0;
            if (hit1) age[hi] = stamp + hit1;
            return;
        }
        age0 = age[lane];
        age1 = age[hi];
    }
    if (hit0) age0 = stamp + hit0;
    if (hit1) age1 = stamp + hit1;
    if (lane >= cap) age0 = INT_MAX;
    if (hi >= cap) age1 = INT_MAX;
    if (lane == 0 && misses) state[273] = count + __popc(misses);

    // Reconsider updated ages after every insertion, in ascending rank order.
    for (unsigned todo = misses; todo; todo &= todo - 1) {
        int r = __ffs(todo) - 1;
        int key = __shfl_sync(full, id, r);
        int oldest = __reduce_min_sync(full, min(age0, age1));
        int victim = __reduce_min_sync(full, age0 == oldest ? lane : age1 == oldest ? hi : 128);
        if (lane == r) slot = victim;
        if (lane == victim) {
            state[lane] = key;
            age0 = stamp + r + 1;
            hit0 = 1;
        }
        if (hi == victim) {
            state[hi] = key;
            age1 = stamp + r + 1;
            hit1 = 1;
        }
    }
    if (lane < 8) state[256 + lane] = slot;
    if (hit0) age[lane] = age0;
    if (hit1) age[hi] = age1;
}
