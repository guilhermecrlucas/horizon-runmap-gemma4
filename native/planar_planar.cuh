#pragma once
// Each tile contains 88 blocks, or four rows of 22 blocks.
// Resolve the three component addresses relative to the start of one expert.
struct PlanarQ5 {
    const byte *lo, *hi, *dm;
    __device__ PlanarQ5(const byte *weights, const byte *logical) {
        size_t block = (logical - weights) / 24;
        const byte *tile = weights + (block / 88) * 2112;
        int i = block % 88;
        lo = tile + 16 * i;
        hi = tile + 1408 + 4 * i;
        dm = tile + 1760 + 4 * i;
    }
    __device__ int word(int k) const {
        unsigned high = (unsigned(four(hi)) >> (4*k)) & 15;
        unsigned low = (unsigned(four(lo + 4*(k%4))) >> (4*(k/4))) & 0x0f0f0f0f;
        return int(low | ((high&1)<<4) | ((high&2)<<11) | ((high&4)<<18) | ((high&8)<<25));
    }
};
