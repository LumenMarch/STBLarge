// Test-only GLM expert cache layout. Offsets are bytes from a 256-aligned slot.
#pragma once
#include <stdint.h>
namespace kc10 {
struct Layout {
    uint64_t tiles, scales_bytes, base, codes, directory, side, bound;
};
inline Layout layout(int rows, int k, bool raw) {
    Layout l{};
    l.tiles = uint64_t(rows / 8) * (k / 128);
    l.scales_bytes = uint64_t(rows / 128) * (k / 128) * 4;
    l.base = l.scales_bytes;
    l.codes = (l.base + (raw ? 0 : rows) + 127) & ~uint64_t(127);
    l.directory = l.codes + l.tiles * (raw ? 1024 : 896);
    l.side = l.directory + (raw ? 0 : 12 * l.tiles);
    l.bound = l.side + (raw ? 0 : l.tiles * 128 + 8);
    return l;
}
} // namespace kc10
