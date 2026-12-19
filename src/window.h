#pragma once

#include <algorithm>
#include <array>
#include <vector>

namespace lgcr {

template <size_t N, class Sample, class Consume>
void forEachWindowSum(int width, int height, int radius,
                      Sample sample, Consume consume) {
    using Values = std::array<double, N>;
    std::vector<Values> columns(static_cast<size_t>(width));
    const int cachedRowCount = std::max(1, 2 * radius + 2);
    std::vector<Values> cachedRows(static_cast<size_t>(cachedRowCount) * width);
    int currentTop = 0;
    int currentBottom = -1;

    auto addRow = [&](int y) {
        Values values{};
        for (int x = 0; x < width; ++x) {
            values.fill(0.0);
            sample(x, y, values);
            cachedRows[size_t(y % cachedRowCount) * width + x] = values;
            for (size_t k = 0; k < N; ++k)
                columns[x][k] += values[k];
        }
    };
    auto removeRow = [&](int y) {
        const Values *values = cachedRows.data() + size_t(y % cachedRowCount) * width;
        for (int x = 0; x < width; ++x)
            for (size_t k = 0; k < N; ++k)
                columns[x][k] -= values[x][k];
    };

    for (int y = 0; y < height; ++y) {
        const int top = std::max(0, y - radius);
        const int bottom = std::min(height - 1, y + radius);
        while (currentBottom < bottom)
            addRow(++currentBottom);
        while (currentTop < top)
            removeRow(currentTop++);

        Values total{};
        int right = std::min(width - 1, radius);
        for (int x = 0; x <= right; ++x)
            for (size_t k = 0; k < N; ++k)
                total[k] += columns[x][k];

        for (int x = 0; x < width; ++x) {
            const int left = std::max(0, x - radius);
            right = std::min(width - 1, x + radius);
            const int count = (right - left + 1) * (bottom - top + 1);
            consume(x, y, count, total);
            const int remove = x - radius;
            const int add = x + radius + 1;
            if (remove >= 0)
                for (size_t k = 0; k < N; ++k)
                    total[k] -= columns[remove][k];
            if (add < width)
                for (size_t k = 0; k < N; ++k)
                    total[k] += columns[add][k];
        }
    }
}

} // namespace lgcr
