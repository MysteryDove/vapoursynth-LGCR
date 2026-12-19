#pragma once

#include "degradation.h"

namespace lgcr {
struct ReduceRow {
    int start, taps;
    float weight[18];
};
struct ExpandRow {
    int start, active, i;
    float weight[6], sum, fraction;
};
} // namespace lgcr
