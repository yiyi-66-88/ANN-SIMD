#pragma once
#include <queue>
#include "wrapper.h"

std::priority_queue<std::pair<float, uint32_t>> flat_search_8_unroll(float* base, float* query, size_t base_num, size_t vec_dim, size_t k) {
    std::priority_queue<std::pair<float, uint32_t>> res;

    for (size_t i = 0; i < base_num; i++) {
        simd8float32 s1, s2;
        s1.zero();
        s2.zero();

        const float* bv = base + i * vec_dim;
        size_t idx = 0;

        while (idx + 16 <= vec_dim) {
            simd8float32 vb1(bv + idx);
            simd8float32 vq1(query + idx);
            simd8float32 vb2(bv + idx + 8);
            simd8float32 vq2(query + idx + 8);

            s1 = s1 + vb1 * vq1;
            s2 = s2 + vb2 * vq2;

            idx += 16;
        }

        while (idx + 8 <= vec_dim) {
            simd8float32 vb(bv + idx);
            simd8float32 vq(query + idx);

            s1 = s1 + vb * vq;

            idx += 8;
        }

        simd8float32 total = s1 + s2;
        float dist = total.horizontal_sum();

        for (; idx < vec_dim; idx++) {
            dist += bv[idx] * query[idx];
        }

        dist = 1.0f - dist;

        if (res.size() < k) {
            res.push(std::make_pair(dist, (uint32_t)i));
        } else {
            if (dist < res.top().first) {
                res.pop();
                res.push(std::make_pair(dist, (uint32_t)i));
            }
        }
    }

    return res;
}