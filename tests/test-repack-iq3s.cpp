#include "ggml.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

int main() {
    const int64_t n_blocks = 512;
    const int64_t n_elements = n_blocks * 256;

    const size_t iq3s_bytes = ggml_row_size(GGML_TYPE_IQ3_S, n_elements);
    const size_t q41_bytes  = ggml_row_size(GGML_TYPE_Q4_1,  n_elements);

    std::vector<uint8_t> iq3s_buf(iq3s_bytes);
    std::vector<uint8_t> q41_buf(q41_bytes);
    std::vector<float>   ref_f32(n_elements);
    std::vector<float>   got_f32(n_elements);

    std::mt19937 rng(42);
    std::uniform_int_distribution<uint32_t> byte_dist(0, 255);
    std::uniform_real_distribution<float>   scale_dist(-0.15f, 0.15f);

    const size_t blk_sz = ggml_type_size(GGML_TYPE_IQ3_S);
    for (int64_t b = 0; b < n_blocks; ++b) {
        uint8_t * blk = iq3s_buf.data() + b * blk_sz;
        for (size_t k = 2; k < blk_sz; ++k) {
            blk[k] = (uint8_t) byte_dist(rng);
        }
        float d = (b == 0) ? 0.0f : scale_dist(rng);
        ggml_fp16_t d16 = ggml_fp32_to_fp16(d);
        std::memcpy(blk, &d16, sizeof(d16));
    }

    if (!ggml_repack_iq3_s_to_q4_1(iq3s_buf.data(), q41_buf.data(), n_elements)) {
        std::fprintf(stderr, "FAIL: ggml_repack_iq3_s_to_q4_1 returned false on in-range scales\n");
        return 1;
    }

    if (!ggml_validate_row_data(GGML_TYPE_Q4_1, q41_buf.data(), q41_bytes)) {
        std::fprintf(stderr, "FAIL: ggml_validate_row_data rejected repacked Q4_1\n");
        return 1;
    }

    // Overflow guard: |d| = 200 with ls = 15 yields |7.5 * 2 * 31 * 200| = 93000 > 65504 -> must return false.
    {
        std::vector<uint8_t> ovf_iq3s(blk_sz, 0);
        std::vector<uint8_t> ovf_q41(ggml_row_size(GGML_TYPE_Q4_1, 256), 0);
        ggml_fp16_t d_big = ggml_fp32_to_fp16(200.0f);
        std::memcpy(ovf_iq3s.data(), &d_big, sizeof(d_big));
        ovf_iq3s[blk_sz - 1] = 0xFF; // scales = 15
        if (ggml_repack_iq3_s_to_q4_1(ovf_iq3s.data(), ovf_q41.data(), 256)) {
            std::fprintf(stderr, "FAIL: expected false on fp16 scale overflow\n");
            return 1;
        }
    }

    const ggml_type_traits * tr_iq3s = ggml_get_type_traits(GGML_TYPE_IQ3_S);
    const ggml_type_traits * tr_q41  = ggml_get_type_traits(GGML_TYPE_Q4_1);
    tr_iq3s->to_float(iq3s_buf.data(), ref_f32.data(), n_elements);
    tr_q41->to_float(q41_buf.data(), got_f32.data(), n_elements);

    // Check per-32-element subblock max error normalized by subblock max magnitude
    // (bounded by <= 1.5 fp16 ULPs of the subblock scale).
    float max_abs_err = 0.0f;
    float max_blk_rel_err = 0.0f;
    double sum_sq_err = 0.0;
    double sum_sq_ref = 0.0;

    for (int64_t sb = 0; sb < n_elements / 32; ++sb) {
        float sb_max = 0.0f;
        for (int j = 0; j < 32; ++j) {
            sb_max = std::fmax(sb_max, std::fabs(ref_f32[sb * 32 + j]));
        }
        const float denom = std::fmax(sb_max, 1e-6f);
        for (int j = 0; j < 32; ++j) {
            const float r = ref_f32[sb * 32 + j];
            const float g = got_f32[sb * 32 + j];
            const float err = std::fabs(r - g);
            max_abs_err = std::fmax(max_abs_err, err);
            max_blk_rel_err = std::fmax(max_blk_rel_err, err / denom);
            sum_sq_err += (double) err * (double) err;
            sum_sq_ref += (double) r * (double) r;
        }
    }

    const double rms_rel_err = std::sqrt(sum_sq_err / sum_sq_ref);
    std::printf("test-repack-iq3s: n=%lld max_abs_err=%.6e max_blk_rel_err=%.6e rms_rel_err=%.6e\n",
                (long long) n_elements, max_abs_err, max_blk_rel_err, rms_rel_err);

    if (max_blk_rel_err > 1.5e-3f || rms_rel_err > 1e-3) {
        std::fprintf(stderr, "FAIL: error exceeds fp16 ULP tolerance\n");
        return 1;
    }
    return 0;
}
