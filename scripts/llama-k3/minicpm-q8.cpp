// Convert supported OpenBMB vision encoders without changing the image grid.
#include "ggml.h"
#include "gguf.h"
#include <cstdio>
#include <cstring>
#include <string_view>
#include <vector>

int main(int argc, char ** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: minicpm-q8 SOURCE.gguf OUTPUT.gguf\n");
        return 1;
    }
    ggml_context * source = nullptr;
    auto * in = gguf_init_from_file(argv[1], {false, &source});
    if (!in) return 1;
    auto kind = gguf_find_key(in, "clip.projector_type");
    auto width = gguf_find_key(in, "clip.vision.feed_forward_length");
    const auto name_id = gguf_find_key(in, "general.name");
    const std::string_view type = kind < 0 ? "" : gguf_get_val_str(in, kind);
    const bool jev = type == "qwen3vl_merger" && name_id >= 0 &&
                     std::strcmp(gguf_get_val_str(in, name_id), "MiniCPM-OCR 1.0 Jev") == 0;
    if (width < 0 || (type != "minicpmv4_7" && type != "minicpm_ocr_1_0" && !jev)) {
        std::fprintf(stderr, "expected a MiniCPM-V 4.7, MiniCPM-OCR 1.0 or Jev projector\n");
        return 1;
    }
    const int64_t hidden = gguf_get_val_u32(in, width);
    const int64_t padded = GGML_PAD(hidden, ggml_blck_size(GGML_TYPE_Q8_0));
    auto * out = gguf_init_empty();
    gguf_set_kv(out, in);
    // Jev shares a projector architecture with other Qwen3-VL models. Do
    // not opt unrelated projectors into the vendor weight layout.
    if (jev) gguf_set_val_bool(out, "cortex.jev_ime2", true);
    gguf_set_val_u32(out, "general.file_type", GGML_FTYPE_MOSTLY_Q8_0);
    gguf_set_val_u32(out, "clip.vision.feed_forward_length", padded);
    const auto count = gguf_get_n_tensors(in);
    auto * ctx = ggml_init({ggml_tensor_overhead() * (count + 1), nullptr, true});
    std::vector<std::vector<uint8_t>> data;
    int converted = 0;
    for (int64_t i = 0; i < count; ++i) {
        const char * name = gguf_get_tensor_name(in, i);
        auto * t = ggml_get_tensor(source, name);
        const std::string_view key(name);
        // A zero neuron needs an extra up row, bias and down column. The
        // independent merger MLP already has a block-aligned hidden width.
        const bool block = key.find("v.blk.") == 0;
        const bool bias = hidden != padded && block && key.find(".ffn_up.bias") != key.npos;
        const bool up = block && key.find(".ffn_up.weight") != key.npos;
        const bool down = block && key.find(".ffn_down.weight") != key.npos;
        if (!bias && !(t->type == GGML_TYPE_BF16 && ggml_n_dims(t) == 2)) {
            gguf_add_tensor(out, t);
            continue;
        }
        if ((bias && t->type != GGML_TYPE_F32) || ((bias || down) && t->ne[0] != hidden) ||
            (up && t->ne[1] != hidden)) {
            std::fprintf(stderr, "unexpected FFN tensor: %s\n", name);
            return 1;
        }
        const auto cols = bias || down ? padded : t->ne[0];
        const auto rows = up ? padded : t->ne[1];
        auto * dst = ggml_new_tensor_2d(ctx, bias ? GGML_TYPE_F32 : GGML_TYPE_Q8_0, cols, rows);
        ggml_set_name(dst, name);
        dst->data = data.emplace_back(ggml_nbytes(dst)).data();
        if (bias) {
            std::memcpy(dst->data, t->data, ggml_nbytes(t));
        } else {
            ++converted;
            #pragma omp parallel
            {
                std::vector<float> row(cols);
                #pragma omp for schedule(static)
                for (int64_t r = 0; r < t->ne[1]; ++r) {
                    ggml_bf16_to_fp32_row(static_cast<ggml_bf16_t *>(t->data) + r*t->ne[0], row.data(), t->ne[0]);
                    auto * target = static_cast<uint8_t *>(dst->data) + r*dst->nb[1];
                    ggml_quantize_chunk(GGML_TYPE_Q8_0, row.data(), target, 0, 1, cols, nullptr);
                }
            }
        }
        gguf_add_tensor(out, dst);
    }
    std::printf("%d BF16 matrices -> Q8_0; FFN %lld -> %lld\n", converted, (long long) hidden, (long long) padded);
    bool ok = converted > 0 && gguf_write_to_file(out, argv[2], false);
    gguf_free(out);
    ggml_free(ctx);
    gguf_free(in);
    ggml_free(source);
    return ok ? 0 : 1;
}
