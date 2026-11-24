// sherpa-onnx/csrc/offline-recognizer-qwen3-asr-impl.cc
//
// Copyright (c)  2026 zengyw

#include "sherpa-onnx/csrc/offline-recognizer-qwen3-asr-impl.h"

#include <algorithm>
#include <array>
#include <chrono>  // NOLINT
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

#if __ANDROID_API__ >= 9
#include "android/asset_manager.h"
#include "android/asset_manager_jni.h"
#endif

#if __OHOS__
#include "rawfile/raw_file_manager.h"
#endif

#include "onnxruntime_cxx_api.h"  // NOLINT
#include "sherpa-onnx/csrc/macros.h"
#include "sherpa-onnx/csrc/math.h"
#include "sherpa-onnx/csrc/onnx-utils.h"
#include "sherpa-onnx/csrc/text-utils.h"

namespace sherpa_onnx {

namespace {

// Mel-frame chunk length (in frames) assumed by the Qwen3-ASR conv frontend
// when mapping log-mel features to audio tokens. Must match the chunk size
// baked into the exported ONNX graph; used by FeatToAudioTokensLen() to size
// the encoder mask.
constexpr int32_t kQwen3ChunkSize = 100;
// Number of mel bins per frame for Qwen3-ASR (Whisper-style log-mel). Must
// match the feature extractor (`WhisperTag` dim), `NormalizeWhisperFeatures`
// row width, and the last dimension of the conv-frontend ONNX input.
constexpr int32_t kQwen3MelDim = 128;
// With the GPU prefill (DirectML), features of up to 30 s are padded with
// zeros to this many frames before the conv frontend, so the conv frontend and
// the encoder always see the same shapes: DirectML then does not redo its
// shape work for every segment (encoder + conv frontend about 110 ms -> 30 ms
// per segment). The result does not change: the conv frontend handles every
// chunk of kQwen3ChunkSize frames on its own (and itself pads the last chunk
// with zeros), and the encoder masks the padded tokens, whose output is zero
// and removed by TrimAudioFeatures().
constexpr int32_t kQwen3GpuPadFrames = 3000;

// Qwen3-ASR hotwords are placed in the system-role segment of the chat template
constexpr char kQwen3SystemPromptPrefix[] = "<|im_start|>system\n";
constexpr char kQwen3SystemPromptSuffix[] =
    "<|im_end|>\n<|im_start|>user\n<|audio_start|>";  // NOLINT

// Format hotwords for the Qwen3 chat template: ASCII comma-separated list
// (e.g. "foo,bar,baz");
static std::string Qwen3FormatHotwordsForPrompt(const std::string &csv) {
  const std::vector<std::string> parts = SplitStringAndTrim(csv, ',');
  return Join(parts, " ");
}

static void Qwen3LogMaxTotalLenSuggestions(int32_t max_seq_len,
                                           int32_t model_max_len) {
  SHERPA_ONNX_LOGE(
      "The max_total_len (%d) caps prompt + audio KV (model limit %d). "
      "Suggestions:",
      max_seq_len, model_max_len);
  SHERPA_ONNX_LOGE(
      "  1) Reduce hotwords: fewer or shorter hotwords shorten the prompt.");
  SHERPA_ONNX_LOGE(
      "  2) Shorten audio: shorter clips yield fewer audio_token_len.");
  SHERPA_ONNX_LOGE(
      "  3) Re-export the Qwen3-ASR decoder ONNX with a larger max_total_len, "
      "raise --qwen3-asr-max-total-len (up to the model limit), and/or "
      "increase --qwen3-asr-max-new-tokens if generation is truncated.");
}

int32_t FeatToAudioTokensLen(int32_t feat_len, int32_t chunk_size) {
  if (feat_len <= 0 || chunk_size <= 0) {
    return 0;
  }

  auto conv_out_len_3x_stride2 = [](int32_t n) -> int32_t {
    int32_t x = (n + 1) / 2;
    x = (x + 1) / 2;
    return (x + 1) / 2;
  };

  auto aftercnn = [](int32_t x) -> int32_t {
    if (x <= 0) {
      return 0;
    }
    x = (x - 1) / 2 + 1;
    x = (x - 1) / 2 + 1;
    return (x - 1) / 2 + 1;
  };

  const int32_t cs = chunk_size;
  const int32_t full = feat_len / cs;
  const int32_t rem = feat_len % cs;
  const int32_t tn = conv_out_len_3x_stride2(cs);

  int32_t out = full * tn;
  if (rem > 0) {
    out += aftercnn(rem);
  }

  return std::max(out, 0);
}

inline bool IsFloatOrHalfBitsTensorType(ONNXTensorElementDataType elem_type) {
  return elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
         elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 ||
         elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16;
}

inline float ReadFloatOrHalfBitsValue(const float *data_f32,
                                      const uint16_t *data_f16_bits,
                                      ONNXTensorElementDataType elem_type,
                                      int64_t index) {
  if (elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
    return data_f32[index];
  }

  return HalfBitsToFloat(data_f16_bits[index]);
}

}  // namespace

Ort::Value TrimAudioFeatures(Ort::Value audio_features, OrtAllocator *allocator,
                             bool *all_silent) {
  auto info = audio_features.GetTensorTypeAndShapeInfo();
  auto shape = info.GetShape();
  if (shape.size() != 3 || shape[0] != 1 || shape[1] <= 0 || shape[2] <= 0) {
    return audio_features;
  }

  auto elem_type =
      static_cast<ONNXTensorElementDataType>(info.GetElementType());
  if (!IsFloatOrHalfBitsTensorType(elem_type)) {
    return audio_features;
  }

  const int32_t A = static_cast<int32_t>(shape[1]);
  const int32_t H = static_cast<int32_t>(shape[2]);

  const float *data_f32 = nullptr;
  const uint16_t *data_f16_bits = nullptr;
  if (elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
    data_f32 = audio_features.GetTensorData<float>();
  } else {
    data_f16_bits = audio_features.GetTensorData<uint16_t>();
  }

  int32_t A_valid = 0;
  const float eps = 1e-6f;

  for (int32_t a = A - 1; a >= 0; --a) {
    float max_energy = 0.0f;
    for (int32_t h = 0; h < H; ++h) {
      float v = ReadFloatOrHalfBitsValue(data_f32, data_f16_bits, elem_type,
                                         static_cast<int64_t>(a) * H + h);
      float abs_val = std::abs(v);
      if (abs_val > max_energy) {
        max_energy = abs_val;
      }
    }

    if (max_energy > eps) {
      A_valid = a + 1;
      break;
    }
  }

  if (A_valid <= 0) {
    // The whole clip is silence. Report it so the caller can short-circuit
    // before building any hotwords/language prompt tokens, instead of
    // silently falling through to decoding on an all-silence input.
    if (all_silent != nullptr) {
      *all_silent = true;
    }
    return audio_features;
  }

  if (A_valid == A) {
    return audio_features;
  }

  std::array<int64_t, 3> new_shape{1, static_cast<int64_t>(A_valid), H};
  Ort::Value trimmed = Ort::Value::CreateTensor(allocator, new_shape.data(),
                                                new_shape.size(), elem_type);

  if (elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
    const float *src = audio_features.GetTensorData<float>();
    float *dst = trimmed.GetTensorMutableData<float>();
    std::memcpy(
        dst, src,
        static_cast<size_t>(A_valid) * static_cast<size_t>(H) * sizeof(float));
  } else {
    const uint16_t *src = audio_features.GetTensorData<uint16_t>();
    uint16_t *dst = trimmed.GetTensorMutableData<uint16_t>();
    std::memcpy(dst, src,
                static_cast<size_t>(A_valid) * static_cast<size_t>(H) *
                    sizeof(uint16_t));
  }

  return trimmed;
}

namespace {

Ort::Value TruncateAudioFeatures(Ort::Value audio_features, int32_t keep_frames,
                                 OrtAllocator *allocator) {
  if (keep_frames <= 0) {
    return audio_features;
  }

  auto info = audio_features.GetTensorTypeAndShapeInfo();
  auto shape = info.GetShape();
  if (shape.size() != 3 || shape[0] != 1 || shape[1] <= 0 || shape[2] <= 0) {
    return audio_features;
  }

  int32_t A = static_cast<int32_t>(shape[1]);
  int32_t H = static_cast<int32_t>(shape[2]);
  if (keep_frames >= A) {
    return audio_features;
  }

  auto elem_type =
      static_cast<ONNXTensorElementDataType>(info.GetElementType());
  if (elem_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT &&
      elem_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 &&
      elem_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16) {
    return audio_features;
  }

  std::array<int64_t, 3> new_shape{1, static_cast<int64_t>(keep_frames), H};
  Ort::Value truncated = Ort::Value::CreateTensor(
      allocator, new_shape.data(), new_shape.size(),
      static_cast<ONNXTensorElementDataType>(elem_type));

  if (elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
    const float *src = audio_features.GetTensorData<float>();
    float *dst = truncated.GetTensorMutableData<float>();
    std::memcpy(dst, src,
                static_cast<size_t>(keep_frames) * static_cast<size_t>(H) *
                    sizeof(float));
  } else {
    const uint16_t *src = audio_features.GetTensorData<uint16_t>();
    uint16_t *dst = truncated.GetTensorMutableData<uint16_t>();
    std::memcpy(dst, src,
                static_cast<size_t>(keep_frames) * static_cast<size_t>(H) *
                    sizeof(uint16_t));
  }

  return truncated;
}

Ort::Value BuildCachePosition(OrtAllocator *allocator, int32_t seq_len) {
  std::array<int64_t, 1> pos_shape{seq_len};
  Ort::Value cache_position = Ort::Value::CreateTensor<int64_t>(
      allocator, pos_shape.data(), pos_shape.size());

  int64_t *p = cache_position.GetTensorMutableData<int64_t>();
  std::iota(p, p + seq_len, int64_t{0});

  return cache_position;
}

inline float TensorAbsMax(const Ort::Value &t, int64_t limit) {
  auto info = t.GetTensorTypeAndShapeInfo();
  auto shape = info.GetShape();

  int64_t n = 1;
  for (auto d : shape) {
    if (d <= 0) {
      return 0.0f;
    }
    if (n > (std::numeric_limits<int64_t>::max() / d)) {
      return 0.0f;
    }
    n *= d;
  }

  if (limit > 0 && n > limit) {
    n = limit;
  }

  auto elem_type =
      static_cast<ONNXTensorElementDataType>(info.GetElementType());
  if (!IsFloatOrHalfBitsTensorType(elem_type)) {
    return 0.0f;
  }

  const float *data_f32 = nullptr;
  const uint16_t *data_f16_bits = nullptr;
  if (elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
    data_f32 = t.GetTensorData<float>();
  } else {
    data_f16_bits = t.GetTensorData<uint16_t>();
  }

  float abs_max = 0.0f;
  for (int64_t i = 0; i < n; ++i) {
    float v = std::abs(
        ReadFloatOrHalfBitsValue(data_f32, data_f16_bits, elem_type, i));
    if (std::isfinite(v) && v > abs_max) {
      abs_max = v;
    }
  }

  return abs_max;
}

// Number of trailing tokens to inspect for degenerate repetition, and the
// maximum number of distinct token ids such a window may contain before the
// decode is treated as a repetition loop rather than speech. A degenerate
// greedy decode cycles over two or three token ids until max_new_tokens;
// real transcriptions -- even of repetitive lyrics -- vary more than that
// within 64 consecutive tokens.
constexpr int32_t kQwen3LoopWindow = 64;
constexpr int32_t kQwen3LoopMaxDistinct = 3;

// Returns true if the last kQwen3LoopWindow entries of ids consist of at
// most kQwen3LoopMaxDistinct distinct token ids.
bool IsDegenerateRepetition(const std::vector<int64_t> &ids) {
  if (static_cast<int32_t>(ids.size()) < kQwen3LoopWindow) {
    return false;
  }

  std::array<int64_t, kQwen3LoopMaxDistinct> distinct = {};
  int32_t num_distinct = 0;
  for (size_t i = ids.size() - kQwen3LoopWindow; i != ids.size(); ++i) {
    bool seen = false;
    for (int32_t k = 0; k != num_distinct; ++k) {
      if (distinct[k] == ids[i]) {
        seen = true;
        break;
      }
    }
    if (seen) {
      continue;
    }
    if (num_distinct == kQwen3LoopMaxDistinct) {
      return false;
    }
    distinct[num_distinct++] = ids[i];
  }
  return true;
}

// Removes the degenerate tail from ids: trailing tokens drawn from the token
// set of the final kQwen3LoopWindow entries, scanning no further back than
// that window so text decoded before the collapse is never removed even when
// it ends with a token the loop happens to reuse. What remains is the text
// decoded before the loop started (possibly nothing).
void TrimDegenerateTail(std::vector<int64_t> *ids) {
  std::array<int64_t, kQwen3LoopMaxDistinct> distinct = {};
  int32_t num_distinct = 0;
  for (size_t i = ids->size() - kQwen3LoopWindow; i != ids->size(); ++i) {
    bool seen = false;
    for (int32_t k = 0; k != num_distinct; ++k) {
      if (distinct[k] == (*ids)[i]) {
        seen = true;
        break;
      }
    }
    if (!seen && num_distinct < kQwen3LoopMaxDistinct) {
      distinct[num_distinct++] = (*ids)[i];
    }
  }

  const size_t window_start = ids->size() - kQwen3LoopWindow;
  size_t keep = ids->size();
  while (keep > window_start) {
    bool in_loop_set = false;
    for (int32_t k = 0; k != num_distinct; ++k) {
      if (distinct[k] == (*ids)[keep - 1]) {
        in_loop_set = true;
        break;
      }
    }
    if (!in_loop_set) {
      break;
    }
    --keep;
  }
  ids->resize(keep);
}

inline void RemoveUtf8ReplacementChars(std::string *s) {
  if (!s || s->empty()) {
    return;
  }

  const std::string kReplacement = "\xEF\xBF\xBD";
  size_t pos = 0;
  while ((pos = s->find(kReplacement, pos)) != std::string::npos) {
    s->erase(pos, kReplacement.size());
  }
}

}  // namespace

OfflineRecognizerQwen3ASRImpl::OfflineRecognizerQwen3ASRImpl(
    const OfflineRecognizerConfig &config)
    : OfflineRecognizerImpl(config),
      config_(config),
      model_(std::make_unique<OfflineQwen3ASRModel>(config.model_config)),
      tokenizer_(std::make_unique<QwenAsrTokenizer>(
          config.model_config.qwen3_asr.tokenizer)),
      rng_(config.model_config.qwen3_asr.seed) {
  InitPromptTemplateIds();
}

template <typename Manager>
OfflineRecognizerQwen3ASRImpl::OfflineRecognizerQwen3ASRImpl(
    Manager *mgr, const OfflineRecognizerConfig &config)
    : OfflineRecognizerImpl(mgr, config),
      config_(config),
      model_(std::make_unique<OfflineQwen3ASRModel>(mgr, config.model_config)),
      tokenizer_(std::make_unique<QwenAsrTokenizer>(
          mgr, config.model_config.qwen3_asr.tokenizer)),
      rng_(config.model_config.qwen3_asr.seed) {
  InitPromptTemplateIds();
}

std::unique_ptr<OfflineStream> OfflineRecognizerQwen3ASRImpl::CreateStream()
    const {
  WhisperTag tag;
  tag.dim = kQwen3MelDim;
  // Qwen3-ASR's feature extractor uses a centered STFT; the kaldi-style
  // half-shift frame offset is enough to make the 1.7B model collapse into
  // repetition loops on some inputs (k2-fsa/sherpa-onnx#3535).
  tag.align_to_stft_center = true;
  return std::make_unique<OfflineStream>(tag);
}

void OfflineRecognizerQwen3ASRImpl::InitPromptTemplateIds() {
  const std::string audio_pad = "<|audio_pad|>";
  const std::string user_suffix = "<|audio_end|><|im_end|>\n";
  const std::string assistant_text = "<|im_start|>assistant\n";

  audio_pad_ids_ = tokenizer_->Encode(audio_pad);
  prompt_ids_after_ = tokenizer_->Encode(user_suffix + assistant_text);

  if (audio_pad_ids_.empty()) {
    SHERPA_ONNX_LOGE("Failed to tokenize <|audio_pad|> for qwen3-asr prompt");
    SHERPA_ONNX_EXIT(-1);
  }

  asr_text_token_id_ = tokenizer_->GetTokenId("<asr_text>");
  if (asr_text_token_id_ < 0) {
    SHERPA_ONNX_LOGE("Failed to locate <asr_text> token id for qwen3-asr");
    SHERPA_ONNX_EXIT(-1);
  }
}

std::vector<int64_t> OfflineRecognizerQwen3ASRImpl::BuildSourceIds(
    const std::string &hotwords, const std::string &language,
    int32_t audio_token_len, int32_t *before_len,
    int32_t *fake_audio_token_len) const {
  const std::string before_utf8 = std::string(kQwen3SystemPromptPrefix) +
                                  hotwords + kQwen3SystemPromptSuffix;
  std::vector<int64_t> prompt_ids_before = tokenizer_->Encode(before_utf8);

  if (before_len) {
    *before_len = static_cast<int32_t>(prompt_ids_before.size());
  }
  if (fake_audio_token_len) {
    *fake_audio_token_len = audio_token_len;
  }

  std::vector<int64_t> prompt_ids_after_with_language;
  const std::vector<int64_t> *ids_after = &prompt_ids_after_;
  if (!language.empty()) {
    auto language_ids = tokenizer_->Encode("language " + language);
    prompt_ids_after_with_language.reserve(prompt_ids_after_.size() +
                                           language_ids.size() + 1);
    prompt_ids_after_with_language.insert(prompt_ids_after_with_language.end(),
                                          prompt_ids_after_.begin(),
                                          prompt_ids_after_.end());
    prompt_ids_after_with_language.insert(prompt_ids_after_with_language.end(),
                                          language_ids.begin(),
                                          language_ids.end());
    prompt_ids_after_with_language.push_back(asr_text_token_id_);
    ids_after = &prompt_ids_after_with_language;
  }

  std::vector<int64_t> source_ids;
  size_t estimated_size =
      prompt_ids_before.size() +
      static_cast<size_t>(audio_token_len) * audio_pad_ids_.size() +
      ids_after->size();
  source_ids.reserve(estimated_size);
  source_ids.insert(source_ids.end(), prompt_ids_before.begin(),
                    prompt_ids_before.end());

  for (int32_t i = 0; i < audio_token_len; ++i) {
    source_ids.insert(source_ids.end(), audio_pad_ids_.begin(),
                      audio_pad_ids_.end());
  }

  source_ids.insert(source_ids.end(), ids_after->begin(), ids_after->end());

  return source_ids;
}

int64_t OfflineRecognizerQwen3ASRImpl::SampleTokenFromLogitsFp16OrFp32(
    const void *logits, bool is_fp16, int32_t vocab_size) const {
  if (!logits || vocab_size <= 0) {
    return 0;
  }

  int32_t best = 0;
  float best_val = -std::numeric_limits<float>::infinity();
  bool found_valid = false;

  if (is_fp16) {
    const uint16_t *p = reinterpret_cast<const uint16_t *>(logits);
    for (int32_t i = 0; i < vocab_size; ++i) {
      float v = HalfBitsToFloat(p[i]);
      if (std::isfinite(v) && v > best_val) {
        best_val = v;
        best = i;
        found_valid = true;
      }
    }
  } else {
    const float *p = reinterpret_cast<const float *>(logits);
    for (int32_t i = 0; i < vocab_size; ++i) {
      float v = p[i];
      if (std::isfinite(v) && v > best_val) {
        best_val = v;
        best = i;
        found_valid = true;
      }
    }
  }

  return found_valid ? best : 0;
}

int64_t OfflineRecognizerQwen3ASRImpl::SampleTokenFromLogits(
    const Ort::Value &logits, int32_t time_index, float temperature,
    float top_p) const {
  auto info = logits.GetTensorTypeAndShapeInfo();
  auto shape = info.GetShape();
  if (shape.size() < 3 || shape[1] <= 0 || shape[2] <= 0 || time_index < 0) {
    return 0;
  }

  const int32_t time_dim = static_cast<int32_t>(shape[1]);
  if (time_index >= time_dim) {
    return 0;
  }

  const int32_t vocab_size = static_cast<int32_t>(shape[2]);
  auto elem_type =
      static_cast<ONNXTensorElementDataType>(info.GetElementType());

  if (elem_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT &&
      elem_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 &&
      elem_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16) {
    return 0;
  }

  const bool is_fp16 = (elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 ||
                        elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16);

  const void *base =
      is_fp16 ? static_cast<const void *>(logits.GetTensorData<uint16_t>())
              : static_cast<const void *>(logits.GetTensorData<float>());

  const size_t offset = static_cast<size_t>(time_index) * vocab_size;
  const void *row = is_fp16
                        ? static_cast<const void *>(
                              reinterpret_cast<const uint16_t *>(base) + offset)
                        : static_cast<const void *>(
                              reinterpret_cast<const float *>(base) + offset);

  return SampleTokenWithTemperatureAndTopP(row, is_fp16, vocab_size,
                                           temperature, top_p);
}

int64_t OfflineRecognizerQwen3ASRImpl::SampleTokenWithTemperatureAndTopP(
    const void *logits, bool is_fp16, int32_t vocab_size, float temperature,
    float top_p, int64_t avoid_id) const {
  if (!logits || vocab_size <= 0) {
    return 0;
  }

  if (temperature <= 1e-6f) {
    int32_t best = 0;
    float best_val = -std::numeric_limits<float>::infinity();
    bool found_valid = false;

    if (is_fp16) {
      const uint16_t *p = reinterpret_cast<const uint16_t *>(logits);
      for (int32_t i = 0; i < vocab_size; ++i) {
        if (avoid_id >= 0 && i == avoid_id) {
          continue;
        }
        float v = HalfBitsToFloat(p[i]);
        if (std::isfinite(v) && v > best_val) {
          best_val = v;
          best = i;
          found_valid = true;
        }
      }
    } else {
      const float *p = reinterpret_cast<const float *>(logits);
      for (int32_t i = 0; i < vocab_size; ++i) {
        if (avoid_id >= 0 && i == avoid_id) {
          continue;
        }
        float v = p[i];
        if (std::isfinite(v) && v > best_val) {
          best_val = v;
          best = i;
          found_valid = true;
        }
      }
    }

    return found_valid ? best : 0;
  }

  std::vector<float> probs(vocab_size, 0.0f);
  float max_logit = -std::numeric_limits<float>::infinity();

  if (is_fp16) {
    const uint16_t *p = reinterpret_cast<const uint16_t *>(logits);
    for (int32_t i = 0; i < vocab_size; ++i) {
      if (avoid_id >= 0 && i == avoid_id) {
        probs[i] = -std::numeric_limits<float>::infinity();
        continue;
      }

      float v = HalfBitsToFloat(p[i]);
      if (!std::isfinite(v)) {
        probs[i] = -std::numeric_limits<float>::infinity();
        continue;
      }

      probs[i] = v / temperature;
      if (probs[i] > max_logit) {
        max_logit = probs[i];
      }
    }
  } else {
    const float *p = reinterpret_cast<const float *>(logits);
    for (int32_t i = 0; i < vocab_size; ++i) {
      if (avoid_id >= 0 && i == avoid_id) {
        probs[i] = -std::numeric_limits<float>::infinity();
        continue;
      }

      float v = p[i];
      if (!std::isfinite(v)) {
        probs[i] = -std::numeric_limits<float>::infinity();
        continue;
      }

      probs[i] = v / temperature;
      if (probs[i] > max_logit) {
        max_logit = probs[i];
      }
    }
  }

  if (!std::isfinite(max_logit)) {
    return SampleTokenFromLogitsFp16OrFp32(logits, is_fp16, vocab_size);
  }

  float sum = 0.0f;
  for (int32_t i = 0; i < vocab_size; ++i) {
    if (!std::isfinite(probs[i])) {
      probs[i] = 0.0f;
      continue;
    }

    probs[i] = std::exp(probs[i] - max_logit);
    sum += probs[i];
  }

  if (sum <= 0.0f) {
    return SampleTokenFromLogitsFp16OrFp32(logits, is_fp16, vocab_size);
  }

  if (top_p < 1.0f - 1e-6f) {
    std::vector<std::pair<int32_t, float>> prob_idx;
    prob_idx.reserve(vocab_size);

    for (int32_t i = 0; i < vocab_size; ++i) {
      if (probs[i] > 0.0f) {
        prob_idx.emplace_back(i, probs[i]);
      }
    }

    if (prob_idx.empty()) {
      return SampleTokenFromLogitsFp16OrFp32(logits, is_fp16, vocab_size);
    }

    std::sort(
        prob_idx.begin(), prob_idx.end(),
        [](const std::pair<int32_t, float> &a,
           const std::pair<int32_t, float> &b) { return a.second > b.second; });

    float kept_sum = 0.0f;
    int32_t cutoff = static_cast<int32_t>(prob_idx.size());
    for (int32_t i = 0; i < static_cast<int32_t>(prob_idx.size()); ++i) {
      kept_sum += prob_idx[i].second;
      if (kept_sum / sum >= top_p) {
        cutoff = i + 1;
        break;
      }
    }

    if (cutoff <= 0) {
      return prob_idx[0].first;
    }

    kept_sum = 0.0f;
    for (int32_t i = 0; i < cutoff; ++i) {
      kept_sum += prob_idx[i].second;
    }

    if (kept_sum <= 0.0f) {
      return prob_idx[0].first;
    }

    float r = 0.0f;
    {
      std::scoped_lock lock(rng_mutex_);
      r = std::uniform_real_distribution<float>(0.0f, kept_sum)(rng_);
    }
    float cumsum = 0.0f;
    for (int32_t i = 0; i < cutoff; ++i) {
      cumsum += prob_idx[i].second;
      if (r <= cumsum) {
        return prob_idx[i].first;
      }
    }

    return prob_idx[cutoff - 1].first;
  }

  float r = 0.0f;
  {
    std::scoped_lock lock(rng_mutex_);
    r = std::uniform_real_distribution<float>(0.0f, sum)(rng_);
  }
  float cumsum = 0.0f;
  for (int32_t i = 0; i < vocab_size; ++i) {
    cumsum += probs[i];
    if (r <= cumsum) {
      return i;
    }
  }

  return vocab_size - 1;
}

bool OfflineRecognizerQwen3ASRImpl::BuildPrompt(Ort::Value audio_features,
                                                int32_t audio_token_len,
                                                OfflineStream *stream,
                                                Qwen3Prompt *prompt) const {
  const auto &qwen3_config = config_.model_config.qwen3_asr;

  int32_t max_new_tokens =
      stream->GetOptionInt("max_new_tokens", qwen3_config.max_new_tokens);
  if (max_new_tokens <= 0) {
    max_new_tokens = qwen3_config.max_new_tokens;
  }

  const float temperature =
      stream->GetOptionFloat("temperature", qwen3_config.temperature);
  const float top_p = stream->GetOptionFloat("top_p", qwen3_config.top_p);

  bool all_silent = false;
  Ort::Value trimmed_audio_features = TrimAudioFeatures(
      std::move(audio_features), model_->Allocator(), &all_silent);

  auto trimmed_shape =
      trimmed_audio_features.GetTensorTypeAndShapeInfo().GetShape();
  if (trimmed_shape.size() == 3 && trimmed_shape[1] > 0) {
    audio_token_len = std::min<int32_t>(audio_token_len,
                                        static_cast<int32_t>(trimmed_shape[1]));
  }

  if (all_silent) {
    // The whole clip is silence. Force an empty result now, before any
    // hotwords/language prompt tokens are built, so they cannot bias the
    // decoder into hallucinating text for silent audio.
    audio_token_len = 0;
  }

  if (config_.model_config.debug) {
    float abs_max = TensorAbsMax(trimmed_audio_features, 1LL << 20);
    SHERPA_ONNX_LOGE(
        "qwen3-asr: audio_features shape=[%d,%d,%d] abs_max=%f "
        "audio_token_len=%d",
        static_cast<int32_t>(!trimmed_shape.empty() ? trimmed_shape[0] : -1),
        static_cast<int32_t>(trimmed_shape.size() > 1 ? trimmed_shape[1] : -1),
        static_cast<int32_t>(trimmed_shape.size() > 2 ? trimmed_shape[2] : -1),
        abs_max, audio_token_len);
  }

  if (audio_token_len <= 0) {
    return false;
  }

  // Optional per-stream hotwords via SetOption("hotwords", comma-separated
  // CSV).
  const std::string hotwords = Qwen3FormatHotwordsForPrompt(
      stream->HasOption("hotwords") ? stream->GetOption("hotwords")
                                    : qwen3_config.hotwords);

  std::string language;
  if (stream->HasOption("language")) {
    language = stream->GetOption("language");
  }

  int32_t before_len = 0;
  int32_t fake_audio_token_len = 0;
  std::vector<int64_t> source_ids = BuildSourceIds(
      hotwords, language, audio_token_len, &before_len, &fake_audio_token_len);

  int32_t context_len = static_cast<int32_t>(source_ids.size());
  if (context_len == 0) {
    return false;
  }

  const int32_t model_max_len = model_->GetMaxTotalLen();
  int32_t max_seq_len = model_max_len;
  const int32_t max_total_len_opt =
      stream->GetOptionInt("max_total_len", qwen3_config.max_total_len);
  if (max_total_len_opt > 0) {
    max_seq_len = std::min(model_max_len, max_total_len_opt);
  }

  if (!hotwords.empty()) {
    const std::string scaffold_no_hw =
        std::string(kQwen3SystemPromptPrefix) + kQwen3SystemPromptSuffix;
    const std::vector<int64_t> base_ids = tokenizer_->Encode(scaffold_no_hw);
    const int32_t base_before = static_cast<int32_t>(base_ids.size());
    const int32_t hotword_tokens = std::max(0, before_len - base_before);

    const int32_t tail_len = static_cast<int32_t>(prompt_ids_after_.size());
    const int32_t one_audio_len = static_cast<int32_t>(audio_pad_ids_.size());
    const int32_t room = max_seq_len - before_len - tail_len;
    const bool tight = hotword_tokens >= 48 ||
                       (one_audio_len > 0 && room < one_audio_len * 32);

    if (config_.model_config.debug || tight) {
      SHERPA_ONNX_LOGE(
          "qwen3-asr: hotwords add %d tokenizer tokens in the prompt head "
          "(before_audio=%d, scaffold_without_hotwords=%d).",
          hotword_tokens, before_len, base_before);
    }
    if (tight) {
      Qwen3LogMaxTotalLenSuggestions(max_seq_len, model_max_len);
    }
  }

  if (context_len > max_seq_len) {
    const int32_t one_audio_len = static_cast<int32_t>(audio_pad_ids_.size());
    if (one_audio_len <= 0) {
      return false;
    }

    int32_t after_len =
        context_len - before_len - fake_audio_token_len * one_audio_len;
    if (after_len < 0) {
      after_len = 0;
    }

    int32_t keep_audio = (max_seq_len - before_len - after_len) / one_audio_len;
    if (keep_audio < 0) {
      SHERPA_ONNX_LOGE(
          "qwen3-asr prompt scaffold exceeds max_total_len: before=%d after=%d "
          "max_total_len=%d",
          before_len, after_len, max_seq_len);
      Qwen3LogMaxTotalLenSuggestions(max_seq_len, model_max_len);
      return false;
    }

    if (keep_audio == 0) {
      SHERPA_ONNX_LOGE(
          "qwen3-asr max_total_len=%d leaves no room for audio placeholders "
          "(before=%d after=%d)",
          max_seq_len, before_len, after_len);
      Qwen3LogMaxTotalLenSuggestions(max_seq_len, model_max_len);
      return false;
    }

    if (keep_audio < fake_audio_token_len) {
      SHERPA_ONNX_LOGE(
          "qwen3-asr: context_len (%d) exceeds max_total_len (%d). Truncating "
          "audio placeholders: audio_token_len=%d -> keep_audio=%d (before=%d "
          "after=%d).",
          context_len, max_seq_len, fake_audio_token_len, keep_audio,
          before_len, after_len);
      Qwen3LogMaxTotalLenSuggestions(max_seq_len, model_max_len);
      std::vector<int64_t> ids_before(source_ids.begin(),
                                      source_ids.begin() + before_len);
      std::vector<int64_t> ids_after(source_ids.end() - after_len,
                                     source_ids.end());

      source_ids.clear();
      source_ids.reserve(before_len + keep_audio * one_audio_len + after_len);
      source_ids.insert(source_ids.end(), ids_before.begin(), ids_before.end());

      for (int32_t i = 0; i < keep_audio; ++i) {
        source_ids.insert(source_ids.end(), audio_pad_ids_.begin(),
                          audio_pad_ids_.end());
      }

      source_ids.insert(source_ids.end(), ids_after.begin(), ids_after.end());

      fake_audio_token_len = keep_audio;
      audio_token_len = keep_audio;
      context_len = static_cast<int32_t>(source_ids.size());

      trimmed_audio_features = TruncateAudioFeatures(
          std::move(trimmed_audio_features), keep_audio, model_->Allocator());
    }
  }

  prompt->source_ids = std::move(source_ids);
  prompt->audio_features = std::move(trimmed_audio_features);
  prompt->context_len = context_len;
  prompt->max_seq_len = max_seq_len;
  prompt->max_new_tokens = max_new_tokens;
  prompt->temperature = temperature;
  prompt->top_p = top_p;
  return true;
}

OfflineRecognitionResult OfflineRecognizerQwen3ASRImpl::GenerateText(
    Ort::Value audio_features, int32_t audio_token_len,
    OfflineStream *stream) const {
  OfflineRecognitionResult result;
  Qwen3Prompt prompt;
  if (!BuildPrompt(std::move(audio_features), audio_token_len, stream,
                   &prompt)) {
    result.text = "";
    return result;
  }
  auto memory_info =
      Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
  const std::vector<int64_t> &source_ids = prompt.source_ids;
  Ort::Value &trimmed_audio_features = prompt.audio_features;
  const int32_t context_len = prompt.context_len;
  const int32_t max_seq_len = prompt.max_seq_len;
  const int32_t max_new_tokens = prompt.max_new_tokens;
  const float temperature = prompt.temperature;
  const float top_p = prompt.top_p;

  // With the GPU prefill the KV cache never exists on the CPU.
  std::vector<std::pair<Ort::Value, Ort::Value>> cache_kv;
  if (!model_->HasGpuPrefill()) {
    cache_kv = model_->CreateEmptyKVCache(1);
  }
  std::vector<int64_t> input_ids = source_ids;
  std::array<int64_t, 2> ids_shape{1, context_len};
  Ort::Value input_ids_tensor =
      Ort::Value::CreateTensor(memory_info, input_ids.data(), input_ids.size(),
                               ids_shape.data(), ids_shape.size());

  std::array<int64_t, 2> attn_mask_shape{1, context_len};
  std::vector<int64_t> attn_mask_vec(context_len, 1);
  Ort::Value attention_mask = Ort::Value::CreateTensor<int64_t>(
      memory_info, attn_mask_vec.data(), attn_mask_vec.size(),
      attn_mask_shape.data(), attn_mask_shape.size());

  Ort::Value cache_position =
      BuildCachePosition(model_->Allocator(), context_len);
  Ort::Value audio_features_view = View(&trimmed_audio_features);

  // SHERPA_ONNX_QWEN3_TIMING=1 logs prefill time and time per decode step.
  const char *timing_env = std::getenv("SHERPA_ONNX_QWEN3_TIMING");
  const bool log_timing = timing_env && std::string(timing_env) == "1";
  const auto t_prefill = std::chrono::steady_clock::now();

  Ort::Value logits{nullptr};
  // Row of `logits` that holds the last prompt token.
  int32_t logits_row = context_len - 1;
  std::unique_ptr<OfflineQwen3ASRModel::GpuDecodeState> gpu_state;
  if (model_->HasGpuPrefill()) {
    // Fixed-length prefill on the GPU: its K/V output is the KV cache of the
    // decode steps, and it returns the logits of the last token only.
    gpu_state = model_->PrefillGpu(source_ids, trimmed_audio_features,
                                   &logits);
    logits_row = 0;
  } else {
    auto tmp = model_->ForwardLLM(
        std::move(input_ids_tensor), std::move(audio_features_view),
        std::move(attention_mask), cache_position, cache_kv);
    logits = std::move(tmp.first);
    auto kv_outputs = std::move(tmp.second);

    // DirectML with the static decode model: the KV cache moves to the GPU
    // after the prefill and stays there.
    if (model_->HasGpuDecode()) {
      gpu_state = model_->BeginGpuDecode(cache_kv, kv_outputs, context_len);
      kv_outputs.clear();
      cache_kv.clear();  // the CPU copy is no longer used
    } else {
      model_->ApplyKvDeltaInplace(&cache_kv, kv_outputs, cache_position);
    }
  }
  const auto t_decode = std::chrono::steady_clock::now();
  int32_t num_steps = 0;

  std::vector<int64_t> generated_ids;
  generated_ids.reserve(static_cast<size_t>(max_new_tokens));

  const int64_t eos_id = tokenizer_->GetEosTokenId();

  auto log_shape = logits.GetTensorTypeAndShapeInfo().GetShape();
  if (log_shape.size() < 3) {
    result.text = "";
    return result;
  }

  const int32_t time_dim = static_cast<int32_t>(log_shape[1]);
  const int32_t last_idx = logits_row;
  if (last_idx >= time_dim) {
    if (config_.model_config.debug) {
      SHERPA_ONNX_LOGE(
          "qwen3-asr: logits time_dim (%d) < context_len (%d); "
          "cannot sample first token",
          time_dim, context_len);
    }
    result.text = "";
    return result;
  }

  int64_t next_id = SampleTokenFromLogits(logits, last_idx, temperature, top_p);

  if (next_id == eos_id) {
    if (config_.model_config.debug) {
      float abs_max = TensorAbsMax(logits, 1LL << 20);
      SHERPA_ONNX_LOGE(
          "qwen3-asr: first token is EOS (eos_id=%d). logits_abs_max=%f "
          "context_len=%d max_total_len=%d",
          static_cast<int32_t>(eos_id), abs_max, context_len, max_seq_len);
    }

    const int32_t vocab_size = static_cast<int32_t>(log_shape[2]);
    auto elem_type = static_cast<ONNXTensorElementDataType>(
        logits.GetTensorTypeAndShapeInfo().GetElementType());
    const bool is_fp16 = (elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 ||
                          elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16);

    const void *base =
        is_fp16 ? static_cast<const void *>(logits.GetTensorData<uint16_t>())
                : static_cast<const void *>(logits.GetTensorData<float>());

    const size_t offset = static_cast<size_t>(last_idx) * vocab_size;
    const void *row =
        is_fp16 ? static_cast<const void *>(
                      reinterpret_cast<const uint16_t *>(base) + offset)
                : static_cast<const void *>(
                      reinterpret_cast<const float *>(base) + offset);

    next_id = SampleTokenWithTemperatureAndTopP(row, is_fp16, vocab_size,
                                                temperature, top_p, eos_id);

    if (next_id == eos_id) {
      result.text = "";
      return result;
    }
  }

  generated_ids.push_back(next_id);
  int32_t cur_len = context_len;

  for (int32_t step = 1; step < max_new_tokens; ++step) {
    if (cur_len >= max_seq_len) {
      break;
    }

    if (step + 1 == max_new_tokens) {
      SHERPA_ONNX_LOGE(
          "Result is truncated. max_new_tokens %d is too small for "
          "this audio input. Please either use a shorter audio or use a "
          "larger max_new_tokens",
          max_new_tokens);
    }

    const int64_t last_token_id = next_id;

    if (gpu_state) {
      logits = model_->ForwardStepGpu(gpu_state.get(), last_token_id, cur_len);
    } else {
      std::vector<int64_t> one_id{last_token_id};
      std::array<int64_t, 2> one_shape{1, 1};
      Ort::Value one_tensor =
          Ort::Value::CreateTensor(memory_info, one_id.data(), one_id.size(),
                                   one_shape.data(), one_shape.size());

      std::array<int64_t, 2> mask_shape{1, 1};
      std::vector<int64_t> mask_vec(1, 1);
      Ort::Value next_attention_mask = Ort::Value::CreateTensor<int64_t>(
          memory_info, mask_vec.data(), mask_vec.size(), mask_shape.data(),
          mask_shape.size());

      std::array<int64_t, 1> cache_pos_shape{1};
      std::vector<int64_t> cache_pos_vec{static_cast<int64_t>(cur_len)};
      Ort::Value next_cache_position = Ort::Value::CreateTensor<int64_t>(
          memory_info, cache_pos_vec.data(), cache_pos_vec.size(),
          cache_pos_shape.data(), cache_pos_shape.size());

      Ort::Value audio_features_view2 = View(&trimmed_audio_features);

      auto tmp2 = model_->ForwardLLM(
          std::move(one_tensor), std::move(audio_features_view2),
          std::move(next_attention_mask), next_cache_position, cache_kv);
      logits = std::move(tmp2.first);
      auto kv_outputs2 = std::move(tmp2.second);

      model_->ApplyKvDeltaInplace(&cache_kv, kv_outputs2, next_cache_position);
    }
    ++num_steps;

    auto log_shape2 = logits.GetTensorTypeAndShapeInfo().GetShape();
    if (log_shape2.size() < 3) {
      break;
    }

    const int32_t time_dim2 = static_cast<int32_t>(log_shape2[1]);
    if (time_dim2 < 1) {
      break;
    }

    next_id = SampleTokenFromLogits(logits, time_dim2 - 1, temperature, top_p);

    if (next_id == eos_id) {
      break;
    }

    generated_ids.push_back(next_id);
    ++cur_len;

    if (IsDegenerateRepetition(generated_ids)) {
      // The decoder has collapsed into cycling over a couple of token ids;
      // it will not recover under greedy decoding and would only repeat
      // them until max_new_tokens. Stop, and drop the repetition so the
      // caller sees the text decoded before the collapse instead of a
      // window full of one syllable. Seen with the Qwen3-ASR 1.7B model on
      // some sung inputs; see k2-fsa/sherpa-onnx#3535.
      SHERPA_ONNX_LOGE(
          "qwen3-asr: decode collapsed into a repetition loop after %d "
          "tokens; truncating the repetition",
          static_cast<int32_t>(generated_ids.size()));
      TrimDegenerateTail(&generated_ids);
      break;
    }
  }

  if (log_timing) {
    using Ms = std::chrono::duration<double, std::milli>;
    const auto t_end = std::chrono::steady_clock::now();
    const double prefill_ms = Ms(t_decode - t_prefill).count();
    const double decode_ms = Ms(t_end - t_decode).count();
    SHERPA_ONNX_LOGE(
        "qwen3-asr timing: prompt %d tokens (padded to %d), prefill %.1f ms, "
        "%d decode steps, %.1f ms/step (%s)",
        context_len,
        model_->HasGpuPrefill() ? model_->GpuPrefillLen(context_len)
                                : context_len,
        prefill_ms, num_steps,
        num_steps > 0 ? decode_ms / num_steps : 0.0,
        gpu_state ? "gpu kv cache" : "cpu kv cache");
    if (gpu_state && num_steps > 0) {
      const auto &ph = gpu_state->phase_ms;
      double in_model = 0;
      for (double v : ph) in_model += v;
      SHERPA_ONNX_LOGE(
          "qwen3-asr timing per step (ms): %s %.2f, %s %.2f, %s %.2f, "
          "%s %.2f, %s %.2f, outside the model %.2f",
          OfflineQwen3ASRModel::kGpuStepPhaseNames[0], ph[0] / num_steps,
          OfflineQwen3ASRModel::kGpuStepPhaseNames[1], ph[1] / num_steps,
          OfflineQwen3ASRModel::kGpuStepPhaseNames[2], ph[2] / num_steps,
          OfflineQwen3ASRModel::kGpuStepPhaseNames[3], ph[3] / num_steps,
          OfflineQwen3ASRModel::kGpuStepPhaseNames[4], ph[4] / num_steps,
          (decode_ms - in_model) / num_steps);
    }
  }

  return MakeResult(generated_ids);
}

OfflineRecognitionResult OfflineRecognizerQwen3ASRImpl::MakeResult(
    const std::vector<int64_t> &generated_ids) const {
  OfflineRecognitionResult result;
  std::vector<int64_t> cleaned_ids = generated_ids;
  if (!generated_ids.empty()) {
    const size_t prefix_window = std::min<size_t>(16, generated_ids.size());
    auto asr_text_it =
        std::find(generated_ids.begin(), generated_ids.begin() + prefix_window,
                  asr_text_token_id_);

    // Only strip a leading scaffold prefix recognized by token ID.
    if (asr_text_it != generated_ids.begin() + prefix_window &&
        asr_text_it != generated_ids.begin()) {
      std::vector<int64_t> prefix_ids(generated_ids.begin(),
                                      std::next(asr_text_it));
      std::string prefix_text = tokenizer_->Decode(prefix_ids);
      if (prefix_text.rfind("language ", 0) == 0 && prefix_text.size() >= 10 &&
          prefix_text.compare(prefix_text.size() - 10, 10, "<asr_text>") == 0) {
        cleaned_ids.assign(std::next(asr_text_it), generated_ids.end());
      }
    }
  }

  result.text = tokenizer_->Decode(cleaned_ids);
  RemoveUtf8ReplacementChars(&result.text);

  if (!cleaned_ids.empty()) {
    std::vector<std::string> all_tokens;
    all_tokens.reserve(cleaned_ids.size());
    std::string pending_bytes;

    for (int64_t token_id : cleaned_ids) {
      std::string s =
          tokenizer_->GetTokenStringStreaming(token_id, &pending_bytes);
      all_tokens.push_back(std::move(s));
    }

    if (!pending_bytes.empty() && !all_tokens.empty()) {
      all_tokens.back().append("\xEF\xBF\xBD");
    }

    result.tokens = std::move(all_tokens);
  }

  return result;
}

void OfflineRecognizerQwen3ASRImpl::DecodeStreams(OfflineStream **ss,
                                                  int32_t n) const {
  if (model_->GpuBatchSize() > 1) {
    DecodeBatchGpu(ss, n);
    return;
  }
  for (int32_t i = 0; i != n; ++i) {
    Decode(ss[i]);
  }
}

namespace {

// Streams handled together by DecodeBatchGpu(): their audio features are kept
// until decoded (about 1.6 MB per 30 s segment), and they are sorted by
// length within this many.
constexpr int32_t kQwen3BatchChunk = 64;

// Logits of row `row` (its last time step), or nullptr.
const void *LogitsRow(const Ort::Value &logits, int64_t row, int32_t *vocab,
                      bool *is_fp16) {
  auto info = logits.GetTensorTypeAndShapeInfo();
  auto shape = info.GetShape();
  auto type = static_cast<ONNXTensorElementDataType>(info.GetElementType());
  if (shape.size() != 3 || row < 0 || row >= shape[0] || shape[1] <= 0 ||
      shape[2] <= 0 || !IsFloatOrHalfBitsTensorType(type)) {
    return nullptr;
  }
  *vocab = static_cast<int32_t>(shape[2]);
  *is_fp16 = type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
  const size_t offset = static_cast<size_t>((row + 1) * shape[1] - 1) *
                        static_cast<size_t>(shape[2]);
  if (*is_fp16) {
    return logits.GetTensorData<uint16_t>() + offset;
  }
  return logits.GetTensorData<float>() + offset;
}

}  // namespace

// Like Decode() for each stream, with every decode step running
// GpuBatchSize() segments at once on the GPU. Segments are decoded in groups:
// longest prompts first, so a group's segments finish at about the same step.
// Each row follows the same rules as GenerateText(): the first token is never
// EOS if anything else is possible, at most max_new_tokens tokens and
// max_total_len positions, and a repetition loop is cut off.
void OfflineRecognizerQwen3ASRImpl::DecodeBatchGpu(OfflineStream **ss,
                                                   int32_t n) const {
  std::lock_guard<std::mutex> lock(gpu_batch_mutex_);
  const int32_t B = model_->GpuBatchSize();
  OfflineQwen3ASRModel::GpuDecodeState *state = model_->GpuBatchState();
  const int64_t eos_id = tokenizer_->GetEosTokenId();
  const char *timing_env = std::getenv("SHERPA_ONNX_QWEN3_TIMING");
  const bool log_timing = timing_env && std::string(timing_env) == "1";
  using Ms = std::chrono::duration<double, std::milli>;

  auto set_empty = [this](OfflineStream *s) {
    OfflineRecognitionResult r;
    r.text = ApplyHomophoneReplacer(std::string());
    s->SetResult(r);
  };

  struct Item {
    OfflineStream *stream = nullptr;
    Qwen3Prompt prompt;
  };
  struct Row {
    bool active = false;
    int64_t last = 0;
    int32_t cur_len = 0;
    int32_t step = 0;
    std::vector<int64_t> ids;
  };

  for (int32_t begin = 0; begin < n; begin += kQwen3BatchChunk) {
    const int32_t end = std::min(n, begin + kQwen3BatchChunk);
    std::vector<Item> items;
    items.reserve(end - begin);
    for (int32_t i = begin; i != end; ++i) {
      Ort::Value audio_features{nullptr};
      int32_t valid_frames = 0;
      if (!ComputeAudioFeatures(ss[i], &audio_features, &valid_frames)) {
        continue;  // result already set
      }
      Item item;
      item.stream = ss[i];
      if (!BuildPrompt(std::move(audio_features), valid_frames, ss[i],
                       &item.prompt)) {
        set_empty(ss[i]);
        continue;
      }
      items.push_back(std::move(item));
    }
    std::stable_sort(items.begin(), items.end(),
                     [](const Item &a, const Item &b) {
                       return a.prompt.context_len > b.prompt.context_len;
                     });

    for (size_t g = 0; g < items.size(); g += B) {
      const int32_t m =
          static_cast<int32_t>(std::min<size_t>(B, items.size() - g));
      const auto t_prefill = std::chrono::steady_clock::now();
      std::vector<Row> rows(B);
      int32_t num_short = 0;  // rows prefilled with the shorter prefill
      for (int32_t r = 0; r != m; ++r) {
        const Qwen3Prompt &p = items[g + r].prompt;
        if (model_->GpuPrefillLen(p.context_len) < model_->GetMaxTotalLen()) {
          ++num_short;
        }
        Ort::Value logits{nullptr};
        model_->PrefillGpuRow(state, r, p.source_ids, p.audio_features,
                              &logits);
        int32_t vocab = 0;
        bool is_fp16 = false;
        const void *row = LogitsRow(logits, 0, &vocab, &is_fp16);
        if (!row) {
          continue;
        }
        int64_t first = SampleTokenWithTemperatureAndTopP(
            row, is_fp16, vocab, p.temperature, p.top_p);
        if (first == eos_id) {
          first = SampleTokenWithTemperatureAndTopP(
              row, is_fp16, vocab, p.temperature, p.top_p, eos_id);
        }
        if (first == eos_id) {
          continue;  // nothing to say
        }
        rows[r].active = true;
        rows[r].last = first;
        rows[r].cur_len = p.context_len;
        rows[r].step = 1;
        rows[r].ids.reserve(static_cast<size_t>(p.max_new_tokens));
        rows[r].ids.push_back(first);
      }

      const auto t_decode = std::chrono::steady_clock::now();
      int32_t num_steps = 0;
      std::vector<int64_t> ids(B, eos_id);
      std::vector<int64_t> pos(B, 0);
      while (true) {
        bool any = false;
        for (int32_t r = 0; r != m; ++r) {
          Row &row = rows[r];
          if (!row.active) {
            continue;
          }
          const Qwen3Prompt &p = items[g + r].prompt;
          if (row.step >= p.max_new_tokens || row.cur_len >= p.max_seq_len) {
            row.active = false;
            continue;
          }
          if (row.step + 1 == p.max_new_tokens) {
            SHERPA_ONNX_LOGE(
                "Result is truncated. max_new_tokens %d is too small for "
                "this audio input. Please either use a shorter audio or use a "
                "larger max_new_tokens",
                p.max_new_tokens);
          }
          any = true;
        }
        if (!any) {
          break;
        }
        for (int32_t r = 0; r != B; ++r) {
          const bool on = r < m && rows[r].active;
          ids[r] = on ? rows[r].last : eos_id;
          pos[r] = on ? rows[r].cur_len : 0;
        }
        Ort::Value logits = model_->ForwardStepGpuBatch(state, ids, pos);
        ++num_steps;
        for (int32_t r = 0; r != m; ++r) {
          Row &row = rows[r];
          if (!row.active) {
            continue;
          }
          const Qwen3Prompt &p = items[g + r].prompt;
          ++row.step;
          int32_t vocab = 0;
          bool is_fp16 = false;
          const void *lr = LogitsRow(logits, r, &vocab, &is_fp16);
          const int64_t next =
              lr ? SampleTokenWithTemperatureAndTopP(lr, is_fp16, vocab,
                                                     p.temperature, p.top_p)
                 : eos_id;
          if (next == eos_id) {
            row.active = false;
            continue;
          }
          row.ids.push_back(next);
          row.last = next;
          ++row.cur_len;
          if (IsDegenerateRepetition(row.ids)) {
            // See GenerateText().
            SHERPA_ONNX_LOGE(
                "qwen3-asr: decode collapsed into a repetition loop after %d "
                "tokens; truncating the repetition",
                static_cast<int32_t>(row.ids.size()));
            TrimDegenerateTail(&row.ids);
            row.active = false;
          }
        }
      }

      for (int32_t r = 0; r != m; ++r) {
        OfflineRecognitionResult res = MakeResult(rows[r].ids);
        res.text = ApplyHomophoneReplacer(std::move(res.text));
        items[g + r].stream->SetResult(res);
      }
      if (log_timing) {
        const auto t_end = std::chrono::steady_clock::now();
        SHERPA_ONNX_LOGE(
            "qwen3-asr batch timing: %d of %d rows, prefill %.1f ms (%d padded "
            "to %d), %d decode steps, %.1f ms/step (batch)",
            m, B, Ms(t_decode - t_prefill).count(), num_short,
            model_->GpuPrefillLen(1), num_steps,
            num_steps > 0 ? Ms(t_end - t_decode).count() / num_steps : 0.0);
      }
    }
  }
}

bool OfflineRecognizerQwen3ASRImpl::ComputeAudioFeatures(
    OfflineStream *stream, Ort::Value *audio_features_out,
    int32_t *audio_token_len) const {
  auto memory_info =
      Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);

  // SHERPA_ONNX_QWEN3_TIMING=1 also logs the time of the audio part:
  // features, conv frontend and encoder.
  const char *timing_env = std::getenv("SHERPA_ONNX_QWEN3_TIMING");
  const bool log_timing = timing_env && std::string(timing_env) == "1";
  const auto t_start = std::chrono::steady_clock::now();
  auto t = t_start;
  auto ms_since = [&t]() {
    auto now = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(now - t).count();
    t = now;
    return ms;
  };

  std::vector<float> f = stream->GetFrames();
  if (f.empty()) {
    OfflineRecognitionResult r;
    r.text = "";
    stream->SetResult(r);
    return false;
  }

  int32_t num_frames =
      static_cast<int32_t>(f.size() / static_cast<size_t>(kQwen3MelDim));
  if (static_cast<size_t>(num_frames) * static_cast<size_t>(kQwen3MelDim) !=
      f.size()) {
    OfflineRecognitionResult r;
    r.text = "";
    stream->SetResult(r);
    return false;
  }
  if (num_frames < 2) {
    OfflineRecognitionResult r;
    r.text = "";
    stream->SetResult(r);
    return false;
  }

  NormalizeWhisperFeatures(f.data(), num_frames, kQwen3MelDim);
  const double features_ms = ms_since();

  int32_t F = kQwen3MelDim;
  int32_t feat_frames = num_frames;
  int32_t conv_in_frames = feat_frames;
  if (model_->HasGpuPrefill() && feat_frames < kQwen3GpuPadFrames) {
    conv_in_frames = kQwen3GpuPadFrames;
    f.resize(static_cast<size_t>(conv_in_frames) * F, 0.0f);
  }

  std::array<int64_t, 3> conv_input_shape{
      1, static_cast<int64_t>(conv_in_frames), static_cast<int64_t>(F)};

  Ort::Value conv_input = Ort::Value::CreateTensor<float>(
      memory_info, f.data(), static_cast<size_t>(conv_in_frames) * F,
      conv_input_shape.data(), conv_input_shape.size());

  Ort::Value conv_output = model_->ForwardConvFrontend(std::move(conv_input));
  const double conv_ms = ms_since();

  auto conv_shape = conv_output.GetTensorTypeAndShapeInfo().GetShape();
  if (conv_shape.size() < 3 || conv_shape[1] <= 0) {
    OfflineRecognitionResult r;
    r.text = "";
    stream->SetResult(r);
    return false;
  }

  int32_t conv_num_frames = static_cast<int32_t>(conv_shape[1]);
  int32_t expected_audio_token_len =
      FeatToAudioTokensLen(feat_frames, kQwen3ChunkSize);

  int32_t valid_frames = std::min(expected_audio_token_len, conv_num_frames);
  auto mask_buf =
      std::make_unique<bool[]>(static_cast<size_t>(conv_num_frames));
  std::fill_n(mask_buf.get(), static_cast<size_t>(valid_frames), true);

  std::array<int64_t, 2> tok_mask_shape{1, conv_num_frames};
  Ort::Value feature_attention_mask = Ort::Value::CreateTensor<bool>(
      memory_info, mask_buf.get(), static_cast<size_t>(conv_num_frames),
      tok_mask_shape.data(), tok_mask_shape.size());

  Ort::Value audio_features = model_->ForwardEncoder(
      std::move(conv_output), std::move(feature_attention_mask));
  if (log_timing) {
    const double encoder_ms = ms_since();
    SHERPA_ONNX_LOGE(
        "qwen3-asr audio timing: %d frames, features %.1f ms, conv %.1f ms, "
        "encoder %.1f ms",
        feat_frames, features_ms, conv_ms, encoder_ms);
  }

  if (config_.model_config.debug) {
    SHERPA_ONNX_LOGE(
        "qwen3-asr: feat_frames=%d conv_frames=%d expected_audio_tokens=%d "
        "valid_audio_tokens=%d",
        feat_frames, conv_num_frames, expected_audio_token_len, valid_frames);
  }

  *audio_features_out = std::move(audio_features);
  *audio_token_len = valid_frames;
  return true;
}

void OfflineRecognizerQwen3ASRImpl::Decode(OfflineStream *stream) const {
  if (model_->GpuBatchSize() > 1) {
    // The GPU decode model then takes GpuBatchSize() segments per step.
    OfflineStream *one[1] = {stream};
    DecodeBatchGpu(one, 1);
    return;
  }

  // SHERPA_ONNX_QWEN3_TIMING=1 also logs the time of the whole segment.
  const char *timing_env = std::getenv("SHERPA_ONNX_QWEN3_TIMING");
  const bool log_timing = timing_env && std::string(timing_env) == "1";
  const auto t_start = std::chrono::steady_clock::now();

  Ort::Value audio_features{nullptr};
  int32_t valid_frames = 0;
  if (!ComputeAudioFeatures(stream, &audio_features, &valid_frames)) {
    return;
  }

  OfflineRecognitionResult r =
      GenerateText(std::move(audio_features), valid_frames, stream);

  r.text = ApplyHomophoneReplacer(std::move(r.text));

  stream->SetResult(r);
  if (log_timing) {
    SHERPA_ONNX_LOGE("qwen3-asr segment total: %.1f ms",
                     std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - t_start)
                         .count());
  }
}

#if __ANDROID_API__ >= 9
template OfflineRecognizerQwen3ASRImpl::OfflineRecognizerQwen3ASRImpl(
    AAssetManager *mgr, const OfflineRecognizerConfig &config);
#endif

#if __OHOS__
template OfflineRecognizerQwen3ASRImpl::OfflineRecognizerQwen3ASRImpl(
    NativeResourceManager *mgr, const OfflineRecognizerConfig &config);
#endif

}  // namespace sherpa_onnx
