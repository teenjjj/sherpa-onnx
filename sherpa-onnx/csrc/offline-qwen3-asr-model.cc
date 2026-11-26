// sherpa-onnx/csrc/offline-qwen3-asr-model.cc
//
// Copyright (c)  2026  zengyw

#include "sherpa-onnx/csrc/offline-qwen3-asr-model.h"

#include <algorithm>
#include <array>
#include <chrono>  // NOLINT
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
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
#include "sherpa-onnx/csrc/file-utils.h"
#include "sherpa-onnx/csrc/macros.h"
#include "sherpa-onnx/csrc/onnx-utils.h"
#include "sherpa-onnx/csrc/session.h"
#include "sherpa-onnx/csrc/text-utils.h"

namespace sherpa_onnx {

namespace {

constexpr int32_t kDecoderCachePositionInputIndex = 3;
constexpr int32_t kDecoderPastKvInputStartIndex = 4;

inline size_t NumelFromShape(const std::vector<int64_t> &shape) {
  if (shape.empty()) return 0;
  size_t n = 1;
  for (auto d : shape) {
    if (d <= 0) return 0;
    n *= static_cast<size_t>(d);
  }
  return n;
}

inline size_t ElemBytesFromTensorType(ONNXTensorElementDataType t) {
  switch (t) {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:
      return 4;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16:
      return 2;
    default:
      SHERPA_ONNX_LOGE("Unsupported tensor element type: %d",
                       static_cast<int>(t));
      SHERPA_ONNX_EXIT(-1);
      return 0;
  }
}

template <typename T>
Ort::Value AllocTensor(OrtAllocator *alloc, const std::vector<int64_t> &shape) {
  return Ort::Value::CreateTensor<T>(alloc, shape.data(), shape.size());
}

inline Ort::Value AllocTensorFp16(OrtAllocator *alloc,
                                  const std::vector<int64_t> &shape) {
  return Ort::Value::CreateTensor(alloc, shape.data(), shape.size(),
                                  ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16);
}

inline Ort::Value AllocTensorUInt16(OrtAllocator *alloc,
                                    const std::vector<int64_t> &shape) {
  return Ort::Value::CreateTensor(alloc, shape.data(), shape.size(),
                                  ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16);
}

inline Ort::Value AllocTensorByElemType(OrtAllocator *alloc,
                                        const std::vector<int64_t> &shape,
                                        ONNXTensorElementDataType t) {
  switch (t) {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:
      return AllocTensor<float>(alloc, shape);

    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16:
      return AllocTensorFp16(alloc, shape);

    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16:
      return AllocTensorUInt16(alloc, shape);

    default:
      SHERPA_ONNX_LOGE("AllocTensorByElemType: unsupported elem_type=%d",
                       static_cast<int>(t));
      SHERPA_ONNX_EXIT(-1);
      return AllocTensor<float>(alloc, shape);
  }
}

inline ONNXTensorElementDataType GetSessionInputElemType(Ort::Session *sess,
                                                         size_t input_index) {
  auto ti = sess->GetInputTypeInfo(input_index);
  auto t = ti.GetTensorTypeAndShapeInfo();
  return static_cast<ONNXTensorElementDataType>(t.GetElementType());
}

// Files of the GPU decode path, put next to decoder.onnx. The decode model has
// fixed shapes (one token, a cache of max_total_len entries) so DirectML does
// not have to sync with the CPU to work out shapes on every layer;
// kv_write.onnx writes the new KV entries into the GPU cache with ScatterND.
//
// Two kinds of decode model are accepted, the first one found wins:
// - decoder.batch-B1-L<len>.onnx: exported from PyTorch for decoding only
//   (inputs input_ids, cache_position and the caches; attention reads the
//   whole cache with a mask instead of slicing it). About 7x faster.
// - decoder.decode-L<len>.onnx: decoder.onnx patched to fixed shapes
//   (also takes audio_features, attention_mask and kv_valid_len).
constexpr const char *kGpuDecodeBatchModelPrefix = "decoder.batch-B1-L";
// Fixed-length prefill exported from PyTorch (export_prefill.py): takes the
// prompt padded to max_total_len tokens, outputs the logits of the last
// prompt token and the K/V of every position, which is a whole KV cache.
constexpr const char *kGpuPrefillModelPrefix = "decoder.prefill-L";
// Any token that is not the audio placeholder will do: tokens after the
// prompt cannot change it (causal attention).
constexpr int64_t kPrefillPadTokenId = 151643;
constexpr const char *kGpuDecodeModelPrefix = "decoder.decode-L";
constexpr const char *kKvWriteModel = "kv_write.onnx";
// Extra input of the decode model: clip(cache_position, 1, max_total_len),
// i.e. how many cache entries attention reads. Computed on the CPU, because
// DirectML wants Slice/Expand parameters in CPU memory.
constexpr const char *kKvValidLenInput = "kv_valid_len";
constexpr const char *kWriteIdxInput = "write_idx";
// decoder.batch-B<n>-L<len>.onnx: the same decode model for n segments at once
// (export_batch_decoder.py --batch n), each segment in its own row of the KV
// cache and at its own position. Needs the GPU prefill, which fills one row.
// The largest n whose KV caches fit in the free video memory is used (see
// FitGpuBatch()); SHERPA_ONNX_QWEN3_BATCH=n picks it by hand (1 = off).
constexpr const char *kGpuDecodeBatchPrefix = "decoder.batch-B";
constexpr int32_t kGpuBatchSizes[] = {8, 4};
// Video memory to leave free besides the KV caches (MB).
constexpr int64_t kGpuBatchMarginMB = 1024;
// decoder.prefill-L<n>.onnx with n = kGpuShortPrefillLen (export_prefill.py
// --max-total-len n), optional: prompts of at most n tokens are padded to n
// instead of max_total_len, which saves most of the prefill work (the prompt
// of a 30 s segment is about 400 tokens). Its K/V output is copied into the
// first n entries of the cache. The decode model masks the other entries, but
// they must hold numbers (not NaN), so a new cache starts from zeros.
constexpr int32_t kGpuShortPrefillLen = 512;

using Clock = std::chrono::steady_clock;

inline double MsSince(Clock::time_point *t) {
  auto now = Clock::now();
  double ms = std::chrono::duration<double, std::milli>(now - *t).count();
  *t = now;
  return ms;
}

inline std::string ToLower(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return s;
}

// "a/b/decoder.onnx" -> "a/b/"; "decoder.onnx" -> ""
inline std::string DirName(const std::string &path) {
  auto p = path.find_last_of("/\\");
  return p == std::string::npos ? std::string() : path.substr(0, p + 1);
}

inline int32_t IndexOf(const std::vector<std::string> &names,
                       const std::string &name) {
  auto it = std::find(names.begin(), names.end(), name);
  return it == names.end() ? -1 : static_cast<int32_t>(it - names.begin());
}

inline bool IsCudaProvider(const std::string &provider) {
  std::string p = provider;
  std::transform(p.begin(), p.end(), p.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return p == "cuda" || (p.size() > 4 && p.find("cuda") == 0);
}

}  // namespace

class OfflineQwen3ASRModel::Impl {
 public:
  explicit Impl(const OfflineModelConfig &config)
      : config_(config),
        env_(ORT_LOGGING_LEVEL_ERROR, "qwen3-asr"),
        sess_opts_conv_(GetSessionOptions(config)),
        sess_opts_encoder_(GetSessionOptions(config)),
        sess_opts_decoder_(GetSessionOptions(config)),
        allocator_(),
        cpu_mem_info_(
            Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault)),
        is_cpu_provider_(config.provider == "cpu" || config.provider.empty()) {
    const auto &c = config_.qwen3_asr;
    const char *timing = std::getenv("SHERPA_ONNX_QWEN3_TIMING");
    time_steps_ = timing && std::string(timing) == "1";
    auto t = Clock::now();

    conv_sess_ = std::make_unique<Ort::Session>(
        env_, SHERPA_ONNX_TO_ORT_PATH(c.conv_frontend), sess_opts_conv_);

    InitConvFrontend(nullptr, 0);
    const double conv_ms = MsSince(&t);

    encoder_sess_ = std::make_unique<Ort::Session>(
        env_, SHERPA_ONNX_TO_ORT_PATH(c.encoder), sess_opts_encoder_);

    InitEncoder(nullptr, 0);
    const double encoder_ms = MsSince(&t);

    // With the GPU prefill, decoder.onnx is never run: the prefill and the
    // decode steps both use the GPU models. Loading it anyway took 16-22 s
    // and about 3 GB of memory, so it is loaded only if the GPU prefill
    // cannot be set up; until then its names and shapes come from the decode
    // model.
    const bool skip_decoder = GpuPrefillFilesExist();
    if (skip_decoder) {
      max_total_len_ = c.max_total_len;
    } else {
      LoadDecoder();
    }
    const double decoder_ms = MsSince(&t);

    InitIoBindingConfig();

    InitGpuDecode();
    if (skip_decoder && !use_gpu_prefill_) {
      SHERPA_ONNX_LOGE("qwen3-asr: the GPU prefill cannot be used; loading %s",
                       c.decoder.c_str());
      ResetGpuDecode();
      use_gpu_decode_ = false;
      LoadDecoder();
      InitGpuDecode();
    }

    if (time_steps_) {
      SHERPA_ONNX_LOGE(
          "qwen3-asr load timing (s): conv_frontend %.1f, encoder %.1f, "
          "decoder.onnx %.1f (%s), decode model %.1f, prefill model %.1f, "
          "kv_write %.1f",
          conv_ms / 1000, encoder_ms / 1000, decoder_ms / 1000,
          decoder_sess_ ? config_.provider.c_str() : "not loaded",
          gpu_load_ms_[0] / 1000, gpu_load_ms_[1] / 1000,
          gpu_load_ms_[2] / 1000);
    }
  }

  template <typename Manager>
  Impl(Manager *mgr, const OfflineModelConfig &config)
      : config_(config),
        env_(ORT_LOGGING_LEVEL_ERROR, "qwen3-asr"),
        sess_opts_conv_(GetSessionOptions(config)),
        sess_opts_encoder_(GetSessionOptions(config)),
        sess_opts_decoder_(GetSessionOptions(config)),
        allocator_(),
        cpu_mem_info_(
            Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault)),
        is_cpu_provider_(config.provider == "cpu" || config.provider.empty()) {
    const auto &c = config_.qwen3_asr;

    {
      auto buf = ReadFile(mgr, c.conv_frontend);
      if (buf.empty()) {
        SHERPA_ONNX_LOGE("Failed to read qwen3_asr.conv_frontend: %s",
                         c.conv_frontend.c_str());
        SHERPA_ONNX_EXIT(-1);
      }
      InitConvFrontend(buf.data(), buf.size());
    }
    {
      auto buf = ReadFile(mgr, c.encoder);
      if (buf.empty()) {
        SHERPA_ONNX_LOGE("Failed to read qwen3_asr.encoder: %s",
                         c.encoder.c_str());
        SHERPA_ONNX_EXIT(-1);
      }
      InitEncoder(buf.data(), buf.size());
    }
    {
      auto buf = ReadFile(mgr, c.decoder);
      if (buf.empty()) {
        SHERPA_ONNX_LOGE("Failed to read qwen3_asr.decoder: %s",
                         c.decoder.c_str());
        SHERPA_ONNX_EXIT(-1);
      }
      InitDecoder(buf.data(), buf.size());
    }

    InitIoBindingConfig();
  }

 private:
  void InitIoBindingConfig() {
    use_cuda_iobinding_ =
        (!is_cpu_provider_ && IsCudaProvider(config_.provider));
    if (use_cuda_iobinding_) {
      cuda_mem_info_ = std::make_unique<Ort::MemoryInfo>(
          "Cuda", OrtDeviceAllocator, 0, OrtMemTypeDefault);
    }
  }

  void InitSessionIo(Ort::Session *sess, std::vector<std::string> *input_names,
                     std::vector<const char *> *input_names_ptr,
                     std::vector<std::string> *output_names,
                     std::vector<const char *> *output_names_ptr) {
    GetInputNames(sess, input_names, input_names_ptr);
    GetOutputNames(sess, output_names, output_names_ptr);
  }

  void InitConvFrontend(void *model_data, size_t model_data_length) {
    if (model_data) {
      conv_sess_ = std::make_unique<Ort::Session>(
          env_, model_data, model_data_length, sess_opts_conv_);
    } else if (!conv_sess_) {
      SHERPA_ONNX_LOGE(
          "Please pass buffer data or initialize conv session outside of "
          "this function");
      SHERPA_ONNX_EXIT(-1);
    }

    InitSessionIo(conv_sess_.get(), &conv_input_names_, &conv_input_names_ptr_,
                  &conv_output_names_, &conv_output_names_ptr_);

    if (conv_input_names_.size() != 1) {
      SHERPA_ONNX_LOGE("conv_frontend must have exactly 1 input, got %zu",
                       conv_input_names_.size());
      SHERPA_ONNX_EXIT(-1);
    }

    if (conv_output_names_.size() != 1) {
      SHERPA_ONNX_LOGE("conv_frontend must have exactly 1 output, got %zu",
                       conv_output_names_.size());
      SHERPA_ONNX_EXIT(-1);
    }
  }

  void InitEncoder(void *model_data, size_t model_data_length) {
    if (model_data) {
      encoder_sess_ = std::make_unique<Ort::Session>(
          env_, model_data, model_data_length, sess_opts_encoder_);
    } else if (!encoder_sess_) {
      SHERPA_ONNX_LOGE(
          "Please pass buffer data or initialize encoder session outside of "
          "this function");
      SHERPA_ONNX_EXIT(-1);
    }

    InitEncoderSession();
  }

  void InitEncoderSession() {
    InitSessionIo(encoder_sess_.get(), &encoder_input_names_,
                  &encoder_input_names_ptr_, &encoder_output_names_,
                  &encoder_output_names_ptr_);

    if (encoder_input_names_.size() != 2) {
      SHERPA_ONNX_LOGE("encoder must have exactly 2 inputs, got %zu",
                       encoder_input_names_.size());
      SHERPA_ONNX_EXIT(-1);
    }

    if (encoder_output_names_.size() != 1) {
      SHERPA_ONNX_LOGE("encoder must have exactly 1 output, got %zu",
                       encoder_output_names_.size());
      SHERPA_ONNX_EXIT(-1);
    }
  }

  void LoadDecoder() {
    decoder_sess_ = std::make_unique<Ort::Session>(
        env_, SHERPA_ONNX_TO_ORT_PATH(config_.qwen3_asr.decoder),
        sess_opts_decoder_);
    InitDecoder(nullptr, 0);
  }

  // Used instead of decoder.onnx when it is not loaded. The decode model has
  // the same input and output names, except that audio_features and
  // attention_mask are not inputs: their entries are placeholders, which
  // nothing feeds (the decode model does not take them).
  bool InitDecoderInfoFromDecodeModel() {
    std::vector<std::string> in, out;
    std::vector<const char *> in_ptr, out_ptr;
    GetInputNames(decode_sess_.get(), &in, &in_ptr);
    GetOutputNames(decode_sess_.get(), &out, &out_ptr);
    // inputs: input_ids, cache_position, 2 caches per layer
    // outputs: logits, 2 deltas per layer
    if (out.size() < 3 || (out.size() - 1) % 2 != 0 ||
        in.size() != out.size() + 1 || in[1] != "cache_position") {
      SHERPA_ONNX_LOGE(
          "qwen3-asr: unexpected inputs or outputs in the decode model");
      return false;
    }
    num_layers_ = static_cast<int32_t>((out.size() - 1) / 2);

    decoder_input_names_ = {in[0], "audio_features", "attention_mask", in[1]};
    decoder_input_names_.insert(decoder_input_names_.end(), in.begin() + 2,
                                in.end());
    decoder_output_names_ = std::move(out);
    decoder_input_names_ptr_.clear();
    for (const auto &n : decoder_input_names_) {
      decoder_input_names_ptr_.push_back(n.c_str());
    }
    decoder_output_names_ptr_.clear();
    for (const auto &n : decoder_output_names_) {
      decoder_output_names_ptr_.push_back(n.c_str());
    }

    past_key_shape_tpl_ = decode_sess_->GetInputTypeInfo(2)
                              .GetTensorTypeAndShapeInfo()
                              .GetShape();
    if (past_key_shape_tpl_.size() != 4 || past_key_shape_tpl_[1] <= 0) {
      SHERPA_ONNX_LOGE("qwen3-asr: the cache of the decode model must have a "
                       "fixed length");
      return false;
    }
    max_total_len_ = static_cast<int32_t>(past_key_shape_tpl_[1]);
    kv_in_type_ = GetSessionInputElemType(decode_sess_.get(), 2);
    kv_in_type_v_ = GetSessionInputElemType(decode_sess_.get(), 3);
    for (auto type : {kv_in_type_, kv_in_type_v_}) {
      if (type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT &&
          type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
        SHERPA_ONNX_LOGE("qwen3-asr: decode model cache elem_type=%d not "
                         "supported", static_cast<int>(type));
        return false;
      }
    }
    return true;
  }

  void InitDecoder(void *model_data, size_t model_data_length) {
    if (model_data) {
      decoder_sess_ = std::make_unique<Ort::Session>(
          env_, model_data, model_data_length, sess_opts_decoder_);
    } else if (!decoder_sess_) {
      SHERPA_ONNX_LOGE(
          "Please pass buffer data or initialize decoder session outside of "
          "this function");
      SHERPA_ONNX_EXIT(-1);
    }

    InitDecoderSession();
  }

  void InitDecoderSession() {
    InitSessionIo(decoder_sess_.get(), &decoder_input_names_,
                  &decoder_input_names_ptr_, &decoder_output_names_,
                  &decoder_output_names_ptr_);

    size_t num_dec_outputs = decoder_output_names_.size();
    if (num_dec_outputs < 1 || ((num_dec_outputs - 1) % 2) != 0) {
      SHERPA_ONNX_LOGE(
          "Decoder model outputs mismatch: expected 1+2*num_layers, got %zu",
          num_dec_outputs);
      SHERPA_ONNX_EXIT(-1);
    }
    num_layers_ = static_cast<int32_t>((num_dec_outputs - 1) / 2);

    int32_t expected_inputs = 4 + 2 * num_layers_;
    int32_t actual_inputs = static_cast<int32_t>(decoder_input_names_.size());
    if (actual_inputs != expected_inputs) {
      SHERPA_ONNX_LOGE(
          "Decoder model inputs mismatch: expected %d (=4+2*num_layers) got %d",
          expected_inputs, actual_inputs);
      SHERPA_ONNX_EXIT(-1);
    }

    auto past_key_ti =
        decoder_sess_->GetInputTypeInfo(kDecoderPastKvInputStartIndex);
    past_key_shape_tpl_ = past_key_ti.GetTensorTypeAndShapeInfo().GetShape();
    if (past_key_shape_tpl_.size() >= 2 && past_key_shape_tpl_[1] > 0) {
      max_total_len_ = static_cast<int32_t>(past_key_shape_tpl_[1]);
    } else {
      max_total_len_ = config_.qwen3_asr.max_total_len;
    }
    if (max_total_len_ <= 0) {
      SHERPA_ONNX_LOGE(
          "Failed to determine max_total_len (past_key dim1 is dynamic or "
          "invalid; set --qwen3-asr-max-total-len)");
      SHERPA_ONNX_EXIT(-1);
    }

    kv_in_type_ = GetSessionInputElemType(decoder_sess_.get(),
                                          kDecoderPastKvInputStartIndex);
    kv_in_type_v_ = GetSessionInputElemType(decoder_sess_.get(),
                                            kDecoderPastKvInputStartIndex + 1);
    if (!(kv_in_type_ == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
          kv_in_type_ == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 ||
          kv_in_type_ == ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16)) {
      SHERPA_ONNX_LOGE("Decoder past_key elem_type=%d not supported",
                       (int)kv_in_type_);
      SHERPA_ONNX_EXIT(-1);
    }
    if (!(kv_in_type_v_ == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
          kv_in_type_v_ == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 ||
          kv_in_type_v_ == ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16)) {
      SHERPA_ONNX_LOGE("Decoder past_value elem_type=%d not supported",
                       (int)kv_in_type_v_);
      SHERPA_ONNX_EXIT(-1);
    }
  }

  std::string GpuFilePath(const char *prefix, int32_t max_total_len) const {
    return DirName(config_.qwen3_asr.decoder) + prefix +
           std::to_string(max_total_len) + ".onnx";
  }

  // Checked before decoder.onnx is loaded, so it uses the configured
  // max_total_len.
  bool GpuPrefillFilesExist() const {
    int32_t len = config_.qwen3_asr.max_total_len;
    return ToLower(config_.provider) == "directml" && len > 0 &&
           FileExists(GpuFilePath(kGpuPrefillModelPrefix, len)) &&
           FileExists(GpuFilePath(kGpuDecodeBatchModelPrefix, len)) &&
           FileExists(DirName(config_.qwen3_asr.decoder) + kKvWriteModel);
  }

  void InitGpuDecode() {
    if (ToLower(config_.provider) != "directml") {
      return;
    }

    const std::string dir = DirName(config_.qwen3_asr.decoder);
    const std::string len = std::to_string(max_total_len_);
    const std::string batch_path = dir + kGpuDecodeBatchModelPrefix + len +
                                   ".onnx";
    const std::string patched_path = dir + kGpuDecodeModelPrefix + len +
                                     ".onnx";
    const std::string prefill_path =
        GpuFilePath(kGpuPrefillModelPrefix, max_total_len_);
    const bool batch_model = FileExists(batch_path);
    std::string decode_path = batch_model ? batch_path : patched_path;

    // Several segments per decode step: start from the largest model file
    // (or the one asked for); FitGpuBatch() may go down once the weights are
    // on the GPU.
    const int32_t want = force_gpu_batch1_ ? 1 : RequestedGpuBatch();
    int32_t batch = 1;
    if (batch_model && FileExists(prefill_path) && want != 1) {
      for (int32_t n : kGpuBatchSizes) {
        if ((want == 0 || n <= want) && FileExists(GpuBatchPath(n))) {
          batch = n;
          decode_path = GpuBatchPath(n);
          break;
        }
      }
    }
    const std::string kv_write_path = dir + kKvWriteModel;
    if (!FileExists(decode_path) || !FileExists(kv_write_path)) {
      SHERPA_ONNX_LOGE(
          "qwen3-asr: no decode model (%s or %s) or no %s. DirectML decoding "
          "keeps the KV cache on the CPU, which is slow",
          batch_path.c_str(), patched_path.c_str(), kv_write_path.c_str());
      return;
    }

    try {
      auto t = Clock::now();
      sess_opts_decode_ =
          std::make_unique<Ort::SessionOptions>(GetSessionOptions(config_));
      decode_sess_ = std::make_unique<Ort::Session>(
          env_, SHERPA_ONNX_TO_ORT_PATH(decode_path), *sess_opts_decode_);
      gpu_load_ms_[0] = MsSince(&t);
      if (!decoder_sess_ && !InitDecoderInfoFromDecodeModel()) {
        ResetGpuDecode();
        return;
      }

      if (batch_model && FileExists(prefill_path)) {
        // With the shorter prefill, the prefill of max_total_len is loaded
        // only when a prompt needs it (segments cut by a VAD never do), so
        // its weights stay off the GPU until then. They take as much video
        // memory as the shorter prefill's: FitGpuBatch() keeps that free.
        const int64_t before = DirectMLAvailableMemoryMB();
        if (LoadShortPrefill()) {
          const int64_t after = DirectMLAvailableMemoryMB();
          if (before >= 0 && after >= 0 && before > after) {
            long_prefill_mb_ = before - after;
          }
        } else {
          LoadLongPrefill();
        }
      }
      gpu_load_ms_[1] = MsSince(&t);
      const bool has_prefill = prefill_sess_ || short_len_ > 0;

      if (batch > 1 && !has_prefill) {
        // Each segment gets into its row through the GPU prefill.
        SHERPA_ONNX_LOGE("qwen3-asr: no GPU prefill, decoding one segment at "
                         "a time");
        ResetGpuDecode();
        force_gpu_batch1_ = true;
        InitGpuDecode();
        return;
      }
      if (batch > 1 && want == 0) {
        const int32_t fit = FitGpuBatch(batch);
        if (fit != batch) {
          decode_sess_.reset();  // frees its weights first
          decode_path = fit > 1 ? GpuBatchPath(fit) : batch_path;
          decode_sess_ = std::make_unique<Ort::Session>(
              env_, SHERPA_ONNX_TO_ORT_PATH(decode_path), *sess_opts_decode_);
          if (!decoder_sess_ && !InitDecoderInfoFromDecodeModel()) {
            ResetGpuDecode();
            return;
          }
          batch = fit;
        }
      }
      gpu_batch_ = batch;

      sess_opts_kv_write_ =
          std::make_unique<Ort::SessionOptions>(GetSessionOptions(config_));
      sess_opts_kv_write_->AddFreeDimensionOverrideByName("cache_len",
                                                          max_total_len_);
      if (has_prefill) {
        // kv_write.onnx then only writes one entry of each row per step: fix
        // every dimension, or DirectML redoes its shape work on every run
        // (about 7 ms per step).
        sess_opts_kv_write_->AddFreeDimensionOverrideByName("batch", batch);
        sess_opts_kv_write_->AddFreeDimensionOverrideByName("n_rows", batch);
        sess_opts_kv_write_->AddFreeDimensionOverrideByName("n_write", 1);
      }
      kv_write_sess_ = std::make_unique<Ort::Session>(
          env_, SHERPA_ONNX_TO_ORT_PATH(kv_write_path), *sess_opts_kv_write_);
      if (batch > 1) {
        // The same model, to copy a prefilled cache (all entries of one
        // segment) into its row.
        sess_opts_kv_row_ =
            std::make_unique<Ort::SessionOptions>(GetSessionOptions(config_));
        sess_opts_kv_row_->AddFreeDimensionOverrideByName("cache_len",
                                                          max_total_len_);
        sess_opts_kv_row_->AddFreeDimensionOverrideByName("batch", batch);
        sess_opts_kv_row_->AddFreeDimensionOverrideByName("n_rows", 1);
        sess_opts_kv_row_->AddFreeDimensionOverrideByName("n_write",
                                                          max_total_len_);
        kv_row_sess_ = std::make_unique<Ort::Session>(
            env_, SHERPA_ONNX_TO_ORT_PATH(kv_write_path), *sess_opts_kv_row_);
      }
      if (short_len_ > 0) {
        // Once more, to copy the shorter prefill output into the first
        // short_len_ entries of a row.
        sess_opts_kv_short_ =
            std::make_unique<Ort::SessionOptions>(GetSessionOptions(config_));
        sess_opts_kv_short_->AddFreeDimensionOverrideByName("cache_len",
                                                            max_total_len_);
        sess_opts_kv_short_->AddFreeDimensionOverrideByName("batch", batch);
        sess_opts_kv_short_->AddFreeDimensionOverrideByName("n_rows", 1);
        sess_opts_kv_short_->AddFreeDimensionOverrideByName("n_write",
                                                            short_len_);
        kv_short_sess_ = std::make_unique<Ort::Session>(
            env_, SHERPA_ONNX_TO_ORT_PATH(kv_write_path),
            *sess_opts_kv_short_);
        const size_t elem = std::max(ElemBytesFromTensorType(kv_in_type_),
                                     ElemBytesFromTensorType(kv_in_type_v_));
        zero_cache_.assign(static_cast<size_t>(batch) * max_total_len_ *
                               past_key_shape_tpl_[2] *
                               past_key_shape_tpl_[3] * elem,
                           0);
      }
      gpu_load_ms_[2] = MsSince(&t);

      if (!CheckGpuDecodeModels()) {
        ResetGpuDecode();
        return;
      }

      // GPU tensors (the KV cache) are allocated with the DirectML allocator
      // of the decode session.
      dml_mem_info_ = std::make_unique<Ort::MemoryInfo>(
          "DML", OrtDeviceAllocator, DirectMLDeviceId(), OrtMemTypeDefault);
      dml_alloc_ =
          std::make_unique<Ort::Allocator>(*decode_sess_, *dml_mem_info_);
    } catch (const Ort::Exception &e) {
      SHERPA_ONNX_LOGE(
          "qwen3-asr: failed to set up the GPU decode path (%s). DirectML "
          "decoding keeps the KV cache on the CPU",
          e.what());
      ResetGpuDecode();
      return;
    }

    use_gpu_decode_ = true;
    use_gpu_prefill_ = prefill_sess_ || short_len_ > 0;
    SHERPA_ONNX_LOGE("qwen3-asr: DirectML decoding keeps the KV cache on the "
                     "GPU (%s + %s)",
                     decode_path.c_str(), kKvWriteModel);
    if (use_gpu_prefill_) {
      SHERPA_ONNX_LOGE("qwen3-asr: the prefill also runs on the GPU (%s%s)",
                       GpuFilePath(kGpuPrefillModelPrefix, max_total_len_)
                           .c_str(),
                       prefill_sess_ ? "" : ", loaded for the first longer "
                                            "prompt");
    }
    if (short_len_ > 0) {
      SHERPA_ONNX_LOGE("qwen3-asr: prompts of up to %d tokens use %s",
                       short_len_,
                       GpuFilePath(kGpuPrefillModelPrefix, short_len_).c_str());
    }
    if (gpu_batch_ > 1) {
      SHERPA_ONNX_LOGE("qwen3-asr: decoding %d segments at once", gpu_batch_);
    }
  }

  // decoder.prefill-L<kGpuShortPrefillLen>.onnx, if it is there and usable.
  // Sets prefill_hidden_. Returns false if it is not used.
  bool LoadShortPrefill() {
    const int32_t n = kGpuShortPrefillLen;
    const std::string path = GpuFilePath(kGpuPrefillModelPrefix, n);
    if (n >= max_total_len_ || !FileExists(path)) {
      return false;
    }
    sess_opts_prefill_short_ =
        std::make_unique<Ort::SessionOptions>(GetSessionOptions(config_));
    prefill_short_sess_ = std::make_unique<Ort::Session>(
        env_, SHERPA_ONNX_TO_ORT_PATH(path), *sess_opts_prefill_short_);
    if (!CheckGpuPrefillModel(prefill_short_sess_.get(), n,
                              &prefill_hidden_)) {
      SHERPA_ONNX_LOGE("qwen3-asr: not using %s", path.c_str());
      prefill_short_sess_.reset();
      sess_opts_prefill_short_.reset();
      prefill_hidden_ = 0;
      return false;
    }
    short_len_ = n;
    return true;
  }

  // decoder.prefill-L<max_total_len>.onnx. Sets prefill_hidden_, which must
  // match the shorter prefill's if that is used. Returns false if it is not
  // usable.
  bool LoadLongPrefill() {
    const std::string path =
        GpuFilePath(kGpuPrefillModelPrefix, max_total_len_);
    sess_opts_prefill_ =
        std::make_unique<Ort::SessionOptions>(GetSessionOptions(config_));
    prefill_sess_ = std::make_unique<Ort::Session>(
        env_, SHERPA_ONNX_TO_ORT_PATH(path), *sess_opts_prefill_);
    int64_t hidden = 0;
    if (!CheckGpuPrefillModel(prefill_sess_.get(), max_total_len_, &hidden) ||
        (short_len_ > 0 && hidden != prefill_hidden_)) {
      SHERPA_ONNX_LOGE("qwen3-asr: not using %s", path.c_str());
      prefill_sess_.reset();
      sess_opts_prefill_.reset();
      return false;
    }
    prefill_hidden_ = hidden;
    return true;
  }

  // decoder.batch-B<n>-L<max_total_len>.onnx
  std::string GpuBatchPath(int32_t n) const {
    return DirName(config_.qwen3_asr.decoder) + kGpuDecodeBatchPrefix +
           std::to_string(n) + "-L" + std::to_string(max_total_len_) +
           ".onnx";
  }

  // SHERPA_ONNX_QWEN3_BATCH=n, or 0 if not set.
  static int32_t RequestedGpuBatch() {
    const char *env = std::getenv("SHERPA_ONNX_QWEN3_BATCH");
    return (env && *env) ? std::max(1, std::atoi(env)) : 0;
  }

  // Bytes of one row of the KV cache: key and value of every layer, each
  // [max_total_len, kv_h, hd].
  int64_t KvRowBytes() const {
    const int64_t n =
        max_total_len_ * past_key_shape_tpl_[2] * past_key_shape_tpl_[3];
    return num_layers_ * n *
           static_cast<int64_t>(ElemBytesFromTensorType(kv_in_type_) +
                                ElemBytesFromTensorType(kv_in_type_v_));
  }

  // The largest batch size, at most `batch`, whose KV caches fit in the video
  // memory left after loading the decode and prefill weights (and keeping
  // room for the prefill of max_total_len if it is not loaded yet): two
  // caches of n rows (used in turn), one row for the prefill output and the
  // shorter prefill's output. 1 if none fits.
  int32_t FitGpuBatch(int32_t batch) const {
    int64_t avail = DirectMLAvailableMemoryMB();
    if (avail >= 0 && !prefill_sess_) {
      avail = std::max<int64_t>(0, avail - long_prefill_mb_);
    }
    const int64_t row_mb = KvRowBytes() >> 20;
    const int64_t short_mb =
        short_len_ > 0 ? row_mb * short_len_ / max_total_len_ : 0;
    int32_t ans = 1;
    for (int32_t n : kGpuBatchSizes) {
      if (n <= batch && FileExists(GpuBatchPath(n)) &&
          (avail < 0 ||
           (2 * n + 1) * row_mb + short_mb + kGpuBatchMarginMB <= avail)) {
        ans = n;
        break;
      }
    }
    SHERPA_ONNX_LOGE(
        "qwen3-asr: %lld MB of video memory free, %lld MB per segment: "
        "decoding %d segment(s) at once",
        static_cast<long long>(avail), static_cast<long long>(2 * row_mb),
        ans);
    return ans;
  }

  void ResetGpuDecode() {
    batch_state_.reset();
    short_row_.clear();
    kv_short_sess_.reset();
    sess_opts_kv_short_.reset();
    prefill_short_sess_.reset();
    sess_opts_prefill_short_.reset();
    short_len_ = 0;
    long_prefill_mb_ = 0;
    std::vector<uint8_t>().swap(zero_cache_);
    gpu_batch_ = 1;
    kv_row_sess_.reset();
    sess_opts_kv_row_.reset();
    dml_alloc_.reset();
    dml_mem_info_.reset();
    kv_write_sess_.reset();
    prefill_sess_.reset();
    sess_opts_prefill_.reset();
    decode_sess_.reset();
    sess_opts_kv_write_.reset();
    sess_opts_decode_.reset();
  }

  // The prefill model must take input_ids [1, L], audio_features [1, L, H]
  // and n_tokens [1], and give logits and every K/V delta of decoder.onnx,
  // each [1, L, kv_h, hd].
  // L: the length the prompt is padded to. Sets *hidden to the width of
  // audio_features.
  bool CheckGpuPrefillModel(Ort::Session *sess, int64_t L, int64_t *hidden) {
    std::vector<std::string> in_names, out_names;
    std::vector<const char *> in_ptr, out_ptr;
    GetInputNames(sess, &in_names, &in_ptr);
    GetOutputNames(sess, &out_names, &out_ptr);
    const std::vector<std::string> want_in = {"input_ids", "audio_features",
                                              "n_tokens"};
    if (in_names != want_in) {
      SHERPA_ONNX_LOGE("qwen3-asr: unexpected inputs in the prefill model");
      return false;
    }
    for (const auto &n : decoder_output_names_) {
      if (IndexOf(out_names, n) < 0) {
        SHERPA_ONNX_LOGE("qwen3-asr: the prefill model has no output '%s'",
                         n.c_str());
        return false;
      }
    }
    auto ids_shape = sess->GetInputTypeInfo(0)
                         .GetTensorTypeAndShapeInfo()
                         .GetShape();
    auto audio_shape = sess->GetInputTypeInfo(1)
                           .GetTensorTypeAndShapeInfo()
                           .GetShape();
    auto kv_shape = sess->GetOutputTypeInfo(IndexOf(
                                      out_names, decoder_output_names_[1]))
                        .GetTensorTypeAndShapeInfo()
                        .GetShape();
    if (ids_shape != std::vector<int64_t>{1, L} ||
        audio_shape.size() != 3 || audio_shape[1] != L ||
        audio_shape[2] <= 0 || kv_shape.size() != 4 || kv_shape[1] != L ||
        kv_shape[2] != past_key_shape_tpl_[2] ||
        kv_shape[3] != past_key_shape_tpl_[3]) {
      SHERPA_ONNX_LOGE(
          "qwen3-asr: the prefill model was made for another max_total_len "
          "or model");
      return false;
    }
    *hidden = audio_shape[2];
    return true;
  }

  // The decode model must take input_ids, cache_position and every cache of
  // decoder.onnx (audio_features, attention_mask and kv_valid_len are
  // optional), give the outputs of decoder.onnx, and have a cache of
  // max_total_len entries; kv_write.onnx must take write_idx, every cache and
  // its delta.
  bool CheckGpuDecodeModels() {
    std::vector<std::string> in_names, out_names;
    std::vector<const char *> in_ptr, out_ptr;
    GetInputNames(decode_sess_.get(), &in_names, &in_ptr);
    GetOutputNames(decode_sess_.get(), &out_names, &out_ptr);

    for (const auto &n : in_names) {
      if (n != kKvValidLenInput && IndexOf(decoder_input_names_, n) < 0) {
        SHERPA_ONNX_LOGE("qwen3-asr: unexpected input '%s' in the decode model",
                         n.c_str());
        return false;
      }
    }
    decode_has_valid_len_ = IndexOf(in_names, kKvValidLenInput) >= 0;
    decode_has_audio_ = IndexOf(in_names, decoder_input_names_[1]) >= 0;
    decode_has_mask_ = IndexOf(in_names, decoder_input_names_[2]) >= 0;
    for (size_t i = 0; i < decoder_input_names_.size(); ++i) {
      if (i == 1 || i == 2) {
        continue;  // audio_features, attention_mask: optional
      }
      const auto &n = decoder_input_names_[i];
      if (IndexOf(in_names, n) < 0) {
        SHERPA_ONNX_LOGE("qwen3-asr: the decode model has no input '%s'",
                         n.c_str());
        return false;
      }
    }
    for (const auto &n : decoder_output_names_) {
      if (IndexOf(out_names, n) < 0) {
        SHERPA_ONNX_LOGE("qwen3-asr: the decode model has no output '%s'",
                         n.c_str());
        return false;
      }
    }

    int32_t key0 = IndexOf(
        in_names, decoder_input_names_[kDecoderPastKvInputStartIndex]);
    auto cache_shape = decode_sess_->GetInputTypeInfo(key0)
                           .GetTensorTypeAndShapeInfo()
                           .GetShape();
    if (cache_shape.size() != 4 || cache_shape[1] != max_total_len_) {
      SHERPA_ONNX_LOGE(
          "qwen3-asr: the decode model was made for another max_total_len "
          "(cache dim 1 = %d, expected %d)",
          cache_shape.size() > 1 ? static_cast<int32_t>(cache_shape[1]) : -1,
          max_total_len_);
      return false;
    }

    // The decode step does not use audio features (only prompt positions
    // holding the audio placeholder token do), but if the model has the input
    // it must be fed.
    if (decode_has_audio_) {
      int32_t audio = IndexOf(in_names, decoder_input_names_[1]);
      auto audio_info =
          decode_sess_->GetInputTypeInfo(audio).GetTensorTypeAndShapeInfo();
      auto audio_shape = audio_info.GetShape();
      if (audio_shape.size() != 3 || NumelFromShape(audio_shape) == 0) {
        SHERPA_ONNX_LOGE(
            "qwen3-asr: audio_features of the decode model must have a fixed "
            "shape");
        return false;
      }
      auto audio_type =
          static_cast<ONNXTensorElementDataType>(audio_info.GetElementType());
      dummy_audio_ = AllocTensorByElemType(allocator_, audio_shape, audio_type);
      std::memset(dummy_audio_.GetTensorMutableData<void>(), 0,
                  NumelFromShape(audio_shape) *
                      ElemBytesFromTensorType(audio_type));
    }

    std::vector<std::string> kv_in, kv_out;
    std::vector<const char *> kv_in_ptr, kv_out_ptr;
    GetInputNames(kv_write_sess_.get(), &kv_in, &kv_in_ptr);
    GetOutputNames(kv_write_sess_.get(), &kv_out, &kv_out_ptr);
    if (IndexOf(kv_in, kWriteIdxInput) < 0) {
      SHERPA_ONNX_LOGE("qwen3-asr: %s has no input '%s'", kKvWriteModel,
                       kWriteIdxInput);
      return false;
    }

    gpu_cache_names_.clear();
    gpu_delta_names_.clear();
    gpu_new_cache_names_.clear();
    for (int32_t j = 0; j < 2 * num_layers_; ++j) {
      const std::string &cache =
          decoder_input_names_[kDecoderPastKvInputStartIndex + j];
      const std::string &delta = decoder_output_names_[1 + j];
      std::string new_cache = "new_" + cache;
      if (IndexOf(kv_in, cache) < 0 || IndexOf(kv_in, delta) < 0 ||
          IndexOf(kv_out, new_cache) < 0) {
        SHERPA_ONNX_LOGE("qwen3-asr: %s does not match the decoder (%s, %s)",
                         kKvWriteModel, cache.c_str(), delta.c_str());
        return false;
      }
      gpu_cache_names_.push_back(cache);
      gpu_delta_names_.push_back(delta);
      gpu_new_cache_names_.push_back(std::move(new_cache));
    }
    return true;
  }

 public:
  bool HasGpuDecode() const { return use_gpu_decode_; }
  bool HasGpuPrefill() const { return use_gpu_prefill_; }

  // Two KV caches (used in turn) and the step's K/V buffers, on the GPU.
  // With rows > 1 (batching) also the buffer the prefill writes one
  // segment's cache into, before it is copied into its row.
  std::unique_ptr<GpuDecodeState> AllocGpuState(int64_t rows = 1) {
    auto state = std::make_unique<GpuDecodeState>();
    const int64_t kv_h = past_key_shape_tpl_[2];
    const int64_t hd = past_key_shape_tpl_[3];
    const int64_t L = max_total_len_;
    const std::vector<int64_t> cache_shape = {rows, L, kv_h, hd};
    const std::vector<int64_t> step_shape = {rows, 1, kv_h, hd};
    const std::vector<int64_t> row_shape = {1, L, kv_h, hd};
    OrtAllocator *gpu = *dml_alloc_;
    for (auto &kv : state->kv) {
      kv.reserve(2 * num_layers_);
    }
    state->delta.reserve(2 * num_layers_);
    for (int32_t j = 0; j < 2 * num_layers_; ++j) {
      auto type = (j % 2 == 0) ? kv_in_type_ : kv_in_type_v_;
      state->kv[0].push_back(AllocTensorByElemType(gpu, cache_shape, type));
      state->kv[1].push_back(AllocTensorByElemType(gpu, cache_shape, type));
      state->delta.push_back(AllocTensorByElemType(gpu, step_shape, type));
      if (rows > 1) {
        state->row.push_back(AllocTensorByElemType(gpu, row_shape, type));
      }
    }
    state->cur = 0;
    state->rows = static_cast<int32_t>(rows);
    return state;
  }

  // The length the GPU prefill pads a prompt of n tokens to.
  int32_t GpuPrefillLen(int64_t n) const {
    return (short_len_ > 0 && n <= short_len_) ? short_len_ : max_total_len_;
  }

  // Returns a new state whose current cache holds the prompt's cache.
  std::unique_ptr<GpuDecodeState> PrefillGpu(
      const std::vector<int64_t> &token_ids, const Ort::Value &audio_features,
      Ort::Value *logits) {
    auto state = AllocGpuState();
    if (RunPrefill(token_ids, audio_features, logits, &state->kv[0])) {
      // A new cache: the entries the shorter prefill does not cover start
      // from zeros.
      WriteRow(state.get(), 0, short_len_, kv_short_sess_.get(), short_row_,
               /*src_zeros=*/true);
    }
    return state;
  }

  int32_t GpuBatchSize() const { return gpu_batch_; }

  // Allocated once, at the first use: the KV caches of gpu_batch_ rows.
  GpuDecodeState *GpuBatchState() {
    if (!batch_state_) {
      batch_state_ = AllocGpuState(gpu_batch_);
      if (short_len_ > 0) {
        // A row filled by the shorter prefill keeps its other entries:
        // start every row from zeros.
        std::vector<Ort::Value> zeros = ZeroCaches(1, short_len_);
        WriteRow(batch_state_.get(), 0, short_len_, kv_short_sess_.get(),
                 zeros, /*src_zeros=*/true);
      }
    }
    return batch_state_.get();
  }

  void PrefillGpuRow(GpuDecodeState *state, int32_t row,
                     const std::vector<int64_t> &token_ids,
                     const Ort::Value &audio_features, Ort::Value *logits) {
    if (!kv_row_sess_ || row < 0 || row >= state->rows ||
        state->row.empty()) {
      SHERPA_ONNX_LOGE("PrefillGpuRow: invalid call (row %d)", row);
      SHERPA_ONNX_EXIT(-1);
    }
    if (RunPrefill(token_ids, audio_features, logits, &state->row)) {
      WriteRow(state, row, short_len_, kv_short_sess_.get(), short_row_,
               /*src_zeros=*/false);
    } else {
      WriteRow(state, row, max_total_len_, kv_row_sess_.get(), state->row,
               /*src_zeros=*/false);
    }
  }

 private:
  // Runs the GPU prefill. The K/V of every position go to *full_out (each
  // [1, max_total_len, kv_h, hd]), or to short_row_ if the prompt fits the
  // shorter prefill; returns true in the second case.
  bool RunPrefill(const std::vector<int64_t> &token_ids,
                  const Ort::Value &audio_features, Ort::Value *logits,
                  std::vector<Ort::Value> *full_out) {
    const int64_t n = static_cast<int64_t>(token_ids.size());
    const int64_t L = GpuPrefillLen(n);
    const bool is_short = L != max_total_len_;
    auto audio_info = audio_features.GetTensorTypeAndShapeInfo();
    auto audio_shape = audio_info.GetShape();
    if (!use_gpu_prefill_ || n <= 0 || n > L || audio_shape.size() != 3 ||
        audio_shape[0] != 1 || audio_shape[1] > L ||
        audio_shape[2] != prefill_hidden_ ||
        audio_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
      SHERPA_ONNX_LOGE("PrefillGpu: invalid input (tokens %d)",
                       static_cast<int32_t>(n));
      SHERPA_ONNX_EXIT(-1);
    }

    // Pad the prompt and the audio features to L positions, on the CPU.
    std::vector<int64_t> ids(L, kPrefillPadTokenId);
    std::copy(token_ids.begin(), token_ids.end(), ids.begin());
    std::vector<float> audio(static_cast<size_t>(L * prefill_hidden_), 0.0f);
    std::memcpy(audio.data(), audio_features.GetTensorData<float>(),
                static_cast<size_t>(audio_shape[1] * prefill_hidden_) *
                    sizeof(float));
    int64_t n_tokens[1] = {n};
    std::array<int64_t, 2> ids_shape = {1, L};
    std::array<int64_t, 3> audio_pad_shape = {1, L, prefill_hidden_};
    std::array<int64_t, 1> n_shape = {1};
    Ort::Value ids_t = Ort::Value::CreateTensor<int64_t>(
        cpu_mem_info_, ids.data(), ids.size(), ids_shape.data(),
        ids_shape.size());
    Ort::Value audio_t = Ort::Value::CreateTensor<float>(
        cpu_mem_info_, audio.data(), audio.size(), audio_pad_shape.data(),
        audio_pad_shape.size());
    Ort::Value n_t = Ort::Value::CreateTensor<int64_t>(
        cpu_mem_info_, n_tokens, 1, n_shape.data(), n_shape.size());

    if (is_short && short_row_.empty()) {
      const std::vector<int64_t> shape = {1, L, past_key_shape_tpl_[2],
                                          past_key_shape_tpl_[3]};
      OrtAllocator *gpu = *dml_alloc_;
      short_row_.reserve(2 * num_layers_);
      for (int32_t j = 0; j < 2 * num_layers_; ++j) {
        auto type = (j % 2 == 0) ? kv_in_type_ : kv_in_type_v_;
        short_row_.push_back(AllocTensorByElemType(gpu, shape, type));
      }
    }
    if (!is_short && !prefill_sess_) {
      auto t = Clock::now();
      if (!LoadLongPrefill()) {
        SHERPA_ONNX_EXIT(-1);
      }
      SHERPA_ONNX_LOGE("qwen3-asr: loaded %s for a prompt of %d tokens "
                       "(%.1f s)",
                       GpuFilePath(kGpuPrefillModelPrefix, max_total_len_)
                           .c_str(),
                       static_cast<int32_t>(n), MsSince(&t) / 1000);
    }
    std::vector<Ort::Value> *out = is_short ? &short_row_ : full_out;
    Ort::Session *sess =
        is_short ? prefill_short_sess_.get() : prefill_sess_.get();

    Ort::IoBinding binding(*sess);
    binding.BindInput("input_ids", ids_t);
    binding.BindInput("audio_features", audio_t);
    binding.BindInput("n_tokens", n_t);
    binding.BindOutput(decoder_output_names_ptr_[0], cpu_mem_info_);
    for (int32_t j = 0; j < 2 * num_layers_; ++j) {
      binding.BindOutput(gpu_delta_names_[j].c_str(), (*out)[j]);
    }
    sess->Run(Ort::RunOptions{nullptr}, binding);
    auto outputs = binding.GetOutputValues();
    // The next session (maybe another DirectML queue) reads the output.
    binding.SynchronizeOutputs();
    if (outputs.empty()) {
      SHERPA_ONNX_LOGE("PrefillGpu: empty outputs");
      SHERPA_ONNX_EXIT(-1);
    }
    *logits = std::move(outputs[0]);
    return is_short;
  }

  // Writes delta (each [1, n, kv_h, hd]) into entries [0, n) of row `row`
  // with `sess` (kv_write.onnx sized for n): reads the current cache, or
  // zeros with src_zeros, writes the other one, then swaps (like
  // ForwardStepGpu()). The rest of the cache is copied as it is.
  void WriteRow(GpuDecodeState *state, int32_t row, int64_t n,
                Ort::Session *sess, const std::vector<Ort::Value> &delta,
                bool src_zeros) {
    std::vector<int64_t> idx(2 * static_cast<size_t>(n));
    for (int64_t p = 0; p < n; ++p) {
      idx[2 * p] = row;
      idx[2 * p + 1] = p;
    }
    std::array<int64_t, 3> idx_shape = {1, n, 2};
    Ort::Value idx_t = Ort::Value::CreateTensor<int64_t>(
        cpu_mem_info_, idx.data(), idx.size(), idx_shape.data(),
        idx_shape.size());
    std::vector<Ort::Value> zeros;
    if (src_zeros) {
      zeros = ZeroCaches(state->rows, max_total_len_);
    }
    const std::vector<Ort::Value> &src =
        src_zeros ? zeros : state->kv[state->cur];
    std::vector<Ort::Value> &dst = state->kv[1 - state->cur];
    Ort::IoBinding write(*sess);
    write.BindInput(kWriteIdxInput, idx_t);
    for (int32_t j = 0; j < 2 * num_layers_; ++j) {
      write.BindInput(gpu_cache_names_[j].c_str(), src[j]);
      write.BindInput(gpu_delta_names_[j].c_str(), delta[j]);
      write.BindOutput(gpu_new_cache_names_[j].c_str(), dst[j]);
    }
    sess->Run(Ort::RunOptions{nullptr}, write);
    write.SynchronizeOutputs();
    state->cur = 1 - state->cur;
  }

  // CPU tensors of zeros shaped like the caches of `rows` rows of `len`
  // entries: read-only views of zero_cache_ (ORT copies them to the GPU).
  std::vector<Ort::Value> ZeroCaches(int64_t rows, int64_t len) {
    const std::array<int64_t, 4> shape = {rows, len, past_key_shape_tpl_[2],
                                          past_key_shape_tpl_[3]};
    std::vector<Ort::Value> ans;
    ans.reserve(2 * num_layers_);
    for (int32_t j = 0; j < 2 * num_layers_; ++j) {
      auto type = (j % 2 == 0) ? kv_in_type_ : kv_in_type_v_;
      const size_t bytes = static_cast<size_t>(rows * len * shape[2] *
                                               shape[3]) *
                           ElemBytesFromTensorType(type);
      if (bytes > zero_cache_.size()) {
        SHERPA_ONNX_LOGE("qwen3-asr: zero cache too small (%zu < %zu bytes)",
                         zero_cache_.size(), bytes);
        SHERPA_ONNX_EXIT(-1);
      }
      ans.push_back(Ort::Value::CreateTensor(
          cpu_mem_info_, zero_cache_.data(), bytes, shape.data(),
          shape.size(), type));
    }
    return ans;
  }

 public:

  // One decode step of every row: ids[r] at position pos[r]. Rows not in use
  // can be given any token at position 0 (only their own row changes).
  Ort::Value ForwardStepGpuBatch(GpuDecodeState *state,
                                 const std::vector<int64_t> &ids,
                                 const std::vector<int64_t> &pos) {
    const int64_t B = state->rows;
    if (static_cast<int64_t>(ids.size()) != B ||
        static_cast<int64_t>(pos.size()) != B) {
      SHERPA_ONNX_LOGE("ForwardStepGpuBatch: expected %d rows",
                       static_cast<int32_t>(B));
      SHERPA_ONNX_EXIT(-1);
    }
    for (int64_t p : pos) {
      if (p < 0 || p >= max_total_len_) {
        SHERPA_ONNX_LOGE("ForwardStepGpuBatch: invalid position %d",
                         static_cast<int32_t>(p));
        SHERPA_ONNX_EXIT(-1);
      }
    }
    std::vector<Ort::Value> &src = state->kv[state->cur];
    std::vector<Ort::Value> &dst = state->kv[1 - state->cur];
    auto t = Clock::now();

    std::vector<int64_t> ids_v = ids;
    std::vector<int64_t> pos_v = pos;
    std::array<int64_t, 2> ids_shape = {B, 1};
    std::array<int64_t, 1> pos_shape = {B};
    Ort::Value ids_t = Ort::Value::CreateTensor<int64_t>(
        cpu_mem_info_, ids_v.data(), ids_v.size(), ids_shape.data(),
        ids_shape.size());
    Ort::Value pos_t = Ort::Value::CreateTensor<int64_t>(
        cpu_mem_info_, pos_v.data(), pos_v.size(), pos_shape.data(),
        pos_shape.size());

    Ort::IoBinding binding(*decode_sess_);
    binding.BindInput(decoder_input_names_ptr_[0], ids_t);
    binding.BindInput(decoder_input_names_ptr_[kDecoderCachePositionInputIndex],
                      pos_t);
    for (int32_t j = 0; j < 2 * num_layers_; ++j) {
      binding.BindInput(gpu_cache_names_[j].c_str(), src[j]);
    }
    binding.BindOutput(decoder_output_names_ptr_[0], cpu_mem_info_);
    for (int32_t j = 0; j < 2 * num_layers_; ++j) {
      binding.BindOutput(gpu_delta_names_[j].c_str(), state->delta[j]);
    }
    if (time_steps_) state->phase_ms[0] += MsSince(&t);
    decode_sess_->Run(Ort::RunOptions{nullptr}, binding);
    if (time_steps_) state->phase_ms[1] += MsSince(&t);
    auto outputs = binding.GetOutputValues();
    if (outputs.empty()) {
      SHERPA_ONNX_LOGE("ForwardStepGpuBatch: empty outputs");
      SHERPA_ONNX_EXIT(-1);
    }
    Ort::Value logits = std::move(outputs[0]);
    if (time_steps_) state->phase_ms[2] += MsSince(&t);

    // Row r writes its new entries at pos[r].
    std::vector<int64_t> idx(2 * static_cast<size_t>(B));
    for (int64_t r = 0; r < B; ++r) {
      idx[2 * r] = r;
      idx[2 * r + 1] = pos[r];
    }
    std::array<int64_t, 3> idx_shape = {B, 1, 2};
    Ort::Value idx_t = Ort::Value::CreateTensor<int64_t>(
        cpu_mem_info_, idx.data(), idx.size(), idx_shape.data(),
        idx_shape.size());
    Ort::IoBinding write(*kv_write_sess_);
    write.BindInput(kWriteIdxInput, idx_t);
    for (int32_t j = 0; j < 2 * num_layers_; ++j) {
      write.BindInput(gpu_cache_names_[j].c_str(), src[j]);
      write.BindInput(gpu_delta_names_[j].c_str(), state->delta[j]);
      write.BindOutput(gpu_new_cache_names_[j].c_str(), dst[j]);
    }
    kv_write_sess_->Run(Ort::RunOptions{nullptr}, write);
    if (time_steps_) state->phase_ms[3] += MsSince(&t);
    // See ForwardStepGpu().
    write.SynchronizeOutputs();
    if (time_steps_) state->phase_ms[4] += MsSince(&t);
    state->cur = 1 - state->cur;
    return logits;
  }

  std::unique_ptr<GpuDecodeState> BeginGpuDecode(
      const std::vector<std::pair<Ort::Value, Ort::Value>> &cache_kv,
      const std::vector<std::pair<Ort::Value, Ort::Value>> &kv_delta,
      int32_t num_tokens) {
    if (!use_gpu_decode_) {
      SHERPA_ONNX_LOGE("BeginGpuDecode: the GPU decode path is not enabled");
      SHERPA_ONNX_EXIT(-1);
    }
    if (cache_kv.size() != static_cast<size_t>(num_layers_) ||
        kv_delta.size() != static_cast<size_t>(num_layers_)) {
      SHERPA_ONNX_LOGE("BeginGpuDecode: invalid kv sizes: cache=%zu delta=%zu",
                       cache_kv.size(), kv_delta.size());
      SHERPA_ONNX_EXIT(-1);
    }
    auto delta_shape0 =
        kv_delta[0].first.GetTensorTypeAndShapeInfo().GetShape();
    if (num_tokens <= 0 || num_tokens > max_total_len_ ||
        delta_shape0.size() != 4 || delta_shape0[1] != num_tokens) {
      SHERPA_ONNX_LOGE("BeginGpuDecode: invalid num_tokens %d", num_tokens);
      SHERPA_ONNX_EXIT(-1);
    }

    auto state = AllocGpuState();

    // Write the prompt's KV entries at [0, num_tokens). The cache inputs are
    // on the CPU, so this run also uploads the cache to the GPU (once per
    // utterance); the result goes to kv[0].
    std::vector<int64_t> idx(2 * static_cast<size_t>(num_tokens));
    for (int32_t p = 0; p < num_tokens; ++p) {
      idx[2 * p] = 0;
      idx[2 * p + 1] = p;
    }
    std::array<int64_t, 3> idx_shape = {1, num_tokens, 2};
    Ort::Value idx_tensor = Ort::Value::CreateTensor<int64_t>(
        cpu_mem_info_, idx.data(), idx.size(), idx_shape.data(),
        idx_shape.size());

    Ort::IoBinding binding(*kv_write_sess_);
    binding.BindInput(kWriteIdxInput, idx_tensor);
    for (int32_t l = 0; l < num_layers_; ++l) {
      binding.BindInput(gpu_cache_names_[2 * l].c_str(), cache_kv[l].first);
      binding.BindInput(gpu_cache_names_[2 * l + 1].c_str(),
                        cache_kv[l].second);
      binding.BindInput(gpu_delta_names_[2 * l].c_str(), kv_delta[l].first);
      binding.BindInput(gpu_delta_names_[2 * l + 1].c_str(),
                        kv_delta[l].second);
    }
    for (int32_t j = 0; j < 2 * num_layers_; ++j) {
      binding.BindOutput(gpu_new_cache_names_[j].c_str(), state->kv[0][j]);
    }
    kv_write_sess_->Run(Ort::RunOptions{nullptr}, binding);
    // GPU work is asynchronous and each session may have its own DirectML
    // queue: wait until the upload and the write are done, before the CPU
    // cache is freed and the decode session reads kv[0].
    binding.SynchronizeOutputs();

    state->cur = 0;
    return state;
  }

  Ort::Value ForwardStepGpu(GpuDecodeState *state, int64_t token_id,
                            int64_t pos) {
    if (!use_gpu_decode_ || !state || pos < 0 || pos >= max_total_len_) {
      SHERPA_ONNX_LOGE("ForwardStepGpu: invalid call (pos=%d)",
                       static_cast<int32_t>(pos));
      SHERPA_ONNX_EXIT(-1);
    }
    std::vector<Ort::Value> &src = state->kv[state->cur];
    std::vector<Ort::Value> &dst = state->kv[1 - state->cur];
    auto t = Clock::now();

    // Small inputs stay on the CPU; ORT copies what the GPU needs.
    int64_t ids[1] = {token_id};
    int64_t mask[1] = {1};
    int64_t cache_pos[1] = {pos};
    int64_t valid_len[1] = {std::min<int64_t>(std::max<int64_t>(pos, 1),
                                              max_total_len_)};
    std::array<int64_t, 2> shape_11 = {1, 1};
    std::array<int64_t, 1> shape_1 = {1};
    Ort::Value ids_t = Ort::Value::CreateTensor<int64_t>(
        cpu_mem_info_, ids, 1, shape_11.data(), shape_11.size());
    Ort::Value mask_t = Ort::Value::CreateTensor<int64_t>(
        cpu_mem_info_, mask, 1, shape_11.data(), shape_11.size());
    Ort::Value pos_t = Ort::Value::CreateTensor<int64_t>(
        cpu_mem_info_, cache_pos, 1, shape_1.data(), shape_1.size());
    Ort::Value valid_t = Ort::Value::CreateTensor<int64_t>(
        cpu_mem_info_, valid_len, 1, shape_1.data(), shape_1.size());

    Ort::IoBinding binding(*decode_sess_);
    binding.BindInput(decoder_input_names_ptr_[0], ids_t);
    if (decode_has_audio_) {
      binding.BindInput(decoder_input_names_ptr_[1], dummy_audio_);
    }
    if (decode_has_mask_) {
      binding.BindInput(decoder_input_names_ptr_[2], mask_t);
    }
    binding.BindInput(decoder_input_names_ptr_[kDecoderCachePositionInputIndex],
                      pos_t);
    if (decode_has_valid_len_) {
      binding.BindInput(kKvValidLenInput, valid_t);
    }
    for (int32_t j = 0; j < 2 * num_layers_; ++j) {
      binding.BindInput(gpu_cache_names_[j].c_str(), src[j]);
    }
    // Logits go back to the CPU to pick the next token; the new KV entries
    // stay on the GPU.
    binding.BindOutput(decoder_output_names_ptr_[0], cpu_mem_info_);
    for (int32_t j = 0; j < 2 * num_layers_; ++j) {
      binding.BindOutput(gpu_delta_names_[j].c_str(), state->delta[j]);
    }
    if (time_steps_) state->phase_ms[0] += MsSince(&t);
    decode_sess_->Run(Ort::RunOptions{nullptr}, binding);
    if (time_steps_) state->phase_ms[1] += MsSince(&t);
    auto outputs = binding.GetOutputValues();
    if (outputs.empty()) {
      SHERPA_ONNX_LOGE("ForwardStepGpu: empty outputs");
      SHERPA_ONNX_EXIT(-1);
    }
    Ort::Value logits = std::move(outputs[0]);
    if (time_steps_) state->phase_ms[2] += MsSince(&t);

    // Write the new entries at `pos`: read src, write dst, then swap.
    int64_t idx[2] = {0, pos};
    std::array<int64_t, 3> idx_shape = {1, 1, 2};
    Ort::Value idx_t = Ort::Value::CreateTensor<int64_t>(
        cpu_mem_info_, idx, 2, idx_shape.data(), idx_shape.size());
    Ort::IoBinding write(*kv_write_sess_);
    write.BindInput(kWriteIdxInput, idx_t);
    for (int32_t j = 0; j < 2 * num_layers_; ++j) {
      write.BindInput(gpu_cache_names_[j].c_str(), src[j]);
      write.BindInput(gpu_delta_names_[j].c_str(), state->delta[j]);
      write.BindOutput(gpu_new_cache_names_[j].c_str(), dst[j]);
    }
    kv_write_sess_->Run(Ort::RunOptions{nullptr}, write);
    if (time_steps_) state->phase_ms[3] += MsSince(&t);
    // Same as in BeginGpuDecode(): the next step must not read dst before
    // this write is done. Skipping it does not make decoding faster (the
    // step already waits for the logits) and does change the output.
    write.SynchronizeOutputs();
    if (time_steps_) state->phase_ms[4] += MsSince(&t);
    state->cur = 1 - state->cur;

    return logits;
  }

  Ort::Value ForwardConvFrontend(Ort::Value input_features) {
    if (use_cuda_iobinding_) {
      Ort::IoBinding binding(*conv_sess_);
      binding.BindInput(conv_input_names_ptr_[0], input_features);
      binding.BindOutput(conv_output_names_ptr_[0], *cuda_mem_info_);
      binding.SynchronizeInputs();
      conv_sess_->Run(Ort::RunOptions{nullptr}, binding);
      binding.SynchronizeOutputs();
      auto outs = binding.GetOutputValues();
      if (outs.empty()) {
        SHERPA_ONNX_LOGE("ForwardConvFrontend: empty outputs");
        SHERPA_ONNX_EXIT(-1);
      }
      return std::move(outs[0]);
    }

    std::array<Ort::Value, 1> inputs = {std::move(input_features)};
    auto outputs = conv_sess_->Run(
        {}, conv_input_names_ptr_.data(), inputs.data(), 1,
        conv_output_names_ptr_.data(), conv_output_names_ptr_.size());
    if (outputs.empty()) {
      SHERPA_ONNX_LOGE("ForwardConvFrontend: empty outputs");
      SHERPA_ONNX_EXIT(-1);
    }
    return std::move(outputs[0]);
  }

  Ort::Value ForwardEncoder(Ort::Value conv_output,
                            Ort::Value feature_attention_mask) {
    auto mask_info = feature_attention_mask.GetTensorTypeAndShapeInfo();
    auto mask_type =
        static_cast<ONNXTensorElementDataType>(mask_info.GetElementType());
    if (mask_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL) {
      SHERPA_ONNX_LOGE(
          "ForwardEncoder: feature_attention_mask must be bool, got "
          "elem_type=%d",
          static_cast<int>(mask_type));
      SHERPA_ONNX_EXIT(-1);
    }

    if (use_cuda_iobinding_) {
      Ort::IoBinding binding(*encoder_sess_);
      binding.BindInput(encoder_input_names_ptr_[0], conv_output);
      binding.BindInput(encoder_input_names_ptr_[1], feature_attention_mask);
      binding.BindOutput(encoder_output_names_ptr_[0], cpu_mem_info_);
      binding.SynchronizeInputs();
      encoder_sess_->Run(Ort::RunOptions{nullptr}, binding);
      binding.SynchronizeOutputs();
      auto outs = binding.GetOutputValues();
      if (outs.empty()) {
        SHERPA_ONNX_LOGE("ForwardEncoder: empty outputs");
        SHERPA_ONNX_EXIT(-1);
      }
      return std::move(outs[0]);
    }

    std::array<Ort::Value, 2> inputs = {std::move(conv_output),
                                        std::move(feature_attention_mask)};
    auto outputs = encoder_sess_->Run(
        {}, encoder_input_names_ptr_.data(), inputs.data(), inputs.size(),
        encoder_output_names_ptr_.data(), encoder_output_names_ptr_.size());
    if (outputs.empty()) {
      SHERPA_ONNX_LOGE("ForwardEncoder: empty outputs");
      SHERPA_ONNX_EXIT(-1);
    }
    return std::move(outputs[0]);
  }

  std::pair<Ort::Value, std::vector<std::pair<Ort::Value, Ort::Value>>>
  ForwardLLM(Ort::Value input_ids, Ort::Value audio_features,
             Ort::Value attention_mask, const Ort::Value &cache_position,
             const std::vector<std::pair<Ort::Value, Ort::Value>> &cache_kv) {
    if (!decoder_sess_) {
      SHERPA_ONNX_LOGE("ForwardLLM: decoder.onnx is not loaded (GPU prefill)");
      SHERPA_ONNX_EXIT(-1);
    }
    if (static_cast<int32_t>(cache_kv.size()) != num_layers_) {
      SHERPA_ONNX_LOGE("ForwardLLM: cache_kv size (%zu) != num_layers (%d)",
                       cache_kv.size(), num_layers_);
      SHERPA_ONNX_EXIT(-1);
    }

    if (!audio_features.IsTensor()) {
      SHERPA_ONNX_LOGE("ForwardLLM: audio_features is not a tensor");
      SHERPA_ONNX_EXIT(-1);
    }

    auto af_info = audio_features.GetTensorTypeAndShapeInfo();
    auto af_shape = af_info.GetShape();
    if (af_shape.size() != 3) {
      SHERPA_ONNX_LOGE(
          "ForwardLLM: audio_features must be 3D tensor [B, A, H]");
      SHERPA_ONNX_EXIT(-1);
    }

    std::vector<Ort::Value> inputs;
    inputs.reserve(4 + 2 * cache_kv.size());
    inputs.push_back(std::move(input_ids));
    inputs.push_back(std::move(audio_features));
    inputs.push_back(std::move(attention_mask));
    inputs.push_back(View(const_cast<Ort::Value *>(&cache_position)));

    for (const auto &kv : cache_kv) {
      inputs.push_back(View(const_cast<Ort::Value *>(&kv.first)));
      inputs.push_back(View(const_cast<Ort::Value *>(&kv.second)));
    }

    std::vector<const char *> input_names_ptr;
    input_names_ptr.reserve(4 + 2 * cache_kv.size());
    input_names_ptr.push_back(decoder_input_names_ptr_[0]);
    input_names_ptr.push_back(decoder_input_names_ptr_[1]);
    input_names_ptr.push_back(decoder_input_names_ptr_[2]);
    input_names_ptr.push_back(
        decoder_input_names_ptr_[kDecoderCachePositionInputIndex]);
    for (size_t i = 0; i < cache_kv.size(); ++i) {
      input_names_ptr.push_back(
          decoder_input_names_ptr_[kDecoderPastKvInputStartIndex + 2 * i]);
      input_names_ptr.push_back(
          decoder_input_names_ptr_[kDecoderPastKvInputStartIndex + 2 * i + 1]);
    }

    std::vector<Ort::Value> outputs;

    if (use_cuda_iobinding_) {
      Ort::IoBinding binding(*decoder_sess_);
      for (size_t i = 0; i < inputs.size(); ++i) {
        binding.BindInput(input_names_ptr[i], inputs[i]);
      }
      binding.BindOutput(decoder_output_names_ptr_[0], cpu_mem_info_);
      for (size_t i = 1; i < decoder_output_names_ptr_.size(); ++i) {
        binding.BindOutput(decoder_output_names_ptr_[i], cpu_mem_info_);
      }
      binding.SynchronizeInputs();
      decoder_sess_->Run(Ort::RunOptions{nullptr}, binding);
      binding.SynchronizeOutputs();
      outputs = binding.GetOutputValues();
    } else {
      outputs = decoder_sess_->Run(
          {}, input_names_ptr.data(), inputs.data(), inputs.size(),
          decoder_output_names_ptr_.data(), decoder_output_names_ptr_.size());
    }

    if (outputs.empty()) {
      SHERPA_ONNX_LOGE("ForwardLLM: empty outputs");
      SHERPA_ONNX_EXIT(-1);
    }

    Ort::Value logits = std::move(outputs[0]);

    if (!logits.IsTensor()) {
      SHERPA_ONNX_LOGE("ForwardLLM: logits is not a tensor");
      SHERPA_ONNX_EXIT(-1);
    }

    auto logits_info = logits.GetTensorTypeAndShapeInfo();
    auto logits_type =
        static_cast<ONNXTensorElementDataType>(logits_info.GetElementType());
    if (outputs.empty() || ((outputs.size() - 1) % 2) != 0) {
      SHERPA_ONNX_LOGE(
          "ForwardLLM: output count mismatch: expect 1+2*num_layers, got %zu",
          outputs.size());
      SHERPA_ONNX_EXIT(-1);
    }
    if (logits_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT &&
        logits_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 &&
        logits_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16) {
      SHERPA_ONNX_LOGE(
          "ForwardLLM: logits must be float32 or float16, got elem_type=%d",
          (int)logits_type);
      SHERPA_ONNX_EXIT(-1);
    }

    int32_t inferred_layers = static_cast<int32_t>((outputs.size() - 1) / 2);
    if (inferred_layers != num_layers_) {
      SHERPA_ONNX_LOGE(
          "ForwardLLM: KV outputs layers mismatch: expected=%d, got=%d",
          num_layers_, inferred_layers);
      SHERPA_ONNX_EXIT(-1);
    }

    std::vector<std::pair<Ort::Value, Ort::Value>> kv_outputs;
    kv_outputs.reserve(num_layers_);
    for (int32_t i = 0; i < num_layers_; ++i) {
      kv_outputs.emplace_back(std::move(outputs[1 + 2 * i]),
                              std::move(outputs[1 + 2 * i + 1]));
    }

    return {std::move(logits), std::move(kv_outputs)};
  }

  std::vector<std::pair<Ort::Value, Ort::Value>> CreateEmptyKVCache(
      int64_t batch) {
    std::vector<std::pair<Ort::Value, Ort::Value>> kv_cache;
    kv_cache.reserve(num_layers_);

    auto &tpl = past_key_shape_tpl_;
    if (tpl.size() < 4) {
      SHERPA_ONNX_LOGE("Invalid KV cache shape template, expected >=4 dims");
      SHERPA_ONNX_EXIT(-1);
    }
    int64_t kv_h = tpl[2];
    int64_t hd = tpl[3];
    std::vector<int64_t> key_shape = {
        batch, static_cast<int64_t>(max_total_len_), kv_h, hd};
    const std::vector<int64_t> &value_shape = key_shape;

    size_t key_numel = NumelFromShape(key_shape);
    size_t value_numel = NumelFromShape(value_shape);

    for (int32_t i = 0; i < num_layers_; ++i) {
      Ort::Value key_tensor =
          AllocTensorByElemType(allocator_, key_shape, kv_in_type_);
      Ort::Value value_tensor =
          AllocTensorByElemType(allocator_, value_shape, kv_in_type_v_);

      if (key_numel > 0) {
        if (kv_in_type_ == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
          std::memset(key_tensor.GetTensorMutableData<float>(), 0,
                      key_numel * sizeof(float));
        } else {
          std::memset(key_tensor.GetTensorMutableData<uint16_t>(), 0,
                      key_numel * sizeof(uint16_t));
        }
      }

      if (value_numel > 0) {
        if (kv_in_type_v_ == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
          std::memset(value_tensor.GetTensorMutableData<float>(), 0,
                      value_numel * sizeof(float));
        } else {
          std::memset(value_tensor.GetTensorMutableData<uint16_t>(), 0,
                      value_numel * sizeof(uint16_t));
        }
      }

      kv_cache.emplace_back(std::move(key_tensor), std::move(value_tensor));
    }
    return kv_cache;
  }

  void ApplyKvDeltaInplace(
      std::vector<std::pair<Ort::Value, Ort::Value>> *cache_kv,
      const std::vector<std::pair<Ort::Value, Ort::Value>> &kv_delta,
      const Ort::Value &cache_position) const {
    if (!cache_kv || cache_kv->size() != static_cast<size_t>(num_layers_) ||
        kv_delta.size() != static_cast<size_t>(num_layers_)) {
      SHERPA_ONNX_LOGE(
          "ApplyKvDeltaInplace: invalid kv sizes: cache=%zu delta=%zu",
          cache_kv ? cache_kv->size() : 0, kv_delta.size());
      SHERPA_ONNX_EXIT(-1);
    }

    if (!cache_position.IsTensor()) {
      SHERPA_ONNX_LOGE("ApplyKvDeltaInplace: cache_position is not a tensor");
      SHERPA_ONNX_EXIT(-1);
    }

    auto pos_info = cache_position.GetTensorTypeAndShapeInfo();
    if (pos_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64) {
      SHERPA_ONNX_LOGE(
          "ApplyKvDeltaInplace: cache_position must be int64, got %d",
          static_cast<int32_t>(pos_info.GetElementType()));
      SHERPA_ONNX_EXIT(-1);
    }
    auto pos_shape = pos_info.GetShape();
    if (pos_shape.size() != 1) {
      SHERPA_ONNX_LOGE(
          "ApplyKvDeltaInplace: cache_position must be 1-D, got %zu-D",
          pos_shape.size());
      SHERPA_ONNX_EXIT(-1);
    }
    int64_t S = pos_shape.empty() ? 0 : pos_shape[0];
    if (S <= 0) {
      SHERPA_ONNX_LOGE("ApplyKvDeltaInplace: cache_position has invalid shape");
      SHERPA_ONNX_EXIT(-1);
    }

    const int64_t *pos_data = cache_position.GetTensorData<int64_t>();
    int64_t pos0 = pos_data[0];

    if (pos0 < 0) {
      SHERPA_ONNX_LOGE("ApplyKvDeltaInplace: pos0 < 0 (%d)",
                       static_cast<int32_t>(pos0));
      SHERPA_ONNX_EXIT(-1);
    }
    if (pos0 + S > max_total_len_) {
      SHERPA_ONNX_LOGE(
          "ApplyKvDeltaInplace: pos0+S exceeds max_total_len_ (%d + %d > "
          "%d), clamping S",
          static_cast<int32_t>(pos0), static_cast<int32_t>(S), max_total_len_);
      S = max_total_len_ - pos0;
      if (S <= 0) return;
    }

    for (int32_t layer = 0; layer < num_layers_; ++layer) {
      Ort::Value &cache_key = (*cache_kv)[layer].first;
      Ort::Value &cache_val = (*cache_kv)[layer].second;

      const Ort::Value &delta_key = kv_delta[layer].first;
      const Ort::Value &delta_val = kv_delta[layer].second;

      auto ck_info = cache_key.GetTensorTypeAndShapeInfo();
      auto ck_shape = ck_info.GetShape();
      auto dk_shape = delta_key.GetTensorTypeAndShapeInfo().GetShape();
      auto cv_shape = cache_val.GetTensorTypeAndShapeInfo().GetShape();
      auto dv_shape = delta_val.GetTensorTypeAndShapeInfo().GetShape();

      if (ck_shape.size() < 4 || cv_shape.size() < 4 || dk_shape.size() < 4 ||
          dv_shape.size() < 4) {
        SHERPA_ONNX_LOGE("ApplyKvDeltaInplace: KV tensors must be >= 4-D");
        SHERPA_ONNX_EXIT(-1);
      }

      int64_t B = ck_shape[0];
      int64_t kv_h = ck_shape[2];
      int64_t hd = ck_shape[3];
      if (B <= 0 || kv_h <= 0 || hd <= 0) {
        SHERPA_ONNX_LOGE("ApplyKvDeltaInplace: invalid cache key shape");
        SHERPA_ONNX_EXIT(-1);
      }

      if (dk_shape[0] != B || dv_shape[0] != B || dk_shape[2] != kv_h ||
          dv_shape[2] != kv_h || dk_shape[3] != hd || dv_shape[3] != hd) {
        SHERPA_ONNX_LOGE("ApplyKvDeltaInplace: delta shape mismatch");
        SHERPA_ONNX_EXIT(-1);
      }

      auto ck_type =
          static_cast<ONNXTensorElementDataType>(ck_info.GetElementType());
      auto cv_type = static_cast<ONNXTensorElementDataType>(
          cache_val.GetTensorTypeAndShapeInfo().GetElementType());
      auto dk_type = static_cast<ONNXTensorElementDataType>(
          delta_key.GetTensorTypeAndShapeInfo().GetElementType());
      auto dv_type = static_cast<ONNXTensorElementDataType>(
          delta_val.GetTensorTypeAndShapeInfo().GetElementType());

      if (ck_type != dk_type) {
        SHERPA_ONNX_LOGE(
            "ApplyKvDeltaInplace: key elem_type mismatch: cache=%d delta=%d",
            static_cast<int>(ck_type), static_cast<int>(dk_type));
        SHERPA_ONNX_EXIT(-1);
      }

      if (cv_type != dv_type) {
        SHERPA_ONNX_LOGE(
            "ApplyKvDeltaInplace: value elem_type mismatch: cache=%d delta=%d",
            static_cast<int>(cv_type), static_cast<int>(dv_type));
        SHERPA_ONNX_EXIT(-1);
      }

      if (dk_shape[1] != dv_shape[1]) {
        SHERPA_ONNX_LOGE(
            "ApplyKvDeltaInplace: delta key/value seq len mismatch: %d vs "
            "%d",
            static_cast<int32_t>(dk_shape[1]),
            static_cast<int32_t>(dv_shape[1]));
        SHERPA_ONNX_EXIT(-1);
      }

      size_t key_bytes_per_pos = static_cast<size_t>(kv_h) *
                                 static_cast<size_t>(hd) *
                                 ElemBytesFromTensorType(ck_type);
      size_t value_bytes_per_pos = static_cast<size_t>(kv_h) *
                                   static_cast<size_t>(hd) *
                                   ElemBytesFromTensorType(cv_type);

      void *dst_k = cache_key.GetTensorMutableData<void>();
      void *dst_v = cache_val.GetTensorMutableData<void>();
      const void *src_k = delta_key.GetTensorData<void>();
      const void *src_v = delta_val.GetTensorData<void>();

      int64_t copy_s = std::min<int64_t>(S, dk_shape[1]);
      if (copy_s <= 0) {
        continue;
      }

      for (int64_t b = 0; b < B; ++b) {
        size_t dst_k_off =
            (static_cast<size_t>(b) * static_cast<size_t>(max_total_len_) +
             static_cast<size_t>(pos0)) *
            key_bytes_per_pos;
        size_t src_k_off =
            (static_cast<size_t>(b) * static_cast<size_t>(dk_shape[1])) *
            key_bytes_per_pos;
        size_t copy_k_bytes = static_cast<size_t>(copy_s) * key_bytes_per_pos;

        size_t dst_v_off =
            (static_cast<size_t>(b) * static_cast<size_t>(max_total_len_) +
             static_cast<size_t>(pos0)) *
            value_bytes_per_pos;
        size_t src_v_off =
            (static_cast<size_t>(b) * static_cast<size_t>(dv_shape[1])) *
            value_bytes_per_pos;
        size_t copy_v_bytes = static_cast<size_t>(copy_s) * value_bytes_per_pos;

        uint8_t *dst_k_ptr = static_cast<uint8_t *>(dst_k) + dst_k_off;
        uint8_t *dst_v_ptr = static_cast<uint8_t *>(dst_v) + dst_v_off;
        const uint8_t *src_k_ptr =
            static_cast<const uint8_t *>(src_k) + src_k_off;
        const uint8_t *src_v_ptr =
            static_cast<const uint8_t *>(src_v) + src_v_off;

        std::memcpy(dst_k_ptr, src_k_ptr, copy_k_bytes);
        std::memcpy(dst_v_ptr, src_v_ptr, copy_v_bytes);
      }
    }
  }

  int32_t GetMaxTotalLen() const { return max_total_len_; }
  OrtAllocator *Allocator() { return allocator_; }

 private:
  OfflineModelConfig config_;

  Ort::Env env_;
  Ort::SessionOptions sess_opts_conv_;
  Ort::SessionOptions sess_opts_encoder_;
  Ort::SessionOptions sess_opts_decoder_;

  std::unique_ptr<Ort::Session> conv_sess_;
  std::unique_ptr<Ort::Session> encoder_sess_;
  std::unique_ptr<Ort::Session> decoder_sess_;

  std::vector<std::string> conv_input_names_;
  std::vector<const char *> conv_input_names_ptr_;
  std::vector<std::string> conv_output_names_;
  std::vector<const char *> conv_output_names_ptr_;

  std::vector<std::string> encoder_input_names_;
  std::vector<const char *> encoder_input_names_ptr_;
  std::vector<std::string> encoder_output_names_;
  std::vector<const char *> encoder_output_names_ptr_;

  std::vector<std::string> decoder_input_names_;
  std::vector<const char *> decoder_input_names_ptr_;
  std::vector<std::string> decoder_output_names_;
  std::vector<const char *> decoder_output_names_ptr_;

  ONNXTensorElementDataType kv_in_type_ =
      ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
  ONNXTensorElementDataType kv_in_type_v_ =
      ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;

  Ort::AllocatorWithDefaultOptions allocator_;
  Ort::MemoryInfo cpu_mem_info_;
  std::unique_ptr<Ort::MemoryInfo> cuda_mem_info_;

  bool is_cpu_provider_ = true;
  bool use_cuda_iobinding_ = false;

  int32_t num_layers_ = 0;
  int32_t max_total_len_ = 0;

  std::vector<int64_t> past_key_shape_tpl_;

  // GPU decode path (DirectML only, see InitGpuDecode()).
  bool use_gpu_decode_ = false;
  bool decode_has_valid_len_ = false;
  bool decode_has_audio_ = false;
  bool time_steps_ = false;  // SHERPA_ONNX_QWEN3_TIMING=1
  // Load time of the decode, prefill and kv_write sessions (ms).
  std::array<double, 3> gpu_load_ms_{};
  bool decode_has_mask_ = false;
  std::unique_ptr<Ort::SessionOptions> sess_opts_decode_;
  std::unique_ptr<Ort::SessionOptions> sess_opts_kv_write_;
  std::unique_ptr<Ort::Session> decode_sess_;
  std::unique_ptr<Ort::Session> kv_write_sess_;
  bool use_gpu_prefill_ = false;
  int64_t prefill_hidden_ = 0;
  std::unique_ptr<Ort::SessionOptions> sess_opts_prefill_;
  std::unique_ptr<Ort::Session> prefill_sess_;
  std::unique_ptr<Ort::MemoryInfo> dml_mem_info_;
  std::unique_ptr<Ort::Allocator> dml_alloc_;
  Ort::Value dummy_audio_{nullptr};
  // 2 * num_layers each, ordered like the decoder: key_0, value_0, key_1, ...
  std::vector<std::string> gpu_cache_names_;
  std::vector<std::string> gpu_delta_names_;
  std::vector<std::string> gpu_new_cache_names_;
  // Batching (decoder.batch-B<n>): n rows per decode step; kv_write.onnx
  // once more, sized to copy a prefilled cache into one row. Declared last,
  // so batch_state_ (tensors of dml_alloc_) is destroyed first.
  int32_t gpu_batch_ = 1;
  bool force_gpu_batch1_ = false;
  std::unique_ptr<Ort::SessionOptions> sess_opts_kv_row_;
  std::unique_ptr<Ort::Session> kv_row_sess_;
  // The shorter prefill (kGpuShortPrefillLen; short_len_ = 0 if not used):
  // its session, the buffers it writes (each [1, short_len_, kv_h, hd]),
  // kv_write.onnx sized to copy them into a row, and zeros on the CPU (one
  // cache of gpu_batch_ rows) to clear a new cache with.
  int32_t short_len_ = 0;
  // Video memory (MB) the shorter prefill's weights took, kept free for the
  // prefill of max_total_len while it is not loaded.
  int64_t long_prefill_mb_ = 0;
  std::unique_ptr<Ort::SessionOptions> sess_opts_prefill_short_;
  std::unique_ptr<Ort::Session> prefill_short_sess_;
  std::unique_ptr<Ort::SessionOptions> sess_opts_kv_short_;
  std::unique_ptr<Ort::Session> kv_short_sess_;
  std::vector<Ort::Value> short_row_;
  std::vector<uint8_t> zero_cache_;
  std::unique_ptr<GpuDecodeState> batch_state_;
};

OfflineQwen3ASRModel::OfflineQwen3ASRModel(const OfflineModelConfig &config)
    : impl_(std::make_unique<Impl>(config)) {}

template <typename Manager>
OfflineQwen3ASRModel::OfflineQwen3ASRModel(Manager *mgr,
                                           const OfflineModelConfig &config)
    : impl_(std::make_unique<Impl>(mgr, config)) {}

OfflineQwen3ASRModel::~OfflineQwen3ASRModel() = default;

Ort::Value OfflineQwen3ASRModel::ForwardConvFrontend(
    Ort::Value input_features) {
  return impl_->ForwardConvFrontend(std::move(input_features));
}

Ort::Value OfflineQwen3ASRModel::ForwardEncoder(
    Ort::Value conv_output, Ort::Value feature_attention_mask) {
  return impl_->ForwardEncoder(std::move(conv_output),
                               std::move(feature_attention_mask));
}

std::pair<Ort::Value, std::vector<std::pair<Ort::Value, Ort::Value>>>
OfflineQwen3ASRModel::ForwardLLM(
    Ort::Value input_ids, Ort::Value audio_features, Ort::Value attention_mask,
    const Ort::Value &cache_position,
    const std::vector<std::pair<Ort::Value, Ort::Value>> &cache_kv) {
  return impl_->ForwardLLM(std::move(input_ids), std::move(audio_features),
                           std::move(attention_mask), cache_position, cache_kv);
}

std::vector<std::pair<Ort::Value, Ort::Value>>
OfflineQwen3ASRModel::CreateEmptyKVCache(int64_t batch) {
  return impl_->CreateEmptyKVCache(batch);
}

void OfflineQwen3ASRModel::ApplyKvDeltaInplace(
    std::vector<std::pair<Ort::Value, Ort::Value>> *cache_kv,
    const std::vector<std::pair<Ort::Value, Ort::Value>> &kv_delta,
    const Ort::Value &cache_position) {
  impl_->ApplyKvDeltaInplace(cache_kv, kv_delta, cache_position);
}

const char *const OfflineQwen3ASRModel::kGpuStepPhaseNames[5] = {
    "bind", "decode run", "get outputs", "kv_write run", "wait for write"};

bool OfflineQwen3ASRModel::HasGpuDecode() const {
  return impl_->HasGpuDecode();
}

bool OfflineQwen3ASRModel::HasGpuPrefill() const {
  return impl_->HasGpuPrefill();
}

int32_t OfflineQwen3ASRModel::GpuBatchSize() const {
  return impl_->GpuBatchSize();
}

OfflineQwen3ASRModel::GpuDecodeState *OfflineQwen3ASRModel::GpuBatchState() {
  return impl_->GpuBatchState();
}

int32_t OfflineQwen3ASRModel::GpuPrefillLen(int32_t num_tokens) const {
  return impl_->GpuPrefillLen(num_tokens);
}

void OfflineQwen3ASRModel::PrefillGpuRow(GpuDecodeState *state, int32_t row,
                                         const std::vector<int64_t> &token_ids,
                                         const Ort::Value &audio_features,
                                         Ort::Value *logits) {
  impl_->PrefillGpuRow(state, row, token_ids, audio_features, logits);
}

Ort::Value OfflineQwen3ASRModel::ForwardStepGpuBatch(
    GpuDecodeState *state, const std::vector<int64_t> &ids,
    const std::vector<int64_t> &pos) {
  return impl_->ForwardStepGpuBatch(state, ids, pos);
}

std::unique_ptr<OfflineQwen3ASRModel::GpuDecodeState>
OfflineQwen3ASRModel::PrefillGpu(const std::vector<int64_t> &token_ids,
                                 const Ort::Value &audio_features,
                                 Ort::Value *logits) {
  return impl_->PrefillGpu(token_ids, audio_features, logits);
}

std::unique_ptr<OfflineQwen3ASRModel::GpuDecodeState>
OfflineQwen3ASRModel::BeginGpuDecode(
    const std::vector<std::pair<Ort::Value, Ort::Value>> &cache_kv,
    const std::vector<std::pair<Ort::Value, Ort::Value>> &kv_delta,
    int32_t num_tokens) {
  return impl_->BeginGpuDecode(cache_kv, kv_delta, num_tokens);
}

Ort::Value OfflineQwen3ASRModel::ForwardStepGpu(GpuDecodeState *state,
                                                int64_t token_id,
                                                int64_t pos) {
  return impl_->ForwardStepGpu(state, token_id, pos);
}

int32_t OfflineQwen3ASRModel::GetMaxTotalLen() const {
  return impl_->GetMaxTotalLen();
}

OrtAllocator *OfflineQwen3ASRModel::Allocator() const {
  return impl_->Allocator();
}

#if __ANDROID_API__ >= 9
template OfflineQwen3ASRModel::OfflineQwen3ASRModel(
    AAssetManager *mgr, const OfflineModelConfig &config);
#endif

#if __OHOS__
template OfflineQwen3ASRModel::OfflineQwen3ASRModel(
    NativeResourceManager *mgr, const OfflineModelConfig &config);
#endif

}  // namespace sherpa_onnx
