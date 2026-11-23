// sherpa-onnx/csrc/offline-recognizer-qwen3-asr-impl.h
//
// Copyright (c)  2026   zengyw

#ifndef SHERPA_ONNX_CSRC_OFFLINE_RECOGNIZER_QWEN3_ASR_IMPL_H_
#define SHERPA_ONNX_CSRC_OFFLINE_RECOGNIZER_QWEN3_ASR_IMPL_H_

#include <cstdint>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "sherpa-onnx/csrc/offline-model-config.h"
#include "sherpa-onnx/csrc/offline-qwen3-asr-model.h"
#include "sherpa-onnx/csrc/offline-recognizer-impl.h"
#include "sherpa-onnx/csrc/offline-recognizer.h"
#include "sherpa-onnx/csrc/qwen-asr-tokenizer.h"

namespace sherpa_onnx {

// Trims trailing near-silent frames from audio_features (shape [1, A, H]).
// If every frame's energy stays below the silence threshold, the tensor is
// returned unmodified and, when |all_silent| is not null, |*all_silent| is
// set to true so the caller can treat the clip as having no speech content.
// Exposed here (rather than kept file-local) so it can be unit tested.
Ort::Value TrimAudioFeatures(Ort::Value audio_features, OrtAllocator *allocator,
                             bool *all_silent = nullptr);

class OfflineRecognizerQwen3ASRImpl : public OfflineRecognizerImpl {
 public:
  explicit OfflineRecognizerQwen3ASRImpl(const OfflineRecognizerConfig &config);

  template <typename Manager>
  OfflineRecognizerQwen3ASRImpl(Manager *mgr,
                                const OfflineRecognizerConfig &config);

  std::unique_ptr<OfflineStream> CreateStream() const override;

  void DecodeStreams(OfflineStream **ss, int32_t n) const override;

  OfflineRecognizerConfig GetConfig() const override { return config_; }

 private:
  void InitPromptTemplateIds();
  std::vector<int64_t> BuildSourceIds(const std::string &hotwords,
                                      const std::string &language,
                                      int32_t audio_token_len,
                                      int32_t *before_len,
                                      int32_t *fake_audio_token_len) const;

  int64_t SampleTokenFromLogitsFp16OrFp32(const void *logits, bool is_fp16,
                                          int32_t vocab_size) const;
  int64_t SampleTokenFromLogits(const Ort::Value &logits, int32_t time_index,
                                float temperature, float top_p) const;

  int64_t SampleTokenWithTemperatureAndTopP(const void *logits, bool is_fp16,
                                            int32_t vocab_size,
                                            float temperature, float top_p,
                                            int64_t avoid_id = -1) const;

  // What decoding one segment needs, built by BuildPrompt().
  struct Qwen3Prompt {
    std::vector<int64_t> source_ids;
    Ort::Value audio_features{nullptr};  // trimmed, on the CPU
    int32_t context_len = 0;
    int32_t max_seq_len = 0;
    int32_t max_new_tokens = 0;
    float temperature = 0;
    float top_p = 1;
  };

  // Features, conv frontend and encoder of one stream. Returns false (and
  // sets the stream's result) if there is nothing to decode.
  bool ComputeAudioFeatures(OfflineStream *stream, Ort::Value *audio_features,
                            int32_t *audio_token_len) const;

  // The prompt for the decoder. Returns false if the result is empty
  // (silence, no room for the audio in max_total_len, ...).
  bool BuildPrompt(Ort::Value audio_features, int32_t audio_token_len,
                   OfflineStream *stream, Qwen3Prompt *prompt) const;

  OfflineRecognitionResult GenerateText(Ort::Value audio_features,
                                        int32_t audio_token_len,
                                        OfflineStream *stream) const;

  // Text and tokens of the generated ids (drops a leading
  // "language ...<asr_text>").
  OfflineRecognitionResult MakeResult(
      const std::vector<int64_t> &generated_ids) const;

  void Decode(OfflineStream *stream) const;

  // DirectML with decoder.batch-B<n>: n segments per decode step.
  void DecodeBatchGpu(OfflineStream **ss, int32_t n) const;

  OfflineRecognizerConfig config_;
  std::unique_ptr<OfflineQwen3ASRModel> model_;
  std::unique_ptr<QwenAsrTokenizer> tokenizer_;
  std::vector<int64_t> audio_pad_ids_;
  std::vector<int64_t> prompt_ids_after_;
  int64_t asr_text_token_id_ = -1;
  mutable std::mt19937 rng_;
  // Protects rng_, which is shared and drawn from by
  // SampleTokenWithTemperatureAndTopP(). DecodeStreams() may be called
  // concurrently from multiple threads on the same recognizer instance (see
  // sherpa-onnx-offline-parallel.cc), so draws from rng_ must be serialized to
  // avoid a data race.
  mutable std::mutex rng_mutex_;
  // The GPU batch state (KV caches) is shared: one DecodeBatchGpu() at a time.
  mutable std::mutex gpu_batch_mutex_;
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_OFFLINE_RECOGNIZER_QWEN3_ASR_IMPL_H_
