// sherpa-onnx/csrc/offline-qwen3-asr-model.h
//
// Copyright (c)  2026  zengyw

#ifndef SHERPA_ONNX_CSRC_OFFLINE_QWEN3_ASR_MODEL_H_
#define SHERPA_ONNX_CSRC_OFFLINE_QWEN3_ASR_MODEL_H_

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

#include "onnxruntime_cxx_api.h"  // NOLINT
#include "sherpa-onnx/csrc/offline-model-config.h"
#include "sherpa-onnx/csrc/offline-qwen3-asr-model-config.h"

namespace sherpa_onnx {

class OfflineQwen3ASRModel {
 public:
  explicit OfflineQwen3ASRModel(const OfflineModelConfig &config);

  template <typename Manager>
  OfflineQwen3ASRModel(Manager *mgr, const OfflineModelConfig &config);

  ~OfflineQwen3ASRModel();

  /** Run the conv_frontend model.
   *
   * @param input_features  A tensor of shape (N, T, C). Mel features.
   * @return Return conv output of shape (N, T', C')
   */
  Ort::Value ForwardConvFrontend(Ort::Value input_features);

  /** Run the encoder model.
   *
   * @param conv_output  A tensor of shape (N, T, C). Conv frontend output.
   * @param feature_attention_mask  A tensor of shape (N, T) containing
   * attention mask, bool.
   * @return Return audio features of shape (N, T', hidden_size)
   */
  Ort::Value ForwardEncoder(Ort::Value conv_output,
                            Ort::Value feature_attention_mask);

  /** Run the LLM model (KV cache mode).
   *
   * @param input_ids  A tensor of shape (N, T) containing token IDs, int64.
   * @param audio_features  A tensor of shape (N, A, hidden_size) containing
   * audio embeddings, float32.
   * @param attention_mask  A tensor of shape (N, T) containing attention mask,
   * int64.
   * @param cache_position  A tensor of shape (T,) containing cache positions,
   * int64.
   * @param cache_kv  Fixed-size KV cache, vector of (key, value) pairs.
   * @return Return tuple (logits, kv_outputs...). Logits shape (N, T,
   * vocab_size), float32. kv_outputs is a vector of (key_delta, value_delta)
   * pairs for each layer.
   */
  std::pair<Ort::Value, std::vector<std::pair<Ort::Value, Ort::Value>>>
  ForwardLLM(Ort::Value input_ids, Ort::Value audio_features,
             Ort::Value attention_mask, const Ort::Value &cache_position,
             const std::vector<std::pair<Ort::Value, Ort::Value>> &cache_kv);

  /** Create fixed-size KV cache buffer.
   *
   * @param batch  Batch size (usually 1).
   * @return Return vector of (key, value) pairs with fixed cache dimensions [B,
   * max_total_len, kv_h, hd].
   */
  std::vector<std::pair<Ort::Value, Ort::Value>> CreateEmptyKVCache(
      int64_t batch);

  /** Apply KV delta in-place to KV cache buffer.
   *
   * @param cache_kv  Fixed-size KV cache to update, vector of (key, value)
   * pairs.
   * @param kv_delta  KV deltas from current step, vector of (key_delta,
   * value_delta) pairs.
   * @param cache_position  Cache position tensor indicating where to write
   * deltas.
   */
  void ApplyKvDeltaInplace(
      std::vector<std::pair<Ort::Value, Ort::Value>> *cache_kv,
      const std::vector<std::pair<Ort::Value, Ort::Value>> &kv_delta,
      const Ort::Value &cache_position);

  /** Per-utterance state of the GPU decode path (DirectML only).
   *
   * The KV cache lives on the GPU for the whole utterance. There are two
   * copies used in turn: each step reads kv[cur] and writes the updated
   * cache into kv[1 - cur], because one ORT run cannot read and write the
   * same buffer.
   */
  struct GpuDecodeState {
    // kv[i][2 * layer] is the key cache, kv[i][2 * layer + 1] the value cache;
    // each of shape [1, max_total_len, kv_h, hd], on the GPU.
    std::array<std::vector<Ort::Value>, 2> kv;
    // Output of one decode step, [1, 1, kv_h, hd] each, on the GPU.
    std::vector<Ort::Value> delta;
    int32_t cur = 0;
    // Batching: rows of kv and delta (one segment each), and the prefill
    // output of one segment, [1, max_total_len, kv_h, hd] each.
    int32_t rows = 1;
    std::vector<Ort::Value> row;
    // With SHERPA_ONNX_QWEN3_TIMING=1: time spent in ForwardStepGpu() per
    // phase, summed over the steps (ms). See kGpuStepPhaseNames.
    std::array<double, 5> phase_ms{};
  };

  /** Names of GpuDecodeState::phase_ms, for logging. */
  static const char *const kGpuStepPhaseNames[5];

  /** True if decoding runs on the GPU path: provider is directml and the
   * model directory has decoder.decode-L<max_total_len>.onnx and
   * kv_write.onnx next to decoder.onnx (see make_static_decoder.py).
   */
  bool HasGpuDecode() const;

  /** Call after the prefill ForwardLLM, instead of ApplyKvDeltaInplace.
   *
   * Uploads the (empty) cache to the GPU and writes the prefill KV deltas
   * at positions [0, num_tokens).
   *
   * @param cache_kv  The empty KV cache passed to the prefill ForwardLLM.
   * @param kv_delta  KV deltas returned by the prefill ForwardLLM.
   * @param num_tokens  Prompt length of the prefill.
   */
  std::unique_ptr<GpuDecodeState> BeginGpuDecode(
      const std::vector<std::pair<Ort::Value, Ort::Value>> &cache_kv,
      const std::vector<std::pair<Ort::Value, Ort::Value>> &kv_delta,
      int32_t num_tokens);

  /** True if the prefill also runs on the GPU path: HasGpuDecode() and the
   * model directory has decoder.prefill-L<max_total_len>.onnx (see
   * export_prefill.py).
   */
  bool HasGpuPrefill() const;

  /** Prefill on the GPU, instead of ForwardLLM() + BeginGpuDecode().
   *
   * The prompt is padded to GpuPrefillLen() tokens; the K/V output becomes
   * the KV cache of the returned state.
   *
   * @param token_ids  The prompt, at most max_total_len tokens.
   * @param audio_features  Encoder output of shape (1, A, hidden_size),
   *                        float32, on the CPU.
   * @param logits  Receives the logits of the last prompt token, of shape
   *                (1, 1, vocab_size), on the CPU.
   */
  std::unique_ptr<GpuDecodeState> PrefillGpu(
      const std::vector<int64_t> &token_ids, const Ort::Value &audio_features,
      Ort::Value *logits);

  /** One decode step on the GPU path.
   *
   * Runs the static decode model with the GPU cache, then writes the new
   * KV entries at position `pos` with kv_write.onnx. Only the logits are
   * copied back to the CPU.
   *
   * @param state  Returned by BeginGpuDecode().
   * @param token_id  The last generated token.
   * @param pos  Its position in the sequence (= number of cached tokens).
   * @return Logits of shape (1, 1, vocab_size), on the CPU.
   */
  Ort::Value ForwardStepGpu(GpuDecodeState *state, int64_t token_id,
                            int64_t pos);

  /** Number of segments decoded at once on the GPU path (1 = no batching).
   * See decoder.batch-B<n> in offline-qwen3-asr-model.cc. When > 1, decode
   * with GpuBatchState(), PrefillGpuRow() and ForwardStepGpuBatch(); the
   * one-segment calls above cannot be used.
   */
  int32_t GpuBatchSize() const;

  /** The length the GPU prefill pads a prompt of `num_tokens` tokens to:
   * max_total_len, or less if the model directory has a shorter prefill
   * (decoder.prefill-L<n>.onnx, see offline-qwen3-asr-model.cc).
   */
  int32_t GpuPrefillLen(int32_t num_tokens) const;

  /** The KV caches of GpuBatchSize() rows, kept by the model. */
  GpuDecodeState *GpuBatchState();

  /** Prefill one segment (like PrefillGpu()) into row `row` of `state`.
   *
   * @param logits  Receives the logits of the last prompt token, of shape
   *                (1, 1, vocab_size), on the CPU.
   */
  void PrefillGpuRow(GpuDecodeState *state, int32_t row,
                     const std::vector<int64_t> &token_ids,
                     const Ort::Value &audio_features, Ort::Value *logits);

  /** One decode step of every row of `state`: token ids[r] at position
   * pos[r]. Rows not in use take any token at position 0.
   *
   * @return Logits of shape (rows, 1, vocab_size), on the CPU.
   */
  Ort::Value ForwardStepGpuBatch(GpuDecodeState *state,
                                 const std::vector<int64_t> &ids,
                                 const std::vector<int64_t> &pos);

  /** Return the maximum total sequence length (from metadata or config)
   */
  int32_t GetMaxTotalLen() const;

  /** Return an allocator for allocating memory
   */
  OrtAllocator *Allocator() const;

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_OFFLINE_QWEN3_ASR_MODEL_H_
