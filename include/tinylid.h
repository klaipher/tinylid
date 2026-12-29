#ifndef TINYLID_H
#define TINYLID_H

#include <stddef.h>
#include <stdint.h>

/* Annotations for importers and checkers (Swift's safe interop, clang's analyses): which pointers may be NULL, which
 * arrays the call does not keep, and how many elements they hold. Clang only; gcc, MSVC, cbindgen's users and a clang
 * without an attribute get nothing, so the prototypes and the ABI are the same everywhere. */
#ifdef __clang__
#if __has_feature(nullability)
#define TINYLID_NULLABLE _Nullable
#define TINYLID_NONNULL _Nonnull
#endif
#if __has_attribute(noescape)
#define TINYLID_NOESCAPE __attribute__((__noescape__))
#endif
#if __has_feature(bounds_attributes) || __has_feature(bounds_safety_attributes)
#define TINYLID_COUNTED_BY(n) __attribute__((__counted_by__(n)))
#define TINYLID_COUNTED_BY_OR_NULL(n) __attribute__((__counted_by_or_null__(n)))
#endif
#endif
#ifndef TINYLID_NULLABLE
#define TINYLID_NULLABLE
#define TINYLID_NONNULL
#endif
#ifndef TINYLID_NOESCAPE
#define TINYLID_NOESCAPE
#endif
#ifndef TINYLID_COUNTED_BY
#define TINYLID_COUNTED_BY(n)
#define TINYLID_COUNTED_BY_OR_NULL(n)
#endif

#ifdef __cplusplus
extern "C" {
#endif
#ifdef __clang__
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wnullability-extension" /* for -pedantic builds */
#endif

/* Spoken language identification (tinylid). One model instance is immutable after loading and
   can be shared between threads; tinylid starts no threads of its own. */
typedef struct TinylidModel TinylidModel;

/* Parses a model file (tinylid.bin). The bytes are copied; the buffer can be freed afterwards.
   Returns NULL if the data is not a valid model. */
TinylidModel *TINYLID_NULLABLE tinylid_load(const uint8_t *TINYLID_NULLABLE TINYLID_NOESCAPE TINYLID_COUNTED_BY_OR_NULL(len) model, size_t len);
void tinylid_free(TinylidModel *TINYLID_NULLABLE m);

/* Number of output classes and their codes (ISO 639-1 where one exists, e.g. "uk", "en";
   "nospeech" in models trained with a silence class). The string lives as long as the model. */
uint32_t tinylid_num_languages(const TinylidModel *TINYLID_NULLABLE m);
const char *TINYLID_NULLABLE tinylid_language(const TinylidModel *TINYLID_NULLABLE m, uint32_t i);

/* Language probabilities for mono float audio in [-1, 1] at a sample rate of 1-768 kHz (resampled to
   16 kHz internally; only the first 30 s are used). probs_out must hold tinylid_num_languages() floats.
   exact = 1: pad to 30 s as in training (most accurate, fixed cost);
   exact = 0: only the real audio (faster for short clips, slightly less accurate).
   Returns 0 on success, -1 on invalid arguments (NULL pointers, another sample rate). */
int32_t tinylid_predict(const TinylidModel *TINYLID_NULLABLE m, const float *TINYLID_NULLABLE TINYLID_NOESCAPE TINYLID_COUNTED_BY_OR_NULL(n) audio, size_t n, uint32_t sample_rate,
                        int32_t exact, float *TINYLID_NULLABLE TINYLID_NOESCAPE probs_out);

/* As tinylid_predict, but once the log-mel is computed, classify (when not NULL) is called with it first: mel is
   frames x n_mels floats (row-major), valid the encoder frames pooling reads, probs_out n_langs floats to fill.
   It returns 0 when it wrote the probabilities; anything else has tinylid classify the same log-mel on the CPU.
   For a host classifier (the app's GPU). Returns 0, or -1 as tinylid_predict. */
int32_t tinylid_predict_with(const TinylidModel *TINYLID_NULLABLE m, const float *TINYLID_NULLABLE TINYLID_NOESCAPE TINYLID_COUNTED_BY_OR_NULL(n) audio, size_t n,
                             uint32_t sample_rate, int32_t exact,
                             int32_t (*TINYLID_NULLABLE classify)(void *TINYLID_NULLABLE ctx, const float *TINYLID_NONNULL TINYLID_NOESCAPE TINYLID_COUNTED_BY(frames * n_mels) mel,
                                                    size_t frames, size_t n_mels, size_t valid,
                                                    float *TINYLID_NONNULL TINYLID_NOESCAPE TINYLID_COUNTED_BY(n_langs) probs_out, size_t n_langs),
                             void *TINYLID_NULLABLE ctx, float *TINYLID_NULLABLE TINYLID_NOESCAPE probs_out);

/* Limits probabilities from tinylid_predict to the languages the host can use: langs is a comma-separated
   list of codes ("ru,en"; a subtag such as "uz-Cyrl" counts as its base "uz"). A language outside the list gives
   its probability to its most likely listed close language (Ukrainian speech with only "ru" listed counts as
   Russian; groups are stored in the model file, or built in for older files), else to "other" when the model has
   it. out (num_languages floats, may be probs itself) then sums to 1 over the listed languages and "other".
   NULL or an empty list copies probs. Returns 0, or -1 on NULL model / probs / out. */
int32_t tinylid_restrict(const TinylidModel *TINYLID_NULLABLE m, const float *TINYLID_NULLABLE TINYLID_NOESCAPE probs, const char *TINYLID_NULLABLE TINYLID_NOESCAPE langs,
                         float *TINYLID_NULLABLE TINYLID_NOESCAPE out);

/* Whisper/Ear log-mel input of the first 30 s: out must hold 80 * 3000 floats (mel-major). Returns 0, or -1 on bad
   arguments or a model with another number of mel bins (every released one has 80). */
int32_t tinylid_log_mel(const TinylidModel *TINYLID_NULLABLE m, const float *TINYLID_NULLABLE TINYLID_NOESCAPE TINYLID_COUNTED_BY_OR_NULL(n) audio, size_t n, uint32_t sample_rate,
                        float *TINYLID_NULLABLE TINYLID_NOESCAPE out);

#ifdef __wasm__
/* 16-byte aligned buffers in wasm memory, for a JS host to pass model bytes and audio. */
uint8_t *TINYLID_NULLABLE tinylid_alloc(size_t len);
void tinylid_dealloc(uint8_t *TINYLID_NULLABLE p, size_t len);
#endif

#ifdef __clang__
#pragma clang diagnostic pop
#endif
#ifdef __cplusplus
}
#endif

#endif
