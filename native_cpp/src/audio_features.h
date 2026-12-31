#pragma once

#include <cstddef>
#include <vector>

namespace eft {

constexpr int kSampleRate = 16000;
constexpr int kWindowSamples = 32000;  // 2.0s @ 16 kHz
constexpr int kNFft = 512;
constexpr int kNBins = kNFft / 2 + 1;  // 257
constexpr int kHopLength = 160;        // 10 ms
constexpr int kWinLength = 400;        // 25 ms
constexpr int kNMels = 64;
constexpr double kFMin = 60.0;
constexpr double kFMax = 7600.0;
constexpr int kTargetFrames = 201;

// Pad or crop mono 16 kHz signal to exactly target_len samples (matches Python pad_or_crop_window).
void pad_or_crop_window(const float* src, size_t src_len, float* dst, int target_len = kWindowSamples, bool center = true);

// Compute (64 x 201) row-major Log-Mel spectrogram matching Python compute_log_mel(audio, cmvn=True).
void compute_log_mel(const float* audio_16k, int len, float* out_mel, bool cmvn = true);

// Compute standard RMS of window.
float compute_rms(const float* audio_16k, int len);

// Compute RMS of the loudest 25% of 100 ms (1600-sample) frames (matches Python compute_active_rms).
float compute_active_rms(const float* audio_16k, int len, int frame_len = 1600);

// Stateful polyphase Kaiser-windowed sinc resampler (matches scipy.signal.resample_poly behavior).
class StreamingResampler {
public:
    explicit StreamingResampler(int src_sr = 48000, int dst_sr = kSampleRate);
    void reset(int src_sr, int dst_sr = kSampleRate);
    void process(const float* in_mono, size_t in_len, std::vector<float>& out);
    void flush(std::vector<float>& out);

    int src_sr() const { return src_sr_; }
    int dst_sr() const { return dst_sr_; }

private:
    int src_sr_ = 48000;
    int dst_sr_ = kSampleRate;
    int up_ = 1;
    int down_ = 3;
    int half_len_ = 10;       // taps per side in downsampled domain (scaled by max(up, down))
    int taps_per_phase_ = 0;
    int group_delay_ = 0;     // in upsampled ticks
    bool bypass_ = false;
    bool use_poly_ = true;
    double step_ = 1.0;       // fallback linear-sinc step
    double frac_pos_ = 0.0;

    std::vector<std::vector<float>> phases_;  // [up_][taps_per_phase_]
    std::vector<float> history_;
    int64_t out_phase_ = 0;   // phase offset in upsampled samples
    int64_t input_pos_ = 0;   // next sample index within history_ for polyphase consumption
    int64_t total_in_ = 0;    // total input samples fed
    int64_t total_out_ = 0;   // total output samples emitted
    bool started_ = false;
};

}  // namespace eft
