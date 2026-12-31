#include "audio_features.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>

namespace eft {

namespace {

constexpr double kPi = 3.14159265358979323846;

double hz_to_mel(double hz) {
    return 2595.0 * std::log10(1.0 + hz / 700.0);
}

double mel_to_hz(double mel) {
    return 700.0 * (std::pow(10.0, mel / 2595.0) - 1.0);
}

double bessel_i0(double x) {
    double sum = 1.0;
    double term = 1.0;
    const double y = (x * x) * 0.25;
    for (int k = 1; k < 50; ++k) {
        term *= y / (static_cast<double>(k) * static_cast<double>(k));
        sum += term;
        if (term <= 1e-16 * sum) {
            break;
        }
    }
    return sum;
}

double sinc(double x) {
    if (std::abs(x) < 1e-12) return 1.0;
    const double px = kPi * x;
    return std::sin(px) / px;
}

struct MelTables {
    float hann[kWinLength]{};
    float mel_fb[kNMels * kNBins]{};
    float twiddle_re[kNFft / 2]{};
    float twiddle_im[kNFft / 2]{};
    int bitrev[kNFft]{};

    MelTables() {
        // Matches numpy.hanning(400): symmetric denominator (N - 1 = 399)
        for (int n = 0; n < kWinLength; ++n) {
            hann[n] = static_cast<float>(0.5 - 0.5 * std::cos(2.0 * kPi * static_cast<double>(n) / static_cast<double>(kWinLength - 1)));
        }

        // Matches _build_mel_filterbank() in src/common/audio_features.py
        const double mel_min = hz_to_mel(kFMin);
        const double mel_max = hz_to_mel(kFMax);
        double hz_pts[kNMels + 2];
        for (int i = 0; i < kNMels + 2; ++i) {
            const double t = static_cast<double>(i) / static_cast<double>(kNMels + 1);
            hz_pts[i] = mel_to_hz(mel_min + (mel_max - mel_min) * t);
        }

        double fft_freqs[kNBins];
        for (int k = 0; k < kNBins; ++k) {
            fft_freqs[k] = (static_cast<double>(kSampleRate) * 0.5) * static_cast<double>(k) / static_cast<double>(kNBins - 1);
        }

        for (int m = 0; m < kNMels; ++m) {
            const double f_left = hz_pts[m];
            const double f_center = hz_pts[m + 1];
            const double f_right = hz_pts[m + 2];
            const double enorm = 2.0 / std::max(1e-8, f_right - f_left);
            for (int k = 0; k < kNBins; ++k) {
                const double f = fft_freqs[k];
                const double up = (f_center > f_left) ? (f - f_left) / (f_center - f_left) : 0.0;
                const double down = (f_right > f_center) ? (f_right - f) / (f_right - f_center) : 0.0;
                const double w = std::max(0.0, std::min(up, down));
                mel_fb[m * kNBins + k] = static_cast<float>(w * enorm);
            }
        }

        // Precompute 512-pt radix-2 FFT bit-reversal & twiddle factors
        constexpr int kLogN = 9;  // 2^9 = 512
        for (int i = 0; i < kNFft; ++i) {
            int r = 0;
            int x = i;
            for (int b = 0; b < kLogN; ++b) {
                r = (r << 1) | (x & 1);
                x >>= 1;
            }
            bitrev[i] = r;
        }
        for (int k = 0; k < kNFft / 2; ++k) {
            const double ang = -2.0 * kPi * static_cast<double>(k) / static_cast<double>(kNFft);
            twiddle_re[k] = static_cast<float>(std::cos(ang));
            twiddle_im[k] = static_cast<float>(std::sin(ang));
        }
    }
};

const MelTables& get_tables() {
    static const MelTables t;
    return t;
}

void rfft_512_power(const float* time_buf, float* out_power) {
    const auto& tbl = get_tables();
    float re[kNFft];
    float im[kNFft];
    for (int i = 0; i < kNFft; ++i) {
        re[tbl.bitrev[i]] = time_buf[i];
        im[tbl.bitrev[i]] = 0.0f;
    }

    for (int size = 2; size <= kNFft; size <<= 1) {
        const int half = size >> 1;
        const int step = kNFft / size;
        for (int i = 0; i < kNFft; i += size) {
            for (int j = 0; j < half; ++j) {
                const int tw = j * step;
                const float wr = tbl.twiddle_re[tw];
                const float wi = tbl.twiddle_im[tw];
                const int u = i + j;
                const int v = u + half;
                const float tr = wr * re[v] - wi * im[v];
                const float ti = wr * im[v] + wi * re[v];
                re[v] = re[u] - tr;
                im[v] = im[u] - ti;
                re[u] += tr;
                im[u] += ti;
            }
        }
    }

    for (int k = 0; k < kNBins; ++k) {
        out_power[k] = re[k] * re[k] + im[k] * im[k];
    }
}

int reflect_index(int i, int n) {
    if (n <= 1) return 0;
    const int period = 2 * (n - 1);
    int m = i % period;
    if (m < 0) m += period;
    if (m >= n) m = period - m;
    return m;
}

}  // namespace

void pad_or_crop_window(const float* src, size_t src_len, float* dst, int target_len, bool center) {
    if (target_len <= 0) return;
    if (static_cast<int>(src_len) == target_len) {
        std::memcpy(dst, src, static_cast<size_t>(target_len) * sizeof(float));
        return;
    }
    if (static_cast<int>(src_len) > target_len) {
        const size_t start = center ? (src_len - static_cast<size_t>(target_len)) / 2 : 0;
        std::memcpy(dst, src + start, static_cast<size_t>(target_len) * sizeof(float));
        return;
    }
    std::memset(dst, 0, static_cast<size_t>(target_len) * sizeof(float));
    if (src_len > 0) {
        const int pad_left = center ? (target_len - static_cast<int>(src_len)) / 2 : 0;
        std::memcpy(dst + pad_left, src, src_len * sizeof(float));
    }
}

void compute_log_mel(const float* audio_16k, int len, float* out_mel, bool cmvn) {
    const auto& tbl = get_tables();
    constexpr int kPad = kNFft / 2;  // 256
    constexpr int kWinStart = (kNFft - kWinLength) / 2;  // 56

    const int padded_len = len + 2 * kPad;
    std::vector<float> padded(static_cast<size_t>(padded_len), 0.0f);
    if (len <= kPad) {
        if (len > 0) {
            std::memcpy(padded.data() + kPad, audio_16k, static_cast<size_t>(len) * sizeof(float));
        }
    } else {
        for (int i = 0; i < padded_len; ++i) {
            padded[static_cast<size_t>(i)] = audio_16k[reflect_index(i - kPad, len)];
        }
    }

    int n_frames = 1 + (padded_len - kNFft) / kHopLength;
    if (n_frames <= 0) {
        padded.assign(static_cast<size_t>(len + kPad + kNFft), 0.0f);
        if (len > 0) {
            std::memcpy(padded.data() + kPad, audio_16k, static_cast<size_t>(len) * sizeof(float));
        }
        n_frames = 1 + (static_cast<int>(padded.size()) - kNFft) / kHopLength;
    }
    const int out_frames = std::min(n_frames, kTargetFrames);

    float win_buf[kNFft];
    float power[kNBins];
    double sum = 0.0;

    for (int t = 0; t < out_frames; ++t) {
        std::memset(win_buf, 0, sizeof(win_buf));
        const int base = t * kHopLength + kWinStart;
        for (int i = 0; i < kWinLength; ++i) {
            win_buf[kWinStart + i] = padded[static_cast<size_t>(base + i)] * tbl.hann[i];
        }
        rfft_512_power(win_buf, power);

        for (int m = 0; m < kNMels; ++m) {
            const float* fb_row = &tbl.mel_fb[m * kNBins];
            float acc = 0.0f;
            for (int k = 0; k < kNBins; ++k) {
                acc += fb_row[k] * power[k];
            }
            const float lm = std::log(std::max(acc, 1e-10f));
            out_mel[m * out_frames + t] = lm;
            sum += static_cast<double>(lm);
        }
    }

    if (cmvn && out_frames > 0) {
        const size_t total = static_cast<size_t>(kNMels) * static_cast<size_t>(out_frames);
        const double mean = sum / static_cast<double>(total);
        double var_sum = 0.0;
        for (size_t i = 0; i < total; ++i) {
            const double d = static_cast<double>(out_mel[i]) - mean;
            var_sum += d * d;
        }
        const double std_val = std::sqrt(var_sum / static_cast<double>(total));
        const float fmean = static_cast<float>(mean);
        if (std_val > 1e-5) {
            const float inv_std = static_cast<float>(1.0 / std_val);
            for (size_t i = 0; i < total; ++i) {
                out_mel[i] = (out_mel[i] - fmean) * inv_std;
            }
        } else {
            for (size_t i = 0; i < total; ++i) {
                out_mel[i] = out_mel[i] - fmean;
            }
        }
    }
}

float compute_rms(const float* audio_16k, int len) {
    if (len <= 0) return 0.0f;
    double acc = 0.0;
    for (int i = 0; i < len; ++i) {
        const double s = static_cast<double>(audio_16k[i]);
        acc += s * s;
    }
    return static_cast<float>(std::sqrt(acc / static_cast<double>(len)));
}

float compute_active_rms(const float* audio_16k, int len, int frame_len) {
    if (len <= 0) return 0.0f;
    if (len < frame_len) return compute_rms(audio_16k, len);
    const int n_frames = len / frame_len;
    std::vector<float> frame_rms(static_cast<size_t>(n_frames), 0.0f);
    for (int f = 0; f < n_frames; ++f) {
        frame_rms[static_cast<size_t>(f)] = compute_rms(audio_16k + f * frame_len, frame_len);
    }
    const int k = std::max(1, static_cast<int>(std::ceil(static_cast<double>(n_frames) * 0.25)));
    std::nth_element(frame_rms.begin(), frame_rms.end() - k, frame_rms.end());
    double acc = 0.0;
    for (int i = n_frames - k; i < n_frames; ++i) {
        const double r = static_cast<double>(frame_rms[static_cast<size_t>(i)]);
        acc += r * r;
    }
    return static_cast<float>(std::sqrt(acc / static_cast<double>(k)));
}

StreamingResampler::StreamingResampler(int src_sr, int dst_sr) {
    reset(src_sr, dst_sr);
}

void StreamingResampler::reset(int src_sr, int dst_sr) {
    src_sr_ = std::max(1000, src_sr);
    dst_sr_ = std::max(1000, dst_sr);
    history_.clear();
    phases_.clear();
    out_phase_ = 0;
    input_pos_ = 0;
    total_in_ = 0;
    total_out_ = 0;
    frac_pos_ = 0.0;
    started_ = false;

    if (src_sr_ == dst_sr_) {
        bypass_ = true;
        use_poly_ = false;
        up_ = 1;
        down_ = 1;
        return;
    }
    bypass_ = false;

    const int g = std::gcd(src_sr_, dst_sr_);
    up_ = dst_sr_ / g;
    down_ = src_sr_ / g;

    // Exact SciPy resample_poly Kaiser FIR design for common ratios (up <= 512, down <= 512)
    if (up_ <= 512 && down_ <= 512) {
        use_poly_ = true;
        const int max_rate = std::max(up_, down_);
        const double fc = 1.0 / static_cast<double>(max_rate);
        half_len_ = 10 * max_rate;
        const int n_taps = 2 * half_len_ + 1;
        const double beta = 5.0;
        const double i0_beta = bessel_i0(beta);

        std::vector<double> h(static_cast<size_t>(n_taps), 0.0);
        double h_sum = 0.0;
        for (int i = 0; i < n_taps; ++i) {
            const double t = static_cast<double>(i - half_len_);
            const double u = (2.0 * static_cast<double>(i) / static_cast<double>(n_taps - 1)) - 1.0;
            const double win = bessel_i0(beta * std::sqrt(std::max(0.0, 1.0 - u * u))) / i0_beta;
            h[static_cast<size_t>(i)] = fc * sinc(fc * t) * win;
            h_sum += h[static_cast<size_t>(i)];
        }
        // Unity DC gain scaled by up_ (matches scipy.signal.resample_poly gain=up)
        const double scale = (h_sum > 1e-12) ? (static_cast<double>(up_) / h_sum) : static_cast<double>(up_);
        for (double& v : h) v *= scale;

        // Decompose into polyphase branches for zero-overhead streaming convolution
        taps_per_phase_ = (n_taps + up_ - 1) / up_;
        phases_.assign(static_cast<size_t>(up_), std::vector<float>(static_cast<size_t>(taps_per_phase_), 0.0f));
        for (int k = 0; k < n_taps; ++k) {
            const int p = k % up_;
            const int j = k / up_;
            phases_[static_cast<size_t>(p)][static_cast<size_t>(j)] = static_cast<float>(h[static_cast<size_t>(k)]);
        }
        group_delay_ = half_len_;
        // Pre-pad left history with zeros matching convolution causal start aligned to group_delay_
        history_.assign(static_cast<size_t>(taps_per_phase_), 0.0f);
        out_phase_ = 0;
        input_pos_ = 0;
        started_ = true;
    } else {
        use_poly_ = false;
        step_ = static_cast<double>(src_sr_) / static_cast<double>(dst_sr_);
    }
}

void StreamingResampler::process(const float* in_mono, size_t in_len, std::vector<float>& out) {
    if (in_len == 0) return;
    if (bypass_) {
        out.insert(out.end(), in_mono, in_mono + in_len);
        return;
    }
    if (!use_poly_) {
        const size_t old_sz = history_.size();
        history_.resize(old_sz + in_len);
        std::memcpy(history_.data() + old_sz, in_mono, in_len * sizeof(float));
        while (frac_pos_ + 1.0 < static_cast<double>(history_.size())) {
            const size_t idx = static_cast<size_t>(frac_pos_);
            const double f = frac_pos_ - static_cast<double>(idx);
            const float s = static_cast<float>((1.0 - f) * history_[idx] + f * history_[idx + 1]);
            out.push_back(s);
            frac_pos_ += step_;
        }
        const size_t drop = static_cast<size_t>(frac_pos_);
        if (drop > 0 && drop <= history_.size()) {
            history_.erase(history_.begin(), history_.begin() + static_cast<ptrdiff_t>(drop));
            frac_pos_ -= static_cast<double>(drop);
        }
        return;
    }

    const size_t old_sz = history_.size();
    history_.resize(old_sz + in_len);
    std::memcpy(history_.data() + old_sz, in_mono, in_len * sizeof(float));
    total_in_ += static_cast<int64_t>(in_len);

    // Upsampled output index m = k * down_ + group_delay_ corresponds to:
    // phase p = m % up_, input anchor n = m / up_
    // Needs history indices [n - taps_per_phase_ + 1 .. n] (shifted by left padding taps_per_phase_ - 1).
    const int64_t avail_n = static_cast<int64_t>(history_.size()) - 1;
    while (true) {
        const int64_t m = out_phase_ + group_delay_;
        const int64_t n_in = m / up_;
        const int p = static_cast<int>(m % up_);
        const int64_t hist_idx = n_in - input_pos_ + (taps_per_phase_ - 1);
        if (hist_idx > avail_n) break;
        if (hist_idx >= taps_per_phase_ - 1) {
            const float* coef = phases_[static_cast<size_t>(p)].data();
            const float* src = history_.data() + hist_idx;
            float acc = 0.0f;
            for (int j = 0; j < taps_per_phase_; ++j) {
                acc += coef[j] * src[-j];
            }
            out.push_back(acc);
            ++total_out_;
        }
        out_phase_ += down_;
    }

    // Drop consumed history samples while keeping (taps_per_phase_ - 1) lookback taps
    const int64_t next_n_in = (out_phase_ + group_delay_) / up_;
    const int64_t drop = next_n_in - input_pos_;
    if (drop > 0 && drop < static_cast<int64_t>(history_.size())) {
        history_.erase(history_.begin(), history_.begin() + static_cast<ptrdiff_t>(drop));
        input_pos_ += drop;
    }
}

void StreamingResampler::flush(std::vector<float>& out) {
    if (bypass_ || !use_poly_) return;
    // Exact scipy.signal.resample_poly output length = ceil(total_in * up_ / down_)
    const int64_t expected_out = (total_in_ * static_cast<int64_t>(up_) + down_ - 1) / down_;
    const int64_t saved_in = total_in_;
    const size_t pad_in = static_cast<size_t>(group_delay_ / up_) + static_cast<size_t>(taps_per_phase_) + 8;
    std::vector<float> zeros(pad_in, 0.0f);
    const size_t start_sz = out.size();
    process(zeros.data(), zeros.size(), out);
    total_in_ = saved_in;
    const int64_t need_more = expected_out - (total_out_ - static_cast<int64_t>(out.size() - start_sz));
    if (need_more >= 0 && start_sz + static_cast<size_t>(need_more) < out.size()) {
        out.resize(start_sz + static_cast<size_t>(need_more));
        total_out_ = expected_out;
    }
}

}  // namespace eft
