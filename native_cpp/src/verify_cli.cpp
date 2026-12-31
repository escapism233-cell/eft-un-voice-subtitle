#include "audio_features.h"
#include "config.h"
#include "json_lite.h"
#include "onnx_engine.h"
#include "trigger_guard.h"
#include "wav_reader.h"

#include <windows.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using namespace eft;

static int cmd_verify_mel(const std::wstring& bin_in, const std::wstring& bin_out) {
    HANDLE hf = CreateFileW(bin_in.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (hf == INVALID_HANDLE_VALUE) {
        std::fprintf(stderr, "Cannot open input bin\n");
        return 1;
    }
    LARGE_INTEGER li{};
    GetFileSizeEx(hf, &li);
    std::vector<float> all(static_cast<size_t>(li.QuadPart) / sizeof(float), 0.0f);
    DWORD got = 0;
    ReadFile(hf, all.data(), static_cast<DWORD>(all.size() * sizeof(float)), &got, nullptr);
    CloseHandle(hf);

    const size_t n_cases = all.size() / kWindowSamples;
    std::vector<float> out;
    out.reserve(n_cases * (kNMels * kTargetFrames + 2));
    std::vector<float> mel(kNMels * kTargetFrames, 0.0f);

    for (size_t c = 0; c < n_cases; ++c) {
        const float* sig = all.data() + c * kWindowSamples;
        compute_log_mel(sig, kWindowSamples, mel.data(), true);
        const float rms = compute_rms(sig, kWindowSamples);
        const float arms = compute_active_rms(sig, kWindowSamples, 1600);
        out.push_back(rms);
        out.push_back(arms);
        out.insert(out.end(), mel.begin(), mel.end());
    }

    HANDLE ho = CreateFileW(bin_out.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (ho == INVALID_HANDLE_VALUE) return 1;
    DWORD written = 0;
    WriteFile(ho, out.data(), static_cast<DWORD>(out.size() * sizeof(float)), &written, nullptr);
    CloseHandle(ho);
    std::printf("Wrote %zu mel cases (%zu floats)\n", n_cases, out.size());
    return 0;
}

static int cmd_verify_clips(const std::wstring& dist_dir, const std::vector<std::wstring>& wavs) {
    OnnxVoiceEngine engine;
    std::string err;
    if (!engine.init(dist_dir, dist_dir + L"\\models\\eft_voice_cls.onnx", dist_dir + L"\\models\\labels.json", 2, err)) {
        std::fprintf(stderr, "Engine init failed: %s\n", err.c_str());
        return 1;
    }
    for (const auto& wp : wavs) {
        std::vector<float> audio;
        int sr = 0;
        if (!load_wav_mono(wp, audio, sr, true, err)) {
            std::fprintf(stderr, "WAV load failed: %s\n", err.c_str());
            return 1;
        }
        InferenceResult res;
        if (!engine.predict_window(audio.data(), audio.size(), res, err)) {
            std::fprintf(stderr, "Predict failed: %s\n", err.c_str());
            return 1;
        }
        std::printf(
            "{\"wav\":\"%s\",\"label_key\":\"%s\",\"top1\":%.6f,\"top2\":%.6f,\"bg\":%.6f,\"infer_ms\":%.3f,\"zh_text\":\"%s\"}\n",
            json_escape(wide_to_utf8(wp)).c_str(),
            json_escape(res.label_key).c_str(),
            res.top1_prob, res.top2_prob, res.bg_prob, res.infer_ms,
            json_escape(res.zh_text).c_str());
    }
    return 0;
}

static int cmd_replay(const std::wstring& dist_dir, const std::wstring& wav_path) {
    AppConfig cfg = load_config(dist_dir + L"\\config\\overlay_config.json");
    OnnxVoiceEngine engine;
    std::string err;
    if (!engine.init(dist_dir, dist_dir + L"\\models\\eft_voice_cls.onnx", dist_dir + L"\\models\\labels.json", 2, err)) {
        std::fprintf(stderr, "Engine init failed: %s\n", err.c_str());
        return 1;
    }
    std::vector<float> audio;
    int sr = 0;
    if (!load_wav_mono(wav_path, audio, sr, true, err)) {
        std::fprintf(stderr, "WAV load failed: %s\n", err.c_str());
        return 1;
    }

    const int hop = std::max(160, static_cast<int>(kSampleRate * cfg.hop_sec));
    std::vector<size_t> positions;
    if (audio.size() <= static_cast<size_t>(kWindowSamples)) {
        positions.push_back(0);
    } else {
        for (size_t p = 0; p + kWindowSamples <= audio.size(); p += static_cast<size_t>(hop)) {
            positions.push_back(p);
        }
        const size_t tail = audio.size() - kWindowSamples;
        if (positions.back() != tail) positions.push_back(tail);
    }

    TriggerGuard guard(cfg);
    double sum_ms = 0.0;
    int triggers = 0;
    for (size_t pos : positions) {
        const size_t win_len = std::min(static_cast<size_t>(kWindowSamples), audio.size() - pos);
        const double t_sec = static_cast<double>(pos + win_len) / static_cast<double>(kSampleRate);
        InferenceResult res;
        if (!engine.predict_window(audio.data() + pos, win_len, res, err)) {
            std::fprintf(stderr, "Predict failed: %s\n", err.c_str());
            return 1;
        }
        sum_ms += res.infer_ms;
        if (guard.update(res, t_sec)) {
            ++triggers;
            std::printf(
                "{\"time_sec\":%.2f,\"label_key\":\"%s\",\"prob\":%.4f,\"bg_prob\":%.4f,\"infer_ms\":%.2f,\"zh_text\":\"%s\"}\n",
                t_sec, json_escape(res.label_key).c_str(), res.top1_prob, res.bg_prob, res.infer_ms,
                json_escape(res.zh_text).c_str());
        }
    }
    std::printf("REPLAY_SUMMARY={\"windows\":%zu,\"mean_infer_ms\":%.3f,\"trigger_count\":%d}\n",
                positions.size(), sum_ms / std::max<size_t>(1, positions.size()), triggers);
    return 0;
}

static int cmd_verify_resample(const std::wstring& dist_dir, const std::wstring& wav_path) {
    OnnxVoiceEngine engine;
    std::string err;
    if (!engine.init(dist_dir, dist_dir + L"\\models\\eft_voice_cls.onnx", dist_dir + L"\\models\\labels.json", 2, err)) {
        std::fprintf(stderr, "Engine init failed: %s\n", err.c_str());
        return 1;
    }
    std::vector<float> audio16;
    int sr = 0;
    if (!load_wav_mono(wav_path, audio16, sr, true, err)) {
        std::fprintf(stderr, "WAV load failed: %s\n", err.c_str());
        return 1;
    }
    // Synthesize 48 kHz and 44.1 kHz versions via streaming resampler and feed randomized packet sizes
    for (int test_sr : {48000, 44100}) {
        StreamingResampler up(kSampleRate, test_sr);
        std::vector<float> hi;
        up.process(audio16.data(), audio16.size(), hi);
        up.flush(hi);

        StreamingResampler dn_chunk(test_sr, kSampleRate);
        std::vector<float> back;
        size_t pos = 0;
        size_t step_seed = 17;
        while (pos < hi.size()) {
            step_seed = (step_seed * 1103515245 + 12345) & 0x7fffffff;
            const size_t pkt = 160 + (step_seed % 800);
            const size_t n = std::min(pkt, hi.size() - pos);
            dn_chunk.process(hi.data() + pos, n, back);
            pos += n;
        }
        dn_chunk.flush(back);

        InferenceResult r_ref, r_rt;
        engine.predict_window(audio16.data(), audio16.size(), r_ref, err);
        engine.predict_window(back.data(), back.size(), r_rt, err);
        std::printf("RESAMPLE_%d: ref=%s(%.4f) vs chunked=%s(%.4f) len_ref=%zu len_back=%zu\n",
                    test_sr, r_ref.label_key.c_str(), r_ref.top1_prob,
                    r_rt.label_key.c_str(), r_rt.top1_prob, audio16.size(), back.size());
    }
    return 0;
}

int wmain(int argc, wchar_t** argv) {
    SetConsoleOutputCP(CP_UTF8);
    if (argc < 2) {
        std::fprintf(stderr, "Usage: eft_voice_verify --verify-mel IN OUT | --verify-clips DIST WAV... | --replay DIST WAV | --verify-resample DIST WAV\n");
        return 1;
    }
    const std::wstring mode = argv[1];
    if (mode == L"--verify-mel" && argc >= 4) {
        return cmd_verify_mel(argv[2], argv[3]);
    }
    if (mode == L"--verify-clips" && argc >= 4) {
        std::vector<std::wstring> wavs;
        for (int i = 3; i < argc; ++i) wavs.push_back(argv[i]);
        return cmd_verify_clips(argv[2], wavs);
    }
    if (mode == L"--replay" && argc >= 4) {
        return cmd_replay(argv[2], argv[3]);
    }
    if (mode == L"--verify-resample" && argc >= 4) {
        return cmd_verify_resample(argv[2], argv[3]);
    }
    std::fprintf(stderr, "Invalid arguments\n");
    return 1;
}
