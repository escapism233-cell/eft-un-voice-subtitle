#include "wav_reader.h"

#include "audio_features.h"

#include <windows.h>

#include <cstdint>
#include <cstring>

namespace eft {

namespace {

uint16_t read_u16(const uint8_t* p) {
    uint16_t v = 0;
    std::memcpy(&v, p, 2);
    return v;
}

uint32_t read_u32(const uint8_t* p) {
    uint32_t v = 0;
    std::memcpy(&v, p, 4);
    return v;
}

}  // namespace

bool load_wav_mono(const std::wstring& path, std::vector<float>& out_mono, int& out_sr, bool resample_16k, std::string& err) {
    HANDLE hFile = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (hFile == INVALID_HANDLE_VALUE) {
        err = "Cannot open WAV file";
        return false;
    }
    LARGE_INTEGER li{};
    if (!GetFileSizeEx(hFile, &li) || li.QuadPart < 44 || li.QuadPart > 512LL * 1024 * 1024) {
        CloseHandle(hFile);
        err = "Invalid WAV file size";
        return false;
    }
    std::vector<uint8_t> buf(static_cast<size_t>(li.QuadPart));
    DWORD got = 0;
    const BOOL ok = ReadFile(hFile, buf.data(), static_cast<DWORD>(buf.size()), &got, nullptr);
    CloseHandle(hFile);
    if (!ok || got != buf.size()) {
        err = "Failed to read WAV file";
        return false;
    }

    if (std::memcmp(buf.data(), "RIFF", 4) != 0 || std::memcmp(buf.data() + 8, "WAVE", 4) != 0) {
        err = "Not a RIFF/WAVE file";
        return false;
    }

    uint16_t audio_fmt = 0;
    uint16_t num_ch = 0;
    uint32_t sample_rate = 0;
    uint16_t bits_per_sample = 0;
    const uint8_t* data_ptr = nullptr;
    uint32_t data_size = 0;

    size_t pos = 12;
    while (pos + 8 <= buf.size()) {
        const uint8_t* ch_id = buf.data() + pos;
        const uint32_t ch_sz = read_u32(buf.data() + pos + 4);
        pos += 8;
        if (pos + ch_sz > buf.size()) break;
        if (std::memcmp(ch_id, "fmt ", 4) == 0 && ch_sz >= 16) {
            audio_fmt = read_u16(buf.data() + pos);
            num_ch = read_u16(buf.data() + pos + 2);
            sample_rate = read_u32(buf.data() + pos + 4);
            bits_per_sample = read_u16(buf.data() + pos + 14);
            if (audio_fmt == 0xFFFE && ch_sz >= 40) {
                audio_fmt = read_u16(buf.data() + pos + 24);
            }
        } else if (std::memcmp(ch_id, "data", 4) == 0) {
            data_ptr = buf.data() + pos;
            data_size = ch_sz;
        }
        pos += ch_sz + (ch_sz & 1);
    }

    if (!data_ptr || num_ch == 0 || sample_rate == 0 || (audio_fmt != 1 && audio_fmt != 3)) {
        err = "Unsupported WAV format (expected PCM or IEEE float)";
        return false;
    }
    const size_t bytes_per_sample = bits_per_sample / 8;
    if (bytes_per_sample == 0) {
        err = "Invalid bits_per_sample";
        return false;
    }
    const size_t frame_bytes = bytes_per_sample * num_ch;
    const size_t n_frames = data_size / frame_bytes;
    std::vector<float> mono(n_frames, 0.0f);
    const float inv_ch = 1.0f / static_cast<float>(num_ch);

    for (size_t i = 0; i < n_frames; ++i) {
        const uint8_t* frame = data_ptr + i * frame_bytes;
        float sum = 0.0f;
        for (uint16_t c = 0; c < num_ch; ++c) {
            const uint8_t* sp = frame + c * bytes_per_sample;
            float v = 0.0f;
            if (audio_fmt == 3 && bits_per_sample == 32) {
                std::memcpy(&v, sp, 4);
            } else if (audio_fmt == 1 && bits_per_sample == 16) {
                int16_t s = 0;
                std::memcpy(&s, sp, 2);
                v = static_cast<float>(s) / 32768.0f;
            } else if (audio_fmt == 1 && bits_per_sample == 24) {
                int32_t s = (static_cast<int32_t>(sp[0]) | (static_cast<int32_t>(sp[1]) << 8) |
                             (static_cast<int32_t>(sp[2]) << 16));
                if (s & 0x800000) s |= ~0xFFFFFF;
                v = static_cast<float>(s) / 8388608.0f;
            } else if (audio_fmt == 1 && bits_per_sample == 32) {
                int32_t s = 0;
                std::memcpy(&s, sp, 4);
                v = static_cast<float>(static_cast<double>(s) / 2147483648.0);
            } else {
                err = "Unsupported WAV bit depth";
                return false;
            }
            sum += v;
        }
        mono[i] = sum * inv_ch;
    }

    if (resample_16k && static_cast<int>(sample_rate) != kSampleRate) {
        StreamingResampler rs(static_cast<int>(sample_rate), kSampleRate);
        out_mono.clear();
        out_mono.reserve(static_cast<size_t>(static_cast<double>(n_frames) * kSampleRate / sample_rate) + 64);
        rs.process(mono.data(), mono.size(), out_mono);
        rs.flush(out_mono);
        out_sr = kSampleRate;
    } else {
        out_mono = std::move(mono);
        out_sr = static_cast<int>(sample_rate);
    }
    return true;
}

}  // namespace eft
