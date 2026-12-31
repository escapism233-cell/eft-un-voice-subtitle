#pragma once

#include <string>
#include <vector>

namespace eft {

// Reads RIFF/WAVE (PCM 16/24/32-bit or IEEE float 32-bit), downmixes to mono, and optionally resamples to 16 kHz.
bool load_wav_mono(const std::wstring& path, std::vector<float>& out_mono, int& out_sr, bool resample_16k, std::string& err);

}  // namespace eft
