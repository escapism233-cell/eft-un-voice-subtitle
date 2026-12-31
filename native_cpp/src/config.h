#pragma once

#include <optional>
#include <string>

namespace eft {

struct AppConfig {
    int x = 360;
    int y = 780;
    int width = 900;
    int font_size = 18;             // Subtitle font size in points (10..42)
    int border_size = 2;            // Card/overlay border width in pixels (0..12, 0=none)
    std::string sensitivity = "distant"; // "standard" | "distant" | "ultra"
    double hop_sec = 0.25;
    double energy_threshold = 0.0005;
    bool adaptive_energy_gate = true;
    double adaptive_floor_margin = 1.15;
    double energy_threshold_max = 0.0018;
    double stale_timeout_sec = 1.0;
    double conf_threshold = 0.72;
    double bg_max_prob = 0.30;
    int min_hits = 2;
    double fast_path_conf = 0.92;
    double short_clip_sec = 1.5;
    double short_clip_conf_threshold = 0.80;
    int short_clip_min_hits = 2;
    std::optional<double> short_clip_fast_path_conf = std::nullopt;
    double cooldown_sec = 5.0;
    double display_sec = 4.5;
    bool show_en = true;
    bool overlay_enabled = false;   // Default SAFE mode: non-topmost window + web subtitles
    bool allow_lan = false;         // Default loopback-only 127.0.0.1
    int web_port = 18765;
    std::string device_id;          // Empty = default render loopback endpoint
};

void apply_sensitivity_preset(AppConfig& cfg, const std::string& preset);
AppConfig load_config(const std::wstring& path);
bool save_config(const std::wstring& path, const AppConfig& cfg);
std::wstring get_exe_dir();
std::wstring utf8_to_wide(const std::string& s);
std::string wide_to_utf8(const std::wstring& ws);

}  // namespace eft
