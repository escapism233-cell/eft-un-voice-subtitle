#include "config.h"

#include "json_lite.h"

#include <windows.h>

#include <algorithm>
#include <cstdio>

namespace eft {

std::wstring get_exe_dir() {
    wchar_t buf[MAX_PATH]{};
    DWORD n = GetModuleFileNameW(nullptr, buf, MAX_PATH);
    std::wstring path(buf, n);
    const size_t slash = path.find_last_of(L"\\/");
    if (slash != std::wstring::npos) {
        return path.substr(0, slash);
    }
    return L".";
}

std::wstring utf8_to_wide(const std::string& s) {
    if (s.empty()) return L"";
    int len = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(), static_cast<int>(s.size()), nullptr, 0);
    if (len <= 0) {
        len = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
        if (len <= 0) return L"";
        std::wstring ws(static_cast<size_t>(len), L'\0');
        MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), ws.data(), len);
        return ws;
    }
    std::wstring ws(static_cast<size_t>(len), L'\0');
    MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(), static_cast<int>(s.size()), ws.data(), len);
    return ws;
}

std::string wide_to_utf8(const std::wstring& ws) {
    if (ws.empty()) return "";
    const int len = WideCharToMultiByte(CP_UTF8, 0, ws.data(), static_cast<int>(ws.size()), nullptr, 0, nullptr, nullptr);
    if (len <= 0) return "";
    std::string s(static_cast<size_t>(len), '\0');
    WideCharToMultiByte(CP_UTF8, 0, ws.data(), static_cast<int>(ws.size()), s.data(), len, nullptr, nullptr);
    return s;
}

void apply_sensitivity_preset(AppConfig& cfg, const std::string& preset) {
    if (preset == "standard") {
        cfg.sensitivity = "standard";
        cfg.conf_threshold = 0.85;
        cfg.short_clip_conf_threshold = 0.90;
        cfg.bg_max_prob = 0.25;
        cfg.energy_threshold = 0.0015;
        cfg.energy_threshold_max = 0.0060;
        cfg.adaptive_floor_margin = 1.35;
        cfg.fast_path_conf = 0.96;
        cfg.min_hits = 2;
        cfg.short_clip_min_hits = 2;
    } else if (preset == "ultra") {
        cfg.sensitivity = "ultra";
        cfg.conf_threshold = 0.65;
        cfg.short_clip_conf_threshold = 0.75;
        cfg.bg_max_prob = 0.32;
        cfg.energy_threshold = 0.0003;
        cfg.energy_threshold_max = 0.0012;
        cfg.adaptive_floor_margin = 1.10;
        cfg.fast_path_conf = 0.88;
        cfg.min_hits = 2;
        cfg.short_clip_min_hits = 2;
    } else {
        cfg.sensitivity = "distant";
        cfg.conf_threshold = 0.72;
        cfg.short_clip_conf_threshold = 0.80;
        cfg.bg_max_prob = 0.30;
        cfg.energy_threshold = 0.0005;
        cfg.energy_threshold_max = 0.0018;
        cfg.adaptive_floor_margin = 1.15;
        cfg.fast_path_conf = 0.92;
        cfg.min_hits = 2;
        cfg.short_clip_min_hits = 2;
    }
}

AppConfig load_config(const std::wstring& path) {
    AppConfig cfg;
    HANDLE hFile = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (hFile == INVALID_HANDLE_VALUE) return cfg;
    LARGE_INTEGER li{};
    if (!GetFileSizeEx(hFile, &li) || li.QuadPart <= 0 || li.QuadPart > 1024 * 1024) {
        CloseHandle(hFile);
        return cfg;
    }
    std::string raw(static_cast<size_t>(li.QuadPart), '\0');
    DWORD got = 0;
    const BOOL ok = ReadFile(hFile, raw.data(), static_cast<DWORD>(raw.size()), &got, nullptr);
    CloseHandle(hFile);
    if (!ok || got != raw.size()) return cfg;

    JsonValue root;
    std::string err;
    if (!parse_json(raw, root, err) || !root.is_object()) return cfg;

    const std::string sens = root.get_string("sensitivity", cfg.sensitivity);
    apply_sensitivity_preset(cfg, sens);

    cfg.x = static_cast<int>(root.get_number("x", cfg.x));
    cfg.y = static_cast<int>(root.get_number("y", cfg.y));
    cfg.width = std::clamp(static_cast<int>(root.get_number("width", cfg.width)), 420, 1920);
    cfg.font_size = std::clamp(static_cast<int>(root.get_number("font_size", cfg.font_size)), 10, 42);
    cfg.border_size = std::clamp(static_cast<int>(root.get_number("border_size", cfg.border_size)), 0, 12);
    cfg.hop_sec = std::max(0.05, root.get_number("hop_sec", cfg.hop_sec));
    cfg.energy_threshold = std::max(0.0, root.get_number("energy_threshold", cfg.energy_threshold));
    cfg.adaptive_energy_gate = root.get_bool("adaptive_energy_gate", cfg.adaptive_energy_gate);
    cfg.adaptive_floor_margin = std::max(1.0, root.get_number("adaptive_floor_margin", cfg.adaptive_floor_margin));
    cfg.energy_threshold_max = std::max(cfg.energy_threshold, root.get_number("energy_threshold_max", cfg.energy_threshold_max));
    cfg.stale_timeout_sec = std::max(0.2, root.get_number("stale_timeout_sec", cfg.stale_timeout_sec));
    cfg.conf_threshold = std::clamp(root.get_number("conf_threshold", cfg.conf_threshold), 0.1, 0.999);
    cfg.bg_max_prob = std::clamp(root.get_number("bg_max_prob", cfg.bg_max_prob), 0.01, 1.0);
    cfg.min_hits = std::max(1, static_cast<int>(root.get_number("min_hits", cfg.min_hits)));
    cfg.fast_path_conf = std::clamp(root.get_number("fast_path_conf", cfg.fast_path_conf), 0.5, 1.0);
    cfg.short_clip_sec = std::max(0.0, root.get_number("short_clip_sec", cfg.short_clip_sec));
    cfg.short_clip_conf_threshold = std::clamp(root.get_number("short_clip_conf_threshold", cfg.short_clip_conf_threshold), 0.1, 0.999);
    cfg.short_clip_min_hits = std::max(1, static_cast<int>(root.get_number("short_clip_min_hits", cfg.short_clip_min_hits)));
    if (const auto* v = root.get("short_clip_fast_path_conf")) {
        if (v->is_number()) cfg.short_clip_fast_path_conf = v->num_val;
        else cfg.short_clip_fast_path_conf = std::nullopt;
    }
    cfg.cooldown_sec = std::max(0.0, root.get_number("cooldown_sec", cfg.cooldown_sec));
    cfg.display_sec = std::max(1.0, root.get_number("display_sec", cfg.display_sec));
    cfg.show_en = root.get_bool("show_en", cfg.show_en);
    cfg.overlay_enabled = root.get_bool("overlay_enabled", cfg.overlay_enabled);
    cfg.allow_lan = root.get_bool("allow_lan", cfg.allow_lan);
    cfg.web_port = std::clamp(static_cast<int>(root.get_number("web_port", cfg.web_port)), 1024, 65535);
    cfg.device_id = root.get_string("device_id", "");
    return cfg;
}

bool save_config(const std::wstring& path, const AppConfig& cfg) {
    const size_t slash = path.find_last_of(L"\\/");
    if (slash != std::wstring::npos) {
        CreateDirectoryW(path.substr(0, slash).c_str(), nullptr);
    }

    char buf[2048];
    const std::string sfp = cfg.short_clip_fast_path_conf.has_value()
                                ? std::to_string(*cfg.short_clip_fast_path_conf)
                                : "null";
    std::snprintf(
        buf, sizeof(buf),
        "{\n"
        "  \"x\": %d,\n"
        "  \"y\": %d,\n"
        "  \"width\": %d,\n"
        "  \"font_size\": %d,\n"
        "  \"border_size\": %d,\n"
        "  \"sensitivity\": \"%s\",\n"
        "  \"hop_sec\": %.3f,\n"
        "  \"energy_threshold\": %.6f,\n"
        "  \"adaptive_energy_gate\": %s,\n"
        "  \"adaptive_floor_margin\": %.3f,\n"
        "  \"energy_threshold_max\": %.6f,\n"
        "  \"stale_timeout_sec\": %.3f,\n"
        "  \"conf_threshold\": %.3f,\n"
        "  \"bg_max_prob\": %.3f,\n"
        "  \"min_hits\": %d,\n"
        "  \"fast_path_conf\": %.3f,\n"
        "  \"short_clip_sec\": %.3f,\n"
        "  \"short_clip_conf_threshold\": %.3f,\n"
        "  \"short_clip_min_hits\": %d,\n"
        "  \"short_clip_fast_path_conf\": %s,\n"
        "  \"cooldown_sec\": %.3f,\n"
        "  \"display_sec\": %.3f,\n"
        "  \"show_en\": %s,\n"
        "  \"overlay_enabled\": %s,\n"
        "  \"allow_lan\": %s,\n"
        "  \"web_port\": %d,\n"
        "  \"device_id\": \"%s\"\n"
        "}\n",
        cfg.x, cfg.y, cfg.width, cfg.font_size, cfg.border_size, json_escape(cfg.sensitivity).c_str(), cfg.hop_sec,
        cfg.energy_threshold, cfg.adaptive_energy_gate ? "true" : "false",
        cfg.adaptive_floor_margin, cfg.energy_threshold_max, cfg.stale_timeout_sec,
        cfg.conf_threshold, cfg.bg_max_prob, cfg.min_hits, cfg.fast_path_conf,
        cfg.short_clip_sec, cfg.short_clip_conf_threshold, cfg.short_clip_min_hits,
        sfp.c_str(), cfg.cooldown_sec, cfg.display_sec,
        cfg.show_en ? "true" : "false",
        cfg.overlay_enabled ? "true" : "false",
        cfg.allow_lan ? "true" : "false",
        cfg.web_port,
        json_escape(cfg.device_id).c_str());

    const std::wstring tmp_path = path + L".tmp";
    HANDLE hFile = CreateFileW(tmp_path.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (hFile == INVALID_HANDLE_VALUE) return false;
    DWORD written = 0;
    const DWORD len = static_cast<DWORD>(std::strlen(buf));
    const BOOL ok = WriteFile(hFile, buf, len, &written, nullptr);
    CloseHandle(hFile);
    if (!ok || written != len) {
        DeleteFileW(tmp_path.c_str());
        return false;
    }
    return MoveFileExW(tmp_path.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0;
}

}  // namespace eft
