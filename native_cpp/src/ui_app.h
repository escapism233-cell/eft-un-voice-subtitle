#pragma once

#include "config.h"

namespace eft {

// Runs the native Win32 dual-mode application (default SAFE window + web server, optional click-through overlay).
int run_gui_app(AppConfig& cfg, const std::wstring& cfg_path, const std::wstring& exe_dir);

// Headless startup verification (--self-test): validates ONNX+labels SHA-256, WASAPI devices, and HTTP 200.
int run_self_test(const AppConfig& cfg, const std::wstring& exe_dir, const std::wstring& out_json_path);

}  // namespace eft
