#include "config.h"
#include "ui_app.h"

#include <windows.h>
#include <shellapi.h>

#include <cstdlib>
#include <string>

int WINAPI wWinMain(HINSTANCE, HINSTANCE, PWSTR, int) {
    int argc = 0;
    LPWSTR* argv = CommandLineToArgvW(GetCommandLineW(), &argc);

    const std::wstring exe_dir = eft::get_exe_dir();
    const std::wstring cfg_path = exe_dir + L"\\config\\overlay_config.json";
    eft::AppConfig cfg = eft::load_config(cfg_path);

    bool self_test = false;
    std::wstring out_path;

    for (int i = 1; i < argc; ++i) {
        std::wstring a = argv[i];
        if (a == L"--overlay") {
            cfg.overlay_enabled = true;
        } else if (a == L"--safe" || a == L"--no-overlay") {
            cfg.overlay_enabled = false;
        } else if (a == L"--lan") {
            cfg.allow_lan = true;
        } else if (a == L"--port" && i + 1 < argc) {
            cfg.web_port = _wtoi(argv[++i]);
        } else if (a == L"--self-test") {
            self_test = true;
        } else if (a == L"--out" && i + 1 < argc) {
            out_path = argv[++i];
        }
    }
    if (argv) LocalFree(argv);

    if (self_test) {
        return eft::run_self_test(cfg, exe_dir, out_path);
    }
    return eft::run_gui_app(cfg, cfg_path, exe_dir);
}
