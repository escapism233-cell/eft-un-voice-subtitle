#include "ui_app.h"

#include "json_lite.h"
#include "onnx_engine.h"
#include "trigger_guard.h"
#include "wasapi_loopback.h"
#include "web_server.h"

#include <windows.h>
#include <objidl.h>
#include <commctrl.h>
#include <gdiplus.h>
#include <shellapi.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace eft {

namespace {

constexpr UINT WM_APP_SUBTITLE = WM_APP + 101;
constexpr UINT WM_APP_STATUS = WM_APP + 102;
constexpr UINT_PTR kTimerHideOverlay = 1;

constexpr int IDC_DEVICE_COMBO = 1001;
constexpr int IDC_TOGGLE_OVERLAY = 1002;
constexpr int IDC_TOGGLE_DRAG = 1003;
constexpr int IDC_LAN_CHECK = 1004;
constexpr int IDC_OPEN_WEB = 1005;
constexpr int IDC_FONT_LBL = 1006;
constexpr int IDC_FONT_DEC = 1007;
constexpr int IDC_FONT_VAL = 1008;
constexpr int IDC_FONT_INC = 1009;
constexpr int IDC_BORDER_LBL = 1010;
constexpr int IDC_BORDER_DEC = 1011;
constexpr int IDC_BORDER_VAL = 1012;
constexpr int IDC_BORDER_INC = 1013;
constexpr int IDC_SHOW_EN_CHECK = 1014;
constexpr int IDC_PREVIEW_STYLE = 1015;
constexpr int IDC_SENS_LBL = 1016;
constexpr int IDC_SENS_COMBO = 1017;

int sensitivity_to_index(const std::string& s) {
    if (s == "standard") return 0;
    if (s == "ultra") return 2;
    return 1;  // distant (default)
}

const wchar_t* sensitivity_short_label(const std::string& s) {
    if (s == "standard") return L"标准";
    if (s == "ultra") return L"极敏";
    return L"远距增强";
}

int compute_overlay_height(const AppConfig& cfg) {
    const int badge_h = std::max(22, static_cast<int>(cfg.font_size * 1.35));
    const int zh_h = std::max(44, static_cast<int>(cfg.font_size * 3.0));
    const int en_h = cfg.show_en ? std::max(26, static_cast<int>(cfg.font_size * 1.65)) : 0;
    return std::clamp(badge_h + zh_h + en_h + cfg.border_size * 2 + 28, 120, 340);
}

struct HudColors {
    Gdiplus::Color accent;
    Gdiplus::Color zh_fg;
    const wchar_t* act_label;
};

HudColors resolve_hud_style(const std::string& priority, const std::string& action_type) {
    const wchar_t* act = L"背景";
    if (action_type == "prohibition") act = L"高危禁止";
    else if (action_type == "warning") act = L"警告";
    else if (action_type == "command") act = L"指令";
    else if (action_type == "status") act = L"状态";

    if (priority == "high" && action_type == "prohibition") {
        return {Gdiplus::Color(255, 255, 82, 82), Gdiplus::Color(255, 255, 235, 238), L"高危 · 高危禁止"};
    }
    if (priority == "high" && action_type == "warning") {
        return {Gdiplus::Color(255, 255, 112, 67), Gdiplus::Color(255, 255, 243, 224), L"高危 · 警告"};
    }
    if (priority == "high" && action_type == "command") {
        return {Gdiplus::Color(255, 255, 213, 79), Gdiplus::Color(255, 255, 253, 231), L"高危 · 指令"};
    }
    if (priority == "high" && action_type == "status") {
        return {Gdiplus::Color(255, 105, 240, 174), Gdiplus::Color(255, 232, 245, 233), L"高危 · 状态"};
    }
    if (priority == "medium") {
        return {Gdiplus::Color(255, 79, 195, 247), Gdiplus::Color(255, 255, 255, 255), act};
    }
    return {Gdiplus::Color(255, 176, 190, 197), Gdiplus::Color(255, 236, 239, 241), act};
}

std::wstring badge_for_category(const std::string& cat) {
    if (cat == "un_voice") return L"[UNTAR]";
    if (cat == "radio_dialogue") return L"[RADIO]";
    if (cat == "radio_cue") return L"[CUE]";
    return L"[VOICE]";
}

std::string current_time_hms() {
    SYSTEMTIME st{};
    GetLocalTime(&st);
    char buf[16];
    std::snprintf(buf, sizeof(buf), "%02d:%02d:%02d", st.wHour, st.wMinute, st.wSecond);
    return std::string(buf);
}

void add_rounded_rect(Gdiplus::GraphicsPath& path, Gdiplus::RectF r, float radius) {
    const float d = radius * 2.0f;
    path.AddArc(r.X, r.Y, d, d, 180.0f, 90.0f);
    path.AddArc(r.X + r.Width - d, r.Y, d, d, 270.0f, 90.0f);
    path.AddArc(r.X + r.Width - d, r.Y + r.Height - d, d, d, 0.0f, 90.0f);
    path.AddArc(r.X, r.Y + r.Height - d, d, d, 90.0f, 90.0f);
    path.CloseFigure();
}

struct HistoryItem {
    InferenceResult res;
    std::string time_str;
};

struct AppState {
    AppConfig cfg;
    std::wstring cfg_path;
    std::wstring exe_dir;

    OnnxVoiceEngine engine;
    WasapiLoopbackCapture capture;
    SubtitleWebServer web;
    std::vector<AudioDeviceInfo> devices;

    std::atomic<bool> stop_flag{false};
    std::thread infer_thread;

    HWND main_hwnd = nullptr;
    HWND overlay_hwnd = nullptr;
    HWND combo_dev = nullptr;
    HWND btn_overlay = nullptr;
    HWND btn_drag = nullptr;
    HWND chk_lan = nullptr;
    HWND btn_web = nullptr;
    HWND lbl_font = nullptr;
    HWND btn_font_dec = nullptr;
    HWND lbl_font_val = nullptr;
    HWND btn_font_inc = nullptr;
    HWND lbl_border = nullptr;
    HWND btn_border_dec = nullptr;
    HWND lbl_border_val = nullptr;
    HWND btn_border_inc = nullptr;
    HWND chk_show_en = nullptr;
    HWND btn_preview = nullptr;
    HWND lbl_sens = nullptr;
    HWND combo_sens = nullptr;
    HFONT ui_font = nullptr;

    std::atomic<bool> guard_dirty{false};
    AppConfig guard_cfg;

    bool overlay_active = false;
    bool overlay_drag_mode = false;
    bool has_subtitle = false;

    std::mutex data_mu;
    InferenceResult latest_res;
    std::string latest_time_str;
    std::deque<HistoryItem> history;
    double last_infer_ms = 0.0;
    double last_gate_rms = 0.0015;
    std::string status_device;
    std::string error_banner;
};

void render_overlay_window(AppState* app) {
    if (!app->overlay_hwnd) return;
    const int w = std::max(420, app->cfg.width);
    const int h = compute_overlay_height(app->cfg);

    BITMAPINFO bmi{};
    bmi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
    bmi.bmiHeader.biWidth = w;
    bmi.bmiHeader.biHeight = -h;  // top-down
    bmi.bmiHeader.biPlanes = 1;
    bmi.bmiHeader.biBitCount = 32;
    bmi.bmiHeader.biCompression = BI_RGB;

    void* bits = nullptr;
    HDC hdc_screen = GetDC(nullptr);
    HDC hdc_mem = CreateCompatibleDC(hdc_screen);
    HBITMAP hbm = CreateDIBSection(hdc_screen, &bmi, DIB_RGB_COLORS, &bits, nullptr, 0);
    if (!hbm || !bits) {
        if (hbm) DeleteObject(hbm);
        DeleteDC(hdc_mem);
        ReleaseDC(nullptr, hdc_screen);
        return;
    }
    HBITMAP old_bm = static_cast<HBITMAP>(SelectObject(hdc_mem, hbm));

    {
        Gdiplus::Graphics g(hdc_mem);
        g.Clear(Gdiplus::Color(0, 0, 0, 0));
        g.SetSmoothingMode(Gdiplus::SmoothingModeAntiAlias);
        g.SetTextRenderingHint(Gdiplus::TextRenderingHintAntiAliasGridFit);

        const bool show_card = app->overlay_drag_mode || app->has_subtitle;
        if (show_card) {
            InferenceResult res;
            {
                std::lock_guard<std::mutex> lk(app->data_mu);
                res = app->latest_res;
            }
            const HudColors st = app->overlay_drag_mode
                                     ? HudColors{Gdiplus::Color(255, 79, 195, 247), Gdiplus::Color(255, 255, 255, 255), L"拖动定位模式"}
                                     : resolve_hud_style(res.priority, res.action_type);

            const float pad = std::max(2.0f, static_cast<float>(app->cfg.border_size) * 0.5f + 1.0f);
            Gdiplus::RectF card_rect(pad, pad, static_cast<float>(w) - pad * 2.0f, static_cast<float>(h) - pad * 2.0f);
            Gdiplus::GraphicsPath path;
            add_rounded_rect(path, card_rect, 10.0f);

            Gdiplus::SolidBrush bg_brush(Gdiplus::Color(app->overlay_drag_mode ? 228 : 210, 16, 20, 28));
            g.FillPath(&bg_brush, &path);

            if (app->cfg.border_size > 0) {
                Gdiplus::Pen border_pen(st.accent, static_cast<float>(app->cfg.border_size));
                g.DrawPath(&border_pen, &path);
            }

            const float zh_pt = static_cast<float>(app->cfg.font_size);
            const float badge_pt = std::clamp(zh_pt * 0.62f, 9.0f, 22.0f);
            const float en_pt = std::clamp(zh_pt * 0.65f, 9.0f, 24.0f);

            Gdiplus::FontFamily ff(L"Microsoft YaHei UI");
            Gdiplus::Font f_badge(&ff, badge_pt, Gdiplus::FontStyleBold, Gdiplus::UnitPoint);
            Gdiplus::Font f_zh(&ff, zh_pt, Gdiplus::FontStyleBold, Gdiplus::UnitPoint);
            Gdiplus::Font f_en(&ff, en_pt, Gdiplus::FontStyleRegular, Gdiplus::UnitPoint);

            Gdiplus::SolidBrush b_badge(st.accent);
            Gdiplus::SolidBrush b_zh(st.zh_fg);
            Gdiplus::SolidBrush b_en(Gdiplus::Color(255, 207, 216, 220));

            std::wstring badge_txt;
            std::wstring zh_txt;
            std::wstring en_txt;
            if (app->overlay_drag_mode) {
                badge_txt = L"[EFT 悬浮窗 · 已解锁]";
                zh_txt = L"拖动此窗口到合适位置，再点主窗口「锁定穿透并保存」";
                en_txt = L"提示：仅在游戏「无边框窗口」模式下可见";
            } else {
                wchar_t pct[32];
                std::swprintf(pct, 32, L"  %.0f%%", res.top1_prob * 100.0f);
                badge_txt = badge_for_category(res.category) + L" · " + st.act_label +
                            (res.needs_manual_review ? L" [待核]" : L"") + pct;
                zh_txt = utf8_to_wide(res.zh_text.empty() ? (res.en_text.empty() ? res.label_key : res.en_text) : res.zh_text);
                if (app->cfg.show_en && !res.en_text.empty() && !res.zh_text.empty()) {
                    en_txt = utf8_to_wide(res.en_text);
                }
            }

            const float text_x = pad + 14.0f;
            const float text_w = std::max(100.0f, static_cast<float>(w) - (pad + 14.0f) * 2.0f);
            const float badge_h = std::max(22.0f, zh_pt * 1.35f);
            const float zh_h = std::max(44.0f, zh_pt * 3.0f);
            const float en_h = std::max(26.0f, zh_pt * 1.65f);
            const float y0 = pad + 10.0f;

            Gdiplus::StringFormat sf;
            sf.SetTrimming(Gdiplus::StringTrimmingEllipsisCharacter);

            g.DrawString(badge_txt.c_str(), -1, &f_badge, Gdiplus::RectF(text_x, y0, text_w, badge_h), &sf, &b_badge);
            g.DrawString(zh_txt.c_str(), -1, &f_zh, Gdiplus::RectF(text_x, y0 + badge_h + 2.0f, text_w, zh_h), &sf, &b_zh);
            if (!en_txt.empty()) {
                g.DrawString(en_txt.c_str(), -1, &f_en, Gdiplus::RectF(text_x, y0 + badge_h + zh_h + 2.0f, text_w, en_h), &sf, &b_en);
            }
        }
    }

    POINT pt_dst{app->cfg.x, app->cfg.y};
    SIZE sz{w, h};
    POINT pt_src{0, 0};
    BLENDFUNCTION bf{};
    bf.BlendOp = AC_SRC_OVER;
    bf.SourceConstantAlpha = 255;
    bf.AlphaFormat = AC_SRC_ALPHA;
    const bool show_card = app->overlay_drag_mode || app->has_subtitle;
    UpdateLayeredWindow(app->overlay_hwnd, hdc_screen, &pt_dst, &sz, hdc_mem, &pt_src, 0, &bf, ULW_ALPHA);

    if (show_card) {
        if (!IsWindowVisible(app->overlay_hwnd)) {
            ShowWindow(app->overlay_hwnd, SW_SHOWNOACTIVATE);
        }
        SetWindowPos(app->overlay_hwnd, HWND_TOPMOST, app->cfg.x, app->cfg.y, w, h,
                     SWP_NOACTIVATE | SWP_NOSIZE | SWP_NOMOVE | SWP_SHOWWINDOW);
    } else if (IsWindowVisible(app->overlay_hwnd)) {
        // Never leave an invisible popup window over the game when idle.
        ShowWindow(app->overlay_hwnd, SW_HIDE);
    }

    SelectObject(hdc_mem, old_bm);
    DeleteObject(hbm);
    DeleteDC(hdc_mem);
    ReleaseDC(nullptr, hdc_screen);
}

LRESULT CALLBACK OverlayWndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
    auto* app = reinterpret_cast<AppState*>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
    if (msg == WM_NCCREATE) {
        auto* cs = reinterpret_cast<CREATESTRUCTW*>(lParam);
        SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(cs->lpCreateParams));
        return TRUE;
    }
    if (!app) return DefWindowProcW(hwnd, msg, wParam, lParam);

    switch (msg) {
        case WM_NCHITTEST:
            if (app->overlay_drag_mode) return HTCAPTION;
            return HTTRANSPARENT;
        case WM_MOUSEACTIVATE:
            return app->overlay_drag_mode ? MA_ACTIVATE : MA_NOACTIVATE;
        case WM_MOVE:
            if (app->overlay_drag_mode && !IsIconic(hwnd)) {
                RECT rc{};
                GetWindowRect(hwnd, &rc);
                app->cfg.x = rc.left;
                app->cfg.y = rc.top;
            }
            return 0;
        case WM_TIMER:
            if (wParam == kTimerHideOverlay && !app->overlay_drag_mode) {
                KillTimer(hwnd, kTimerHideOverlay);
                app->has_subtitle = false;
                render_overlay_window(app);
            }
            return 0;
        default:
            return DefWindowProcW(hwnd, msg, wParam, lParam);
    }
}

void destroy_overlay_window(AppState* app) {
    if (app->overlay_hwnd) {
        KillTimer(app->overlay_hwnd, kTimerHideOverlay);
        DestroyWindow(app->overlay_hwnd);
        app->overlay_hwnd = nullptr;
    }
}

void recreate_overlay_window(AppState* app) {
    destroy_overlay_window(app);
    if (!app->overlay_active) return;

    HINSTANCE hInst = GetModuleHandleW(nullptr);
    static bool reg = false;
    if (!reg) {
        WNDCLASSEXW wc{};
        wc.cbSize = sizeof(wc);
        wc.lpfnWndProc = OverlayWndProc;
        wc.hInstance = hInst;
        wc.lpszClassName = L"EFTVoiceLayeredOverlay";
        wc.hCursor = LoadCursorW(nullptr, IDC_SIZEALL);
        RegisterClassExW(&wc);
        reg = true;
    }
    // Always create a fresh HWND with exact extended styles instead of mutating
    // WS_EX_TRANSPARENT on a live WS_EX_LAYERED window (DWM hit-test can go stale).
    DWORD ex = WS_EX_TOPMOST | WS_EX_LAYERED | WS_EX_TOOLWINDOW;
    if (!app->overlay_drag_mode) {
        ex |= WS_EX_TRANSPARENT | WS_EX_NOACTIVATE;
    }
    app->overlay_hwnd = CreateWindowExW(
        ex, L"EFTVoiceLayeredOverlay", L"EFT Subtitle Overlay",
        WS_POPUP, app->cfg.x, app->cfg.y, app->cfg.width, compute_overlay_height(app->cfg),
        nullptr, nullptr, hInst, app);
    render_overlay_window(app);
    if (!app->overlay_drag_mode && app->has_subtitle && app->overlay_hwnd) {
        SetTimer(app->overlay_hwnd, kTimerHideOverlay,
                 static_cast<UINT>(std::max(1000.0, app->cfg.display_sec * 1000.0)), nullptr);
    }
}

void lock_overlay_clickthrough(AppState* app, bool save_pos) {
    if (!app->overlay_drag_mode) return;
    if (save_pos && app->overlay_hwnd) {
        RECT rc{};
        if (GetWindowRect(app->overlay_hwnd, &rc)) {
            app->cfg.x = rc.left;
            app->cfg.y = rc.top;
        }
    }
    app->overlay_drag_mode = false;
    if (save_pos) {
        save_config(app->cfg_path, app->cfg);
    }
    if (app->overlay_active) {
        recreate_overlay_window(app);
    } else {
        destroy_overlay_window(app);
    }
    if (app->btn_drag) {
        SetWindowTextW(app->btn_drag, L"解锁拖动悬浮窗");
    }
    if (app->main_hwnd) {
        InvalidateRect(app->main_hwnd, nullptr, FALSE);
    }
}

void refresh_style_labels(AppState* app) {
    wchar_t buf[32];
    if (app->lbl_font_val) {
        std::swprintf(buf, 32, L"%d pt", app->cfg.font_size);
        SetWindowTextW(app->lbl_font_val, buf);
    }
    if (app->lbl_border_val) {
        std::swprintf(buf, 32, L"%d px", app->cfg.border_size);
        SetWindowTextW(app->lbl_border_val, buf);
    }
    if (app->chk_show_en) {
        SendMessageW(app->chk_show_en, BM_SETCHECK, app->cfg.show_en ? BST_CHECKED : BST_UNCHECKED, 0);
    }
}

void apply_style_change(AppState* app) {
    refresh_style_labels(app);
    save_config(app->cfg_path, app->cfg);
    app->web.set_style(app->cfg.font_size, app->cfg.border_size, app->cfg.show_en);
    if (app->overlay_active && app->overlay_hwnd) {
        render_overlay_window(app);
    }
    if (app->main_hwnd) {
        InvalidateRect(app->main_hwnd, nullptr, FALSE);
    }
}

void set_overlay_enabled(AppState* app, bool enable) {
    app->overlay_active = enable;
    app->cfg.overlay_enabled = enable;
    app->overlay_drag_mode = false;
    if (enable) {
        recreate_overlay_window(app);
    } else {
        destroy_overlay_window(app);
    }
    if (app->btn_overlay) {
        SetWindowTextW(app->btn_overlay, enable ? L"关闭透明悬浮窗" : L"开启透明悬浮窗");
    }
    if (app->btn_drag) {
        EnableWindow(app->btn_drag, enable ? TRUE : FALSE);
        SetWindowTextW(app->btn_drag, L"解锁拖动悬浮窗");
    }
    save_config(app->cfg_path, app->cfg);
    InvalidateRect(app->main_hwnd, nullptr, FALSE);
}

void paint_main_window(AppState* app, HWND hwnd) {
    PAINTSTRUCT ps;
    HDC hdc = BeginPaint(hwnd, &ps);
    RECT rc{};
    GetClientRect(hwnd, &rc);
    const int cw = rc.right - rc.left;
    const int ch = rc.bottom - rc.top;
    if (cw <= 0 || ch <= 0) {
        EndPaint(hwnd, &ps);
        return;
    }

    HDC mem = CreateCompatibleDC(hdc);
    HBITMAP bmp = CreateCompatibleBitmap(hdc, cw, ch);
    HBITMAP old_bmp = static_cast<HBITMAP>(SelectObject(mem, bmp));

    {
        Gdiplus::Graphics g(mem);
        g.SetSmoothingMode(Gdiplus::SmoothingModeAntiAlias);
        g.SetTextRenderingHint(Gdiplus::TextRenderingHintClearTypeGridFit);
        g.Clear(Gdiplus::Color(255, 13, 17, 23));

        // Toolbar separator bar (2 rows = 96 px)
        Gdiplus::SolidBrush bar_bg(Gdiplus::Color(255, 22, 27, 34));
        g.FillRectangle(&bar_bg, 0, 0, cw, 96);
        Gdiplus::Pen sep(Gdiplus::Color(255, 48, 54, 61), 1.0f);
        g.DrawLine(&sep, 0, 96, cw, 96);

        InferenceResult res;
        std::deque<HistoryItem> hist;
        std::string dev_name;
        std::string err_txt;
        double infer_ms = 0.0;
        double gate_rms = 0.0015;
        bool has_sub = app->has_subtitle;
        {
            std::lock_guard<std::mutex> lk(app->data_mu);
            res = app->latest_res;
            hist = app->history;
            dev_name = app->status_device;
            err_txt = app->error_banner;
            infer_ms = app->last_infer_ms;
            gate_rms = app->last_gate_rms;
        }

        const float zh_pt = static_cast<float>(app->cfg.font_size);
        const float badge_pt = std::clamp(zh_pt * 0.60f, 9.0f, 20.0f);
        const float en_pt = std::clamp(zh_pt * 0.62f, 9.0f, 22.0f);
        const float b_w = static_cast<float>(app->cfg.border_size);

        Gdiplus::FontFamily ff(L"Microsoft YaHei UI");
        Gdiplus::Font f_badge(&ff, badge_pt, Gdiplus::FontStyleBold, Gdiplus::UnitPoint);
        Gdiplus::Font f_zh(&ff, zh_pt, Gdiplus::FontStyleBold, Gdiplus::UnitPoint);
        Gdiplus::Font f_en(&ff, en_pt, Gdiplus::FontStyleRegular, Gdiplus::UnitPoint);
        Gdiplus::Font f_sec(&ff, 10.0f, Gdiplus::FontStyleBold, Gdiplus::UnitPoint);
        Gdiplus::Font f_hist(&ff, 10.5f, Gdiplus::FontStyleRegular, Gdiplus::UnitPoint);
        Gdiplus::Font f_stat(&ff, 9.0f, Gdiplus::FontStyleRegular, Gdiplus::UnitPoint);

        // Current subtitle card (height scales with font size so large fonts never clip)
        const float card_h = static_cast<float>(std::clamp(static_cast<int>(zh_pt * 5.2f) + app->cfg.border_size * 2 + 44, 130, 230));
        Gdiplus::RectF card(20.0f, 112.0f, static_cast<float>(std::max(200, cw - 40)), card_h);
        Gdiplus::GraphicsPath cp;
        add_rounded_rect(cp, card, 10.0f);
        Gdiplus::SolidBrush card_bg(Gdiplus::Color(255, 22, 27, 34));
        g.FillPath(&card_bg, &cp);

        const HudColors st = has_sub
                                 ? resolve_hud_style(res.priority, res.action_type)
                                 : HudColors{Gdiplus::Color(255, 79, 195, 247), Gdiplus::Color(255, 230, 237, 243), L"待机"};
        if (app->cfg.border_size > 0) {
            const float bar_w = std::max(2.0f, b_w * 2.0f);
            Gdiplus::SolidBrush accent_bar(st.accent);
            g.FillRectangle(&accent_bar, card.X, card.Y + 6.0f, bar_w, card.Height - 12.0f);
            Gdiplus::Pen card_border(st.accent, b_w);
            g.DrawPath(&card_border, &cp);
        }

        Gdiplus::SolidBrush b_acc(st.accent);
        Gdiplus::SolidBrush b_zh(st.zh_fg);
        Gdiplus::SolidBrush b_en(Gdiplus::Color(255, 158, 167, 179));
        Gdiplus::SolidBrush b_dim(Gdiplus::Color(255, 139, 148, 158));

        Gdiplus::StringFormat sf;
        sf.SetTrimming(Gdiplus::StringTrimmingEllipsisCharacter);

        const float tx = card.X + 18.0f + (app->cfg.border_size > 0 ? b_w * 1.5f : 0.0f);
        const float tw = std::max(120.0f, card.Width - 36.0f - (app->cfg.border_size > 0 ? b_w * 1.5f : 0.0f));
        const float badge_h = std::max(22.0f, zh_pt * 1.25f);
        const float zh_h = std::max(44.0f, zh_pt * 2.25f);
        const float en_h = std::max(24.0f, zh_pt * 1.3f);

        if (!err_txt.empty()) {
            std::wstring ew = utf8_to_wide(err_txt);
            Gdiplus::SolidBrush b_err(Gdiplus::Color(255, 255, 107, 107));
            g.DrawString(L"[错误]", -1, &f_badge, Gdiplus::RectF(tx, card.Y + 14.0f, tw, 24.0f), &sf, &b_err);
            g.DrawString(ew.c_str(), -1, &f_hist, Gdiplus::RectF(tx, card.Y + 44.0f, tw, card_h - 56.0f), &sf, &b_err);
        } else if (has_sub) {
            wchar_t pct[32];
            std::swprintf(pct, 32, L"  %.0f%%", res.top1_prob * 100.0f);
            std::wstring btxt = badge_for_category(res.category) + L" · " + st.act_label +
                                (res.needs_manual_review ? L" [待核]" : L"") + pct;
            std::wstring zh = utf8_to_wide(res.zh_text.empty() ? res.en_text : res.zh_text);
            std::wstring en = utf8_to_wide(res.en_text);
            g.DrawString(btxt.c_str(), -1, &f_badge, Gdiplus::RectF(tx, card.Y + 12.0f, tw, badge_h), &sf, &b_acc);
            g.DrawString(zh.c_str(), -1, &f_zh, Gdiplus::RectF(tx, card.Y + 14.0f + badge_h, tw, zh_h), &sf, &b_zh);
            if (app->cfg.show_en && !en.empty()) {
                g.DrawString(en.c_str(), -1, &f_en, Gdiplus::RectF(tx, card.Y + 14.0f + badge_h + zh_h, tw, en_h), &sf, &b_en);
            }
        } else {
            g.DrawString(L"[UNTAR / RADIO] 等待语音触发", -1, &f_badge, Gdiplus::RectF(tx, card.Y + 14.0f, tw, badge_h), &sf, &b_acc);
            g.DrawString(L"安全无悬浮窗模式运行中", -1, &f_zh, Gdiplus::RectF(tx, card.Y + 16.0f + badge_h, tw, zh_h), &sf, &b_zh);
            if (app->cfg.show_en) {
                std::wstring hint = L"网页字幕: " + utf8_to_wide(app->web.lan_url()) + L"  （可点上方「预览样式」即时查看字号和边框）";
                g.DrawString(hint.c_str(), -1, &f_stat, Gdiplus::RectF(tx, card.Y + 16.0f + badge_h + zh_h, tw, 24.0f), &sf, &b_en);
            }
        }

        // History list
        const float hist_title_y = card.Y + card.Height + 14.0f;
        g.DrawString(L"最近识别记录", -1, &f_sec, Gdiplus::PointF(22.0f, hist_title_y), &b_dim);
        float hy = hist_title_y + 24.0f;
        int shown = 0;
        for (const auto& item : hist) {
            if (shown >= 6 || hy + 30.0f > static_cast<float>(ch - 38)) break;
            const HudColors hst = resolve_hud_style(item.res.priority, item.res.action_type);
            Gdiplus::SolidBrush hbg(Gdiplus::Color(255, 19, 24, 32));
            g.FillRectangle(&hbg, 20.0f, hy, static_cast<float>(std::max(180, cw - 40)), 28.0f);
            Gdiplus::SolidBrush hbar(hst.accent);
            g.FillRectangle(&hbar, 20.0f, hy, 3.0f, 28.0f);
            std::wstring htxt = utf8_to_wide("[" + item.time_str + "]  " + (item.res.zh_text.empty() ? item.res.en_text : item.res.zh_text));
            g.DrawString(htxt.c_str(), -1, &f_hist, Gdiplus::RectF(30.0f, hy + 4.0f, static_cast<float>(std::max(160, cw - 60)), 22.0f), &sf, &b_zh);
            hy += 32.0f;
            ++shown;
        }

        // Status bar
        Gdiplus::SolidBrush sb_bg(Gdiplus::Color(255, 22, 27, 34));
        g.FillRectangle(&sb_bg, 0, ch - 30, cw, 30);
        g.DrawLine(&sep, 0, ch - 30, cw, ch - 30);
        wchar_t sbuf[512];
        const std::wstring wdev = utf8_to_wide(dev_name.empty() ? "连接中..." : dev_name);
        const std::wstring wurl = utf8_to_wide(app->web.lan_url());
        std::swprintf(
            sbuf, 512,
            L"模式: %s  |  灵敏度: %s (门限%.4f)  |  字号:%dpt 边框:%dpx  |  %zu类(%.2fms)  |  %s  |  %s",
            app->overlay_active ? (app->overlay_drag_mode ? L"双显(拖动中·切出自动锁)" : L"双显(穿透)") : L"安全",
            sensitivity_short_label(app->cfg.sensitivity),
            gate_rms,
            app->cfg.font_size,
            app->cfg.border_size,
            app->engine.num_classes(),
            infer_ms,
            wdev.c_str(),
            wurl.c_str());
        g.DrawString(sbuf, -1, &f_stat, Gdiplus::RectF(12.0f, static_cast<float>(ch - 24), static_cast<float>(cw - 24), 20.0f), &sf, &b_dim);
    }

    // Copy offscreen bitmap directly using StretchDIBits/BitBlt equivalent via SetDIBitsToDevice?
    // Use GDI+ DrawImage onto hdc to avoid importing BitBlt completely!
    {
        Gdiplus::Graphics g_dst(hdc);
        Gdiplus::Bitmap bm(bmp, nullptr);
        g_dst.DrawImage(&bm, 0, 0);
    }
    SelectObject(mem, old_bmp);
    DeleteObject(bmp);
    DeleteDC(mem);
    EndPaint(hwnd, &ps);
}

void layout_controls(AppState* app, int cw) {
    if (!app->combo_dev) return;
    int x = 14;
    const int y = 12;
    const int combo_w = std::clamp(cw - 560, 160, 340);
    MoveWindow(app->combo_dev, x, y, combo_w, 260, TRUE);
    x += combo_w + 10;
    MoveWindow(app->btn_overlay, x, y - 1, 130, 28, TRUE);
    x += 138;
    MoveWindow(app->btn_drag, x, y - 1, 130, 28, TRUE);
    x += 138;
    MoveWindow(app->chk_lan, x, y + 2, 118, 22, TRUE);
    x += 124;
    MoveWindow(app->btn_web, x, y - 1, 108, 28, TRUE);

    // Row 2: font size, border size, show English, preview style
    int x2 = 14;
    const int y2 = 54;
    MoveWindow(app->lbl_font, x2, y2 + 4, 42, 22, TRUE);
    x2 += 44;
    MoveWindow(app->btn_font_dec, x2, y2, 32, 26, TRUE);
    x2 += 36;
    MoveWindow(app->lbl_font_val, x2, y2 + 4, 52, 22, TRUE);
    x2 += 56;
    MoveWindow(app->btn_font_inc, x2, y2, 32, 26, TRUE);
    x2 += 52;

    MoveWindow(app->lbl_border, x2, y2 + 4, 42, 22, TRUE);
    x2 += 44;
    MoveWindow(app->btn_border_dec, x2, y2, 32, 26, TRUE);
    x2 += 36;
    MoveWindow(app->lbl_border_val, x2, y2 + 4, 52, 22, TRUE);
    x2 += 56;
    MoveWindow(app->btn_border_inc, x2, y2, 32, 26, TRUE);
    x2 += 52;

    MoveWindow(app->chk_show_en, x2, y2 + 2, 92, 22, TRUE);
    x2 += 98;
    MoveWindow(app->btn_preview, x2, y2 - 1, 92, 28, TRUE);
    x2 += 106;
    MoveWindow(app->lbl_sens, x2, y2 + 4, 54, 22, TRUE);
    x2 += 56;
    MoveWindow(app->combo_sens, x2, y2 - 1, 156, 160, TRUE);
}

LRESULT CALLBACK MainWndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
    auto* app = reinterpret_cast<AppState*>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
    if (msg == WM_NCCREATE) {
        auto* cs = reinterpret_cast<CREATESTRUCTW*>(lParam);
        SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(cs->lpCreateParams));
        return TRUE;
    }
    if (!app) return DefWindowProcW(hwnd, msg, wParam, lParam);

    switch (msg) {
        case WM_CREATE: {
            app->main_hwnd = hwnd;
            app->ui_font = CreateFontW(-14, 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE,
                                       DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
                                       CLEARTYPE_QUALITY, DEFAULT_PITCH | FF_SWISS, L"Microsoft YaHei UI");
            HINSTANCE hi = GetModuleHandleW(nullptr);
            app->combo_dev = CreateWindowExW(0, L"COMBOBOX", L"", WS_CHILD | WS_VISIBLE | CBS_DROPDOWNLIST | WS_VSCROLL,
                                             14, 14, 240, 260, hwnd, reinterpret_cast<HMENU>(static_cast<INT_PTR>(IDC_DEVICE_COMBO)), hi, nullptr);
            app->btn_overlay = CreateWindowExW(0, L"BUTTON", app->cfg.overlay_enabled ? L"关闭透明悬浮窗" : L"开启透明悬浮窗",
                                               WS_CHILD | WS_VISIBLE | BS_PUSHBUTTON, 264, 13, 130, 28, hwnd,
                                               reinterpret_cast<HMENU>(static_cast<INT_PTR>(IDC_TOGGLE_OVERLAY)), hi, nullptr);
            app->btn_drag = CreateWindowExW(0, L"BUTTON", L"解锁拖动悬浮窗",
                                            WS_CHILD | WS_VISIBLE | BS_PUSHBUTTON, 402, 13, 130, 28, hwnd,
                                            reinterpret_cast<HMENU>(static_cast<INT_PTR>(IDC_TOGGLE_DRAG)), hi, nullptr);
            app->chk_lan = CreateWindowExW(0, L"BUTTON", L"允许局域网网页",
                                           WS_CHILD | WS_VISIBLE | BS_AUTOCHECKBOX, 540, 16, 118, 22, hwnd,
                                           reinterpret_cast<HMENU>(static_cast<INT_PTR>(IDC_LAN_CHECK)), hi, nullptr);
            app->btn_web = CreateWindowExW(0, L"BUTTON", L"打开网页字幕",
                                           WS_CHILD | WS_VISIBLE | BS_PUSHBUTTON, 664, 13, 108, 28, hwnd,
                                           reinterpret_cast<HMENU>(static_cast<INT_PTR>(IDC_OPEN_WEB)), hi, nullptr);

            app->lbl_font = CreateWindowExW(0, L"STATIC", L"字号:", WS_CHILD | WS_VISIBLE | SS_LEFT,
                                            14, 58, 42, 22, hwnd, reinterpret_cast<HMENU>(static_cast<INT_PTR>(IDC_FONT_LBL)), hi, nullptr);
            app->btn_font_dec = CreateWindowExW(0, L"BUTTON", L"-", WS_CHILD | WS_VISIBLE | BS_PUSHBUTTON,
                                                58, 54, 32, 26, hwnd, reinterpret_cast<HMENU>(static_cast<INT_PTR>(IDC_FONT_DEC)), hi, nullptr);
            app->lbl_font_val = CreateWindowExW(0, L"STATIC", L"18 pt", WS_CHILD | WS_VISIBLE | SS_CENTER,
                                                94, 58, 52, 22, hwnd, reinterpret_cast<HMENU>(static_cast<INT_PTR>(IDC_FONT_VAL)), hi, nullptr);
            app->btn_font_inc = CreateWindowExW(0, L"BUTTON", L"+", WS_CHILD | WS_VISIBLE | BS_PUSHBUTTON,
                                                150, 54, 32, 26, hwnd, reinterpret_cast<HMENU>(static_cast<INT_PTR>(IDC_FONT_INC)), hi, nullptr);

            app->lbl_border = CreateWindowExW(0, L"STATIC", L"边框:", WS_CHILD | WS_VISIBLE | SS_LEFT,
                                              202, 58, 42, 22, hwnd, reinterpret_cast<HMENU>(static_cast<INT_PTR>(IDC_BORDER_LBL)), hi, nullptr);
            app->btn_border_dec = CreateWindowExW(0, L"BUTTON", L"-", WS_CHILD | WS_VISIBLE | BS_PUSHBUTTON,
                                                  246, 54, 32, 26, hwnd, reinterpret_cast<HMENU>(static_cast<INT_PTR>(IDC_BORDER_DEC)), hi, nullptr);
            app->lbl_border_val = CreateWindowExW(0, L"STATIC", L"2 px", WS_CHILD | WS_VISIBLE | SS_CENTER,
                                                  282, 58, 52, 22, hwnd, reinterpret_cast<HMENU>(static_cast<INT_PTR>(IDC_BORDER_VAL)), hi, nullptr);
            app->btn_border_inc = CreateWindowExW(0, L"BUTTON", L"+", WS_CHILD | WS_VISIBLE | BS_PUSHBUTTON,
                                                  338, 54, 32, 26, hwnd, reinterpret_cast<HMENU>(static_cast<INT_PTR>(IDC_BORDER_INC)), hi, nullptr);

            app->chk_show_en = CreateWindowExW(0, L"BUTTON", L"显示英文", WS_CHILD | WS_VISIBLE | BS_AUTOCHECKBOX,
                                               390, 56, 92, 22, hwnd, reinterpret_cast<HMENU>(static_cast<INT_PTR>(IDC_SHOW_EN_CHECK)), hi, nullptr);
            app->btn_preview = CreateWindowExW(0, L"BUTTON", L"预览样式", WS_CHILD | WS_VISIBLE | BS_PUSHBUTTON,
                                               492, 53, 92, 28, hwnd, reinterpret_cast<HMENU>(static_cast<INT_PTR>(IDC_PREVIEW_STYLE)), hi, nullptr);
            app->lbl_sens = CreateWindowExW(0, L"STATIC", L"灵敏度:", WS_CHILD | WS_VISIBLE | SS_LEFT,
                                            598, 58, 54, 22, hwnd, reinterpret_cast<HMENU>(static_cast<INT_PTR>(IDC_SENS_LBL)), hi, nullptr);
            app->combo_sens = CreateWindowExW(0, L"COMBOBOX", L"", WS_CHILD | WS_VISIBLE | CBS_DROPDOWNLIST,
                                              654, 53, 156, 160, hwnd, reinterpret_cast<HMENU>(static_cast<INT_PTR>(IDC_SENS_COMBO)), hi, nullptr);
            SendMessageW(app->combo_sens, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"标准防误触"));
            SendMessageW(app->combo_sens, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"远距增强 (推荐)"));
            SendMessageW(app->combo_sens, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"极敏远距"));
            SendMessageW(app->combo_sens, CB_SETCURSEL, sensitivity_to_index(app->cfg.sensitivity), 0);

            for (HWND c : {app->combo_dev, app->btn_overlay, app->btn_drag, app->chk_lan, app->btn_web,
                           app->lbl_font, app->btn_font_dec, app->lbl_font_val, app->btn_font_inc,
                           app->lbl_border, app->btn_border_dec, app->lbl_border_val, app->btn_border_inc,
                           app->chk_show_en, app->btn_preview, app->lbl_sens, app->combo_sens}) {
                SendMessageW(c, WM_SETFONT, reinterpret_cast<WPARAM>(app->ui_font), TRUE);
            }
            refresh_style_labels(app);

            // Populate audio output devices
            SendMessageW(app->combo_dev, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"默认系统输出设备 (WASAPI Loopback)"));
            int sel = 0;
            for (size_t i = 0; i < app->devices.size(); ++i) {
                std::wstring label = utf8_to_wide(app->devices[i].name + (app->devices[i].is_default ? " (默认)" : ""));
                SendMessageW(app->combo_dev, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(label.c_str()));
                if (!app->cfg.device_id.empty() && app->devices[i].id == app->cfg.device_id) {
                    sel = static_cast<int>(i + 1);
                }
            }
            SendMessageW(app->combo_dev, CB_SETCURSEL, sel, 0);
            SendMessageW(app->chk_lan, BM_SETCHECK, app->cfg.allow_lan ? BST_CHECKED : BST_UNCHECKED, 0);
            EnableWindow(app->btn_drag, app->cfg.overlay_enabled ? TRUE : FALSE);
            return 0;
        }
        case WM_SIZE:
            if (wParam == SIZE_MINIMIZED) {
                lock_overlay_clickthrough(app, true);
                return 0;
            }
            layout_controls(app, LOWORD(lParam));
            InvalidateRect(hwnd, nullptr, FALSE);
            return 0;
        case WM_ACTIVATEAPP:
            // Auto-relock click-through whenever focus leaves our app (e.g. clicking back into the game).
            if (wParam == FALSE && app->overlay_drag_mode) {
                lock_overlay_clickthrough(app, true);
            }
            return 0;
        case WM_COMMAND: {
            const int id = LOWORD(wParam);
            const int code = HIWORD(wParam);
            if (id == IDC_DEVICE_COMBO && code == CBN_SELCHANGE) {
                const int idx = static_cast<int>(SendMessageW(app->combo_dev, CB_GETCURSEL, 0, 0));
                if (idx <= 0) app->cfg.device_id.clear();
                else if (idx - 1 < static_cast<int>(app->devices.size())) app->cfg.device_id = app->devices[idx - 1].id;
                app->capture.switch_device(app->cfg.device_id);
                save_config(app->cfg_path, app->cfg);
            } else if (id == IDC_TOGGLE_OVERLAY && code == BN_CLICKED) {
                set_overlay_enabled(app, !app->overlay_active);
            } else if (id == IDC_TOGGLE_DRAG && code == BN_CLICKED) {
                if (app->overlay_active && app->overlay_hwnd) {
                    if (app->overlay_drag_mode) {
                        lock_overlay_clickthrough(app, true);
                    } else {
                        app->overlay_drag_mode = true;
                        recreate_overlay_window(app);
                        SetWindowTextW(app->btn_drag, L"锁定穿透并保存");
                        InvalidateRect(hwnd, nullptr, FALSE);
                    }
                }
            } else if (id == IDC_LAN_CHECK && code == BN_CLICKED) {
                const bool want_lan = (SendMessageW(app->chk_lan, BM_GETCHECK, 0, 0) == BST_CHECKED);
                app->cfg.allow_lan = want_lan;
                std::string werr;
                app->web.start(app->cfg.web_port, want_lan, werr);
                save_config(app->cfg_path, app->cfg);
                InvalidateRect(hwnd, nullptr, FALSE);
            } else if (id == IDC_OPEN_WEB && code == BN_CLICKED) {
                const std::wstring url = utf8_to_wide(app->web.local_url());
                ShellExecuteW(nullptr, L"open", url.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
            } else if (id == IDC_FONT_DEC && code == BN_CLICKED) {
                app->cfg.font_size = std::clamp(app->cfg.font_size - 2, 10, 42);
                apply_style_change(app);
            } else if (id == IDC_FONT_INC && code == BN_CLICKED) {
                app->cfg.font_size = std::clamp(app->cfg.font_size + 2, 10, 42);
                apply_style_change(app);
            } else if (id == IDC_BORDER_DEC && code == BN_CLICKED) {
                app->cfg.border_size = std::clamp(app->cfg.border_size - 1, 0, 12);
                apply_style_change(app);
            } else if (id == IDC_BORDER_INC && code == BN_CLICKED) {
                app->cfg.border_size = std::clamp(app->cfg.border_size + 1, 0, 12);
                apply_style_change(app);
            } else if (id == IDC_SHOW_EN_CHECK && code == BN_CLICKED) {
                app->cfg.show_en = (SendMessageW(app->chk_show_en, BM_GETCHECK, 0, 0) == BST_CHECKED);
                apply_style_change(app);
            } else if (id == IDC_SENS_COMBO && code == CBN_SELCHANGE) {
                const int idx = static_cast<int>(SendMessageW(app->combo_sens, CB_GETCURSEL, 0, 0));
                const std::string preset = (idx == 0) ? "standard" : ((idx == 2) ? "ultra" : "distant");
                apply_sensitivity_preset(app->cfg, preset);
                {
                    std::lock_guard<std::mutex> lk(app->data_mu);
                    app->guard_cfg = app->cfg;
                    app->last_gate_rms = app->cfg.energy_threshold;
                }
                app->guard_dirty.store(true);
                save_config(app->cfg_path, app->cfg);
                InvalidateRect(hwnd, nullptr, FALSE);
            } else if (id == IDC_PREVIEW_STYLE && code == BN_CLICKED) {
                InferenceResult sample;
                sample.class_idx = 1;
                sample.label_key = "style_preview";
                sample.category = "un_voice";
                sample.priority = "high";
                sample.action_type = "prohibition";
                sample.top1_prob = 0.98f;
                sample.zh_text = "【禁奔跑】检查站禁跑，慢走";
                sample.en_text = "No running at the checkpoint. Walk.";
                const std::string tstr = current_time_hms();
                {
                    std::lock_guard<std::mutex> lk(app->data_mu);
                    app->latest_res = sample;
                    app->latest_time_str = tstr;
                }
                char jbuf[512];
                std::snprintf(
                    jbuf, sizeof(jbuf),
                    "{\"label_key\":\"style_preview\",\"category\":\"un_voice\",\"priority\":\"high\",\"action_type\":\"prohibition\","
                    "\"needs_manual_review\":false,\"prob\":0.98,\"bg_prob\":0.0,\"infer_ms\":0.0,"
                    "\"time_str\":\"%s\",\"en_text\":\"%s\",\"zh_text\":\"%s\"}",
                    tstr.c_str(), json_escape(sample.en_text).c_str(), json_escape(sample.zh_text).c_str());
                app->web.broadcast_json(jbuf);
                PostMessageW(hwnd, WM_APP_SUBTITLE, 0, 0);
            }
            return 0;
        }
        case WM_CTLCOLORSTATIC: {
            HDC hdc_s = reinterpret_cast<HDC>(wParam);
            HWND ctl = reinterpret_cast<HWND>(lParam);
            if (ctl == app->lbl_font || ctl == app->lbl_font_val ||
                ctl == app->lbl_border || ctl == app->lbl_border_val ||
                ctl == app->lbl_sens ||
                ctl == app->chk_lan || ctl == app->chk_show_en) {
                SetTextColor(hdc_s, RGB(230, 237, 243));
                SetBkColor(hdc_s, RGB(22, 27, 34));
                static HBRUSH s_bg = CreateSolidBrush(RGB(22, 27, 34));
                return reinterpret_cast<LRESULT>(s_bg);
            }
            return DefWindowProcW(hwnd, msg, wParam, lParam);
        }
        case WM_APP_SUBTITLE:
            app->has_subtitle = true;
            if (app->overlay_active) {
                if (!app->overlay_hwnd) {
                    recreate_overlay_window(app);
                } else {
                    render_overlay_window(app);
                }
                if (!app->overlay_drag_mode && app->overlay_hwnd) {
                    SetTimer(app->overlay_hwnd, kTimerHideOverlay,
                             static_cast<UINT>(std::max(1000.0, app->cfg.display_sec * 1000.0)), nullptr);
                }
            }
            InvalidateRect(hwnd, nullptr, FALSE);
            return 0;
        case WM_APP_STATUS:
            InvalidateRect(hwnd, nullptr, FALSE);
            return 0;
        case WM_ERASEBKGND:
            return 1;
        case WM_PAINT:
            paint_main_window(app, hwnd);
            return 0;
        case WM_DESTROY:
            app->stop_flag.store(true);
            if (app->overlay_hwnd) {
                DestroyWindow(app->overlay_hwnd);
                app->overlay_hwnd = nullptr;
            }
            if (app->ui_font) {
                DeleteObject(app->ui_font);
                app->ui_font = nullptr;
            }
            PostQuitMessage(0);
            return 0;
        default:
            return DefWindowProcW(hwnd, msg, wParam, lParam);
    }
}

void inference_loop(AppState* app) {
    TriggerGuard guard(app->cfg);
    double hop_sec = std::max(0.05, app->cfg.hop_sec);
    double stale_timeout = std::max(0.2, app->cfg.stale_timeout_sec);
    uint64_t last_gen = 0;
    uint64_t tick = 0;
    const auto t_origin = std::chrono::steady_clock::now();

    while (!app->stop_flag.load()) {
        if (app->guard_dirty.exchange(false)) {
            AppConfig nc;
            {
                std::lock_guard<std::mutex> lk(app->data_mu);
                nc = app->guard_cfg;
            }
            guard = TriggerGuard(nc);
            hop_sec = std::max(0.05, nc.hop_sec);
            stale_timeout = std::max(0.2, nc.stale_timeout_sec);
        }
        const auto t_loop0 = std::chrono::steady_clock::now();
        const double now_sec = std::chrono::duration<double>(t_loop0 - t_origin).count();

        const CaptureSnapshot snap = app->capture.read_snapshot();
        const double pkt_age = snap.last_packet_sec > 0.0 ? (now_sec - snap.last_packet_sec) : 0.0;
        // Wait until audio stream delivers fresh packets; prevent retriggering on stale ring buffer
        const bool is_stale = (!snap.connected || snap.samples_written == 0 || snap.generation == last_gen ||
                               (snap.last_packet_sec > 0.0 && pkt_age > stale_timeout));
        if (is_stale) {
            guard.reset_state(false);
        } else {
            last_gen = snap.generation;
            InferenceResult res;
            std::string err;
            if (app->engine.predict_window(snap.window.data(), snap.window.size(), res, err)) {
                {
                    std::lock_guard<std::mutex> lk(app->data_mu);
                    app->last_infer_ms = res.infer_ms;
                    app->last_gate_rms = guard.effective_energy_threshold();
                    app->status_device = snap.active_device_name;
                }
                if (guard.update(res, now_sec)) {
                    const std::string tstr = current_time_hms();
                    {
                        std::lock_guard<std::mutex> lk(app->data_mu);
                        app->latest_res = res;
                        app->latest_time_str = tstr;
                        app->history.push_front({res, tstr});
                        if (app->history.size() > 20) app->history.pop_back();
                    }
                    char jbuf[2048];
                    std::snprintf(
                        jbuf, sizeof(jbuf),
                        "{\"label_key\":\"%s\",\"category\":\"%s\",\"priority\":\"%s\",\"action_type\":\"%s\","
                        "\"needs_manual_review\":%s,\"prob\":%.4f,\"bg_prob\":%.4f,\"infer_ms\":%.2f,"
                        "\"time_str\":\"%s\",\"en_text\":\"%s\",\"zh_text\":\"%s\"}",
                        json_escape(res.label_key).c_str(),
                        json_escape(res.category).c_str(),
                        json_escape(res.priority).c_str(),
                        json_escape(res.action_type).c_str(),
                        res.needs_manual_review ? "true" : "false",
                        res.top1_prob, res.bg_prob, res.infer_ms,
                        tstr.c_str(),
                        json_escape(res.en_text).c_str(),
                        json_escape(res.zh_text).c_str());
                    app->web.broadcast_json(jbuf);
                    if (app->main_hwnd) PostMessageW(app->main_hwnd, WM_APP_SUBTITLE, 0, 0);
                }
            }
        }

        if (++tick % 8 == 0 && app->main_hwnd) {
            std::lock_guard<std::mutex> lk(app->data_mu);
            app->status_device = snap.active_device_name;
            PostMessageW(app->main_hwnd, WM_APP_STATUS, 0, 0);
        }

        const double spent = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_loop0).count();
        const int sleep_ms = std::max(10, static_cast<int>((hop_sec - spent) * 1000.0));
        Sleep(static_cast<DWORD>(sleep_ms));
    }
}

}  // namespace

int run_gui_app(AppConfig& cfg, const std::wstring& cfg_path, const std::wstring& exe_dir) {
    Gdiplus::GdiplusStartupInput gdi_in;
    ULONG_PTR gdi_token = 0;
    Gdiplus::GdiplusStartup(&gdi_token, &gdi_in, nullptr);

    INITCOMMONCONTROLSEX icc{sizeof(icc), ICC_STANDARD_CLASSES};
    InitCommonControlsEx(&icc);

    AppState app;
    app.cfg = cfg;
    app.guard_cfg = cfg;
    app.last_gate_rms = cfg.energy_threshold;
    app.cfg_path = cfg_path;
    app.exe_dir = exe_dir;
    app.devices = list_render_devices();

    std::string err;
    const std::wstring onnx_path = exe_dir + L"\\models\\eft_voice_cls.onnx";
    const std::wstring labels_path = exe_dir + L"\\models\\labels.json";
    if (!app.engine.init(exe_dir, onnx_path, labels_path, 2, err)) {
        app.error_banner = "模型初始化失败: " + err;
    }

    std::string werr;
    if (!app.web.start(app.cfg.web_port, app.cfg.allow_lan, werr)) {
        if (app.error_banner.empty()) app.error_banner = "网页字幕服务启动失败: " + werr;
    } else {
        app.web.set_style(app.cfg.font_size, app.cfg.border_size, app.cfg.show_en);
    }

    HINSTANCE hInst = GetModuleHandleW(nullptr);
    WNDCLASSEXW wc{};
    wc.cbSize = sizeof(wc);
    wc.lpfnWndProc = MainWndProc;
    wc.hInstance = hInst;
    wc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
    wc.hbrBackground = nullptr;
    wc.lpszClassName = L"EFTVoiceSafeMainWnd";
    RegisterClassExW(&wc);

    // Default SAFE window: standard non-topmost desktop window
    HWND hwnd = CreateWindowExW(
        0, L"EFTVoiceSafeMainWnd", L"EFT 语音字幕翻译器 (纯本地音频 · 零游戏交互)",
        WS_OVERLAPPEDWINDOW, CW_USEDEFAULT, CW_USEDEFAULT, 1000, 560,
        nullptr, nullptr, hInst, &app);
    if (!hwnd) {
        Gdiplus::GdiplusShutdown(gdi_token);
        return 1;
    }

    ShowWindow(hwnd, SW_SHOW);
    UpdateWindow(hwnd);

    if (app.cfg.overlay_enabled) {
        set_overlay_enabled(&app, true);
    }

    if (app.error_banner.empty()) {
        app.capture.start(app.cfg.device_id);
        app.infer_thread = std::thread(inference_loop, &app);
    }

    MSG msg{};
    while (GetMessageW(&msg, nullptr, 0, 0) > 0) {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }

    app.stop_flag.store(true);
    if (app.infer_thread.joinable()) app.infer_thread.join();
    app.capture.stop();
    app.web.stop();
    Gdiplus::GdiplusShutdown(gdi_token);
    return 0;
}

int run_self_test(const AppConfig& cfg, const std::wstring& exe_dir, const std::wstring& out_json_path) {
    OnnxVoiceEngine engine;
    std::string err;
    const std::wstring onnx_path = exe_dir + L"\\models\\eft_voice_cls.onnx";
    const std::wstring labels_path = exe_dir + L"\\models\\labels.json";
    const bool ok_model = engine.init(exe_dir, onnx_path, labels_path, 2, err);

    const auto devs = list_render_devices();
    SubtitleWebServer web;
    std::string werr;
    const bool ok_web = web.start(cfg.web_port, false, werr);
    bool ok_http = false;
    if (ok_web) {
        ok_http = web.self_check_http_200(werr);
        web.stop();
    }

    char buf[2048];
    std::snprintf(
        buf, sizeof(buf),
        "{\n"
        "  \"ok\": %s,\n"
        "  \"model_loaded\": %s,\n"
        "  \"ort_version\": \"%s\",\n"
        "  \"num_classes\": %zu,\n"
        "  \"labels_sha256\": \"%s\",\n"
        "  \"render_device_count\": %zu,\n"
        "  \"http_200\": %s,\n"
        "  \"error\": \"%s\"\n"
        "}\n",
        (ok_model && ok_http) ? "true" : "false",
        ok_model ? "true" : "false",
        json_escape(engine.ort_version()).c_str(),
        engine.num_classes(),
        json_escape(engine.manifest().labels_sha256).c_str(),
        devs.size(),
        ok_http ? "true" : "false",
        json_escape(ok_model ? (ok_http ? "" : werr) : err).c_str());

    if (!out_json_path.empty()) {
        HANDLE hFile = CreateFileW(out_json_path.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (hFile != INVALID_HANDLE_VALUE) {
            DWORD written = 0;
            WriteFile(hFile, buf, static_cast<DWORD>(std::strlen(buf)), &written, nullptr);
            CloseHandle(hFile);
        }
    }
    return (ok_model && ok_http) ? 0 : 1;
}

}  // namespace eft
