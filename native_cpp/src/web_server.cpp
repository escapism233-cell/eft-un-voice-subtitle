#include "web_server.h"

#include <winsock2.h>
#include <ws2tcpip.h>
#include <iphlpapi.h>
#include <windows.h>
#include <bcrypt.h>

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace eft {

namespace {

constexpr const char* kIndexHtml = R"HTML(<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>EFT 语音字幕 (离线音频)</title>
<style>
  :root { color-scheme: dark; }
  body { margin:0; font-family:"Microsoft YaHei UI","Segoe UI",sans-serif; background:#0d1117; color:#e6edf3; padding:16px; }
  .top { display:flex; justify-content:space-between; align-items:center; margin-bottom:14px; font-size:13px; color:#8b949e; }
  .dot { display:inline-block; width:9px; height:9px; border-radius:50%; background:#f85149; margin-right:6px; vertical-align:middle; }
  .dot.ok { background:#3fb950; }
  .card { background:#161b22; border-radius:12px; padding:18px 22px; border:2px solid #4fc3f7; border-left:6px solid #4fc3f7; box-shadow:0 4px 18px rgba(0,0,0,.35); min-height:110px; }
  .badge { font-size:13px; font-weight:700; letter-spacing:.3px; margin-bottom:8px; color:#4fc3f7; }
  .zh { font-size:28px; font-weight:700; line-height:1.3; margin-bottom:6px; color:#ffffff; }
  .en { font-size:15px; color:#9ea7b3; line-height:1.35; }
  h3 { font-size:13px; color:#8b949e; margin:18px 0 8px; font-weight:600; }
  .hist { display:flex; flex-direction:column; gap:6px; }
  .hitem { background:#131820; border-radius:8px; padding:8px 12px; font-size:14px; display:flex; justify-content:space-between; gap:10px; border-left:3px solid #30363d; }
  .hitem .t { color:#6e7681; font-size:12px; white-space:nowrap; }
</style>
</head>
<body>
  <div class="top">
    <div><span id="dot" class="dot"></span><span id="status">连接中...</span></div>
    <div>纯本地音频识别 · 零游戏交互</div>
  </div>
  <div id="card" class="card">
    <div id="badge" class="badge">[UNTAR / RADIO] 等待语音...</div>
    <div id="zh" class="zh">等待触发撤离指令或对讲机语音</div>
    <div id="en" class="en">请确保电脑音频输出正常</div>
  </div>
  <h3>最近记录</h3>
  <div id="hist" class="hist"></div>
<script>
const params = new URLSearchParams(location.search);
const tok = params.get("token");
const sseUrl = tok ? "/events?token=" + encodeURIComponent(tok) : "/events";
const actMap = { prohibition:"高危禁止", warning:"警告", command:"指令", status:"状态", chatter:"背景" };
function styleOf(p, a) {
  if (p === "high" && a === "prohibition") return ["#ff5252", "#ffebee"];
  if (p === "high" && a === "warning") return ["#ff7043", "#fff3e0"];
  if (p === "high" && a === "command") return ["#ffd54f", "#fffde7"];
  if (p === "high" && a === "status") return ["#69f0ae", "#e8f5e9"];
  if (p === "medium") return ["#4fc3f7", "#ffffff"];
  return ["#b0bec5", "#eceff1"];
}
const hist = [];
let curAccent = "#4fc3f7";
let curBorder = 2;
function applyBorder() {
  const card = document.getElementById("card");
  if (curBorder <= 0) {
    card.style.border = "none";
    card.style.borderLeft = "none";
  } else {
    card.style.border = `${curBorder}px solid ${curAccent}`;
    card.style.borderLeft = `${Math.max(2, curBorder * 2)}px solid ${curAccent}`;
  }
}
function applyStyle(d) {
  const fs = Math.max(10, Math.min(42, Number(d.font_size) || 18));
  curBorder = Math.max(0, Math.min(12, Number(d.border_size ?? 2)));
  document.getElementById("zh").style.fontSize = Math.round(fs * 1.45) + "px";
  const enEl = document.getElementById("en");
  enEl.style.fontSize = Math.round(fs * 0.85) + "px";
  enEl.style.display = d.show_en === false ? "none" : "";
  document.getElementById("badge").style.fontSize = Math.max(11, Math.round(fs * 0.7)) + "px";
  applyBorder();
}
function render(d) {
  if (d.type === "style") { applyStyle(d); return; }
  const [ac, fg] = styleOf(d.priority, d.action_type);
  curAccent = ac;
  applyBorder();
  const badge = document.getElementById("badge");
  const src = d.category === "radio_dialogue" ? "[RADIO]" : (d.category === "radio_cue" ? "[CUE]" : "[UNTAR]");
  const rev = d.needs_manual_review ? " [待核]" : "";
  badge.style.color = ac;
  badge.textContent = `${src} · ${actMap[d.action_type] || d.action_type}${rev}  ${Math.round((d.prob||0)*100)}%`;
  const zh = document.getElementById("zh");
  zh.style.color = fg;
  zh.textContent = d.zh_text || d.en_text || d.label_key;
  document.getElementById("en").textContent = d.en_text || "";
  hist.unshift({ ac, zh: d.zh_text || d.en_text, ts: d.time_str || "" });
  if (hist.length > 20) hist.pop();
  const hEl = document.getElementById("hist");
  hEl.innerHTML = hist.map(x => `<div class="hitem" style="border-left-color:${x.ac}"><span>${escapeHtml(x.zh)}</span><span class="t">${escapeHtml(x.ts)}</span></div>`).join("");
}
function escapeHtml(s) {
  return String(s||"").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
}
const es = new EventSource(sseUrl);
es.onopen = () => { document.getElementById("dot").className = "dot ok"; document.getElementById("status").textContent = "已连接"; };
es.onerror = () => { document.getElementById("dot").className = "dot"; document.getElementById("status").textContent = "重连中..."; };
es.onmessage = (e) => { try { render(JSON.parse(e.data)); } catch (_) {} };
</script>
</body>
</html>
)HTML";

std::string generate_token() {
    unsigned char buf[6]{};
    BCryptGenRandom(nullptr, buf, sizeof(buf), BCRYPT_USE_SYSTEM_PREFERRED_RNG);
    char hex[13]{};
    for (int i = 0; i < 6; ++i) {
        std::snprintf(hex + i * 2, 3, "%02x", buf[i]);
    }
    return std::string(hex, 12);
}

std::string detect_lan_ipv4() {
    ULONG sz = 15000;
    std::vector<BYTE> buf(sz);
    auto* addrs = reinterpret_cast<IP_ADAPTER_ADDRESSES*>(buf.data());
    ULONG ret = GetAdaptersAddresses(AF_INET, GAA_FLAG_SKIP_ANYCAST | GAA_FLAG_SKIP_MULTICAST | GAA_FLAG_SKIP_DNS_SERVER,
                                     nullptr, addrs, &sz);
    if (ret == ERROR_BUFFER_OVERFLOW) {
        buf.resize(sz);
        addrs = reinterpret_cast<IP_ADAPTER_ADDRESSES*>(buf.data());
        ret = GetAdaptersAddresses(AF_INET, GAA_FLAG_SKIP_ANYCAST | GAA_FLAG_SKIP_MULTICAST | GAA_FLAG_SKIP_DNS_SERVER,
                                   nullptr, addrs, &sz);
    }
    if (ret != NO_ERROR) return "127.0.0.1";
    for (auto* a = addrs; a; a = a->Next) {
        if (a->OperStatus != IfOperStatusUp) continue;
        if (a->IfType == IF_TYPE_SOFTWARE_LOOPBACK) continue;
        for (auto* ua = a->FirstUnicastAddress; ua; ua = ua->Next) {
            if (ua->Address.lpSockaddr && ua->Address.lpSockaddr->sa_family == AF_INET) {
                auto* sin = reinterpret_cast<sockaddr_in*>(ua->Address.lpSockaddr);
                char ip[64]{};
                if (inet_ntop(AF_INET, &sin->sin_addr, ip, sizeof(ip))) {
                    std::string s(ip);
                    if (s.rfind("169.254.", 0) != 0 && s != "127.0.0.1") {
                        return s;
                    }
                }
            }
        }
    }
    return "127.0.0.1";
}

bool send_all(SOCKET s, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        const int n = send(s, data + sent, static_cast<int>(len - sent), 0);
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

std::string extract_query_param(const std::string& target, const std::string& name) {
    const size_t q = target.find('?');
    if (q == std::string::npos) return "";
    const std::string qs = target.substr(q + 1);
    const std::string key = name + "=";
    size_t pos = 0;
    while (pos < qs.size()) {
        const size_t amp = qs.find('&', pos);
        const std::string part = (amp == std::string::npos) ? qs.substr(pos) : qs.substr(pos, amp - pos);
        if (part.rfind(key, 0) == 0) {
            return part.substr(key.size());
        }
        if (amp == std::string::npos) break;
        pos = amp + 1;
    }
    return "";
}

}  // namespace

SubtitleWebServer::~SubtitleWebServer() {
    stop();
}

bool SubtitleWebServer::start(int port, bool allow_lan, std::string& err) {
    stop();
    WSADATA wsa{};
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        err = "WSAStartup failed";
        return false;
    }

    port_ = port;
    allow_lan_ = allow_lan;
    token_ = allow_lan ? generate_token() : "";
    lan_ip_ = allow_lan ? detect_lan_ipv4() : "127.0.0.1";

    SOCKET ls = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (ls == INVALID_SOCKET) {
        err = "socket() failed";
        return false;
    }
    BOOL reuse = TRUE;
    setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&reuse), sizeof(reuse));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<u_short>(port_));
    if (allow_lan_) {
        addr.sin_addr.s_addr = htonl(INADDR_ANY);
    } else {
        inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    }

    if (bind(ls, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == SOCKET_ERROR) {
        err = "bind() failed on port " + std::to_string(port_);
        closesocket(ls);
        return false;
    }
    if (listen(ls, 8) == SOCKET_ERROR) {
        err = "listen() failed";
        closesocket(ls);
        return false;
    }

    listen_sock_ = static_cast<uintptr_t>(ls);
    stop_flag_.store(false);
    accept_thread_ = std::thread(&SubtitleWebServer::accept_loop, this);
    return true;
}

void SubtitleWebServer::stop() {
    stop_flag_.store(true);
    if (listen_sock_ != static_cast<uintptr_t>(~0ULL)) {
        closesocket(static_cast<SOCKET>(listen_sock_));
        listen_sock_ = static_cast<uintptr_t>(~0ULL);
    }
    {
        std::lock_guard<std::mutex> lk(clients_mu_);
        for (uintptr_t sv : sse_clients_) {
            closesocket(static_cast<SOCKET>(sv));
        }
        sse_clients_.clear();
    }
    if (accept_thread_.joinable()) {
        accept_thread_.join();
    }
}

std::string SubtitleWebServer::local_url() const {
    return "http://127.0.0.1:" + std::to_string(port_) + "/";
}

std::string SubtitleWebServer::lan_url() const {
    if (!allow_lan_) return local_url();
    return "http://" + lan_ip_ + ":" + std::to_string(port_) + "/?token=" + token_;
}

void SubtitleWebServer::broadcast_json(const std::string& json_payload) {
    const std::string frame = "data: " + json_payload + "\n\n";
    {
        std::lock_guard<std::mutex> lk(clients_mu_);
        if (history_.size() >= 20) history_.pop_front();
        history_.push_back(json_payload);
    }
    send_to_sse_clients(frame);
}

void SubtitleWebServer::set_style(int font_size, int border_size, bool show_en) {
    char buf[160];
    std::snprintf(buf, sizeof(buf),
                  "{\"type\":\"style\",\"font_size\":%d,\"border_size\":%d,\"show_en\":%s}",
                  font_size, border_size, show_en ? "true" : "false");
    std::string frame;
    {
        std::lock_guard<std::mutex> lk(clients_mu_);
        style_json_ = buf;
        frame = "data: " + style_json_ + "\n\n";
    }
    send_to_sse_clients(frame);
}

void SubtitleWebServer::send_to_sse_clients(const std::string& sse_frame) {
    std::lock_guard<std::mutex> lk(clients_mu_);
    std::vector<uintptr_t> alive;
    alive.reserve(sse_clients_.size());
    for (uintptr_t sv : sse_clients_) {
        SOCKET s = static_cast<SOCKET>(sv);
        if (send_all(s, sse_frame.data(), sse_frame.size())) {
            alive.push_back(sv);
        } else {
            closesocket(s);
        }
    }
    sse_clients_.swap(alive);
}

void SubtitleWebServer::accept_loop() {
    DWORD last_ping = GetTickCount();
    while (!stop_flag_.load()) {
        SOCKET ls = static_cast<SOCKET>(listen_sock_);
        if (ls == INVALID_SOCKET) break;

        fd_set rfds;
        FD_ZERO(&rfds);
        FD_SET(ls, &rfds);
        timeval tv{0, 250000};
        const int sel = select(0, &rfds, nullptr, nullptr, &tv);
        if (sel > 0 && FD_ISSET(ls, &rfds)) {
            sockaddr_in cli{};
            int cli_len = sizeof(cli);
            SOCKET cs = accept(ls, reinterpret_cast<sockaddr*>(&cli), &cli_len);
            if (cs != INVALID_SOCKET) {
                DWORD snd_to = 1500;
                DWORD rcv_to = 1500;
                setsockopt(cs, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&snd_to), sizeof(snd_to));
                setsockopt(cs, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&rcv_to), sizeof(rcv_to));
                const bool is_loopback = (ntohl(cli.sin_addr.s_addr) == INADDR_LOOPBACK);
                handle_client(static_cast<uintptr_t>(cs), is_loopback);
            }
        }

        const DWORD now = GetTickCount();
        if (now - last_ping >= 15000) {
            last_ping = now;
            send_to_sse_clients(": ping\n\n");
        }
    }
}

void SubtitleWebServer::handle_client(uintptr_t sock_val, bool is_loopback) {
    SOCKET s = static_cast<SOCKET>(sock_val);
    char req[2048]{};
    const int n = recv(s, req, sizeof(req) - 1, 0);
    if (n <= 0) {
        closesocket(s);
        return;
    }

    // Parse request line: GET /path HTTP/1.1
    std::string req_str(req, static_cast<size_t>(n));
    const size_t eol = req_str.find("\r\n");
    const std::string line = (eol == std::string::npos) ? req_str : req_str.substr(0, eol);
    const size_t sp1 = line.find(' ');
    const size_t sp2 = (sp1 == std::string::npos) ? std::string::npos : line.find(' ', sp1 + 1);
    if (sp1 == std::string::npos || sp2 == std::string::npos) {
        const char* bad = "HTTP/1.1 400 Bad Request\r\nConnection: close\r\n\r\n";
        send_all(s, bad, std::strlen(bad));
        closesocket(s);
        return;
    }
    const std::string method = line.substr(0, sp1);
    const std::string target = line.substr(sp1 + 1, sp2 - sp1 - 1);
    if (method != "GET") {
        const char* mna = "HTTP/1.1 405 Method Not Allowed\r\nConnection: close\r\n\r\n";
        send_all(s, mna, std::strlen(mna));
        closesocket(s);
        return;
    }

    // Enforce session token for non-loopback LAN clients
    if (!is_loopback) {
        if (!allow_lan_ || token_.empty() || extract_query_param(target, "token") != token_) {
            const char* forb = "HTTP/1.1 403 Forbidden\r\nContent-Type: text/plain\r\nConnection: close\r\n\r\nForbidden: missing or invalid token";
            send_all(s, forb, std::strlen(forb));
            closesocket(s);
            return;
        }
    }

    const size_t q = target.find('?');
    const std::string path = (q == std::string::npos) ? target : target.substr(0, q);

    if (path == "/" || path == "/index.html") {
        const size_t html_len = std::strlen(kIndexHtml);
        std::string hdr =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/html; charset=utf-8\r\n"
            "Cache-Control: no-store\r\n"
            "X-Content-Type-Options: nosniff\r\n"
            "Content-Length: " + std::to_string(html_len) + "\r\n"
            "Connection: close\r\n\r\n";
        send_all(s, hdr.data(), hdr.size());
        send_all(s, kIndexHtml, html_len);
        closesocket(s);
        return;
    }

    if (path == "/events") {
        std::lock_guard<std::mutex> lk(clients_mu_);
        if (sse_clients_.size() >= 8) {
            const char* busy = "HTTP/1.1 503 Service Unavailable\r\nConnection: close\r\n\r\nToo many clients";
            send_all(s, busy, std::strlen(busy));
            closesocket(s);
            return;
        }
        const char* hdr =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream; charset=utf-8\r\n"
            "Cache-Control: no-cache\r\n"
            "Connection: keep-alive\r\n\r\n: connected\n\n";
        if (!send_all(s, hdr, std::strlen(hdr))) {
            closesocket(s);
            return;
        }
        if (!style_json_.empty()) {
            const std::string sf = "data: " + style_json_ + "\n\n";
            (void)send_all(s, sf.data(), sf.size());
        }
        if (!history_.empty()) {
            const std::string last = "data: " + history_.back() + "\n\n";
            (void)send_all(s, last.data(), last.size());
        }
        sse_clients_.push_back(sock_val);
        return;
    }

    const char* nf = "HTTP/1.1 404 Not Found\r\nConnection: close\r\n\r\nNot Found";
    send_all(s, nf, std::strlen(nf));
    closesocket(s);
}

bool SubtitleWebServer::self_check_http_200(std::string& err) const {
    SOCKET s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (s == INVALID_SOCKET) {
        err = "self_check socket() failed";
        return false;
    }
    DWORD to = 1500;
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&to), sizeof(to));
    setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&to), sizeof(to));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<u_short>(port_));
    inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (connect(s, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == SOCKET_ERROR) {
        err = "self_check connect() failed";
        closesocket(s);
        return false;
    }
    const char* req = "GET / HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
    send_all(s, req, std::strlen(req));
    char resp[128]{};
    const int n = recv(s, resp, sizeof(resp) - 1, 0);
    closesocket(s);
    if (n <= 0) {
        err = "self_check recv() empty";
        return false;
    }
    if (std::string(resp, static_cast<size_t>(n)).find("200 OK") == std::string::npos) {
        err = "self_check expected HTTP 200 OK";
        return false;
    }
    return true;
}

}  // namespace eft
