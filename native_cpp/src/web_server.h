#pragma once

#include <atomic>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace eft {

class SubtitleWebServer {
public:
    SubtitleWebServer() = default;
    ~SubtitleWebServer();
    SubtitleWebServer(const SubtitleWebServer&) = delete;
    SubtitleWebServer& operator=(const SubtitleWebServer&) = delete;

    // Default: loopback-only (127.0.0.1). When allow_lan=true, binds 0.0.0.0 and enforces a random session token.
    bool start(int port, bool allow_lan, std::string& err);
    void stop();

    void broadcast_json(const std::string& json_payload);
    void set_style(int font_size, int border_size, bool show_en);
    std::string local_url() const;
    std::string lan_url() const;
    bool allow_lan() const { return allow_lan_; }
    int port() const { return port_; }
    std::string token() const { return token_; }

    // Simple internal loopback health check for --self-test.
    bool self_check_http_200(std::string& err) const;

private:
    void accept_loop();
    void handle_client(uintptr_t sock_val, bool is_loopback);
    void send_to_sse_clients(const std::string& sse_frame);

    int port_ = 18765;
    bool allow_lan_ = false;
    std::string token_;
    std::string lan_ip_;
    std::atomic<bool> stop_flag_{false};
    uintptr_t listen_sock_ = static_cast<uintptr_t>(~0ULL);
    std::thread accept_thread_;

    std::mutex clients_mu_;
    std::vector<uintptr_t> sse_clients_;
    std::deque<std::string> history_;
    std::string style_json_;
};

}  // namespace eft
