#pragma once

#include "audio_features.h"

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace eft {

struct AudioDeviceInfo {
    std::string id;
    std::string name;
    bool is_default = false;
};

struct CaptureSnapshot {
    std::vector<float> window;
    uint64_t generation = 0;
    uint64_t samples_written = 0;
    double last_packet_sec = 0.0;
    std::string active_device_name;
    bool connected = false;
};

// Enumerates ONLY active Windows Core Audio render endpoints (eRender) for loopback capture.
// Never enumerates or opens microphones (eCapture).
std::vector<AudioDeviceInfo> list_render_devices();

class WasapiLoopbackCapture {
public:
    WasapiLoopbackCapture() = default;
    ~WasapiLoopbackCapture();
    WasapiLoopbackCapture(const WasapiLoopbackCapture&) = delete;
    WasapiLoopbackCapture& operator=(const WasapiLoopbackCapture&) = delete;

    bool start(const std::string& device_id);
    void stop();
    void switch_device(const std::string& device_id);

    CaptureSnapshot read_snapshot() const;
    std::string active_device_name() const;
    bool is_connected() const { return connected_.load(); }

private:
    void thread_main();
    void append_16k(const float* samples, size_t n, double now_sec);

    mutable std::mutex mutex_;
    std::vector<float> ring_ = std::vector<float>(kWindowSamples, 0.0f);
    uint64_t generation_ = 0;
    uint64_t samples_written_ = 0;
    double last_packet_sec_ = 0.0;
    std::string desired_device_id_;
    std::string active_device_name_;
    std::atomic<bool> stop_flag_{false};
    std::atomic<bool> reconnect_flag_{false};
    std::atomic<bool> connected_{false};
    std::thread worker_;
};

}  // namespace eft
