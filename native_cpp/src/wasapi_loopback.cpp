#include "wasapi_loopback.h"

#include "config.h"

#include <windows.h>
#include <initguid.h>
#include <mmdeviceapi.h>
#include <audioclient.h>
#include <propkey.h>
#include <propvarutil.h>
#include <functiondiscoverykeys_devpkey.h>

#include <chrono>
#include <cstring>

namespace eft {

namespace {

double monotonic_now_sec() {
    static const auto t0 = std::chrono::steady_clock::now();
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

std::string get_device_friendly_name(IMMDevice* dev) {
    IPropertyStore* store = nullptr;
    if (FAILED(dev->OpenPropertyStore(STGM_READ, &store)) || !store) {
        return "Audio Output";
    }
    PROPVARIANT var;
    PropVariantInit(&var);
    std::string name = "Audio Output";
    if (SUCCEEDED(store->GetValue(PKEY_Device_FriendlyName, &var)) && var.vt == VT_LPWSTR && var.pwszVal) {
        name = wide_to_utf8(var.pwszVal);
    }
    PropVariantClear(&var);
    store->Release();
    return name;
}

std::string get_device_id_str(IMMDevice* dev) {
    LPWSTR id = nullptr;
    if (FAILED(dev->GetId(&id)) || !id) return "";
    std::string s = wide_to_utf8(id);
    CoTaskMemFree(id);
    return s;
}

enum class SampleFmt { Float32, Pcm16, Pcm24, Pcm32, Unknown };

SampleFmt detect_format(const WAVEFORMATEX* wfx) {
    if (!wfx) return SampleFmt::Unknown;
    WORD tag = wfx->wFormatTag;
    WORD bps = wfx->wBitsPerSample;
    if (tag == WAVE_FORMAT_EXTENSIBLE && wfx->cbSize >= 22) {
        const auto* ext = reinterpret_cast<const WAVEFORMATEXTENSIBLE*>(wfx);
        if (ext->SubFormat == KSDATAFORMAT_SUBTYPE_IEEE_FLOAT) {
            tag = WAVE_FORMAT_IEEE_FLOAT;
        } else if (ext->SubFormat == KSDATAFORMAT_SUBTYPE_PCM) {
            tag = WAVE_FORMAT_PCM;
        }
    }
    if (tag == WAVE_FORMAT_IEEE_FLOAT && bps == 32) return SampleFmt::Float32;
    if (tag == WAVE_FORMAT_PCM && bps == 16) return SampleFmt::Pcm16;
    if (tag == WAVE_FORMAT_PCM && bps == 24) return SampleFmt::Pcm24;
    if (tag == WAVE_FORMAT_PCM && bps == 32) return SampleFmt::Pcm32;
    return SampleFmt::Unknown;
}

}  // namespace

std::vector<AudioDeviceInfo> list_render_devices() {
    std::vector<AudioDeviceInfo> result;
    const HRESULT hr_com = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    const bool did_init = SUCCEEDED(hr_com);

    IMMDeviceEnumerator* enumerator = nullptr;
    HRESULT hr = CoCreateInstance(__uuidof(MMDeviceEnumerator), nullptr, CLSCTX_ALL,
                                  __uuidof(IMMDeviceEnumerator), reinterpret_cast<void**>(&enumerator));
    if (SUCCEEDED(hr) && enumerator) {
        std::string default_id;
        IMMDevice* def_dev = nullptr;
        if (SUCCEEDED(enumerator->GetDefaultAudioEndpoint(eRender, eConsole, &def_dev)) && def_dev) {
            default_id = get_device_id_str(def_dev);
            def_dev->Release();
        }

        IMMDeviceCollection* col = nullptr;
        if (SUCCEEDED(enumerator->EnumAudioEndpoints(eRender, DEVICE_STATE_ACTIVE, &col)) && col) {
            UINT count = 0;
            if (SUCCEEDED(col->GetCount(&count))) {
                for (UINT i = 0; i < count; ++i) {
                    IMMDevice* dev = nullptr;
                    if (SUCCEEDED(col->Item(i, &dev)) && dev) {
                        AudioDeviceInfo info;
                        info.id = get_device_id_str(dev);
                        info.name = get_device_friendly_name(dev);
                        info.is_default = (!default_id.empty() && info.id == default_id);
                        result.push_back(std::move(info));
                        dev->Release();
                    }
                }
            }
            col->Release();
        }
        enumerator->Release();
    }

    if (did_init) CoUninitialize();
    return result;
}

WasapiLoopbackCapture::~WasapiLoopbackCapture() {
    stop();
}

bool WasapiLoopbackCapture::start(const std::string& device_id) {
    stop();
    {
        std::lock_guard<std::mutex> lk(mutex_);
        desired_device_id_ = device_id;
        std::fill(ring_.begin(), ring_.end(), 0.0f);
        generation_ = 0;
        samples_written_ = 0;
        last_packet_sec_ = 0.0;
    }
    stop_flag_.store(false);
    reconnect_flag_.store(false);
    worker_ = std::thread(&WasapiLoopbackCapture::thread_main, this);
    return true;
}

void WasapiLoopbackCapture::stop() {
    stop_flag_.store(true);
    if (worker_.joinable()) {
        worker_.join();
    }
    connected_.store(false);
}

void WasapiLoopbackCapture::switch_device(const std::string& device_id) {
    {
        std::lock_guard<std::mutex> lk(mutex_);
        desired_device_id_ = device_id;
        std::fill(ring_.begin(), ring_.end(), 0.0f);
        generation_ = 0;
        samples_written_ = 0;
        last_packet_sec_ = 0.0;
    }
    reconnect_flag_.store(true);
}

CaptureSnapshot WasapiLoopbackCapture::read_snapshot() const {
    CaptureSnapshot snap;
    std::lock_guard<std::mutex> lk(mutex_);
    snap.window = ring_;
    snap.generation = generation_;
    snap.samples_written = samples_written_;
    snap.last_packet_sec = last_packet_sec_;
    snap.active_device_name = active_device_name_;
    snap.connected = connected_.load();
    return snap;
}

std::string WasapiLoopbackCapture::active_device_name() const {
    std::lock_guard<std::mutex> lk(mutex_);
    return active_device_name_;
}

void WasapiLoopbackCapture::append_16k(const float* samples, size_t n, double now_sec) {
    if (n == 0) return;
    std::lock_guard<std::mutex> lk(mutex_);
    const size_t w = ring_.size();
    if (n >= w) {
        std::memcpy(ring_.data(), samples + (n - w), w * sizeof(float));
    } else {
        std::memmove(ring_.data(), ring_.data() + n, (w - n) * sizeof(float));
        std::memcpy(ring_.data() + (w - n), samples, n * sizeof(float));
    }
    samples_written_ += n;
    ++generation_;
    last_packet_sec_ = now_sec;
}

void WasapiLoopbackCapture::thread_main() {
    const HRESULT hr_com = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    const bool did_init = SUCCEEDED(hr_com);

    while (!stop_flag_.load()) {
        reconnect_flag_.store(false);
        std::string target_id;
        {
            std::lock_guard<std::mutex> lk(mutex_);
            target_id = desired_device_id_;
        }

        IMMDeviceEnumerator* enumerator = nullptr;
        IMMDevice* device = nullptr;
        IAudioClient* client = nullptr;
        IAudioCaptureClient* capture = nullptr;
        WAVEFORMATEX* wfx = nullptr;

        HRESULT hr = CoCreateInstance(__uuidof(MMDeviceEnumerator), nullptr, CLSCTX_ALL,
                                      __uuidof(IMMDeviceEnumerator), reinterpret_cast<void**>(&enumerator));
        if (SUCCEEDED(hr) && enumerator) {
            if (!target_id.empty()) {
                const std::wstring wid = utf8_to_wide(target_id);
                hr = enumerator->GetDevice(wid.c_str(), &device);
                if (FAILED(hr)) {
                    // Fallback to default render endpoint if saved device vanished
                    hr = enumerator->GetDefaultAudioEndpoint(eRender, eConsole, &device);
                }
            } else {
                hr = enumerator->GetDefaultAudioEndpoint(eRender, eConsole, &device);
            }
        }

        if (SUCCEEDED(hr) && device) {
            const std::string friendly = get_device_friendly_name(device);
            hr = device->Activate(__uuidof(IAudioClient), CLSCTX_ALL, nullptr, reinterpret_cast<void**>(&client));
            if (SUCCEEDED(hr) && client) {
                hr = client->GetMixFormat(&wfx);
            }
            const SampleFmt fmt = detect_format(wfx);
            if (SUCCEEDED(hr) && wfx && fmt != SampleFmt::Unknown) {
                // Shared-mode loopback (100 ms buffer)
                const REFERENCE_TIME buf_dur = 1000000;
                hr = client->Initialize(AUDCLNT_SHAREMODE_SHARED, AUDCLNT_STREAMFLAGS_LOOPBACK,
                                        buf_dur, 0, wfx, nullptr);
            } else if (SUCCEEDED(hr)) {
                hr = E_FAIL;
            }
            if (SUCCEEDED(hr)) {
                hr = client->GetService(__uuidof(IAudioCaptureClient), reinterpret_cast<void**>(&capture));
            }
            if (SUCCEEDED(hr)) {
                hr = client->Start();
            }

            if (SUCCEEDED(hr) && capture && wfx) {
                const int src_sr = static_cast<int>(wfx->nSamplesPerSec);
                const int src_ch = static_cast<int>(wfx->nChannels);
                const SampleFmt sfmt = detect_format(wfx);
                const size_t block_align = wfx->nBlockAlign;
                const float inv_ch = 1.0f / static_cast<float>(std::max(1, src_ch));

                {
                    std::lock_guard<std::mutex> lk(mutex_);
                    active_device_name_ = friendly;
                }
                connected_.store(true);

                StreamingResampler resampler(src_sr, kSampleRate);
                std::vector<float> mono_buf;
                std::vector<float> out_16k;

                while (!stop_flag_.load() && !reconnect_flag_.load()) {
                    UINT32 packet_frames = 0;
                    hr = capture->GetNextPacketSize(&packet_frames);
                    if (hr == AUDCLNT_E_DEVICE_INVALIDATED) break;
                    if (FAILED(hr)) break;

                    bool got_any = false;
                    while (packet_frames > 0 && !stop_flag_.load() && !reconnect_flag_.load()) {
                        BYTE* data = nullptr;
                        UINT32 num_frames = 0;
                        DWORD flags = 0;
                        hr = capture->GetBuffer(&data, &num_frames, &flags, nullptr, nullptr);
                        if (hr == AUDCLNT_E_DEVICE_INVALIDATED) break;
                        if (FAILED(hr)) break;

                        got_any = true;
                        mono_buf.assign(num_frames, 0.0f);
                        if (!(flags & AUDCLNT_BUFFERFLAGS_SILENT) && data && num_frames > 0) {
                            const size_t bps = block_align / static_cast<size_t>(std::max(1, src_ch));
                            for (UINT32 i = 0; i < num_frames; ++i) {
                                const BYTE* frame = data + static_cast<size_t>(i) * block_align;
                                float sum = 0.0f;
                                for (int c = 0; c < src_ch; ++c) {
                                    const BYTE* sp = frame + static_cast<size_t>(c) * bps;
                                    float v = 0.0f;
                                    if (sfmt == SampleFmt::Float32) {
                                        std::memcpy(&v, sp, 4);
                                    } else if (sfmt == SampleFmt::Pcm16) {
                                        int16_t s = 0;
                                        std::memcpy(&s, sp, 2);
                                        v = static_cast<float>(s) / 32768.0f;
                                    } else if (sfmt == SampleFmt::Pcm24) {
                                        int32_t s = static_cast<int32_t>(sp[0]) | (static_cast<int32_t>(sp[1]) << 8) |
                                                    (static_cast<int32_t>(sp[2]) << 16);
                                        if (s & 0x800000) s |= ~0xFFFFFF;
                                        v = static_cast<float>(s) / 8388608.0f;
                                    } else if (sfmt == SampleFmt::Pcm32) {
                                        int32_t s = 0;
                                        std::memcpy(&s, sp, 4);
                                        v = static_cast<float>(static_cast<double>(s) / 2147483648.0);
                                    }
                                    sum += v;
                                }
                                mono_buf[i] = sum * inv_ch;
                            }
                        }
                        capture->ReleaseBuffer(num_frames);

                        out_16k.clear();
                        resampler.process(mono_buf.data(), mono_buf.size(), out_16k);
                        if (!out_16k.empty()) {
                            append_16k(out_16k.data(), out_16k.size(), monotonic_now_sec());
                        }

                        hr = capture->GetNextPacketSize(&packet_frames);
                        if (FAILED(hr)) break;
                    }

                    if (hr == AUDCLNT_E_DEVICE_INVALIDATED || FAILED(hr)) break;
                    if (!got_any) {
                        Sleep(10);
                    }
                }
                connected_.store(false);
                client->Stop();
            }
        }

        if (wfx) CoTaskMemFree(wfx);
        if (capture) capture->Release();
        if (client) client->Release();
        if (device) device->Release();
        if (enumerator) enumerator->Release();

        if (!stop_flag_.load() && !reconnect_flag_.load()) {
            Sleep(500);
        }
    }

    if (did_init) CoUninitialize();
}

}  // namespace eft
