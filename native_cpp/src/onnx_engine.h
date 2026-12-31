#pragma once

#include "labels_store.h"

#include <windows.h>
#include <string>

struct OrtApi;
struct OrtEnv;
struct OrtSession;
struct OrtMemoryInfo;

namespace eft {

struct InferenceResult {
    int class_idx = 0;
    std::string label_key;
    std::string category;
    std::string en_text;
    std::string zh_text;
    float bg_prob = 0.0f;
    float top1_prob = 0.0f;
    float top2_prob = 0.0f;
    float rms = 0.0f;
    float active_rms = 0.0f;
    double infer_ms = 0.0;
    std::string action_type = "chatter";
    std::string priority = "low";
    bool needs_manual_review = false;
    double clip_duration_sec = 2.0;
};

class OnnxVoiceEngine {
public:
    OnnxVoiceEngine() = default;
    ~OnnxVoiceEngine();
    OnnxVoiceEngine(const OnnxVoiceEngine&) = delete;
    OnnxVoiceEngine& operator=(const OnnxVoiceEngine&) = delete;

    // Loads onnxruntime.dll strictly from dll_dir, validates labels.json SHA-256 and output class count.
    bool init(const std::wstring& dll_dir, const std::wstring& onnx_path, const std::wstring& labels_path,
              int intra_threads, std::string& err);

    bool predict_window(const float* audio_16k, size_t len, InferenceResult& out, std::string& err);

    size_t num_classes() const { return manifest_.labels.size(); }
    const LabelsManifest& manifest() const { return manifest_; }
    const std::string& ort_version() const { return ort_version_; }

private:
    bool check_status(void* status, const char* ctx, std::string& err);

    HMODULE ort_dll_ = nullptr;
    const OrtApi* api_ = nullptr;
    OrtEnv* env_ = nullptr;
    OrtSession* session_ = nullptr;
    OrtMemoryInfo* mem_info_ = nullptr;
    std::string input_name_;
    std::string output_name_;
    std::string ort_version_;
    LabelsManifest manifest_;
};

}  // namespace eft
