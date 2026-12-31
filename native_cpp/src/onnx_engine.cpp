#include "onnx_engine.h"

#include "audio_features.h"
#include "config.h"

#include <onnxruntime_c_api.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <vector>

namespace eft {

OnnxVoiceEngine::~OnnxVoiceEngine() {
    if (api_) {
        if (session_) api_->ReleaseSession(session_);
        if (mem_info_) api_->ReleaseMemoryInfo(mem_info_);
        if (env_) api_->ReleaseEnv(env_);
    }
    session_ = nullptr;
    mem_info_ = nullptr;
    env_ = nullptr;
    api_ = nullptr;
    if (ort_dll_) {
        FreeLibrary(ort_dll_);
        ort_dll_ = nullptr;
    }
}

bool OnnxVoiceEngine::check_status(void* st_ptr, const char* ctx, std::string& err) {
    if (!st_ptr) return true;
    auto* st = static_cast<OrtStatus*>(st_ptr);
    const char* msg = api_->GetErrorMessage(st);
    err = std::string(ctx) + ": " + (msg ? msg : "unknown ORT error");
    api_->ReleaseStatus(st);
    return false;
}

bool OnnxVoiceEngine::init(const std::wstring& dll_dir, const std::wstring& onnx_path, const std::wstring& labels_path,
                           int intra_threads, std::string& err) {
    if (!load_and_verify_labels(labels_path, manifest_, err)) {
        return false;
    }

    const std::wstring dll_path = dll_dir + L"\\onnxruntime.dll";
    ort_dll_ = LoadLibraryExW(dll_path.c_str(), nullptr,
                              LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    if (!ort_dll_) {
        err = "Failed to load onnxruntime.dll from application directory (err=" + std::to_string(GetLastError()) + ")";
        return false;
    }

    using GetApiBaseFn = const OrtApiBase*(ORT_API_CALL*)(void);
    auto get_base = reinterpret_cast<GetApiBaseFn>(GetProcAddress(ort_dll_, "OrtGetApiBase"));
    if (!get_base) {
        err = "onnxruntime.dll missing OrtGetApiBase export";
        return false;
    }
    const OrtApiBase* base = get_base();
    if (!base) {
        err = "OrtGetApiBase returned null";
        return false;
    }
    ort_version_ = base->GetVersionString() ? base->GetVersionString() : "unknown";
    api_ = base->GetApi(17);
    if (!api_) {
        err = "onnxruntime.dll does not support ORT C API v17";
        return false;
    }

    if (!check_status(api_->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "eft_voice", &env_), "CreateEnv", err)) {
        return false;
    }

    OrtSessionOptions* opts = nullptr;
    if (!check_status(api_->CreateSessionOptions(&opts), "CreateSessionOptions", err)) {
        return false;
    }
    const bool ok_opts =
        check_status(api_->SetIntraOpNumThreads(opts, std::max(1, intra_threads)), "SetIntraOpNumThreads", err) &&
        check_status(api_->SetInterOpNumThreads(opts, 1), "SetInterOpNumThreads", err) &&
        check_status(api_->SetSessionExecutionMode(opts, ORT_SEQUENTIAL), "SetSessionExecutionMode", err) &&
        check_status(api_->SetSessionGraphOptimizationLevel(opts, ORT_ENABLE_ALL), "SetSessionGraphOptimizationLevel", err) &&
        check_status(api_->AddSessionConfigEntry(opts, "session.intra_op.allow_spinning", "0"), "AddSessionConfigEntry", err);
    if (!ok_opts) {
        api_->ReleaseSessionOptions(opts);
        return false;
    }

    const bool ok_sess = check_status(api_->CreateSession(env_, onnx_path.c_str(), opts, &session_), "CreateSession", err);
    api_->ReleaseSessionOptions(opts);
    if (!ok_sess) return false;

    if (!check_status(api_->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mem_info_), "CreateCpuMemoryInfo", err)) {
        return false;
    }

    OrtAllocator* alloc = nullptr;
    if (!check_status(api_->GetAllocatorWithDefaultOptions(&alloc), "GetAllocatorWithDefaultOptions", err)) {
        return false;
    }

    char* in_name = nullptr;
    char* out_name = nullptr;
    if (!check_status(api_->SessionGetInputName(session_, 0, alloc, &in_name), "SessionGetInputName", err)) {
        return false;
    }
    input_name_ = in_name;
    (void)alloc->Free(alloc, in_name);

    if (!check_status(api_->SessionGetOutputName(session_, 0, alloc, &out_name), "SessionGetOutputName", err)) {
        return false;
    }
    output_name_ = out_name;
    (void)alloc->Free(alloc, out_name);

    OrtTypeInfo* out_ti = nullptr;
    if (!check_status(api_->SessionGetOutputTypeInfo(session_, 0, &out_ti), "SessionGetOutputTypeInfo", err)) {
        return false;
    }
    const OrtTensorTypeAndShapeInfo* shape_info = nullptr;
    if (!check_status(api_->CastTypeInfoToTensorInfo(out_ti, &shape_info), "CastTypeInfoToTensorInfo", err)) {
        api_->ReleaseTypeInfo(out_ti);
        return false;
    }
    size_t dim_count = 0;
    (void)api_->GetDimensionsCount(shape_info, &dim_count);
    std::vector<int64_t> dims(dim_count, 0);
    if (dim_count > 0) {
        (void)api_->GetDimensions(shape_info, dims.data(), dim_count);
    }
    api_->ReleaseTypeInfo(out_ti);

    if (dim_count >= 1 && dims.back() > 0 && static_cast<size_t>(dims.back()) != manifest_.labels.size()) {
        err = "ONNX class count (" + std::to_string(dims.back()) + ") != labels.json (" +
              std::to_string(manifest_.labels.size()) + ")";
        return false;
    }
    return true;
}

bool OnnxVoiceEngine::predict_window(const float* audio_16k, size_t len, InferenceResult& out, std::string& err) {
    const auto t0 = std::chrono::steady_clock::now();

    std::vector<float> win(static_cast<size_t>(kWindowSamples), 0.0f);
    pad_or_crop_window(audio_16k, len, win.data(), kWindowSamples, true);
    const float rms = compute_rms(win.data(), kWindowSamples);
    const float active_rms = compute_active_rms(win.data(), kWindowSamples, 1600);

    std::vector<float> mel(static_cast<size_t>(kNMels * kTargetFrames), 0.0f);
    compute_log_mel(win.data(), kWindowSamples, mel.data(), true);

    const int64_t in_dims[4] = {1, 1, kNMels, kTargetFrames};
    OrtValue* in_tensor = nullptr;
    if (!check_status(
            api_->CreateTensorWithDataAsOrtValue(mem_info_, mel.data(), mel.size() * sizeof(float), in_dims, 4,
                                                  ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &in_tensor),
            "CreateTensorWithDataAsOrtValue", err)) {
        return false;
    }

    const char* in_names[1] = {input_name_.c_str()};
    const char* out_names[1] = {output_name_.c_str()};
    OrtValue* out_tensor = nullptr;
    const bool ok_run = check_status(
        api_->Run(session_, nullptr, in_names, &in_tensor, 1, out_names, 1, &out_tensor),
        "Run", err);
    api_->ReleaseValue(in_tensor);
    if (!ok_run) return false;

    float* logits = nullptr;
    if (!check_status(api_->GetTensorMutableData(out_tensor, reinterpret_cast<void**>(&logits)), "GetTensorMutableData", err)) {
        api_->ReleaseValue(out_tensor);
        return false;
    }

    const size_t n_cls = manifest_.labels.size();
    float max_l = logits[0];
    for (size_t i = 1; i < n_cls; ++i) {
        if (logits[i] > max_l) max_l = logits[i];
    }
    std::vector<float> probs(n_cls, 0.0f);
    double sum_exp = 0.0;
    for (size_t i = 0; i < n_cls; ++i) {
        const double e = std::exp(static_cast<double>(logits[i] - max_l));
        probs[i] = static_cast<float>(e);
        sum_exp += e;
    }
    api_->ReleaseValue(out_tensor);

    const float inv_sum = (sum_exp > 0.0) ? static_cast<float>(1.0 / sum_exp) : 0.0f;
    size_t idx1 = 0, idx2 = 1;
    float p1 = -1.0f, p2 = -1.0f;
    for (size_t i = 0; i < n_cls; ++i) {
        const float p = probs[i] * inv_sum;
        probs[i] = p;
        if (p > p1) {
            p2 = p1;
            idx2 = idx1;
            p1 = p;
            idx1 = i;
        } else if (p > p2) {
            p2 = p;
            idx2 = i;
        }
    }
    (void)idx2;

    const auto& meta = manifest_.labels[idx1];
    const auto t1 = std::chrono::steady_clock::now();
    const double infer_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    out = InferenceResult{};
    out.class_idx = static_cast<int>(idx1);
    out.label_key = meta.label_key;
    out.category = meta.category;
    out.en_text = meta.en_text;
    out.zh_text = meta.zh_text;
    out.bg_prob = probs[0];
    out.top1_prob = p1;
    out.top2_prob = std::max(0.0f, p2);
    out.rms = rms;
    out.active_rms = active_rms;
    out.infer_ms = infer_ms;
    out.action_type = meta.action_type;
    out.priority = meta.priority;
    out.needs_manual_review = meta.needs_manual_review;
    out.clip_duration_sec = meta.max_duration_sec > 0.0 ? meta.max_duration_sec : meta.duration_sec;
    return true;
}

}  // namespace eft
