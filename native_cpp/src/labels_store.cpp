#include "labels_store.h"

#include "json_lite.h"

#include <windows.h>
#include <bcrypt.h>

#include <cstdio>
#include <fstream>
#include <sstream>

namespace eft {

bool sha256_hex(const std::string& data, std::string& out_hex, std::string& err) {
    BCRYPT_ALG_HANDLE alg = nullptr;
    NTSTATUS st = BCryptOpenAlgorithmProvider(&alg, BCRYPT_SHA256_ALGORITHM, nullptr, 0);
    if (st != 0) {
        err = "BCryptOpenAlgorithmProvider failed";
        return false;
    }
    DWORD obj_len = 0, cb = 0, hash_len = 0;
    st = BCryptGetProperty(alg, BCRYPT_OBJECT_LENGTH, reinterpret_cast<PUCHAR>(&obj_len), sizeof(obj_len), &cb, 0);
    if (st != 0) {
        BCryptCloseAlgorithmProvider(alg, 0);
        err = "BCryptGetProperty(OBJECT_LENGTH) failed";
        return false;
    }
    st = BCryptGetProperty(alg, BCRYPT_HASH_LENGTH, reinterpret_cast<PUCHAR>(&hash_len), sizeof(hash_len), &cb, 0);
    if (st != 0 || hash_len != 32) {
        BCryptCloseAlgorithmProvider(alg, 0);
        err = "BCryptGetProperty(HASH_LENGTH) failed";
        return false;
    }

    std::vector<UCHAR> obj_buf(obj_len);
    UCHAR digest[32]{};
    BCRYPT_HASH_HANDLE hash = nullptr;
    st = BCryptCreateHash(alg, &hash, obj_buf.data(), obj_len, nullptr, 0, 0);
    if (st == 0) {
        if (!data.empty()) {
            st = BCryptHashData(hash, reinterpret_cast<PUCHAR>(const_cast<char*>(data.data())),
                                static_cast<ULONG>(data.size()), 0);
        }
        if (st == 0) {
            st = BCryptFinishHash(hash, digest, sizeof(digest), 0);
        }
        BCryptDestroyHash(hash);
    }
    BCryptCloseAlgorithmProvider(alg, 0);
    if (st != 0) {
        err = "BCrypt hash computation failed";
        return false;
    }

    char hex[65]{};
    for (int i = 0; i < 32; ++i) {
        std::snprintf(hex + i * 2, 3, "%02x", digest[i]);
    }
    out_hex.assign(hex, 64);
    return true;
}

bool load_and_verify_labels(const std::wstring& path, LabelsManifest& out, std::string& err) {
    HANDLE hFile = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (hFile == INVALID_HANDLE_VALUE) {
        err = "Cannot open labels.json";
        return false;
    }
    LARGE_INTEGER li{};
    if (!GetFileSizeEx(hFile, &li) || li.QuadPart <= 0 || li.QuadPart > 64LL * 1024 * 1024) {
        CloseHandle(hFile);
        err = "Invalid labels.json size";
        return false;
    }
    std::string raw(static_cast<size_t>(li.QuadPart), '\0');
    DWORD bytes_read = 0;
    const BOOL ok = ReadFile(hFile, raw.data(), static_cast<DWORD>(raw.size()), &bytes_read, nullptr);
    CloseHandle(hFile);
    if (!ok || bytes_read != raw.size()) {
        err = "Failed to read labels.json";
        return false;
    }

    JsonValue root;
    if (!parse_json(raw, root, err) || !root.is_object()) {
        if (err.empty()) err = "labels.json root must be an object";
        return false;
    }
    out.arch = root.get_string("arch");
    out.label_mode = root.get_string("label_mode");
    out.labels_sha256 = root.get_string("labels_sha256");

    const JsonValue* arr = root.get("labels");
    if (!arr || !arr->is_array() || arr->arr_val.size() < 2) {
        err = "labels.json 'labels' must be an array with >= 2 classes";
        return false;
    }

    out.labels.clear();
    out.labels.reserve(arr->arr_val.size());

    std::string digest_payload;
    digest_payload.reserve(arr->arr_val.size() * 28);
    digest_payload.push_back('[');

    for (size_t i = 0; i < arr->arr_val.size(); ++i) {
        const auto& j = arr->arr_val[i];
        if (!j.is_object()) {
            err = "labels.json entry is not an object at index " + std::to_string(i);
            return false;
        }
        LabelEntry e;
        e.class_idx = static_cast<int>(j.get_number("class_idx", -1.0));
        e.label_key = j.get_string("label_key");
        e.category = j.get_string("category");
        e.sub_source = j.get_string("sub_source");
        e.en_text = j.get_string("en_text");
        e.zh_text = j.get_string("zh_text");
        e.action_type = j.get_string("action_type", "chatter");
        if (e.action_type.empty()) e.action_type = "chatter";
        e.priority = j.get_string("priority", "low");
        if (e.priority.empty()) e.priority = "low";
        e.needs_manual_review = j.get_bool("needs_manual_review", false);
        e.duration_sec = j.get_number("duration_sec", 2.0);
        e.max_duration_sec = j.get_number("max_duration_sec", e.duration_sec);

        if (e.class_idx != static_cast<int>(i)) {
            err = "Non-contiguous class_idx at position " + std::to_string(i);
            return false;
        }
        if (e.label_key.empty()) {
            err = "Empty label_key at index " + std::to_string(i);
            return false;
        }

        if (i > 0) digest_payload.push_back(',');
        digest_payload.push_back('[');
        digest_payload += std::to_string(e.class_idx);
        digest_payload += ",\"";
        digest_payload += json_escape(e.label_key);
        digest_payload += "\"]";

        out.labels.push_back(std::move(e));
    }
    digest_payload.push_back(']');

    if (out.labels[0].label_key != "__BACKGROUND__") {
        err = "class_idx=0 must be __BACKGROUND__";
        return false;
    }

    if (!out.labels_sha256.empty()) {
        std::string actual_sha;
        if (!sha256_hex(digest_payload, actual_sha, err)) return false;
        if (actual_sha != out.labels_sha256) {
            err = "labels_sha256 mismatch: expected " + out.labels_sha256 + ", got " + actual_sha;
            return false;
        }
    }

    const int num_classes = static_cast<int>(root.get_number("num_classes", static_cast<double>(out.labels.size())));
    if (num_classes != static_cast<int>(out.labels.size())) {
        err = "num_classes does not match labels array length";
        return false;
    }
    return true;
}

}  // namespace eft
