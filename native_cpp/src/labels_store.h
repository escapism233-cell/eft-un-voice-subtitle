#pragma once

#include <string>
#include <vector>

namespace eft {

struct LabelEntry {
    int class_idx = 0;
    std::string label_key;
    std::string category;
    std::string sub_source;
    std::string en_text;
    std::string zh_text;
    std::string action_type = "chatter";
    std::string priority = "low";
    bool needs_manual_review = false;
    double duration_sec = 2.0;
    double max_duration_sec = 2.0;
};

struct LabelsManifest {
    std::string arch;
    std::string label_mode;
    std::string labels_sha256;
    std::vector<LabelEntry> labels;
};

// Loads labels.json (UTF-8), validates contiguous indices, __BACKGROUND__ at 0, and CNG SHA-256 integrity.
bool load_and_verify_labels(const std::wstring& path, LabelsManifest& out, std::string& err);

// Computes SHA-256 hex digest using Windows CNG (bcrypt.dll).
bool sha256_hex(const std::string& data, std::string& out_hex, std::string& err);

}  // namespace eft
