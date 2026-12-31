#include "trigger_guard.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace eft {

TriggerGuard::TriggerGuard(const AppConfig& cfg)
    : energy_threshold_(cfg.energy_threshold),
      adaptive_energy_gate_(cfg.adaptive_energy_gate),
      adaptive_floor_margin_(cfg.adaptive_floor_margin),
      energy_threshold_max_(cfg.energy_threshold_max),
      conf_threshold_(cfg.conf_threshold),
      bg_max_prob_(cfg.bg_max_prob),
      min_hits_(cfg.min_hits),
      fast_path_conf_(cfg.fast_path_conf),
      short_clip_sec_(cfg.short_clip_sec),
      short_clip_conf_threshold_(cfg.short_clip_conf_threshold),
      short_clip_min_hits_(cfg.short_clip_min_hits),
      short_clip_fast_path_conf_(cfg.short_clip_fast_path_conf),
      cooldown_sec_(cfg.cooldown_sec) {}

void TriggerGuard::reset_state(bool reset_floor) {
    last_key_.clear();
    streak_ = 0;
    if (reset_floor) {
        rms_history_.clear();
    }
}

double TriggerGuard::effective_energy_threshold() const {
    if (!adaptive_energy_gate_ || rms_history_.size() < 8) {
        return energy_threshold_;
    }
    std::vector<float> vals(rms_history_.begin(), rms_history_.end());
    std::sort(vals.begin(), vals.end());
    const double pos = 0.10 * static_cast<double>(vals.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(pos));
    const size_t hi = std::min(vals.size() - 1, lo + 1);
    const double frac = pos - static_cast<double>(lo);
    const double floor_rms = (1.0 - frac) * vals[lo] + frac * vals[hi];
    const double dyn = floor_rms * adaptive_floor_margin_;
    return std::max(energy_threshold_, std::min(energy_threshold_max_, dyn));
}

bool TriggerGuard::update(const InferenceResult& res, double now_sec) {
    const double sig_energy = std::max(static_cast<double>(res.rms), static_cast<double>(res.active_rms));
    const double gate = effective_energy_threshold();

    // Update ambient floor ONLY on background/low-confidence windows so sustained speech doesn't inflate it
    if (res.class_idx == 0 || res.top1_prob < 0.50f) {
        if (rms_history_.size() >= 40) rms_history_.pop_front();
        rms_history_.push_back(res.rms);
    }

    if (sig_energy < gate) {
        last_key_.clear();
        streak_ = 0;
        return false;
    }

    const bool is_short = res.clip_duration_sec < short_clip_sec_;
    const double req_conf = is_short ? std::max(conf_threshold_, short_clip_conf_threshold_) : conf_threshold_;
    const int req_hits = is_short ? std::max(min_hits_, short_clip_min_hits_) : min_hits_;

    if (res.class_idx == 0 || static_cast<double>(res.bg_prob) >= bg_max_prob_ ||
        static_cast<double>(res.top1_prob) < req_conf) {
        last_key_.clear();
        streak_ = 0;
        return false;
    }

    if (res.label_key == last_key_) {
        ++streak_;
    } else {
        last_key_ = res.label_key;
        streak_ = 1;
    }

    bool fast_ok = false;
    if (is_short) {
        fast_ok = short_clip_fast_path_conf_.has_value() &&
                  static_cast<double>(res.top1_prob) >= *short_clip_fast_path_conf_ &&
                  res.bg_prob < 0.05f;
    } else {
        fast_ok = static_cast<double>(res.top1_prob) >= fast_path_conf_ && res.bg_prob < 0.05f;
    }

    if (streak_ < req_hits && !fast_ok) {
        return false;
    }

    auto it = last_trigger_ts_.find(res.label_key);
    const double prev_ts = (it != last_trigger_ts_.end()) ? it->second : -1e9;
    if ((now_sec - prev_ts) < cooldown_sec_) {
        return false;
    }

    last_trigger_ts_[res.label_key] = now_sec;
    last_key_.clear();
    streak_ = 0;
    return true;
}

}  // namespace eft
