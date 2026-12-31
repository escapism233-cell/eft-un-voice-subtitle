#pragma once

#include "config.h"
#include "onnx_engine.h"

#include <deque>
#include <map>
#include <string>

namespace eft {

class TriggerGuard {
public:
    explicit TriggerGuard(const AppConfig& cfg);

    void reset_state(bool reset_floor = false);
    double effective_energy_threshold() const;
    bool update(const InferenceResult& res, double now_sec);

private:
    double energy_threshold_ = 0.0015;
    bool adaptive_energy_gate_ = true;
    double adaptive_floor_margin_ = 1.35;
    double energy_threshold_max_ = 0.006;
    double conf_threshold_ = 0.85;
    double bg_max_prob_ = 0.25;
    int min_hits_ = 2;
    double fast_path_conf_ = 0.96;
    double short_clip_sec_ = 1.5;
    double short_clip_conf_threshold_ = 0.90;
    int short_clip_min_hits_ = 2;
    std::optional<double> short_clip_fast_path_conf_ = std::nullopt;
    double cooldown_sec_ = 5.0;

    std::deque<float> rms_history_;
    std::string last_key_;
    int streak_ = 0;
    std::map<std::string, double> last_trigger_ts_;
};

}  // namespace eft
