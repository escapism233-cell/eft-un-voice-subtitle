#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace eft {

struct JsonValue {
    enum class Type { Null, Bool, Number, String, Array, Object };

    Type type = Type::Null;
    bool bool_val = false;
    double num_val = 0.0;
    std::string str_val;
    std::vector<JsonValue> arr_val;
    std::map<std::string, JsonValue> obj_val;

    bool is_null() const { return type == Type::Null; }
    bool is_bool() const { return type == Type::Bool; }
    bool is_number() const { return type == Type::Number; }
    bool is_string() const { return type == Type::String; }
    bool is_array() const { return type == Type::Array; }
    bool is_object() const { return type == Type::Object; }

    const JsonValue* get(const std::string& key) const {
        if (type != Type::Object) return nullptr;
        auto it = obj_val.find(key);
        return (it != obj_val.end()) ? &it->second : nullptr;
    }

    std::string get_string(const std::string& key, const std::string& def = "") const {
        const auto* v = get(key);
        return (v && v->is_string()) ? v->str_val : def;
    }

    double get_number(const std::string& key, double def = 0.0) const {
        const auto* v = get(key);
        return (v && v->is_number()) ? v->num_val : def;
    }

    bool get_bool(const std::string& key, bool def = false) const {
        const auto* v = get(key);
        return (v && v->is_bool()) ? v->bool_val : def;
    }
};

bool parse_json(const std::string& text, JsonValue& out, std::string& err);
std::string json_escape(const std::string& s);

}  // namespace eft
