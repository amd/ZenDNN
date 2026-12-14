/********************************************************************************
# * Copyright (c) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
# *
# * Licensed under the Apache License, Version 2.0 (the "License");
# * you may not use this file except in compliance with the License.
# * You may obtain a copy of the License at
# *
# *     http://www.apache.org/licenses/LICENSE-2.0
# *
# * Unless required by applicable law or agreed to in writing, software
# * distributed under the License is distributed on an "AS IS" BASIS,
# * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# * See the License for the specific language governing permissions and
# * limitations under the License.
# *******************************************************************************/

#include "common/op_config.hpp"
#include <cstdio>
#include <cstring>
#include <mutex>
#include "common/zendnnl_global.hpp"

namespace zendnnl {
namespace common {

using namespace zendnnl::error_handling;

namespace {
constexpr int32_t kDefaultBmmAlgo
        = static_cast<int32_t>(matmul_algo_t::native_brgemm_blocked);
}

void matmul_config_t::set_default_config() {
    // Set default configuration for matmul
    int32_t matmul_algo = static_cast<int32_t>(matmul_algo_t::none);
    int32_t bmm_algo = kDefaultBmmAlgo;
    set_algo(matmul_algo);
    set_bmm_algo(bmm_algo);
    set_weight_cache(2);
    set_custom_kernel_route(true);
    set_otf_bpack(0);
    set_zp_comp_cache(true); // Enable ZP compensation caching by default
    set_accum_type(data_type_t::f32); // Default to F32 accumulation
    set_mm_partitioner_enabled(false);
    set_tile_m(0);
    set_tile_n(0);
    set_dlp_m_hint(0);
}

status_t matmul_config_t::set_user_config(json config_json) {
    // Set user-defined configuration for matmul from json
    auto runtime_variables_json = config_json["runtime_variables"];
    if (runtime_variables_json.empty()) { return status_t::failure; }
    // get matmul_algo
    int32_t matmul_algo = static_cast<int32_t>(matmul_algo_t::none);
    int32_t bmm_algo = kDefaultBmmAlgo;
    int32_t matmul_weight_cache = 2;
    int32_t matmul_otf_bpack_json = 0;
    bool zp_comp_cache_enabled = true; // Default enabled
    bool custom_kernel_route = true;
    uint32_t lru_cache_capacity = std::numeric_limits<uint32_t>::max();
    bool mm_partitioner_enabled = false;
    int32_t tile_m = 0;
    int32_t tile_n = 0;
    int64_t dlp_m_hint = 0;
    auto matmul_json = runtime_variables_json["matmul"];
    if (!matmul_json.empty()) {
        auto matmul_algo_json = matmul_json["mm_kernel"];
        if (!matmul_algo_json.empty()) {
            auto matmul_algo_str = matmul_algo_json.template get<std::string>();
            if (!matmul_algo_str.empty()) {
                matmul_algo = static_cast<int32_t>(
                        str_to_matmul_algo(matmul_algo_str));
            }
        }
        auto mm_partitioner_json = matmul_json["mm_partitioner_enabled"];
        if (!mm_partitioner_json.empty()) {
            auto mm_partitioner_str
                    = mm_partitioner_json.template get<std::string>();
            if (!mm_partitioner_str.empty()) {
                std::transform(mm_partitioner_str.begin(),
                        mm_partitioner_str.end(), mm_partitioner_str.begin(),
                        [](unsigned char c) { return std::tolower(c); });
                mm_partitioner_enabled = (mm_partitioner_str == "true"
                        || mm_partitioner_str == "1"
                        || mm_partitioner_str == "on");
            }
        }
        auto tile_m_json = matmul_json["tile_m"];
        if (!tile_m_json.empty()) {
            tile_m = tile_m_json.template get<int32_t>();
            if (tile_m <= 0) { tile_m = 0; }
        }
        auto tile_n_json = matmul_json["tile_n"];
        if (!tile_n_json.empty()) {
            tile_n = tile_n_json.template get<int32_t>();
            if (tile_n <= 0) { tile_n = 0; }
        }
        if (matmul_json.contains("dlp_m_hint")) {
            const auto &dlp_m_hint_json = matmul_json["dlp_m_hint"];
            bool valid = false;
            if (dlp_m_hint_json.is_number_integer()) {
                const int64_t value = dlp_m_hint_json.template get<int64_t>();
                if (value >= 0) {
                    dlp_m_hint = value;
                    valid = true;
                }
            }
            if (!valid) {
                apilog_warning("Unrecognized matmul dlp_m_hint JSON value ",
                        dlp_m_hint_json.dump(),
                        "; expected a non-negative integer (0 disables "
                        "hints). Defaulting to 0.");
            }
        }
        auto bmm_algo_json = matmul_json["bmm_kernel"];
        if (!bmm_algo_json.empty()) {
            auto bmm_algo_str = bmm_algo_json.template get<std::string>();
            if (!bmm_algo_str.empty()) {
                bmm_algo = static_cast<int32_t>(
                        str_to_matmul_algo(bmm_algo_str));
            }
        }

        auto matmul_weight_cache_json = matmul_json["weight_cache"];
        if (!matmul_weight_cache_json.empty()) {
            auto matmul_weight_cache_str
                    = matmul_weight_cache_json.template get<std::string>();
            if (!matmul_weight_cache_str.empty()) {
                // 0: disabled, 1: out-of-place, 2: inplace (default)
                if (matmul_weight_cache_str == "0") {
                    matmul_weight_cache = 0;
                } else if (matmul_weight_cache_str == "1") {
                    matmul_weight_cache = 1;
                } else if (matmul_weight_cache_str == "2") {
                    matmul_weight_cache = 2;
                } else {
                    apilog_warning(
                            "Unrecognized matmul weight_cache JSON value '",
                            matmul_weight_cache_str,
                            "'; expected \"0\" (disabled), \"1\" "
                            "(out-of-place) or \"2\" (in-place). "
                            "Defaulting to 2 (in-place).");
                    matmul_weight_cache = 2;
                }
            }
        }
        if (matmul_json.contains("custom_kernel")) {
            const auto &custom_kernel_json = matmul_json["custom_kernel"];
            bool valid = false;
            if (custom_kernel_json.is_boolean()) {
                custom_kernel_route = custom_kernel_json.template get<bool>();
                valid = true;
            } else if (custom_kernel_json.is_string()) {
                const std::string value
                        = custom_kernel_json.template get<std::string>();
                if (value == "0" || value == "1") {
                    custom_kernel_route = value == "1";
                    valid = true;
                }
            }
            if (!valid) {
                apilog_warning("Unrecognized matmul custom_kernel JSON value ",
                        custom_kernel_json.dump(),
                        "; expected false/true or \"0\"/\"1\". "
                        "Defaulting to enabled.");
            }
        }
        auto otf_bpack_json = matmul_json["otf_bpack"];
        if (!otf_bpack_json.empty()) {
            auto otf_bpack_str = otf_bpack_json.template get<std::string>();
            if (!otf_bpack_str.empty()) {
                matmul_otf_bpack_json = (otf_bpack_str == "1") ? 1 : 0;
            }
        }

        // Read ZP compensation cache setting from JSON
        auto zp_comp_cache_json = matmul_json["zp_comp_cache"];
        if (!zp_comp_cache_json.empty()) {
            auto zp_comp_cache_str
                    = zp_comp_cache_json.template get<std::string>();
            if (!zp_comp_cache_str.empty()) {
                zp_comp_cache_enabled = (zp_comp_cache_str != "0");
            }
        }
    }
    // Read LRU cache capacity setting from JSON
    auto lru_cache_json = config_json["lru_cache"];
    if (!lru_cache_json.empty()) {
        //get log levels of each log
        auto capacity_json = lru_cache_json["capacity"];
        if (!capacity_json.empty()) {
            lru_cache_capacity = capacity_json.get<uint32_t>();
        }
    }
    set_algo(matmul_algo);
    set_bmm_algo(bmm_algo);
    set_weight_cache(matmul_weight_cache);
    set_custom_kernel_route(custom_kernel_route);
    set_otf_bpack(matmul_otf_bpack_json);
    set_zp_comp_cache(zp_comp_cache_enabled);
    set_lru_cache_capacity(lru_cache_capacity);
    set_mm_partitioner_enabled(mm_partitioner_enabled);
    set_tile_m(tile_m);
    set_tile_n(tile_n);
    set_dlp_m_hint(dlp_m_hint);
    // TODO: Add support for user flexibility to set accumulation type.
    set_accum_type(data_type_t::f32);

    return status_t::success;
}

void matmul_config_t::set_env_config() {
    // Set environment variables configuration for matmul
    char *algo_env = std::getenv("ZENDNNL_MATMUL_ALGO");
    int32_t matmul_algo = static_cast<int32_t>(matmul_algo_t::none);
    if (algo_env) {
        std::string algoStr(algo_env);
        std::transform(algoStr.begin(), algoStr.end(), algoStr.begin(),
                [](unsigned char c) { return std::tolower(c); });
        if (algoStr == "auto") {
            matmul_algo = static_cast<int32_t>(matmul_algo_t::auto_tuner);
        } else {
            try {
                int32_t algo = std::stoi(algoStr);
                if (is_valid_matmul_algo(algo)) {
                    matmul_algo = static_cast<int32_t>(matmul_algo_t(algo));
                } else {
                    if (algo == 10) {
                        std::fprintf(stderr,
                                "ZenDNN warning: ZENDNNL_MATMUL_ALGO=10 is "
                                "retired; use 3 (native_brgemm_blocked).\n");
                    }
                    matmul_algo
                            = static_cast<int32_t>(matmul_algo_t::algo_count);
                }
            } catch (const std::invalid_argument &e) {
                matmul_algo = static_cast<int32_t>(matmul_algo_t::algo_count);
            } catch (const std::out_of_range &e) {
                matmul_algo = static_cast<int32_t>(matmul_algo_t::algo_count);
            }
        }
    }
    set_algo(matmul_algo);
    char *bmm_algo_env = std::getenv("ZENDNNL_BMM_ALGO");
    int32_t bmm_algo = kDefaultBmmAlgo;
    if (bmm_algo_env) {
        std::string bmm_algoStr(bmm_algo_env);
        std::transform(bmm_algoStr.begin(), bmm_algoStr.end(),
                bmm_algoStr.begin(),
                [](unsigned char c) { return std::tolower(c); });
        if (bmm_algoStr == "auto") {
            bmm_algo = static_cast<int32_t>(matmul_algo_t::auto_tuner);
        } else {
            try {
                int32_t algo = std::stoi(bmm_algoStr);
                if (algo == static_cast<int32_t>(matmul_algo_t::none)) {
                    bmm_algo = algo;
                } else if (is_valid_matmul_algo(algo)) {
                    bmm_algo = static_cast<int32_t>(matmul_algo_t(algo));
                } else {
                    if (algo == 10) {
                        std::fprintf(stderr,
                                "ZenDNN warning: ZENDNNL_BMM_ALGO=10 is "
                                "retired; use 3 (native_brgemm_blocked).\n");
                    }
                    bmm_algo = static_cast<int32_t>(matmul_algo_t::algo_count);
                }
            } catch (const std::invalid_argument &e) {
                bmm_algo = static_cast<int32_t>(matmul_algo_t::algo_count);
            } catch (const std::out_of_range &e) {
                bmm_algo = static_cast<int32_t>(matmul_algo_t::algo_count);
            }
        }
    }

    set_bmm_algo(bmm_algo);
    char *weight_cache_env = std::getenv("ZENDNNL_MATMUL_WEIGHT_CACHE");
    [[maybe_unused]] int32_t matmul_weight_cache = 2;
    if (weight_cache_env) {
        // 0: disabled, 1: out-of-place, 2: inplace (default).
        // Parse defensively: stoi throws on non-numeric input, which would
        // otherwise crash matmul initialisation. Treat anything not in
        // {0, 1, 2} as user error and fall back to the safe default with a
        // warning so misconfigurations are visible rather than silently
        // ignored.
        bool valid = false;
        int32_t weight_cache = 2;
        try {
            size_t consumed = 0;
            weight_cache = std::stoi(weight_cache_env, &consumed);
            // require the whole string to be the integer (no trailing junk)
            valid = (consumed == std::strlen(weight_cache_env))
                    && (weight_cache == 0 || weight_cache == 1
                            || weight_cache == 2);
        } catch (const std::invalid_argument &) {
            valid = false;
        } catch (const std::out_of_range &) { valid = false; }
        if (valid) {
            matmul_weight_cache = weight_cache;
        } else {
            apilog_warning("Unrecognized ZENDNNL_MATMUL_WEIGHT_CACHE value '",
                    weight_cache_env,
                    "'; expected 0 (disabled), 1 (out-of-place) or "
                    "2 (in-place). Defaulting to 2 (in-place).");
        }
    }
    set_weight_cache(matmul_weight_cache);

    const char *custom_kernel_env = std::getenv("ZENDNNL_MATMUL_CUSTOM_KERNEL");
    bool custom_kernel_route = true;
    if (custom_kernel_env != nullptr) {
        if (std::strcmp(custom_kernel_env, "1") == 0) {
            custom_kernel_route = true;
        } else if (std::strcmp(custom_kernel_env, "0") == 0) {
            custom_kernel_route = false;
        } else {
            apilog_warning("Unrecognized ZENDNNL_MATMUL_CUSTOM_KERNEL value '",
                    custom_kernel_env,
                    "'; expected 0 or 1. Defaulting to enabled.");
        }
    }
    set_custom_kernel_route(custom_kernel_route);

    char *otf_bpack_env = std::getenv("ZENDNNL_MATMUL_NATIVE_OTF_BPACK");
    int32_t matmul_otf_bpack = 0;
    if (otf_bpack_env) {
        try {
            int32_t val = std::stoi(otf_bpack_env);
            if (val == 0 || val == 1) { matmul_otf_bpack = val; }
        } catch (...) {}
    }
    set_otf_bpack(matmul_otf_bpack);

    // Read ZP compensation cache setting from environment
    char *zp_comp_cache_env = std::getenv("ZENDNNL_ZP_COMP_CACHE");
    bool zp_comp_cache_enabled = true; // Default enabled
    if (zp_comp_cache_env) {
        zp_comp_cache_enabled = (std::stoi(zp_comp_cache_env) != 0);
    }
    set_zp_comp_cache(zp_comp_cache_enabled);

    char *lru_cache_capacity_env = std::getenv("ZENDNNL_LRU_CACHE_CAPACITY");
    uint32_t lru_cache_capacity = std::numeric_limits<uint32_t>::max();
    if (lru_cache_capacity_env) {
        lru_cache_capacity = std::stoi(lru_cache_capacity_env);
    }
    set_lru_cache_capacity(lru_cache_capacity);

    char *mm_partitioner_env = std::getenv("ZENDNN_ENABLE_MM_PARTITIONER");
    bool mm_partitioner_enabled = false;
    if (mm_partitioner_env) {
        std::string value_str(mm_partitioner_env);
        std::transform(value_str.begin(), value_str.end(), value_str.begin(),
                [](unsigned char c) { return std::tolower(c); });
        mm_partitioner_enabled
                = value_str == "true" || value_str == "1" || value_str == "on";
    }
    set_mm_partitioner_enabled(mm_partitioner_enabled);

    char *tile_m_env = std::getenv("ZENDNN_MM_TILE_M");
    int32_t tile_m = 0;
    if (tile_m_env) {
        try {
            const int32_t value = std::stoi(tile_m_env);
            if (value > 0) { tile_m = value; }
        } catch (const std::exception &) {}
    }
    set_tile_m(tile_m);

    char *tile_n_env = std::getenv("ZENDNN_MM_TILE_N");
    int32_t tile_n = 0;
    if (tile_n_env) {
        try {
            const int32_t value = std::stoi(tile_n_env);
            if (value > 0) { tile_n = value; }
        } catch (const std::exception &) {}
    }
    set_tile_n(tile_n);

    char *dlp_m_hint_env = std::getenv("ZENDNNL_DLP_M_HINT");
    int64_t dlp_m_hint = 0;
    if (dlp_m_hint_env) {
        bool valid = false;
        try {
            size_t consumed = 0;
            const int64_t value = std::stoll(dlp_m_hint_env, &consumed, 10);
            valid = consumed == std::strlen(dlp_m_hint_env) && value >= 0;
            if (valid) { dlp_m_hint = value; }
        } catch (const std::exception &) { valid = false; }
        if (!valid) {
            apilog_warning("Unrecognized ZENDNNL_DLP_M_HINT value '",
                    dlp_m_hint_env,
                    "'; expected a non-negative base-10 integer (0 disables "
                    "hints). Defaulting to 0.");
        }
    }
    set_dlp_m_hint(dlp_m_hint);

    // TODO: Add support for user flexibility to set accumulation type.
    set_accum_type(data_type_t::f32);
}

void matmul_config_t::set_accum_type(data_type_t type) {
    matmul_accum_type = type;
}

data_type_t matmul_config_t::get_accum_type() {
    return matmul_accum_type;
}

std::atomic<int32_t> matmul_config_t::matmul_algo_native_brgemm {
        static_cast<int32_t>(matmul_algo_t::none)};

void matmul_config_t::set_algo(int32_t algo) {
    matmul_algo = algo;
    const bool native
            = algo == static_cast<int32_t>(matmul_algo_t::native_brgemm_blocked)
            || algo == static_cast<int32_t>(matmul_algo_t::native_brgemm);
    matmul_algo_native_brgemm.store(
            native ? algo : static_cast<int32_t>(matmul_algo_t::none),
            std::memory_order_relaxed);
}

int32_t matmul_config_t::get_algo() {
    return matmul_algo;
}

void matmul_config_t::set_bmm_algo(int32_t algo) {
    bmm_algo = algo;
}

int32_t matmul_config_t::get_bmm_algo() {
    return bmm_algo;
}

void matmul_config_t::set_weight_cache(int32_t weight_cache) {
    matmul_weight_cache.store(weight_cache, std::memory_order_relaxed);
}

void matmul_config_t::downgrade_weight_cache(int32_t upper_bound) {
    int32_t current = matmul_weight_cache.load(std::memory_order_relaxed);
    while (current > upper_bound
            && !matmul_weight_cache.compare_exchange_weak(current, upper_bound,
                    std::memory_order_relaxed, std::memory_order_relaxed)) {}
}

int32_t matmul_config_t::get_weight_cache() {
    return matmul_weight_cache.load(std::memory_order_relaxed);
}

void matmul_config_t::set_grp_auto_mixed_inplace(bool enable) {
    grp_auto_mixed_inplace.store(enable, std::memory_order_relaxed);
}

bool matmul_config_t::get_grp_auto_mixed_inplace() {
    return grp_auto_mixed_inplace.load(std::memory_order_relaxed);
}

void matmul_config_t::set_custom_kernel_route(bool enable) {
    custom_kernel_route = enable;
}

bool matmul_config_t::get_custom_kernel_route() {
    return custom_kernel_route;
}

void matmul_config_t::set_otf_bpack(int32_t enable) {
    matmul_otf_bpack = enable;
}

int32_t matmul_config_t::get_otf_bpack() {
    return matmul_otf_bpack;
}

void matmul_config_t::set_zp_comp_cache(bool comp_cache) {
    zp_comp_cache = comp_cache;
}

bool matmul_config_t::get_zp_comp_cache() {
    return zp_comp_cache;
}

void matmul_config_t::set_lru_cache_capacity(uint32_t capacity) {
    lru_cache_capacity = capacity;
}

uint32_t matmul_config_t::get_lru_cache_capacity() {
    return lru_cache_capacity;
}

void matmul_config_t::set_mm_partitioner_enabled(bool enabled) {
    mm_partitioner_enabled = enabled;
}

bool matmul_config_t::get_mm_partitioner_enabled() {
    return mm_partitioner_enabled;
}

void matmul_config_t::set_tile_m(int32_t size) {
    tile_m = size;
}

int32_t matmul_config_t::get_tile_m() {
    return tile_m;
}

void matmul_config_t::set_tile_n(int32_t size) {
    tile_n = size;
}

int32_t matmul_config_t::get_tile_n() {
    return tile_n;
}

void matmul_config_t::set_dlp_m_hint(int64_t hint) {
    dlp_m_hint = hint > 0 ? hint : 0;
}

int64_t matmul_config_t::get_dlp_m_hint() {
    return dlp_m_hint;
}

matmul_config_t &matmul_config_t::instance() {
    // The static local variable 'instance' is created on first call
    // and reused for all subsequent calls, providing global access
    // to configuration.
    static matmul_config_t instance;
    return instance;
}

matmul_algo_t matmul_config_t::str_to_matmul_algo(std::string algo) {
    //transform algo to lower case.
    std::transform(algo.begin(), algo.end(), algo.begin(),
            [](unsigned char c) { return std::tolower(c); });

    if (algo == "none") {
        return matmul_algo_t::none;
    } else if (algo == "dynamic_dispatch") {
        return matmul_algo_t::dynamic_dispatch;
    } else if (algo == "aocl_dlp") {
        return matmul_algo_t::aocl_dlp;
    } else if (algo == "aocl_dlp_blocked") {
        return matmul_algo_t::aocl_dlp_blocked;
    } else if (algo == "onednn") {
        return matmul_algo_t::onednn;
    } else if (algo == "onednn_blocked") {
        return matmul_algo_t::onednn_blocked;
    } else if (algo == "native_brgemm_blocked") {
        return matmul_algo_t::native_brgemm_blocked;
    } else if (algo == "reference") {
        return matmul_algo_t::reference;
    } else if (algo == "batched_sgemm") {
        return matmul_algo_t::batched_sgemm;
    } else if (algo == "auto_tuner") {
        return matmul_algo_t::auto_tuner;
    } else if (algo == "native_brgemm") {
        return matmul_algo_t::native_brgemm;
    }

    return matmul_algo_t::algo_count;
}

void embag_config_t::set_default_config() {
    // Set default configuration for embag
    set_kernel(static_cast<int32_t>(embag_kernel_t::none));
    set_thread_algo(static_cast<int32_t>(eb_thread_algo_t::table_threaded));
    set_accum_type(data_type_t::f32); // Default to F32 accumulation
}

status_t embag_config_t::set_user_config(json config_json) {
    // Set user-defined configuration for embag from json
    auto runtime_variables_json = config_json["runtime_variables"];
    if (runtime_variables_json.empty()) { return status_t::failure; }

    int32_t embag_kernel = static_cast<int32_t>(embag_kernel_t::none);
    auto embag_json = runtime_variables_json["embag"];
    if (!embag_json.empty()) {
        auto embag_kernel_json = embag_json["kernel"];
        if (!embag_kernel_json.empty()) {
            auto embag_kernel_str
                    = embag_kernel_json.template get<std::string>();
            if (!embag_kernel_str.empty()) {
                embag_kernel = static_cast<int32_t>(
                        str_to_embag_kernel(embag_kernel_str));
            }
        }
    }

    set_kernel(embag_kernel);
    // TODO: Add support for user flexibility to set accumulation type.
    set_accum_type(data_type_t::f32);
    return status_t::success;
}

void embag_config_t::set_env_config() {
    set_env_kernel_config();
    set_env_thread_config();
}

void embag_config_t::set_env_kernel_config() {
    // Set the kernel from ZENDNNL_EMBAG_ALGO. The migration warnings below
    // are emitted from here only, so they fire when a call's kernel is
    // actually chosen by the environment (kernel_select) and not when a
    // caller that already pinned its kernel refreshes the thread algorithm.
    char *kernel_env = std::getenv("ZENDNNL_EMBAG_ALGO");
    int32_t embag_kernel = static_cast<int32_t>(embag_kernel_t::none);
    if (kernel_env) {
        std::string kernelStr(kernel_env);
        std::transform(kernelStr.begin(), kernelStr.end(), kernelStr.begin(),
                [](unsigned char c) { return std::tolower(c); });
        // kernel_select() re-reads this variable on every call while
        // params.kernel is none, so each warning is emitted once per process.
        // Each message has its own flag, so one warning does not hide another.
        static std::once_flag embag_algo_reference_warned;
        static std::once_flag embag_algo_invalid_warned;
        if (kernelStr == "auto") {
            embag_kernel = static_cast<int32_t>(embag_kernel_t::native);
        } else {
            try {
                // std::stoi accepts a numeric prefix, so "2native" would
                // parse as 2. Trailing text makes the whole value invalid.
                size_t parsed_len = 0;
                int32_t kernel = std::stoi(kernelStr, &parsed_len);
                if (parsed_len != kernelStr.size()) {
                    throw std::invalid_argument(kernelStr);
                }
                switch (static_cast<embag_kernel_t>(kernel)) {
                    case embag_kernel_t::dynamic_dispatch:
                    case embag_kernel_t::native: embag_kernel = kernel; break;
                    case embag_kernel_t::reference:
                        // Value 2 used to select FBGEMM.
                        embag_kernel = kernel;
                        std::call_once(embag_algo_reference_warned, [] {
                            apilog_warning(
                                    "ZENDNNL_EMBAG_ALGO=2 selects the scalar "
                                    "reference kernel (debugging only). It "
                                    "selected FBGEMM before the FBGEMM "
                                    "backend was removed; use 1 for the "
                                    "native kernel.");
                        });
                        break;
                    default:
                        embag_kernel = static_cast<int32_t>(
                                embag_kernel_t::kernel_count);
                        std::call_once(embag_algo_invalid_warned, [&kernelStr] {
                            apilog_warning("ZENDNNL_EMBAG_ALGO='", kernelStr,
                                    "' is not a valid kernel; running the "
                                    "native kernel. Valid values: 0, 1, 2, "
                                    "auto.");
                        });
                        break;
                }
            } catch (const std::invalid_argument &e) {
                embag_kernel
                        = static_cast<int32_t>(embag_kernel_t::kernel_count);
                std::call_once(embag_algo_invalid_warned, [&kernelStr] {
                    apilog_warning("ZENDNNL_EMBAG_ALGO='", kernelStr,
                            "' is not a valid kernel; running the native "
                            "kernel. Valid values: 0, 1, 2, auto.");
                });
            } catch (const std::out_of_range &e) {
                embag_kernel
                        = static_cast<int32_t>(embag_kernel_t::kernel_count);
                std::call_once(embag_algo_invalid_warned, [&kernelStr] {
                    apilog_warning("ZENDNNL_EMBAG_ALGO='", kernelStr,
                            "' is not a valid kernel; running the native "
                            "kernel. Valid values: 0, 1, 2, auto.");
                });
            }
        }
    }
    set_kernel(embag_kernel);

    // TODO: Add support for user flexibility to set accumulation type.
    set_accum_type(data_type_t::f32);
}

void embag_config_t::set_env_thread_config() {
    // Set thread algorithm from environment variable
    char *thread_env = std::getenv("ZENDNNL_EMBAG_THREAD_ALGO");
    int32_t thread_val = static_cast<int32_t>(eb_thread_algo_t::table_threaded);
    if (thread_env) {
        std::string threadStr(thread_env);
        std::transform(threadStr.begin(), threadStr.end(), threadStr.begin(),
                [](unsigned char c) { return std::tolower(c); });
        if (threadStr == "auto") {
            thread_val = static_cast<int32_t>(eb_thread_algo_t::auto_tuner);
        } else {
            try {
                int32_t algo = std::stoi(threadStr);
                if (algo > static_cast<int32_t>(eb_thread_algo_t::none)
                        && algo < static_cast<int32_t>(
                                   eb_thread_algo_t::thread_algo_count)) {
                    thread_val = static_cast<int32_t>(eb_thread_algo_t(algo));
                } else {
                    thread_val = static_cast<int32_t>(
                            eb_thread_algo_t::thread_algo_count);
                }
            } catch (const std::invalid_argument &e) {
                thread_val = static_cast<int32_t>(
                        eb_thread_algo_t::thread_algo_count);
            } catch (const std::out_of_range &e) {
                thread_val = static_cast<int32_t>(
                        eb_thread_algo_t::thread_algo_count);
            }
        }
    }
    set_thread_algo(thread_val);
}

void embag_config_t::set_kernel(int32_t kernel) {
    embag_kernel = static_cast<embag_kernel_t>(kernel);
}

int32_t embag_config_t::get_kernel() {
    return static_cast<int32_t>(embag_kernel);
}

void embag_config_t::set_accum_type(data_type_t type) {
    embag_accum_type = type;
}

data_type_t embag_config_t::get_accum_type() {
    return embag_accum_type;
}

void embag_config_t::set_thread_algo(int32_t algo) {
    thread_algo = static_cast<eb_thread_algo_t>(algo);
}

eb_thread_algo_t embag_config_t::get_thread_algo() {
    return thread_algo;
}

embag_config_t &embag_config_t::instance() {
    // The static local variable 'instance' is created on first call
    // and reused for all subsequent calls, providing global access
    // to configuration.
    static embag_config_t instance;
    return instance;
}

embag_kernel_t embag_config_t::str_to_embag_kernel(std::string kernel) {
    //transform kernel to lower case.
    std::transform(kernel.begin(), kernel.end(), kernel.begin(),
            [](unsigned char c) { return std::tolower(c); });

    if (kernel == "none") {
        return embag_kernel_t::none;
    } else if (kernel == "native") {
        return embag_kernel_t::native;
    } else if (kernel == "reference") {
        return embag_kernel_t::reference;
    }

    return embag_kernel_t::kernel_count;
}

eb_thread_algo_t embag_config_t::str_to_thread_algo(std::string algo) {
    //transform algo to lower case.
    std::transform(algo.begin(), algo.end(), algo.begin(),
            [](unsigned char c) { return std::tolower(c); });

    if (algo == "batch_threaded" || algo == "0") {
        return eb_thread_algo_t::batch_threaded;
    } else if (algo == "table_threaded" || algo == "1") {
        return eb_thread_algo_t::table_threaded;
    } else if (algo == "ccd_threaded" || algo == "2") {
        return eb_thread_algo_t::ccd_threaded;
    } else if (algo == "hybrid_threaded" || algo == "3") {
        return eb_thread_algo_t::hybrid_threaded;
    }

    return eb_thread_algo_t::batch_threaded;
}

void conv_config_t::set_default_config() {
    set_algo(-1);
}

status_t conv_config_t::set_user_config(json config_json) {
    auto runtime_variables_json = config_json["runtime_variables"];
    if (runtime_variables_json.empty()) { return status_t::failure; }
    auto conv_json = runtime_variables_json["conv"];
    if (conv_json.empty()) { return status_t::success; }
    auto algo_json = conv_json["algo"];
    if (algo_json.empty()) { return status_t::success; }
    std::string text;
    if (algo_json.is_number_integer()) {
        text = std::to_string(algo_json.get<int32_t>());
    } else if (algo_json.is_string()) {
        text = algo_json.get<std::string>();
    }
    const int32_t algo = str_to_conv_algo(text);
    // The logger is not up while the configuration is read: plain stderr.
    if (algo < 0) {
        std::fprintf(stderr,
                "ZenDNN warning: runtime_variables.conv.algo: unknown "
                "algorithm '%s' ignored.\n",
                text.c_str());
    }
    set_algo(algo);
    return status_t::success;
}

void conv_config_t::set_env_config() {
    const char *algo_env = std::getenv("ZENDNNL_CONV_ALGO");
    if (algo_env != nullptr && algo_env[0] != '\0') {
        const int32_t algo = str_to_conv_algo(algo_env);
        if (algo < 0) {
            std::fprintf(stderr,
                    "ZenDNN warning: ZENDNNL_CONV_ALGO: unknown algorithm '%s' "
                    "ignored.\n",
                    algo_env);
        }
        set_algo(algo);
    }
}

void conv_config_t::set_algo(int32_t algo) {
    conv_algo.store(algo, std::memory_order_relaxed);
}

int32_t conv_config_t::get_algo() const {
    return conv_algo.load(std::memory_order_relaxed);
}

conv_config_t &conv_config_t::instance() {
    static conv_config_t instance;
    return instance;
}

int32_t conv_config_t::str_to_conv_algo(std::string algo) {
    std::transform(algo.begin(), algo.end(), algo.begin(),
            [](unsigned char c) { return std::tolower(c); });
    if (algo == "onednn_blocked" || algo == "2") { return 2; }
    if (algo == "onednn" || algo == "5") { return 5; }
    if (algo == "reference" || algo == "9") { return 9; }
    if (algo == "native" || algo == "native_direct" || algo == "10") {
        return 10;
    }
    return -1;
}

} // namespace common
} // namespace zendnnl
