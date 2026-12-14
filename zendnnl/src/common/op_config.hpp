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

#ifndef _OP_CONFIG_HPP_
#define _OP_CONFIG_HPP_

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <string>

#include "common/data_types.hpp"
#include "common/error_status.hpp"
#include "nlohmann/json.hpp"

using json = nlohmann::json;
using status_t = zendnnl::error_handling::status_t;

namespace zendnnl {
namespace common {

/** @class op_config_t
 *  @brief A base class for operator config.
 *
 *  Given an operator, it will have specific runtime parameters that leads
 *  to optimal performance.
 *
 *  operator config can be inherited to different operators and runtime
 *  parameters can be updated accordingly.
 *
 */
class op_config_t {
public:
    /** @brief Set default runtime variables.
  */
    virtual void set_default_config() = 0;

    /** @brief Set runtime variables from json.
  */
    virtual status_t set_user_config(json config_json) = 0;

    /** @brief Set runtime variables from environment.
  */
    virtual void set_env_config() = 0;

    /** @brief Virtual destructor
  *
  *  Virtual since this class acts as virtual base class.
  */
    virtual ~op_config_t() = default;
};

/** @enum matmul_algo_t
 *  @brief defines different algo levels.
 *
 * Defines all available matmul backends.
 */
enum class matmul_algo_t : int32_t {
    none = -1, /*!< No algorithm selected */
    dynamic_dispatch = 0, /*!< Dynamic dispatch */
    aocl_dlp_blocked = 1, /*!< Blocked AOCL */
    onednn_blocked = 2, /*!< Blocked OneDNN */
    native_brgemm_blocked = 3, /*!< Former ID-10 native BRGEMM, with caching */
    aocl_dlp = 4, /*!< AOCL */
    onednn = 5, /*!< OneDNN */
    native_brgemm = 6, /*!< Native BRGEMM with transient weight packing */
    batched_sgemm = 7, /*!< Batched SGEMM */
    auto_tuner = 8, /*!< Auto Tuner */
    reference = 9, /*!< Reference */
    moe_custom_kernel = 11, /*!< group_matmul MoE custom-kernel */
    algo_count = 12 /*!< Algo count */
};

/** @brief True when algo is the value of a matmul algorithm.
 *
 *  none, algo_count and a value that names no enumerator are not.
 */
constexpr bool is_valid_matmul_algo(int32_t algo) {
    switch (static_cast<matmul_algo_t>(algo)) {
        case matmul_algo_t::dynamic_dispatch:
        case matmul_algo_t::aocl_dlp_blocked:
        case matmul_algo_t::onednn_blocked:
        case matmul_algo_t::native_brgemm_blocked:
        case matmul_algo_t::aocl_dlp:
        case matmul_algo_t::onednn:
        case matmul_algo_t::native_brgemm:
        case matmul_algo_t::batched_sgemm:
        case matmul_algo_t::auto_tuner:
        case matmul_algo_t::reference:
        case matmul_algo_t::moe_custom_kernel: return true;
        case matmul_algo_t::none:
        case matmul_algo_t::algo_count: break;
    }
    return false;
}

/**
* @class matmul_config_t
* @brief config for @c matmul_operator_t.
*
* This class encapsulates all configuration parameters and methods
* required to control the behavior of the MatMul operator.
* It supports setting default, user, and environment-based configurations,
* and provides a singleton instance for global access.
*
* Usage:
* - Use @c instance() to access the singleton configuration object.
* - Use @c set_default_config(), @c set_user_config(), and @c set_env_config()
*   to initialize configuration from different sources.
*
* Example:
* @code
* matmul_config_t &config = matmul_config_t::instance();
* config.set_default_config();
* @endcode
*
* @sa matmul_operator_t
*/
class matmul_config_t final : public op_config_t {
public:
    void set_default_config() override;
    status_t set_user_config(json config_json) override;
    void set_env_config() override;

    /** @brief Sets the accumulation type for the reference kernel.
  *
  * This communicates which accumulation precision the reference kernel should
  * use when validating the output of a given matmul kernel.
  *
  * @param type The accumulation data type (data_type_t::f32 or data_type_t::f16).
  */
    void set_accum_type(data_type_t type);

    /** @brief Get the accumulation type for the reference kernel.
   *
   * @return The current accumulation data type.
   */
    data_type_t get_accum_type();

    /** @brief Sets matmul algo.
  *
  * @param algo The MatMul algorithm to set.
  */
    void set_algo(int32_t algo);

    /** @brief Get matmul algo.
   *
   * @return matmul algo.
   */
    int32_t get_algo();

    /** @brief Process-wide native BRGEMM algorithm, or none.
   *
   * A copy set_algo() keeps, read without the singleton for the route
   * decision every matmul_direct call makes.
   */
    static matmul_algo_t get_native_brgemm_algo() {
        return static_cast<matmul_algo_t>(
                matmul_algo_native_brgemm.load(std::memory_order_relaxed));
    }

    /** @brief True when the process-wide algorithm is either native mode. */
    static bool is_native_brgemm_algo() {
        const matmul_algo_t algo = get_native_brgemm_algo();
        return algo == matmul_algo_t::native_brgemm_blocked
                || algo == matmul_algo_t::native_brgemm;
    }

    /** @brief Sets bmm algo.
  *
  * @param algo The BMM algorithm to set.
  */
    void set_bmm_algo(int32_t algo);

    /** @brief Get bmm algo.
   *
   * @return bmm algo.
   */
    int32_t get_bmm_algo();

    /** @brief Sets matmul_weight_cache.
  *
  * @param weight_cache The matmul_weight_cache type to set:
  *                     0 = disabled, 1 = out-of-place, 2 = allow AOCL
  *                     in-place reordering when the layout is safe.
  */
    void set_weight_cache(int32_t weight_cache);

    /** @brief Atomically lower matmul_weight_cache to at most upper_bound.
     *
     * Unlike set_weight_cache(), this never re-enables a mode concurrently
     * disabled by another caller (for example, it cannot overwrite 0 with 1).
     */
    void downgrade_weight_cache(int32_t upper_bound);

    /** @brief Get matmul_weight_cache.
   *
   * @return matmul_weight_cache (0 = disabled, 1 = out-of-place,
   *         2 = in-place).
   */
    int32_t get_weight_cache();

    /** @brief Set the grouped-matmul AUTO mixed-in-place mode flag.
   *
   * See `grp_auto_mixed_inplace` for the contract.  Set by the grouped
   * dispatcher's WEIGHT_CACHE=2 eligibility gate.
   */
    void set_grp_auto_mixed_inplace(bool enable);

    /** @brief Get the grouped-matmul AUTO mixed-in-place mode flag. */
    bool get_grp_auto_mixed_inplace();

    /** @brief Enable eligible single MatMul calls to use grouped AUTO. */
    void set_custom_kernel_route(bool enable);

    /** @brief Get the single MatMul to grouped AUTO routing flag. */
    bool get_custom_kernel_route();

    /** @brief Sets on-the-fly B packing flag for Native kernels.
  *
  * @param enable 0 = disabled (default), 1 = enabled.
  */
    void set_otf_bpack(int32_t enable);

    /** @brief Get on-the-fly B packing flag for Native kernels.
   *
   * @return 0 if disabled, 1 if enabled.
   */
    int32_t get_otf_bpack();

    /** @brief Sets zp_comp_cache enable flag.
  *
  * @param enable Whether to enable zero-point compensation caching.
  */
    void set_zp_comp_cache(bool enable);

    /** @brief Get zp_comp_cache enable flag.
   *
   * @return true if ZP compensation caching is enabled.
   */
    bool get_zp_comp_cache();

    /** @brief Sets lru_cache_capacity.
  *
  * @param capacity The LRU cache capacity to set.
  */
    void set_lru_cache_capacity(uint32_t capacity);

    /** @brief Get lru_cache_capacity.
   *
   * @return lru_cache_capacity.
   */
    uint32_t get_lru_cache_capacity();

    /** Set whether the optional 2D matmul partitioner is enabled. */
    void set_mm_partitioner_enabled(bool enabled);

    /** Return whether the optional 2D matmul partitioner is enabled. */
    bool get_mm_partitioner_enabled();

    /** Set the requested M tile size; zero selects the implementation default. */
    void set_tile_m(int32_t size);

    /** Return the requested M tile size. */
    int32_t get_tile_m();

    /** Set the requested N tile size; zero selects the implementation default. */
    void set_tile_n(int32_t size);

    /** Return the requested N tile size. */
    int32_t get_tile_n();

    /** @brief Sets AOCL DLP GEMM m_hint (0 = disabled, pass nullptr metadata).
  *
  * @param hint Expected M dimension for downstream BF16 and INT8 pure
  *             (non-sym-quant) GEMMs after reorder.
  */
    void set_dlp_m_hint(int64_t hint);

    /** @brief Get AOCL DLP GEMM m_hint (0 = hints disabled). */
    int64_t get_dlp_m_hint();

    /** @brief Returns the singleton instance of matmul_config_t.
  *
  *  This method ensures only one instance of matmul_config_t exists
  *  throughout the program lifetime.
  *
  *  @return Reference to the singleton matmul_config_t instance.
  **/
    static matmul_config_t &instance();

    /** @brief Convert from string to matmul_algo.
  *
  *  @param str_ : string contains matmul algo name.
  *  @return matmul algo for appropriate string.
  *          matmul_algo_t::algo_count if string is not
  *          appropriate.
  */
    matmul_algo_t str_to_matmul_algo(std::string algo);

private:
    /**
  * @brief Private constructor for singleton pattern.
  *
  * The constructor is private to prevent direct instantiation of the class.
  * Use the @c instance() method to access the single global instance.
  */
    matmul_config_t() = default;

    int32_t matmul_algo; /**< Matmul runtime algorithm. */
    /** Native process-wide algorithm, or none. */
    ZENDNNL_API static std::atomic<int32_t> matmul_algo_native_brgemm;
    int32_t bmm_algo; /**< Batched Matmul algorithm. */
    data_type_t
            matmul_accum_type; /**< Accumulation type for reference kernel. */
    /// Matmul weight cache type (0=disabled, 1=out-of-place, 2=in-place).
    /// Defaults to 2: backends that support in-place weight packing use it,
    /// and the rest fall back to out-of-place caching on their own.
    /// Atomic because the grouped dispatcher can mutate it at runtime
    /// (`set_weight_cache(1)` on the WEIGHT_CACHE=2 AUTO safety downgrade)
    /// concurrently with other threads reading it via `get_weight_cache()`;
    /// a plain int32_t there is a C++ data race.  Relaxed ordering is
    /// sufficient — the value is an independent flag, not a release gate
    /// for other memory.
    std::atomic<int32_t> matmul_weight_cache {2};
    /// Grouped-matmul AUTO "mixed in-place" mode for WEIGHT_CACHE=2.  When
    /// set, the grouped AUTO path keeps WC=2 (instead of downgrading to 1)
    /// and routes asymmetrically: the AOCL full-weight (prompt) reorder
    /// mutates the weight buffer IN PLACE while every other consumer (CK
    /// decode pack, AOCL per-tile decode) stays OUT-OF-PLACE, pre-warmed
    /// from the raw weights by cross-warm before the mutation.  Set once by
    /// `group_matmul_execute` when the eligibility gate holds
    /// (AUTO + WC2 + PREPACK + CROSS_WARM + the custom-kernel decode pack +
    /// unlimited LRU capacity — AOCL per-tile does NOT substitute for the CK
    /// pack, its keys embed the N split); read by
    /// the CK runtime and the prepack warmers.  Atomic for the same
    /// concurrent read/write reason as `matmul_weight_cache`.
    std::atomic<bool> grp_auto_mixed_inplace {false};
    bool custom_kernel_route {true};
    int32_t matmul_otf_bpack; /**< On-the-fly B packing for Native kernels. */
    bool zp_comp_cache; /**< Enable zero-point compensation caching. */
    uint32_t lru_cache_capacity
            = std::numeric_limits<uint32_t>::max(); /**< LRU cache capacity. */
    bool mm_partitioner_enabled = false; /**< Enable the 2D MM partitioner. */
    int32_t tile_m = 0; /**< Requested tile size for the M dimension. */
    int32_t tile_n = 0; /**< Requested tile size for the N dimension. */
    int64_t dlp_m_hint = 0; /**< AOCL DLP m_hint; 0 disables gemm_hints. */
};

/** @enum embag_algo_t
 *  @brief Embedding bag reduction mode.
 */
enum class embag_algo_t : uint8_t { none = 0, sum = 1, mean = 2, max = 3 };

/** @enum embag_kernel_t
 *  @brief defines different kernel levels.
 *
 * Defines all available embedding bag kernel backends.
 */
enum class embag_kernel_t : int32_t {
    none = -1, /*!< No kernel selected */
    dynamic_dispatch = 0, /*!< Dynamic dispatch */
    native = 1, /*!< Native kernel */
    reference = 2, /*!< Reference kernel */
    kernel_count /*!< Kernel count */
};

/** @enum eb_thread_algo_t
 *  @brief Defines different threading algorithms for group embedding bag operations.
 *
 * These algorithms control how work is distributed across threads when
 * processing multiple embedding tables in parallel.
 */
enum class eb_thread_algo_t : int32_t {
    none = -1, /*!< No thread algorithm selected */
    dynamic_dispatch = 0, /*!< Dynamic dispatch */
    table_threaded = 1, /*!< Thread-per-table parallelism */
    batch_threaded = 2, /*!< Sequential tables with batch-level threading */
    ccd_threaded = 3, /*!< CCD-aware threading with nested parallelism */
    hybrid_threaded = 4, /*!< Hybrid threading when tables < threads */
    auto_tuner = 5, /*!< Auto-tuner thread algorithm */
    thread_algo_count /*!< Thread algorithm count */
};

/**
* @class embag_config_t
* @brief config for @c embag_operator_t.
*
* This class encapsulates all configuration parameters and methods
* required to control the behavior of the Embedding Bag operator.
* It supports setting default, user, and environment-based configurations,
* and provides a singleton instance for global access.
*
* Usage:
* - Use @c instance() to access the singleton configuration object.
* - Use @c set_default_config() to set default configuration.
* - Use @c set_user_config() to set configuration from JSON file.
* - Use @c set_env_config() to initialize configuration from environment variables.
*
* Example:
* @code
* embag_config_t &config = embag_config_t::instance();
* config.set_default_config();
* config.set_user_config(config_json);
* config.set_env_config();
* @endcode
*
* @sa embag_operator_t
*/
class embag_config_t final : public op_config_t {
public:
    void set_default_config() override;
    status_t set_user_config(json config_json) override;
    void set_env_config() override;

    /** @brief Reads ZENDNNL_EMBAG_ALGO (kernel and accumulation type only).
   *
   * Emits the ZENDNNL_EMBAG_ALGO migration warnings. Call it only when the
   * environment is choosing the kernel.
   */
    void set_env_kernel_config();

    /** @brief Reads ZENDNNL_EMBAG_THREAD_ALGO (thread algorithm only). */
    void set_env_thread_config();

    /** @brief Sets embedding bag kernel.
  *
  * @param kernel The Embedding Bag kernel to set.
  */
    void set_kernel(int32_t kernel);

    /** @brief Get embedding bag kernel.
   *
   * @return embedding bag kernel.
   */
    int32_t get_kernel();

    /** @brief Sets the accumulation type for the reference kernel.
   *
   * Communicates which accumulation precision the operator reference kernel
   * should use when validating an operator execute path. Those execute
   * paths write this value immediately before compute, and
   * ops::embag_ref_kernel reads it to produce a bit-exact match. The
   * LOWOHA direct path does not publish here.
   *
   * Note: this mirrors the matmul_config_t::set_accum_type pattern. It is
   * a process-wide singleton. Callers that validate with
   * ops::embag_ref_kernel concurrently with another actual kernel should
   * serialize those flows.
   *
   * The LOWOHA reference path (embedding_bag_ref_direct) does not use this
   * field. It passes the accumulation mode into its templates per
   * invocation, so group_embedding_bag_direct can run mixed F16/F32
   * reference kernels from an OpenMP parallel region.
   * lowoha::dispatch_avx512_kernel does not publish it either: that
   * function runs native kernels from the same parallel region,
   * and a process-wide write would race. kernel_select refreshes this
   * singleton only while params.kernel is still none, which the group
   * path does on the calling thread before entering that region.
   *
   * The operator execute paths (embag_*_avx512_kernel_t::execute) each
   * call set_accum_type() with the same F16-FMA-vs-F32 rule. Keep those
   * writers in sync until they share one helper.
   *
   * @param type The accumulation data type (data_type_t::f32 or data_type_t::f16).
   */
    void set_accum_type(data_type_t type);

    /** @brief Get the accumulation type for the reference kernel.
   *
   * @return The current accumulation data type.
   */
    data_type_t get_accum_type();

    /** @brief Sets thread algorithm for group embedding bag.
  *
  * @param algo The thread algorithm to set.
  */
    void set_thread_algo(int32_t algo);

    /** @brief Get thread algorithm for group embedding bag.
   *
   * @return thread algorithm.
   */
    eb_thread_algo_t get_thread_algo();

    static embag_config_t &instance();

    /** @brief Convert from string to embag_kernel.
  *
  *  @param str_ : string contains embag kernel name.
  *  @return embag kernel for appropriate string.
  *          embag_kernel_t::kernel_count if string is not
  *          appropriate.
  */
    embag_kernel_t str_to_embag_kernel(std::string kernel);

    /** @brief Convert from string to thread algorithm.
  *
  *  @param str_ : string contains thread algo name.
  *  @return thread algorithm for appropriate string.
  */
    eb_thread_algo_t str_to_thread_algo(std::string algo);

private:
    /**
  * @brief Private constructor for singleton pattern.
  *
  * The constructor is private to prevent direct instantiation of the class.
  * Use the @c instance() method to access the single global instance.
  */
    embag_config_t() = default;

    embag_kernel_t embag_kernel {
            embag_kernel_t::none}; /**< Embag runtime kernel. */
    eb_thread_algo_t thread_algo {
            eb_thread_algo_t::table_threaded}; /**< Thread algorithm. */
    data_type_t embag_accum_type {data_type_t::
                    f32}; /**< Accumulation type for reference kernel. Default F32. */
};

/**
* @class conv_config_t
* @brief Convolution runtime configuration: the algorithm a call runs when it
* selects none.
*
* ZENDNNL_CONV_ALGO, or the JSON config's runtime_variables.conv.algo, takes a
* lowoha::conv::conv_algo_t number (2 onednn_blocked, 5 onednn, 9 reference,
* 10 native_direct) or its name (onednn_blocked, onednn, reference, native or
* native_direct). Unset or unrecognized, a call keeps the library default.
* The algorithm is kept as its number, since conv_algo_t lives with the
* operator.
*/
class conv_config_t final : public op_config_t {
public:
    void set_default_config() override;
    status_t set_user_config(json config_json) override;
    void set_env_config() override;
    /** @brief Sets the algorithm (a conv_algo_t number, -1 for none). */
    void set_algo(int32_t algo);
    /** @brief The algorithm (a conv_algo_t number, -1 for none). */
    int32_t get_algo() const;
    static conv_config_t &instance();
    /** @brief The conv_algo_t number of a name or number; -1 when the string
   *  names none of them.
   */
    static int32_t str_to_conv_algo(std::string algo);

private:
    conv_config_t() = default;
    std::atomic<int32_t> conv_algo {-1}; /**< The configured algorithm. */
};

} // namespace common
} // namespace zendnnl

#endif
