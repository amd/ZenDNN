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

#ifndef _GTEST_UTILS_HPP_
#define _GTEST_UTILS_HPP_
#include <algorithm>
#include <cstdlib>
#include <omp.h>
#include <optional>
#include <random>
#include <string>
#include <variant>
#include <vector>
#include "common/zendnnl_compat.hpp"
#include "common/zendnnl_global.hpp"
#include "memory/tensor.hpp"

// Portable env helpers: setenv/unsetenv are POSIX and are not provided by the
// MSVC CRT. Map them onto _putenv_s (honoring setenv's overwrite flag;
// _putenv_s(name, "") removes the variable, matching unsetenv). Gated on
// _MSC_VER (real cl and clang-cl share the MSVC CRT) rather than _WIN32:
// MinGW and other non-MSVC Windows toolchains provide the real POSIX
// setenv/unsetenv, so defining the shim there would clash with them. GCC/Clang
// on Linux keep the POSIX functions too, so the test bodies stay unchanged.
#if defined(_MSC_VER)
static inline int setenv(const char *name, const char *value, int overwrite) {
    if (!overwrite && std::getenv(name) != nullptr) { return 0; }
    return _putenv_s(name, value);
}
static inline int unsetenv(const char *name) {
    return _putenv_s(name, "");
}
#endif
#include "gtest_native_refusal.hpp"
#include "lowoha_operators/embedding_bag/lowoha_embedding_bag.hpp"
#include "lowoha_operators/matmul/lowoha_matmul.hpp"
#include "lowoha_operators/normalization/lowoha_normalization.hpp"
#include "lowoha_operators/normalization/lowoha_normalization_utils.hpp"
#include "lowoha_operators/reorder/lowoha_reorder.hpp"
#include "lowoha_operators/sdpa/lowoha_sdpa.hpp"
#include "lowoha_operators/sdpa/lowoha_sdpa_common.hpp"
#include "lowoha_operators/softmax/lowoha_softmax.hpp"
#include "operators/embag/embag_context.hpp"
#include "operators/embag/embag_operator.hpp"
#include "operators/matmul/matmul_context.hpp"
#include "operators/matmul/matmul_operator.hpp"
#include "operators/reorder/reorder_context.hpp"
#include "operators/reorder/reorder_operator.hpp"

#define MATMUL_SIZE_START 1
#define MATMUL_SIZE_END 3000
#define MATMUL_SIZE_END_PRESUB 512
#define MATMUL_LARGE_SIZE_END 10000
#define BATCH_START 1
#define BATCH_END 256
#define BATCH_END_PRESUB 32
#define ENABLE_F32_RELAXATION 0
#define POST_OPS_LIMIT 3

#define EMBEDDING_SIZE_START 128
#define EMBEDDING_SIZE_END 2048
#define EMBEDDING_DIM_START 16
#define EMBEDDING_DIM_END 512
#define NUM_INDICES_START 128
#define NUM_INDICES_END 2048
#define NUM_BAGS_START 16
#define NUM_BAGS_END 512

using namespace zendnnl::memory;
using namespace zendnnl::error_handling;
using namespace zendnnl::common;
using namespace zendnnl::ops;
using namespace zendnnl::lowoha::matmul;
using namespace zendnnl::lowoha::reorder;
using namespace zendnnl::lowoha::embag;
using namespace zendnnl::lowoha::normalization;
using namespace zendnnl::lowoha::sdpa;
using namespace zendnnl::lowoha::softmax;

// RAII guard for the process-wide AOCL weight-cache mode
// (ZENDNNL_MATMUL_WEIGHT_CACHE): saves the current value at construction, sets
// the requested mode, and restores the previous value on scope exit so a test
// pinning a mode does not leak into sibling tests running in the same process.
class WeightCacheGuard {
public:
    explicit WeightCacheGuard(int32_t mode)
        : prev_(matmul_config_t::instance().get_weight_cache()) {
        matmul_config_t::instance().set_weight_cache(mode);
    }
    ~WeightCacheGuard() { matmul_config_t::instance().set_weight_cache(prev_); }
    WeightCacheGuard(const WeightCacheGuard &) = delete;
    WeightCacheGuard &operator=(const WeightCacheGuard &) = delete;

private:
    int32_t prev_;
};

// RAII guard for the process-wide INT8 zero-point compensation cache toggle
// (ZENDNNL_ZP_COMP_CACHE): saves/sets on construction, restores on scope exit.
class ZpCompCacheGuard {
public:
    explicit ZpCompCacheGuard(bool enable)
        : prev_(matmul_config_t::instance().get_zp_comp_cache()) {
        matmul_config_t::instance().set_zp_comp_cache(enable);
    }
    ~ZpCompCacheGuard() {
        matmul_config_t::instance().set_zp_comp_cache(prev_);
    }
    ZpCompCacheGuard(const ZpCompCacheGuard &) = delete;
    ZpCompCacheGuard &operator=(const ZpCompCacheGuard &) = delete;

private:
    bool prev_;
};

// RAII guard for ZENDNNL_DLP_M_HINT: saves/sets on construction, restores
// on scope exit. 0 turns gemm_hints off.
class DlpMHintGuard {
public:
    explicit DlpMHintGuard(int64_t hint)
        : prev_(matmul_config_t::instance().get_dlp_m_hint()) {
        matmul_config_t::instance().set_dlp_m_hint(hint);
    }
    ~DlpMHintGuard() { matmul_config_t::instance().set_dlp_m_hint(prev_); }
    DlpMHintGuard(const DlpMHintGuard &) = delete;
    DlpMHintGuard &operator=(const DlpMHintGuard &) = delete;

private:
    int64_t prev_;
};

using StorageParam = std::variant<std::pair<size_t, void *>, tensor_t>;

struct MatmulInput {
    std::optional<uint64_t> batch_size;
    std::optional<uint64_t> m;
    std::optional<uint64_t> k;
    std::optional<uint64_t> n;
    /** When set, length must be <= POST_OPS_LIMIT (enforced again in MatmulType). */
    std::optional<std::vector<post_op_type_t>> po_types;
    std::optional<matmul_algo_t> algo;
    std::optional<bool> transA;
    std::optional<bool> transB;
    std::optional<float> alpha;
    std::optional<float> beta;
    std::optional<data_type_t> src_dtype;
    std::optional<data_type_t> dst_dtype;
    std::optional<quant_granularity_t> weight_granularity;
};

struct ReorderInput {
    std::optional<bool> inplace_reorder;
    MatmulInput matmul_input;
    std::optional<uint64_t> num_groups;
    std::optional<uint32_t> dim_choice;
};

struct NormalizationInput {
    std::optional<norm_type_t> norm_type;
    std::optional<std::vector<uint64_t>> norm_shape;
    std::optional<bool> use_scale;
    std::optional<bool> use_shift;
    std::optional<data_type_t> gamma_dt;
    std::optional<data_type_t> beta_dt;
};

struct EmbeddingInput {
    std::optional<uint64_t> num_embeddings;
    std::optional<uint64_t> embedding_dim;
    std::optional<uint64_t> num_indices;
    std::optional<int64_t> padding_index;
    std::optional<bool> is_weights;
    std::optional<data_type_t> indices_dtype;
    std::optional<bool> fp16_scale_bias;
    std::optional<bool> strided;
};

struct EmbagInput {
    std::optional<uint64_t> num_bags;
    std::optional<embag_algo_t> embag_algo;
    std::optional<bool> include_last_offset;
    EmbeddingInput embedding_input;
};

/** @brief Matmul Op Parameters Structure */
struct MatmulType {
    uint64_t matmul_m;
    uint64_t matmul_k;
    uint64_t matmul_n;
    std::vector<post_op_type_t> po_types;
    bool transA;
    bool transB;
    //TODO: Add support for other data_types as well
    float alpha;
    float beta;
    bool use_LOWOHA;
    matmul_algo_t algo = matmul_algo_t::none;
    data_type_t source_dtype;
    data_type_t output_dtype;
    quant_granularity_t weight_granularity;
    int32_t num_threads;
    MatmulType(const MatmulInput &matmul_input = MatmulInput(),
            bool is_bmm = false);
};

// `GroupQuantMatmulType` (group-matmul-quant fixture parameter) was
// lifted into `group_matmul/group_matmul_test_helpers.hpp` during the
// gtests folder refactor so this header stays operator-agnostic.

/** @brief BatchMatmul Op Parameters Structure */
struct BatchMatmulType {
    uint64_t batch_size;
    /** Variant selector: index among the test_num variants generated for one
     *  input line (0..test_num-1). layout = test_index % 3 (used by F32 and
     *  BF16 tests; F16 ignores it). BF16/F16 output type = test_index % 2
     *  (F32 always outputs f32). */
    uint32_t test_index;
    MatmulType mat {};
    BatchMatmulType(const MatmulInput &matmul_input = MatmulInput(),
            uint32_t test_index = 0);
};

// `ReorderType` was lifted into `reorder/reorder_test_helpers.hpp` (`ReorderInput` stays — it's a `CLIParams` member).

/** @brief Embag Op Parameters Structure */
struct EmbagType {
    uint64_t num_embeddings;
    uint64_t embedding_dim;
    uint64_t num_bags;
    uint64_t num_indices;
    embag_algo_t algo;
    int64_t padding_index;
    bool include_last_offset;
    bool is_weights;
    data_type_t indices_dtype;
    data_type_t offsets_dtype;
    bool fp16_scale_bias;
    bool strided;
    bool use_LOWOHA;
    int32_t num_threads;
    EmbagType(const EmbagInput &embag_input = EmbagInput());
};

/** @brief Embedding Op Parameters Structure */
struct EmbeddingType {
    uint64_t num_embeddings;
    uint64_t embedding_dim;
    uint64_t num_indices;
    int64_t padding_index;
    bool is_weights;
    data_type_t indices_dtype;
    bool fp16_scale_bias;
    bool strided;
    bool use_LOWOHA;
    int32_t num_threads;
    EmbeddingType(const EmbeddingInput &embedding_input = EmbeddingInput());
};

/** @brief Normalization Op Parameters Structure */
struct NormalizationType {
    norm_type_t norm_type;
    uint64_t batch;
    uint64_t norm_size;
    uint64_t num_channels;
    std::vector<uint64_t> shape;
    float epsilon;
    bool use_scale;
    bool use_shift;
    data_type_t gamma_dt;
    data_type_t beta_dt;
    uint32_t num_threads;
    NormalizationType(const NormalizationInput &normalization_input
            = NormalizationInput());
};

/** @brief SDPA Op Parameters Structure
 *
 *  Holds the randomized shape/configuration shared across all SDPA test
 *  variants. Each test (F32_F32_*, BF16_BF16_*, *_MASK_*) hard-codes its
 *  own QKV dtype, so the same SdpaType instance is fanned out across both
 *  the FP32 and BF16 reference kernels for matched per-shape coverage.
 */
struct SdpaType {
    uint64_t batch;
    uint64_t num_heads;
    uint64_t seq_len; // Q sequence length (S_q)
    uint64_t kv_seq_len; // K/V sequence length (S_kv); == seq_len for self-attn
    uint64_t head_dim;
    float scale;
    bool is_causal;
    bool has_mask;
    int32_t num_threads;
    SdpaType();
};

/** @brief Softmax Op Parameters Structure */
struct SoftmaxType {
    int ndims;
    uint64_t shape[SOFTMAX_MAX_NDIMS];
    int axis;
    bool log_softmax;
    bool softmin;
    int32_t num_threads;
    SoftmaxType();
};

/** Optional CLI overrides for matmul/BMM/reorder, embag/embedding, and norm tests. Unset std::optional members are ignored; set values override defaults in the corresponding *Type constructors. */
struct CLIParams {
    /* Matmul, BatchMatmul and Reorder CLI params*/
    MatmulInput matmul_input;
    ReorderInput reorder_input;
    /* Embag and Embedding CLI params*/
    EmbagInput embag_input;
    EmbeddingInput embedding_input;
    /* Normalization CLI params*/
    NormalizationInput normalization_input;
};

extern int gtest_argc;
extern char **gtest_argv;
extern const uint32_t po_size; //Supported postop
extern const uint32_t dtype_size;
extern int64_t seed;
extern std::string cmd_lowoha;
/** @brief Parsed --lowoha value; nullopt when unset or invalid. */
std::optional<bool> parse_cmd_lowoha();
extern uint32_t cmd_num_threads;
/** @brief --presub true|false; nullopt when omitted (treated as false). */
extern std::optional<bool> cmd_presub;

/** @brief Effective upper bound for random M/K/N (`rand() %` span). */
uint32_t matmul_size_end();
/** @brief Effective upper bound for random batch size (`rand() %` span). */
uint32_t batch_size_end();

extern CLIParams cli_params;
extern const float MATMUL_F32_TOL;
extern const float MATMUL_BF16_TOL;
extern const float REORDER_TOL;
extern const float EMBAG_F32_TOL;
extern const float EMBAG_BF16_TOL;
extern const float EMBAG_F16_TOL;
extern const float EMBAG_INT4_TOL;
extern const float LOWOHA_REORDER_INT8_TOL;
extern const float LOWOHA_REORDER_BF16_TOL;
extern const float LOWOHA_REORDER_F32_TOL;
extern const float NORM_F32_TOL;
extern const float NORM_BF16_TOL;
extern const float NORM_F16_TOL;
extern const float SOFTMAX_F32_TOL;
extern const float SOFTMAX_BF16_TOL;
extern const float SOFTMAX_F16_TOL;
extern const float epsilon_f32;
extern const float epsilon_bf16;
extern const float rtol_f32;
extern const float rtol_bf16;
extern const float epsilon_woq;
extern const float rtol_woq;
extern const float MATMUL_POSTOP_CLIP_LOWER;
extern const float MATMUL_POSTOP_CLIP_UPPER;
extern const float MATMUL_POSTOP_ELTWISE_ALPHA;
extern const float MATMUL_POSTOP_SUM_SCALE;
extern const int32_t MATMUL_POSTOP_SUM_ZERO_POINT;
extern std::vector<MatmulType> matmul_test;
// `quant_matmul_test` was lifted into `group_matmul/group_matmul_test_helpers.hpp`.
extern std::vector<BatchMatmulType> batchmatmul_test;
// `reorder_test` was lifted into `reorder/reorder_test_helpers.hpp`.
extern std::vector<EmbagType> embag_test;
extern std::vector<EmbeddingType> embedding_test;
extern std::vector<NormalizationType> normalization_test;
extern std::vector<SdpaType> sdpa_test;
extern std::vector<SoftmaxType> softmax_test;

// TODO: Unify the tensor_factory in examples and gtest
//To generate random tensor
class tensor_factory_t {
public:
    /** @brief Index type */
    using index_type = tensor_t::index_type;
    using data_type = data_type_t;

    /** @brief zero tensor */
    tensor_t zero_tensor(const std::vector<index_type> size_, data_type dtype_,
            tensor_t scale = tensor_t(), tensor_t zp = tensor_t(),
            bool strided = false, bool trans = false);

    /** @brief uniformly distributed tensor */

    tensor_t uniform_dist_tensor(const std::vector<index_type> size_,
            data_type dtype_, float val, bool trans = false,
            tensor_t scale = tensor_t(), tensor_t zp = tensor_t());

    /** @brief uniformly distributed strided tensor */
    tensor_t uniform_dist_strided_tensor(const std::vector<index_type> size_,
            const std::vector<index_type> stride_, data_type dtype_,
            float range_, bool trans = false, tensor_t scale = tensor_t(),
            tensor_t zp = tensor_t());

    /** @brief uniform tensor with optional transpose and quantization support */
    tensor_t uniform_tensor(const std::vector<index_type> size_,
            data_type dtype_, float val_, std::string tensor_name_ = "uniform",
            bool trans = false, tensor_t scale = tensor_t(),
            tensor_t zp = tensor_t());

    /** @brief blocked tensor */
    tensor_t blocked_tensor(
            const std::vector<index_type> size_, data_type dtype_, float val);

    /** @brief copy tensor */
    tensor_t copy_tensor(const std::vector<index_type> size_, data_type dtype_,
            StorageParam param, bool trans, bool is_blocked);

    /** @brief Generate random indices tensor with optional padding index */
    tensor_t random_indices_tensor(const std::vector<index_type> size_,
            uint64_t num_embeddings_, data_type_t indices_dtype_);

    /** @brief Generate random offsets tensor for bag boundaries */
    tensor_t random_offsets_tensor(const std::vector<index_type> size_,
            uint64_t num_indices_, data_type_t offsets_dtype_,
            bool include_last_offset_ = true);

    /** @brief Generate quantized random table tensor for embedding & embag */
    tensor_t quantized_embedding_tensor_random(
            const std::vector<index_type> size_, data_type dtype_,
            std::string tensor_name_ = "quant random",
            bool fp16_scale_bias = true, float scale_min = 0.10,
            float scale_max = 0.19, float bias_min = 0, float bias_max = 7);
};

/**
 * @class Parser
 * @brief Command Line Parser Utility for gtest
 *
 * This class provides functionality to read command line arguments and properly
 * handles them.
 *
 */
class Parser {
    /** @brief Map to store command line arguments as {key,val} pair */
    std::unordered_map<std::string, std::string> umap {};
    /** @brief check if string is numeric or not */
    bool isInteger(const std::string &s);
    /** @brief read from key if valid or invalid key is given */
    void read_from_umap(const std::string &key, int64_t &num);
    void read_from_umap(const std::string &key, uint32_t &num);
    void read_from_umap(const std::string &key, std::string &num);
    void read_from_umap(const std::string &key,
            std::optional<std::vector<post_op_type_t>> &out);
    void read_from_umap(
            const std::string &key, std::optional<matmul_algo_t> &out);
    void read_from_umap(const std::string &key, std::optional<uint64_t> &out);
    void read_from_umap(const std::string &key, std::optional<int64_t> &out);
    void read_from_umap(const std::string &key, std::optional<bool> &out);
    void read_from_umap(const std::string &key, std::optional<float> &out);
    void read_from_umap(
            const std::string &key, std::optional<data_type_t> &out);
    void read_from_umap(
            const std::string &key, std::optional<quant_granularity_t> &out);
    void read_from_umap(const std::string &key, std::optional<uint32_t> &out);
    void read_from_umap(
            const std::string &key, std::optional<embag_algo_t> &out);
    void read_from_umap(
            const std::string &key, std::optional<norm_type_t> &out);
    void read_from_umap(
            const std::string &key, std::optional<std::vector<uint64_t>> &out);

public:
    /** @brief to make object callable */
    void operator()(const int &argc, char *argv[], int64_t &seed,
            uint32_t &test_num, std::string &ai_test_mode, std::string &lowoha,
            uint32_t &num_threads, std::optional<bool> &presub,
            std::string &input_file, std::string &op, uint32_t &ndims,
            CLIParams &cli_params);
};

bool is_binary_postop(post_op_type_t post_op);

std::vector<tensor_t> make_binary_postop_tensors(tensor_factory_t &factory,
        const std::vector<post_op_type_t> &po_types,
        const std::vector<tensor_factory_t::index_type> &output_shape,
        data_type_t binary_dtype = data_type_t::f32,
        float uniform_range = 2.0f);
// Array of supported post operations
const post_op_type_t post_op_arr[] = {post_op_type_t::relu,
        post_op_type_t::gelu_tanh, post_op_type_t::gelu_erf,
        post_op_type_t::sigmoid, post_op_type_t::swish, post_op_type_t::tanh,
        post_op_type_t::clip, post_op_type_t::binary_add,
        post_op_type_t::binary_mul, post_op_type_t::binary_sub,
        post_op_type_t::binary_div, post_op_type_t::mish,
        post_op_type_t::hardswish, post_op_type_t::hardsigmoid,
        post_op_type_t::sum, post_op_type_t::none};

//Supported Dtype declaration
extern std::vector<data_type_t> dtype_arr;

/** @brief Print MatmulType for GTest parameterized test failure messages. */
void PrintTo(const MatmulType &value, ::std::ostream *os);
// `PrintTo(GroupQuantMatmulType, ...)` was lifted into
// `group_matmul/group_matmul_test_helpers.hpp`.
/** @brief Print BatchMatmulType for GTest parameterized test failure messages. */
void PrintTo(const BatchMatmulType &value, ::std::ostream *os);
// `PrintTo(ReorderType, ...)` was lifted into `reorder/reorder_test_helpers.hpp`.
/** @brief Print EmbagType for GTest parameterized test failure messages. */
void PrintTo(const EmbagType &value, ::std::ostream *os);
/** @brief Print EmbeddingType for GTest parameterized test failure messages. */
void PrintTo(const EmbeddingType &value, ::std::ostream *os);
/** @brief Print NormalizationType for GTest parameterized test failure messages. */
void PrintTo(const NormalizationType &value, ::std::ostream *os);
/** @brief Print SdpaType for GTest parameterized test failure messages. */
void PrintTo(const SdpaType &value, ::std::ostream *os);
/** @brief Print SoftmaxType for GTest parameterized test failure messages. */
void PrintTo(const SoftmaxType &value, ::std::ostream *os);

/** @brief Convert string representation to data type */
data_type_t strToDatatype(const std::string &str);

/** @brief Convert string representation to embedding algorithm type */
embag_algo_t strToEmbagAlgo(std::string str);

/** @fn strToAlgo
 *  @brief Convert string representation to matmul algorithm type
 *
 *  This function converts a string representation of a matrix multiplication
 *  algorithm to the corresponding matmul_algo_t enumeration value.
 *
 *  @param str String representation of the algorithm (e.g., "onednn", "aocl_dlp", etc.)
 *  @return matmul_algo_t The corresponding algorithm enumeration value
 */
matmul_algo_t strToAlgo(std::string str);

/** @fn algoToStr
 *  @brief Convert matmul algorithm type to string representation
 *
 *  This function converts a matmul_algo_t enumeration value to its
 *  corresponding string representation for display or logging purposes.
 *
 *  @param algo The matmul algorithm enumeration value
 *  @return std::string String representation of the algorithm
 */
std::string algoToStr(matmul_algo_t algo);

/**
* @fn strToPostOps
* @brief Converts a string representation of a post operation to its corresponding enum value
*
* This function translates a string such as "relu", "gelu_tanh" into the
* corresponding `post_op_type_t`
*
* @param str String representation of the post operation (e.g., "relu", "gelu_tanh").
* @return post_op_type_t Corresponding enum value.
*/
post_op_type_t strToPostOps(const std::string &str);

/**
 * @brief Converts a post_op_type_t enum value to its string representation.
 *
 * This function maps a post_op_type_t value (e.g., relu, gelu_tanh) to its corresponding
 * string (e.g., "relu", "gelu_tanh") for display or output purposes.
 *
 * @param post_op The post_op_type_t enum value to convert.
 * @return std::string The string representation of the post operation.
 */
std::string postOpsToStr(post_op_type_t post_op);

/**
 * @brief Joins a sequence of post-op types for logging (e.g. "relu:binary_add").
 *        Entries equal to `none` are skipped so the string matches the
 *        post-op chain actually built by tests (e.g. matmul_kernel_test).
 * @return Empty string if all entries are `none` or the vector is empty; otherwise
 *         non-`none` names joined with ':'.
 */
std::string postOpTypesToStr(const std::vector<post_op_type_t> &po_types);

/**
 * @fn neutralize_mish_quant_int8
 * @brief Replace mish with `none` in INT8 dynamic- and symmetric-quant tests.
 *
 * @param po_types Post-op chain to mutate in place.
 */
void neutralize_mish_quant_int8(std::vector<post_op_type_t> &po_types);

/**
 * @fn neutralize_unsupported_quant_int8_postops
 * @brief Replace post-ops outside the common INT8 per-group backend support
 *        intersection with `none`.
 *
 * Portable randomized tests can select AOCL-DLP, oneDNN or their blocked
 * variants. Extended backend-specific post-op coverage belongs in focused
 * tests; these tests need a chain that every fallback can execute.
 *
 * @param po_types Post-op chain to mutate in place.
 */
void neutralize_unsupported_quant_int8_postops(
        std::vector<post_op_type_t> &po_types);

/** @fn read_matmul_inputs
 *  @brief Read and parse matmul test configurations from a file
 *
 *  This function reads a file containing matmul test parameters and returns
 *  a vector of MatmulInput configurations via a single function that handles
 *  both 2D matmul (ndims=2) and 3D batch matmul (ndims=3) based on `ndims`.
 *
 *  Input format (comma-separated; empty fields are optional and use test defaults):
 *  - 2D (ndims=2): M,K,N,postOp,kernel,transA,transB,alpha,beta,src_dtype,dst_dtype,weight_granularity (12 fields)
 *  - 3D (ndims=3): BS,M,K,N,postOp,kernel,transA,transB,alpha,beta,src_dtype,dst_dtype,weight_granularity (13 fields)
 *  - postOp: post-op names joined with ':' (e.g. binary_add:relu)
 *  - transA, transB: true/1 or false/0; other values reject the line
 *  - src_dtype, dst_dtype: f32, bf16, f16, s8, etc. (see strToDatatype)
 *  - weight_granularity: tensor (or per_tensor), channel (or per_channel)
 *    Group granularity is not supported for matmul input files.
 *
 *  @param file Path to the input file
 *  @param ndims Dimension of matmul operation (2 for matmul, 3 for batch matmul). Default is 2.
 *  @return std::vector<MatmulInput> Vector of parsed matmul configurations
 */
std::vector<MatmulInput> read_matmul_inputs(
        const std::string &file, uint32_t ndims = 2);
/** @fn read_reorder_inputs
 *  @brief Read and parse reorder test configurations from a file
 *
 *  This function reads a file containing reorder test parameters and returns
 *  a vector of ReorderInput configurations. The parsed line layout depends on
 *  @p is_lowoha_test (from `--lowoha true` or `--lowoha false` on the gtest
 *  binary); callers must validate the flag before invoking this function.
 *
 *  Input format (comma-separated; empty fields are optional and use test defaults):
 *  - Regular reorder (`--lowoha false`): M,K,N,postOp,kernel,transA,transB,inplace_reorder (8 fields)
 *  - LOWOHA reorder (`--lowoha true`): batch_size,M,N,src_dtype,dst_dtype,weight_granularity,num_groups,dim_choice (8 fields)
 *  - postOp: post-op names joined with ':' (e.g. relu:gelu_tanh)
 *  - kernel: matmul backend (aocl_dlp, onednn, native_brgemm, …; see
 *    strToAlgo)
 *  - transA, transB, inplace_reorder: true/1 or false/0; other values reject the line
 *  - src_dtype, dst_dtype: f32, bf16, f16, s8, etc. (see strToDatatype)
 *  - weight_granularity: tensor (or per_tensor), channel (or per_channel), group (or per_group)
 *  - num_groups: positive integer; applied only when weight_granularity is group/per_group
 *  - dim_choice: 1–3 only (LOWOHA tensor dimensionality; invalid values reject the line)
 *
 *  @param file Path to the input file
 *  @param is_lowoha_test When true, parse LOWOHA reorder lines; when false, regular reorder lines
 *  @return std::vector<ReorderInput> Vector of parsed reorder configurations
 */
std::vector<ReorderInput> read_reorder_inputs(
        const std::string &file, bool is_lowoha_test);

/** @fn read_normalization_inputs
 *  @brief Read and parse normalization test configurations from a file
 *
 *  Input format (comma-separated, six fields per line):
 *  norm_type,norm_shape,use_scale,use_shift,gamma_dt,beta_dt
 *
 *  - norm_type: layer, batch, rms, fusedaddrms, fusedlayeradd, rmsaddrms
 *  - norm_shape: positive dimensions joined with ':' (e.g. 2:4096, 32:64:56:56)
 *  - use_scale, use_shift: true/1 or false/0; other values reject the line
 *  - gamma_dt, beta_dt: optional (bf16, f32); empty fields use constructor defaults
 *  - num_threads: use --num_threads on the command line, not the input file
 *
 *  @param file Path to the input file
 *  @return std::vector<NormalizationInput> Vector of parsed normalization configurations
 */
std::vector<NormalizationInput> read_normalization_inputs(
        const std::string &file);

/** @fn read_embag_inputs
 *  @brief Read and parse embedding-bag test configurations from a file
 *
 *  Input format (comma-separated; empty fields are optional and use test defaults):
 *  num_embeddings,embedding_dim,num_bags,num_indices,embag_algo,padding_index,
 *  include_last_offset,is_weights,indices_dtype,fp16_scale_bias,strided
 *
 *  - num_embeddings, embedding_dim, num_bags, num_indices: positive integers
 *  - embag_algo: sum, mean, max (see strToEmbagAlgo)
 *  - include_last_offset, is_weights, fp16_scale_bias, strided: true/1 or false/0;
 *    other values reject the line
 *  - indices_dtype: s32 or s64
 *
 *  @param file Path to the input file
 *  @return std::vector<EmbagInput> Vector of parsed embedding-bag configurations
 */
std::vector<EmbagInput> read_embag_inputs(const std::string &file);

/** @fn read_embedding_inputs
 *  @brief Read and parse embedding test configurations from a file
 *
 *  Input format (comma-separated; empty fields are optional and use test defaults):
 *  num_embeddings,embedding_dim,num_indices,padding_index,is_weights,indices_dtype,
 *  fp16_scale_bias,strided
 *
 *  - num_embeddings, embedding_dim, num_indices: positive integers
 *  - is_weights, fp16_scale_bias, strided: true/1 or false/0; other values reject the line
 *  - indices_dtype: s32 or s64
 *
 *  @param file Path to the input file
 *  @return std::vector<EmbeddingInput> Vector of parsed embedding configurations
 */
std::vector<EmbeddingInput> read_embedding_inputs(const std::string &file);

/** @brief Map a normalization type string to norm_type_t (case-insensitive).
 *
 *  Accepted values: layer, batch, rms, fusedaddrms, fusedlayeradd
 *  (alias: fusedlayernormadd), rmsaddrms.
 */
norm_type_t strToNormType(const std::string &str);

/** @brief Parse a colon-separated normalization shape (e.g. 2:4096, 32:64:56:56).
 *
 *  Each dimension must be a positive integer. Returns an empty vector on error.
 */
std::vector<uint64_t> parse_norm_shape_field(const std::string &shape_str);

/** @brief Parse true/1 as true, false/0/empty as false; invalid tokens return nullopt.
 *
 *  When @p column is non-empty, logs "Invalid <column>: <flag>". Otherwise logs a
 *  generic boolean error.
 */
std::optional<bool> parse_bool_field(
        const std::string &flag, const std::string &column = {});

/** @brief Parse a positive uint64 from a CSV field (digits only, no sign). */
std::optional<uint64_t> parse_positive_uint64_field(const std::string &field);

/** @fn trim
 *  @brief Remove leading and trailing whitespace from a string
 *
 *  This helper function removes all leading and trailing whitespace characters
 *  from the input string. The string is modified in-place.
 *
 *  @param str Reference to the string to be trimmed (modified in-place)
 */
void trim(std::string &str);

/** @fn split
 *  @brief Split a string into tokens based on a delimiter
 *
 *  This helper function splits a string into multiple substrings using the
 *  specified delimiter character. Empty tokens are preserved in the result.
 *
 *  @param s The input string to split
 *  @param delimiter The character to use as delimiter (typically ',')
 *  @return std::vector<std::string> Vector of tokenized substrings
 */
std::vector<std::string> split(const std::string &s, char delimiter);

/** @fn matmul_kernel_test
 *  @brief Run fused matmul via LOWOHA direct API or the matmul operator.
 *
 *  This function computes fused matmul with optional post-ops, either through
 *  matmul_direct (LOWOHA) or the matmul operator API.
 *
 *  @param use_reference When true, dispatch matmul_algo_t::reference via LOWOHA
 *                       (golden reference; ignores pack_format_b).
 *
 *  @return matmul status
 * */
status_t matmul_kernel_test(tensor_t &input_tensor, tensor_t &weights,
        tensor_t &bias, tensor_t &output_tensor,
        const std::vector<post_op_type_t> &po_types,
        const std::vector<tensor_t> &binary_tensors, bool use_LOWOHA,
        matmul_algo_t algo, float alpha = 1.0f, float beta = 0.0f,
        bool use_reference = false, int pack_format_b = 0,
        bool is_superblock = false);

/// A tensor of t's size, aligned size, order and data type, holding a copy of
/// its values. It owns its storage, so a kernel that rewrites t in place (a
/// constant weight packed by a backend) leaves the copy as it was.
tensor_t deep_copy_tensor(const tensor_t &t);

/// The reference of an f16 call on a CPU without AVX512-FP16, where the
/// reference route takes no f16 operand: the reference over f32 copies of
/// the call's f16 operands, which it builds from each operand's own geometry
/// (the transpose flag included), its output rounded to f16 into an f16
/// output. An f32 output is computed in place.
status_t f16_reference_in_f32(tensor_t &input, tensor_t &weight, tensor_t &bias,
        tensor_t &output, const std::vector<post_op_type_t> &po_types,
        const std::vector<tensor_t> &binary_tensors, bool use_LOWOHA,
        matmul_algo_t algo, float alpha, float beta);

/** @brief Fill every stored f32, bf16, or f16 element with a quiet NaN.
 *
 *  Integer destinations are left unchanged: NaN is not representable.
 *  Call this only when the kernel is invoked with beta == 0. A non-zero
 *  beta accumulates into the existing buffer, and NaN would poison it.
 *  The buffer overload is for destinations that are not a tensor_t.
 */
void fill_buffer_with_nan(void *buf, size_t nbytes, data_type_t dt);
void fill_tensor_with_nan(tensor_t &tensor);

/** @brief Fill every stored element (padding included) with the values a
 *  sum post-op reads: a function of the element index alone, so two tensors
 *  of one shape get the same values; multiples of 0.5 in [-1.5, 1.5] for a
 *  float type, [-3, 3] for s8 / s32 and [0, 6] for u8.
 */
void fill_tensor_for_sum(tensor_t &tensor);

// `group_matmul_kernel_test` was lifted into
// `group_matmul/group_matmul_test_helpers.hpp` during the gtests folder
// refactor so this header stays operator-agnostic.

// `reorder_kernel_test` was lifted into `reorder/reorder_test_helpers.hpp`.

/** @fn embag_kernel_test
 *  @brief Test function for embag kernel
 *
 * @param kernel Selects the LOWOHA kernel. Forwarded into `params.kernel`
 *        (`embag_kernel_t::none` for default dispatch via kernel_select /
 *        `ZENDNNL_EMBAG_ALGO`, `native` to pin the native TUs, `reference`
 *        for the reference kernel). Ignored when @p use_LOWOHA is false
 *        (operator API path).
 *
 * @return status_t Success or failure status
 */
status_t embag_kernel_test(tensor_t &table_tensor, tensor_t &indices_tensor,
        tensor_t &offsets_tensor, tensor_t &weights_tensor,
        tensor_t &output_tensor, embag_algo_t algo, int64_t padding_index,
        bool include_last_offset, bool is_weights, bool fp16_scale_bias,
        embag_kernel_t kernel, bool use_LOWOHA = false);

/** @fn embedding_kernel_test
 *  @brief Test function for embedding kernel
 *
 * @param kernel Selects the LOWOHA kernel. Forwarded into `params.kernel`
 *        (`embag_kernel_t::none` for default dispatch via kernel_select /
 *        `ZENDNNL_EMBAG_ALGO`, `native` to pin the native TUs, `reference`
 *        for the reference kernel). Ignored when @p use_LOWOHA is false
 *        (operator API path).
 *
 * @return status_t Success or failure status
 */
status_t embedding_kernel_test(tensor_t &table_tensor, tensor_t &indices_tensor,
        tensor_t &weights_tensor, tensor_t &output_tensor,
        int64_t padding_index, bool is_weights, bool fp16_scale_bias,
        embag_kernel_t kernel, bool use_LOWOHA = false);

/** @fn no_int8_int4_kernel
 *  @brief Whether @p status is the expected isa_unsupported of an INT8 or
 *         INT4 table. They have no AVX2 kernel, so they have none when the
 *         native AVX-512 kernels may not run: the CPU lacks AVX-512F or
 *         AVX512-BF16, or ZENDNNL_EMBAG_ISA=avx2.
 */
inline bool no_int8_int4_kernel(status_t status) {
    return status == status_t::isa_unsupported
            && (!can_use_avx512_embag_kernel()
                    || embag_isa_env_requests_avx2());
}

/**
 * @brief Repack separate int8 weights and fp32 scales into GGML Q8_0 blocked format.
 *
 * The output is a contiguous array of block_q8_0 blocks where each block
 * contains one fp16 scale followed by 32 int8 weights (34 bytes total).
 *
 * @param weight_buffer  Flat int8 weights, row-major [M x K]
 * @param scale_buffer   Flat fp32 scales, column-major [ng x M] where ng = K/32
 * @param M              Number of rows (output channels)
 * @param K              Number of columns (must be divisible by 32)
 * @param out_blocks     Output buffer, must be at least M * (K/32) * 34 bytes
 */
void repack_weights_q8_0(const int8_t *weight_buffer, const float *scale_buffer,
        int64_t M, int64_t K, void *out_blocks);

/**
 * @brief Repack signed-int8 weights and fp32 scales into GGML Q4_0 blocked
 *        format (block_q4_0: one fp16 scale + 16 packed-nibble bytes).
 *
 * Each block holds 32 quants as GGML low/high nibbles with the unsigned +8
 * offset the regular Q4_0 unpack reverses.  Weight values MUST lie in [-8, 7]
 * so the 4-bit round-trip is lossless.
 *
 * @param weight_buffer  Flat int8 weights in [-8, 7], row-major [M x K]
 * @param scale_buffer   Flat fp32 scales, column-major [ng x M] where ng = K/32
 * @param M              Number of rows (output channels)
 * @param K              Number of columns (must be divisible by 32)
 * @param out_blocks     Output buffer, must be at least M * (K/32) * 18 bytes
 */
void repack_weights_q4_0(const int8_t *weight_buffer, const float *scale_buffer,
        int64_t M, int64_t K, void *out_blocks);

/**
 * @brief Repack signed-int8 weights and fp32 scales into GGML Q4_0 superblock
 *        format (block_q4_0x8: 8 fp16 scales + 128 interleaved nibble bytes).
 *
 * Nibbles are stored already signed (no +8 bias).  M must be divisible by 8
 * and K by 32.  Weight values MUST lie in [-8, 7].
 *
 * @param out_blocks  Output buffer, at least (M/8) * (K/32) * 144 bytes
 */
void repack_weights_q4_0_superblock(const int8_t *weight_buffer,
        const float *scale_buffer, int64_t M, int64_t K, void *out_blocks);

/** @fn compare_tensor_2D
 *  @brief Function to compare two 2D tensor
 *
 *  This function compares two 2D tensors element by element and checks if they are
 *  within a specified tolerance (Either Absolute or relative).
 *  @return void
 * */
// ToDO: Replace with comparator operator
void compare_tensor_2D(tensor_t &output_tensor, tensor_t &output_tensor_ref,
        uint64_t m, uint64_t n, const float tol,
        bool &is_comparison_successful);

/** @fn compare_tensor_2D_matrix
 *  @brief Function to compare two matrix result after matrix matmul
 *
 *  This function compares two 2D tensors representing matrix matmul element by element
 *  and checks if they are within a specified bound or not.
 *  Bound is based on error-propagation thoery.
 *  Pass nullptr for po_types or binary_tensors to leave the bound unscaled.
 *  binary_tensors must follow the order of the binary post-ops in po_types.
 *  @return void
 *
 * */
void compare_tensor_2D_matrix(tensor_t &output_tensor,
        tensor_t &output_tensor_ref, uint64_t m, uint64_t n, uint64_t k,
        const float rtol, const float epsilon, bool &flag,
        bool enable_f32_relaxation = false, float alpha = 1.0f,
        bool is_quant = false, float beta = 0.0f,
        const std::vector<post_op_type_t> *po_types = nullptr,
        const std::vector<tensor_t> *binary_tensors = nullptr);

/** @fn compare_tensor_3D_matrix
 *  @brief Function to compare two matrix result after batch-matrix matmul
 *
 *  This function compares two 3D tensors representing batch-matrix matmul
 *  element by element and checks if they are within a specified bound or not.
 *  Bound is based on error-propagation thoery.
 *  @return void
 *
 * */
void compare_tensor_3D_matrix(tensor_t &output_tensor,
        tensor_t &output_tensor_ref, uint64_t batch_size, uint64_t m,
        uint64_t n, uint64_t k, const float rtol, const float epsilon,
        bool &flag, bool enable_f32_relaxation = false, float alpha = 1.0f,
        float beta = 0.0f,
        const std::vector<post_op_type_t> *po_types = nullptr,
        const std::vector<tensor_t> *binary_tensors = nullptr);

/** @fn get_aligned_size
 *  @brief Function to align the given size_ according to the alignment
 *
 * */
size_t get_aligned_size(size_t alignment, size_t size_);

// The reorder LOWOHA kernel/compare/shape helpers were lifted into `reorder/reorder_test_helpers.hpp`.

/** @fn quant_params_compute
 *  @brief Compute quantization parameters from float data, and optionally quantize.
 *
 *  Uses reorder_direct with dynamic_quant=true to compute quantization
 *  parameters (scale, zero-point) from the source data via compute_scale_zp.
 *
 *  When dst_out is nullptr (default), only scale/zp are computed (compute-only
 *  mode). When dst_out is provided, the source data is also quantized and the
 *  quantized tensor is written to *dst_out.
 *
 *  @param factory     Tensor factory for buffer allocation
 *  @param src_ref     Float reference tensor (bf16 or f32)
 *  @param src_dtype   Data type of src_ref (bf16 or f32)
 *  @param dst_dtype   Quantized type (s8 or u8, determines symmetric vs asymmetric)
 *  @param scale_dims  Quantization granularity dims for reorder_direct
 *  @param scale_dt    Scale output data type (f32 or bf16)
 *  @param scale_out   [out] Computed scale tensor
 *  @param zp_out      [out] Computed zero-point tensor (empty for symmetric/s8)
 *  @param dst_out     [out] Optional: if non-null, also quantizes and writes result
 *  @return status_t::success or status_t::failure
 */
status_t quant_params_compute(tensor_factory_t &factory,
        const tensor_t &src_ref, data_type_t src_dtype, data_type_t dst_dtype,
        const std::vector<int64_t> &scale_dims, data_type_t scale_dt,
        tensor_t &scale_out, tensor_t &zp_out, tensor_t *dst_out = nullptr);
/** @fn normalization_kernel_test
 *  @brief Test function for normalization kernel
 *
 *  Calls normalization_direct() which dispatches to the best available
 *  kernel: AVX-512-FP16 / AVX-512 for LayerNorm, RMSNorm,
 *  FusedAddRMSNorm, FusedLayerNormAdd, and RMSNormAddRMSNorm, reference for
 *  BatchNorm.
 *
 * @param algo Selects the LOWOHA algorithm (defaults to `norm_algo_t::none`
 *        for the default AVX-512-FP16 / AVX-512 / reference dispatch,
 *        `norm_algo_t::reference` to force the scalar reference kernel).
 *        Both paths run through normalization_direct(); for the reference
 *        path params.accum_type (recorded by a preceding native run) is
 *        preserved so the reference bit-matches.
 *
 *  @return status_t::success, status_t::isa_unsupported when an f16 buffer
 *  is used on a host without AVX-512-FP16 (unless the library was built
 *  with -DZENDNNL_NATIVE_F32_ACCUM=ON), or status_t::failure otherwise.
 */
status_t normalization_kernel_test(tensor_t &input_tensor,
        tensor_t &output_tensor, tensor_t &gamma_tensor, tensor_t &beta_tensor,
        tensor_t &running_mean_tensor, tensor_t &running_var_tensor,
        tensor_t &residual_tensor, norm_params &params,
        norm_algo_t algo = norm_algo_t::none);

/** @fn compare_norm_tensors
 *  @brief Compare two tensors element-by-element for any dimensionality
 *
 *  Iterates over all elements using flat-to-multidim index conversion,
 *  so it works correctly for 1D, 2D, 3D, 4D, 5D tensors.
 *
 *  @param output Actual output tensor
 *  @param output_ref Reference output tensor
 *  @param shape Tensor shape vector
 *  @param total_elements Total number of elements in the tensor
 *  @param tol Base tolerance value
 *  @param is_comparison_successful Output flag indicating comparison result
 */
void compare_norm_tensors(tensor_t &output, tensor_t &output_ref,
        const std::vector<uint64_t> &shape, uint64_t total_elements, float tol,
        bool &is_comparison_successful);

/** @fn clear_matmul_test_caches
 *  @brief Clear matmul_direct weight caches used by gtests.
 *
 *  Forwards to `zendnnl::lowoha::matmul::clear_matmul_weight_caches()`
 *  (AOCL, oneDNN, native, custom-kernel packs and the N-tile f32
 *  weight-scale memo, the prepack fingerprint, plus the calling thread's
 *  AOCL post-op metadata).
 *  Intended for fixture TearDown() to avoid stale pointer-keyed entries from
 *  freed tensors affecting subsequent tests. The umbrella also releases the
 *  shared GGML unpack cache after its dependent backend caches.
 */
void clear_matmul_test_caches();

/** @fn reset_grp_matmul_caches
 *  @brief Clear every cache the `group_matmul` operator stack can populate.
 *
 *  Clears, in order:
 *    1. Custom-kernel pack arenas — BF16 (`clear_custom_kernel_pack_cache_bf16()`),
 *       DQ-INT8 (`clear_custom_kernel_pack_cache_int8()`), FP16
 *       (`clear_custom_kernel_pack_cache_f16()`), and W4A8
 *       (`clear_custom_kernel_pack_cache_w4()`); each is a disjoint singleton.
 *    2. Prepack-module fingerprint cache (`clear_fingerprint_cache_for_test()`)
 *    3. N-tile f32 weight-scale memo
 *    4. `matmul_direct` AOCL / oneDNN / native caches, custom-kernel packs
 *       (again), the N-tile scale memo (again), calling-thread AOCL post-op
 *       metadata, and finally the shared GGML unpack cache via
 *       `clear_matmul_test_caches()` → `clear_matmul_weight_caches()`
 *
 *  Required for any `group_matmul` test running in the same process as
 *  another test that touches the same shape (the AOCL weight LRU is
 *  process-wide and keys on the raw weight pointer + (K, N, ldb, ...);
 *  a stale entry can silently hit if a later test's allocator hands back
 *  the same heap address that a previous test freed).  Call at the top
 *  of every test in test_prepack.cpp / test_fused_moe.cpp / test_algos.cpp.
 *
 *  Single-threaded only; callers must be outside any OMP parallel region.
 */
void reset_grp_matmul_caches();

/** @fn build_sdpa_params_from_tensors
 *  @brief Populate @c sdpa_params and raw data pointers from SDPA test tensors.
 *
 *  Shared setup used by @c sdpa_kernel_test.
 *  Validates 4D Q/K/V/O tensors and their dimension compatibility (batch,
 *  num_heads, head_dim across Q/K/V; shared K/V seq_len; output matches Q),
 *  copies per-tensor strides from each tensor, and builds canonical mask
 *  sizes/strides when @p has_mask is true.
 *
 *  @return status_t::success or status_t::failure
 */
status_t build_sdpa_params_from_tensors(tensor_t &query_tensor,
        tensor_t &key_tensor, tensor_t &value_tensor, tensor_t &mask_tensor,
        tensor_t &output_tensor, float scale, bool is_causal, bool has_mask,
        sdpa_params &params, void *&q_data, void *&k_data, void *&v_data,
        void *&o_data, const void *&mask_ptr);

/** @fn sdpa_kernel_test
 *  @brief Compute SDPA via @c sdpa_direct with the selected LOWOHA kernel.
 *
 *  Executes Scaled Dot-Product Attention through @c sdpa_direct, dispatching
 *  to flash, reference, or other backends per @p kernel.
 *  Inputs are 4D tensors with Q/output layout
 *  [batch, num_heads, seq_len, head_dim] and K/V layout
 *  [batch, kv_num_heads, kv_seq_len, head_dim].
 *
 *  @param query_tensor  Query tensor (4D)
 *  @param key_tensor    Key tensor (4D, may use fewer GQA/MQA heads)
 *  @param value_tensor  Value tensor (4D, may use fewer GQA/MQA heads)
 *  @param mask_tensor   Optional attention mask tensor (empty if has_mask=false)
 *  @param output_tensor Output tensor (4D)
 *  @param scale         Scale factor applied to Q.K^T
 *  @param is_causal     If true, apply causal (upper-triangular) mask
 *  @param has_mask      If true, use provided mask_tensor as additive mask
 *  @param kernel        LOWOHA backend (e.g. @c sdpa_kernel_t::flash or
 *                       @c sdpa_kernel_t::reference)
 *  @param is_qk_quant Enable dynamic-INT8 QK
 *  @param is_pv_quant Enable dynamic-INT8 PV
 *  @param sliding_window      If true, restrict each query to a band of width
 *                             @p sliding_window_size (default: disabled)
 *  @param sliding_window_size Window width W (L = R = W-1)
 *  @return status_t::success or status_t::failure
 */
status_t sdpa_kernel_test(tensor_t &query_tensor, tensor_t &key_tensor,
        tensor_t &value_tensor, tensor_t &mask_tensor, tensor_t &output_tensor,
        float scale, bool is_causal, bool has_mask, sdpa_kernel_t kernel,
        bool is_qk_quant = false, bool is_pv_quant = false,
        bool sliding_window = false, int64_t sliding_window_size = 0);

/** @fn compare_tensor_4D_sdpa
 *  @brief Compare two 4D SDPA output tensors element-by-element.
 *
 *  Uses an error bound derived from the SDPA computation chain: the first
 *  matmul reduces over @p head_dim, softmax is well-conditioned, and the
 *  second matmul reduces over @p seq_len_kv (== seq_len_q for self-attn).
 *  Both tensors must have shape [batch, num_heads, seq_len_q, head_dim].
 *
 *  @param output_tensor      Tensor under test  [B, H, S_q, D]
 *  @param output_tensor_ref  Reference tensor   [B, H, S_q, D]
 *  @param batch              Batch dimension
 *  @param num_heads          Number of attention heads
 *  @param seq_len_q          Q sequence length (rows of output)
 *  @param seq_len_kv         K/V sequence length (second matmul reduction)
 *  @param head_dim           Per-head feature dimension (cols of output)
 *  @param rtol               Relative tolerance
 *  @param epsilon            Per-op numerical epsilon
 *  @param is_comparison_successful Flag set to false on first mismatch
 */
void compare_tensor_4D_sdpa(tensor_t &output_tensor,
        tensor_t &output_tensor_ref, uint64_t batch, uint64_t num_heads,
        uint64_t seq_len_q, uint64_t seq_len_kv, uint64_t head_dim,
        const float rtol, const float epsilon, bool &is_comparison_successful);
/** @fn softmax_kernel_test
 *  @brief Test function for softmax kernel
 *
 *  Calls softmax_direct() through the production dispatch.
 *
 *  @param algo Selects the LOWOHA algorithm (defaults to `softmax_algo_t::none`
 *         for the default backend — OneDNN when built with it, reference
 *         otherwise — or `softmax_algo_t::reference` to force the scalar
 *         reference kernel).
 *
 *  @return status_t Success or failure status
 */
status_t softmax_kernel_test(const void *input, void *output,
        softmax_params &params, softmax_algo_t algo = softmax_algo_t::none);

/** @fn compare_softmax_tensors
 *  @brief Compare two tensors element-by-element for any dimensionality
 *
 *  Iterates over all elements using flat-to-multidim index conversion,
 *  so it works correctly for 1D through 5D tensors.
 *
 *  @param output Actual output tensor
 *  @param output_ref Reference output tensor
 *  @param shape Tensor shape vector
 *  @param total_elements Total number of elements in the tensor
 *  @param tol Base tolerance value
 *  @param is_comparison_successful Output flag indicating comparison result
 */
void compare_softmax_tensors(tensor_t &output, tensor_t &output_ref,
        const std::vector<uint64_t> &shape, uint64_t total_elements, float tol,
        bool &is_comparison_successful);

#endif
