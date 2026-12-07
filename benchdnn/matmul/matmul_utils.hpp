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
#ifndef _MATMUL_UTILS_HPP_
#define _MATMUL_UTILS_HPP_

#include "benchdnn.hpp"

// Number of extra fields in each matmul input line (beyond ndims)
#define MATMUL_EXTRA_INPUT_FIELD_COUNT 15

// Weight sets warm mode rotates through
#define WARM_WEIGHT_SETS 3

namespace zendnnl {
namespace benchdnn {
namespace matmul {

/**
 * @struct MatmulConfig
 * @brief Holds user-defined parameters for configuring and benchmarking matrix multiplication.
 *
 * This structure encapsulates all the parameters required to configure a matrix multiplication
 * benchmark, including matrix dimensions, number of iterations, data types, bias, post-operations,
 * kernel selection, and warmup iterations.
 *
 * @var bs Batch size (for batched matmul; default 1 for non-batched).
 * @var m Number of rows in matrix A (output rows).
 * @var k Number of columns in matrix A / rows in matrix B (inner dimension).
 * @var n_values Vector of output columns for each layer (multi-layer support).
 * @var iters Number of iterations to run the benchmark.
 * @var dt Data types for input, weights, and output (e.g., f32:f32:f32).
 * @var isBiasEnabled Flag indicating if bias is enabled in the matmul operation.
 * @var bias_dt Data type for the bias tensor (e.g., f32, bf16). Defaults to f32 if not specified.
 * @var post_ops List of post-operations to apply after matmul (e.g., relu, gelu). Parsed from a colon-separated string (e.g., "relu:gelu").
 * @var binary_post_ops_pos List of positions for binary post-operations (indices in the post_ops list where binary ops are applied).
 * @var kernel_name Name of the kernel backend to invoke (e.g., aocl_dlp, aocl_dlp_blocked).
 * @var isTransA Transpose flag for input matrix.
 * @var isTransB Transpose flag for weight matrix.
 * @var warmup_iters Number of warmup iterations to run before actual benchmarking.
 */
struct MatmulConfig {
    std::string
            modelName; /**< Name of the model (used for model-based benchmarking). */
    size_t bs; /**< Batch size (for batched matmul; default 1 for non-batched). */
    size_t m; /**< Number of rows in matrix A (output rows). */
    size_t k; /**< Number of columns in matrix A / rows in matrix B (inner dimension). */
    std::vector<size_t> n_values; /**< Vector of output columns
                                for each layer (multi-layer support). */
    int iters; /**< Number of iterations to run the benchmark. */
    std::vector<zendnnl::common::data_type_t> dt; /**< Data types for
                                                input, weights, and output (e.g., f32:f32:f32). */
    bool isBiasEnabled; /**< Flag indicating if bias is enabled in the matmul operation. */
    zendnnl::common::data_type_t bias_dt = zendnnl::common::data_type_t::
            f32; /**< Data type for the bias tensor
                                        (e.g., f32, bf16). Defaults to f32 if not specified.
                                        The input parsers skip this field when bias is
                                        disabled, so it must not be left indeterminate. */
    std::vector<zendnnl::ops::post_op_type_t>
            post_ops; /**< List of post operations
                                                      to apply (e.g., relu, gelu). */
    zendnnl::common::data_type_t post_op_dt = zendnnl::common::data_type_t::
            f32; /**< Datatype of post operation.
                                        Only parsed for binary post-ops, so it must not
                                        be left indeterminate for the other cases. */
    std::vector<int> binary_post_ops_pos; /**< List of positions for
                                        binary post-operations. */
    std::string kernel_name; /**< Name of the kernel backend
                            to invoke (e.g., aocl_dlp, aocl_dlp_blocked). */
    bool isTransA; /** Transpose flag for input matrix */
    bool isTransB; /** Transpose flag for weight matrix */
    float alpha, beta; /**< Scaling factors for the matrix multiplication. */
    std::string scale_granularity; /**< Granularity
                                  for scaling (e.g., per-tensor, per-channel, per-group). */
    uint64_t group_size; /**< Group size for per-group scaling granularity. */
    zendnnl::common::data_type_t scale_dt; /**< Data type
                                         for scaling factors (e.g., f32, bf16). */
    bool is_weights_const; /**< Flag indicating if weights are constant. */
    int warmup_iters; /**< Number of warmup iterations to run before actual benchmarking. */

    /**
   * Dynamic source quantization (W8A8 and W4A8, symmetric).
   *
   * When `src_dynamic_quant` is true and the dtype combination is
   * (src=bf16/f32, wei=s8) or (src=bf16, wei=s4, dst=bf16), benchdnn drives
   * the runtime's dynamic source-quantization path: source activations are
   * quantized to s8 at runtime against the configured src-scale granularity.
   * Compute target is always s8 (symmetric); src zero-points are not used.
   *
   * Granularity is encoded as the shape of the attached src-scale tensor:
   *   per-tensor -> {1, 1}
   *   per-token  -> {M, 1}
   *   per-group  -> {M, K / src_group_size}
   * If `src_group_size` is 0 or does not divide K, per-group falls back to
   * per-token with a warning.
   *
   * Currently supported only for the LOWOHA path (`--lowoha=true`) with
   * `--ndims=2`. Ignored otherwise.
   */
    bool src_dynamic_quant; /**< Master toggle for dynamic source quantization. */
    std::string
            src_scale_granularity; /**< per-tensor | per-token | per-group. */
    uint64_t
            src_group_size; /**< K-direction group size for per-group; 0 -> per-token. */
    zendnnl::common::data_type_t
            src_scale_dt; /**< Source scale dtype (f32 | bf16). */

    /**
   * Cache mode for this config's measurement (cold/warm/hot). Defaults to the
   * global --cache_mode; the --cache_sweep axis overrides it per expanded row so
   * each cache mode becomes its own benchmark config.
   */
    CacheMode cache_mode = CacheMode::HOT;

    /**
   * Records which sweep-managed dtype/quant fields the input row explicitly
   * provided. During --sweep expansion the input file wins for any field it
   * set; the dtype catalog only fills fields left absent here. Numeric/bool
   * quant fields follow their granularity string: the weight group_size
   * follows the weight scale granularity, while src_dynamic_quant and
   * src_group_size follow the src scale granularity. Default-constructed
   * configs (e.g. model-file rows, which carry only a shape) report nothing
   * provided, so the catalog supplies every dtype/quant field for them.
   */
    struct SweepFieldSource {
        bool dt = false; /**< dtype triple present in the row. */
        bool kernel = false; /**< kernel_name present (or forced via algo). */
        bool wei_scale
                = false; /**< weight scale granularity present (governs group_size). */
        bool wei_scale_dt = false; /**< weight scale dtype present. */
        bool src_scale
                = false; /**< src scale granularity present (governs src_dynamic_quant + src_group_size). */
        bool src_scale_dt = false; /**< src scale dtype present. */
    } provided;
};

/// W4A8 with dynamic source quantization: s4 weights with a bf16 or f32 src
/// and dst, as matmul_direct's W4A8 checks take them.
inline bool is_w4a8_dynamic_dtype(zendnnl::common::data_type_t src,
        zendnnl::common::data_type_t wei, zendnnl::common::data_type_t dst) {
    using zendnnl::common::data_type_t;
    const auto io = [](data_type_t dt) {
        return dt == data_type_t::bf16 || dt == data_type_t::f32;
    };
    return wei == data_type_t::s4 && io(src) && io(dst);
}

/**
 * @brief Parses the input file and populates a vector of MatmulConfig structures.
 *
 * Reads each line from the provided input file stream, parses the matrix multiplication
 * configuration parameters, and appends a MatmulConfig object to the configs vector.
 * Supports multi-layer and post-op parsing, as well as bias and kernel selection.
 *
 * The function also sets the isPipeline flag to true if the input describes a pipeline (multi-layer) configuration.
 *
 * @param infile Reference to an open std::ifstream containing the input configurations.
 * @param configs Reference to a vector of MatmulConfig to be populated.
 * @param isPipeline Reference to a boolean flag that will be set to true if the input describes a pipeline configuration.
 * @param options Global benchmarking options (e.g., ndims, data types).
 */
void inputFileParser(std::ifstream &infile, std::vector<MatmulConfig> &configs,
        bool &isPipeline, const global_options &options);

/**
 * @brief Parses a model input file and populates benchmark configurations for matrix multiplication.
 *
 * Reads the provided model input file stream, extracting configuration parameters for each layer
 * of the model. Populates the vector of MatmulConfig structures with parsed values, including
 * matrix dimensions, data types, bias, post-operations, kernel selection, and warmup iterations.
 * Sets the isPipeline flag to true if the input describes a multi-layer pipeline.
 *
 * @param infile Reference to an open std::ifstream containing the model input configurations.
 * @param configs Reference to a vector of MatmulConfig to be populated.
 * @param isPipeline Reference to a boolean flag that will be set to true if the input describes a pipeline configuration.
 * @param options Global benchmarking options (e.g., ndims, data types).
 */
void inputModelFileParser(std::ifstream &infile,
        std::vector<MatmulConfig> &configs, bool &isPipeline,
        const global_options &options);

/**
 * @brief Parses command-line arguments and populates benchmark configurations for matrix multiplication.
 *
 * Extracts matrix multiplication parameters (such as matrix dimensions, data types, bias, post-operations,
 * kernel selection, and warmup iterations) from command-line arguments and populates the vector of
 * MatmulConfig structures. Sets the isPipeline flag to true if the configuration describes a multi-layer pipeline.
 *
 * @param configs Reference to a vector of MatmulConfig to be populated.
 * @param isPipeline Reference to a boolean flag that will be set to true if the configuration describes a pipeline.
 * @param options Global benchmarking options (e.g., ndims, data_types).
 */
void inputCommandLineParser(std::vector<MatmulConfig> &configs,
        bool &isPipeline, const global_options &options);

/**
 * @brief Normalizes weight and source quantization fields for W4A8 configs.
 *
 * Ensures per-group weight scales for s4 weights with dynamic source
 * quantization and applies sensible defaults when group sizes are unset.
 *
 * @param cfg Matmul configuration to normalize in place.
 */
void normalize_w4a8_quant_config(MatmulConfig &cfg);

/**
 * @brief Expand model-file configs across M sweep and sweep dtypes.
 *
 * Reads `options.m_sweep_str` (default M list when empty, each row's own M
 * for `keep`) and
 * `options.dtype_sweep_str` (empty = preserve file dtype; `all` or
 * comma-separated dtype names when --dtype_sweep is set).
 * Identical expanded configs are collapsed unless `options.sweep_dedup`
 * is false (`--sweep_dedup=false`).
 * Clones each parsed config and patches M + dtype/quant fields.
 */
std::vector<MatmulConfig> expand_matmul_sweep(
        const std::vector<MatmulConfig> &base, const global_options &options,
        bool is_lowoha);

/**
* @brief Logs a detailed error message for a failed benchmark configuration.
*
* Prints configuration parameters and post-ops to the error log for debugging failed runs.
*
* @param cfg MatmulConfig structure for which the benchmark failed.
*/
void log_benchmark_failure(const MatmulConfig &cfg);

/** @brief "cold", "warm" or "hot". */
const char *cache_mode_to_str(CacheMode mode);

/**
 * @brief The number of weight sets warm mode rotates through.
 *
 * Every warm call starts with the caches holding other data, so its weights
 * come from memory whatever their size; the rotation keeps a call from
 * reading the set the previous calls read, whose lines a cache can keep for
 * being read again and again. WARM_WEIGHT_SETS sets do that for any size,
 * and more would only add the library's lookups of more cached weights. At
 * most the sets that fit in a quarter of the available memory (the library
 * keeps a packed copy of each); --num_weight_buffers overrides the count.
 *
 * @param set_bytes Bytes of one weight set (all layers, with scales).
 * @param options Global options (--num_weight_buffers).
 */
int warm_weight_sets(size_t set_bytes, const global_options &options);

/**
 * @brief Prints a summary of matmul execution results immediately after each run.
 *
 * Formats and outputs the configuration parameters (such as matrix dimensions, data types, bias, post-operations,
 * kernel name, warmup iterations) and timing statistics (total time per layer) to the standard output.
 * This function is typically called right after the execution of a matmul configuration.
 *
 * @param cfg The MatmulConfig structure containing the configuration for the current run.
 * @param time_stats_layer Vector of TimingStats for each layer in the current configuration.
 * @param options Global benchmarking options (e.g., ndims, data_types).
 */
void print_matmul_execution_summary(const MatmulConfig &cfg,
        const std::vector<TimingStats> &time_stats_layer,
        const global_options &options);

/**
 * @brief Writes a single configuration's result as a CSV row to the output stream.
 *
 * Formats and writes the timing and performance statistics for a single configuration/layer
 * to the provided output stream, suitable for CSV output. Used for both single-layer and pipeline results.
 *
 * @param config      The matmul configuration for the current run/layer.
 * @param stat        The vector of timing statistics for all layers (per configuration).
 * @param outfile     The output stream to write the CSV row to.
 * @param isLOWOHA       Whether this is a Low Overhead API result.
 * @param layer_num   The index of the layer to extract results for (default: 0).
 * @param percentage  The percentage of total time this layer took (used in pipeline mode, default: 0.0).
 * @param isPipeline  Whether this is a pipeline (multi-layer) result (default: false).
 */
void write_each_config_result(const MatmulConfig &config,
        const std::vector<TimingStats> &stat, std::ostream &outfile,
        const bool isLOWOHA, int layer_num = 0, double percentage = 0.0,
        bool isPipeline = false);

/**
 * @brief Calculates and updates the maximum column widths for table formatting.
 *
 * Examines the formatted data for a single configuration/layer and updates the col_widths vector
 * to ensure proper alignment of table columns for console output.
 *
 * @param config      The matmul configuration for the current run/layer.
 * @param stat        The vector of timing statistics for all layers (per configuration).
 * @param col_widths  The vector of column widths to update.
 * @param st_index    The starting index in col_widths for this row.
 * @param isLOWOHA       Whether this is a Low Overhead API result.
 * @param layer_num   The index of the layer to extract results for (default: 0).
 * @param percentage  The percentage of total time this layer took (used in pipeline mode, default: 0.0).
 * @param isPipeline  Whether this is a pipeline (multi-layer) result (default: false).
 */
void cal_column_width(const MatmulConfig &config,
        const std::vector<TimingStats> &stat, std::vector<size_t> &col_widths,
        int st_index, const bool isLOWOHA, int layer_num = 0,
        double percentage = 0.0, bool isPipeline = false);

/**
 * @brief Fills a vector of strings with formatted benchmarking results for a single matmul configuration/layer.
 *
 * Extracts relevant statistics and configuration details for a given layer of a matmul benchmark run,
 * formats them as strings, and appends them to the provided row vector. The resulting row can be used for table or CSV output.
 *
 * @param config      The matmul configuration for the current run/layer.
 * @param stat        The vector of timing statistics for all layers (per configuration).
 * @param row         The vector to be filled with formatted result strings for this layer.
 * @param isLOWOHA       Whether this is a Low Overhead API result.
 * @param layer_num   The index of the layer to extract results for (default: 0).
 * @param percentage  The percentage of total time this layer took (used in pipeline mode, default: 0.0).
 * @param isPipeline  Whether this is a pipeline (multi-layer) result (default: false).
 */
void fill_row(const MatmulConfig &config, const std::vector<TimingStats> &stat,
        std::vector<std::string> &row, const bool isLOWOHA, int layer_num = 0,
        double percentage = 0.0, bool isPipeline = false);

/**
 * @brief Logs pipeline (multi-layer) matmul benchmark results to a CSV file.
 *
 * Writes a summary and per-layer timing and performance statistics for each configuration
 * in CSV format to the provided output stream. Includes optional timing breakdowns if enabled.
 *
 * @param matmul_results Vector of pairs of MatmulConfig and per-layer TimingStats.
 * @param outfile Output stream to write CSV results to (e.g., std::ofstream).
 * @param inputMode Mode of input (FILE, MODEL, COMMAND_LINE).
 */
void log_pipeline_results(
        std::vector<std::pair<MatmulConfig, std::vector<TimingStats>>>
                &matmul_results,
        std::ostream &outfile, const global_options &options,
        const InputMode inputMode);

/**
 * @brief Prints pipeline (multi-layer) matmul benchmark results as a formatted table.
 *
 * Outputs a summary and per-layer timing and performance statistics for each configuration
 * in a human-readable table format to the provided output stream. Includes optional timing breakdowns if enabled.
 *
 * @param matmul_results Vector of pairs of MatmulConfig and per-layer TimingStats.
 * @param outfile Output stream to print table results to (e.g., std::cout).
 * @param inputMode Mode of input (FILE, MODEL, COMMAND_LINE).
 */
void print_pipeline_results(
        std::vector<std::pair<MatmulConfig, std::vector<TimingStats>>>
                &matmul_results,
        std::ostream &outfile, const global_options &options,
        const InputMode inputMode);

/**
 * @brief Logs single-layer matmul benchmark results to a CSV file.
 *
 * Writes timing and performance statistics for each configuration in CSV format
 * to the provided output stream. Includes optional timing breakdowns if enabled.
 *
 * @param matmul_results Vector of pairs of MatmulConfig and TimingStats.
 * @param outfile Output stream to write CSV results to (e.g., std::ofstream).
 * @param options Global options for command-line configuration.
 * @param isLOWOHA Whether this is a Low Overhead API result.
 * @param inputMode Mode of input (FILE, MODEL, COMMAND_LINE).
 */
void log_results(std::vector<std::pair<MatmulConfig, std::vector<TimingStats>>>
                         &matmul_results,
        std::ostream &outfile, const global_options &options,
        const bool isLOWOHA, const InputMode inputMode);

/**
 * @brief Prints single-layer matmul benchmark results as a formatted table.
 *
 * Outputs timing and performance statistics for each configuration in a human-readable
 * table format to the provided output stream. Includes optional timing breakdowns if enabled.
 *
 * @param matmul_results Vector of pairs of MatmulConfig and TimingStats.
 * @param outfile Output stream to print table results to (e.g., std::cout).
 * @param options Global options for command-line configuration.
 * @param isLOWOHA Whether this is a Low Overhead API result.
 * @param inputMode Mode of input (FILE, MODEL, COMMAND_LINE).
 */
void print_results(
        std::vector<std::pair<MatmulConfig, std::vector<TimingStats>>>
                &matmul_results,
        std::ostream &outfile, const global_options &options,
        const bool isLOWOHA, const InputMode inputMode);
} // namespace matmul
} // namespace benchdnn
} // namespace zendnnl

#endif
