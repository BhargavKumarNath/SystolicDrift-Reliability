"""SystolicDrift: numerical reliability and diagnostics for LLM execution.

The package root exports the NumPy-only Core (simulator, dtypes, tiling, tensor metrics), the
model-level analysis metrics (v0.2), the execution-context invariance analysis (v0.3) and the
v0.4 arithmetic models: block-scaled formats (``formats``), paper-derived and mitigation
accumulators (``accumulators``) and the format-plus-accumulator ``emulator``. The matmul-level
study is ``systolic_drift.arithmetic_study``. The torch-dependent runtime lives in explicit
submodules: ``systolic_drift.intervention``, ``systolic_drift.runtime``,
``systolic_drift.experiment`` and ``systolic_drift.reporting`` (v0.2);
``systolic_drift.batching``, ``systolic_drift.tracing``, ``systolic_drift.batch_invariance`` and
``systolic_drift.batch_reporting`` (v0.3); ``systolic_drift.config_sets`` (v0.4);
``systolic_drift.plans``, ``systolic_drift.mitigation`` and ``systolic_drift.mitigation_reporting``
(v0.5). The v0.5 analytical cost model (``cost``) and Pareto/error-budget analysis (``pareto``)
are NumPy-only and exported here.
"""

from systolic_drift.accumulators import (
    AccumulatorResult,
    HopperAccumulatorConfig,
    SequentialAccumulatorConfig,
    hopper_inspired_matmul,
    sequential_matmul,
)
from systolic_drift.cost import MatmulCost, matmul_cost, operand_storage_bits
from systolic_drift.dtypes import (
    SUPPORTED_ACC_DTYPES,
    SUPPORTED_INPUT_DTYPES,
    get_acc_caster,
    mac_step,
    normalize_dtype_name,
    quantize_tensor,
    round_to_bf16,
    round_to_fp8_e4m3,
    round_to_fp8_e5m2,
    round_to_fp16,
)
from systolic_drift.emulator import (
    EmulationResult,
    EmulatorConfig,
    FP64AccumulatorConfig,
    MatmulEmulator,
)
from systolic_drift.formats import (
    SUPPORTED_OPERAND_FORMATS,
    QuantizedOperand,
    quantize_operand,
)
from systolic_drift.invariance import (
    array_digest,
    attribute_ops,
    bitwise_equal,
    classify_op,
    compare_request,
    run_to_run_check,
    summarize_attribution,
)
from systolic_drift.metrics import (
    DriftReport,
    compute_fp64_reference,
    cosine_similarity,
    evaluate_simulation,
    max_abs_error,
    mean_abs_error,
    relative_l2_error,
    rmse,
    top_k_percent_outlier_error,
)
from systolic_drift.model_metrics import (
    LogitComparison,
    compare_logits,
    first_divergence_position,
    greedy_flips,
    kl_divergence,
    projection_error_budget,
    propagation_ratio,
    top1_top2_margin,
    top_k_overlap,
)
from systolic_drift.pareto import (
    DEFAULT_BUDGETS,
    ErrorBudget,
    cheapest_within_budget,
    pareto_front,
)
from systolic_drift.simulator import (
    SimulationResult,
    SimulationStats,
    SystolicArraySimulator,
    SystolicConfig,
)
from systolic_drift.tensors import (
    LayerWorkload,
    generate_synthetic_workloads,
    load_huggingface_workloads,
    load_workloads,
)
from systolic_drift.tiling import (
    SUPPORTED_LOOP_ORDERS,
    TileSpec,
    compute_tile_ranges,
    generate_tile_schedule,
    infer_tile_dims,
    pad_tile_2d,
)

__all__ = [
    "DEFAULT_BUDGETS",
    "SUPPORTED_ACC_DTYPES",
    "SUPPORTED_INPUT_DTYPES",
    "SUPPORTED_LOOP_ORDERS",
    "SUPPORTED_OPERAND_FORMATS",
    "AccumulatorResult",
    "DriftReport",
    "EmulationResult",
    "EmulatorConfig",
    "ErrorBudget",
    "FP64AccumulatorConfig",
    "HopperAccumulatorConfig",
    "LayerWorkload",
    "LogitComparison",
    "MatmulCost",
    "MatmulEmulator",
    "QuantizedOperand",
    "SequentialAccumulatorConfig",
    "SimulationResult",
    "SimulationStats",
    "SystolicArraySimulator",
    "SystolicConfig",
    "TileSpec",
    "array_digest",
    "attribute_ops",
    "bitwise_equal",
    "cheapest_within_budget",
    "classify_op",
    "compare_logits",
    "compare_request",
    "compute_fp64_reference",
    "compute_tile_ranges",
    "cosine_similarity",
    "evaluate_simulation",
    "first_divergence_position",
    "generate_synthetic_workloads",
    "generate_tile_schedule",
    "get_acc_caster",
    "greedy_flips",
    "hopper_inspired_matmul",
    "infer_tile_dims",
    "kl_divergence",
    "load_huggingface_workloads",
    "load_workloads",
    "mac_step",
    "matmul_cost",
    "max_abs_error",
    "mean_abs_error",
    "normalize_dtype_name",
    "operand_storage_bits",
    "pad_tile_2d",
    "pareto_front",
    "projection_error_budget",
    "propagation_ratio",
    "quantize_operand",
    "quantize_tensor",
    "relative_l2_error",
    "rmse",
    "round_to_bf16",
    "round_to_fp8_e4m3",
    "round_to_fp8_e5m2",
    "round_to_fp16",
    "run_to_run_check",
    "sequential_matmul",
    "summarize_attribution",
    "top1_top2_margin",
    "top_k_overlap",
    "top_k_percent_outlier_error",
]
