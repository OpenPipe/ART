from typing import TYPE_CHECKING, Literal

from typing_extensions import TypedDict

from art.types import SFTMetricLoggingConfig

if TYPE_CHECKING:
    from wandb.sdk.artifacts.artifact import Artifact

    from art.megatron.routing_replay import MoeRoutingReplayBundle


class TrainConfig(TypedDict, total=False):
    advantage_balance: float
    """Balance between negative and positive advantages in the range [-1.0, 1.0]. \
-1.0 means only training on negative advantages, 1.0 means only training on \
positive advantages. Defaults to 0.0 (perfectly balanced)."""
    allow_training_without_logprobs: bool
    epsilon: float  # clip epsilon, using the same name as TRL
    epsilon_high: (
        float | None
    )  # asymmetric clip upper bound. Defaults to epsilon when None
    fipo_alpha: float
    """Scale Future-KL before exponentiation. Defaults to 1.0."""
    fipo_chunk_size: int
    """Block width for the reverse scan. Defaults to 256 tokens."""
    fipo_clip_high: float | None
    """Upper influence weight bound (1.2). None disables it."""
    fipo_clip_low: float | None
    """Lower influence weight bound (1.0). None disables it."""
    fipo_decay_rate: float | None
    """Future-KL half-life in tokens (32.0). Mutually exclusive with fipo_gamma."""
    fipo_enabled: bool
    """Enable Future-KL Influenced Policy Optimization. Defaults to False."""
    fipo_gamma: float | None
    """Explicit per-token discount in [0, 1] in place of the half-life."""
    fipo_kl_mode: Literal["k1", "k2", "k3"]
    """Per-token estimator. Defaults to the signed log-ratio (k1)."""
    fipo_max_future_kl: float
    """Limit the absolute scaled Future-KL before exponentiation. Defaults to 20."""
    fipo_participation_ratio_cap: float | None
    """Exclude ratios above this value from Future-KL. Defaults to None."""
    fipo_safety_min_weight: float
    """Minimum weight when the negative-advantage guard fires. Defaults to 0.8."""
    fipo_safety_threshold: float | None
    """Ratio above which to guard negative advantages (2.0). None disables it."""
    importance_sampling_level: Literal[
        "token", "sequence", "average", "geometric_average"
    ]
    kimi_k2_tau: float | None
    kl_penalty_coef: float
    kl_penalty_reference_step: int | None
    kl_penalty_source: Literal["current_learner", "sample"]
    kl_penalty_step_lag: int | None
    kl_ref_adapter_path: str | None
    logprob_calculation_chunk_size: int
    mask_prob_ratio: bool
    max_negative_advantage_importance_sampling_weight: float
    moe_routing_replay_bundle: "MoeRoutingReplayBundle | None"
    moe_routing_replay_path: str | None
    moe_routing_replay_strict: bool
    num_trajectories_learning_rate_multiplier_power: float
    packed_sequence_length: int | None
    plot_tensors: bool
    ppo: bool
    precalculate_logprobs: bool
    scale_learning_rate_by_reward_std_dev: bool
    scale_rewards: bool
    truncated_importance_sampling: float | None


class TrainSFTConfig(TypedDict, total=False):
    """Experimental SFT configuration options. Use at your own risk."""

    metric_logging: SFTMetricLoggingConfig
    input_artifacts: "list[str | Artifact]"
    """W&B artifacts the training data came from. Backends that log checkpoints \
to W&B record them as inputs of the model's run."""
