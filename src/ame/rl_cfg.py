"""PPO runner configs for the AME and DELTA tasks.

``ame_ppo_runner_cfg`` is the reference (``agents/ame_rsl_rl_ppo_cfg.py``):
entropy 0.008, lr 1e-3 adaptive, γ 0.99, λ 0.95, clip 0.2, 5 epochs × 4
minibatches, 24 steps/env, 10k iterations, hidden dims (512, 256, 128),
no observation normalization.  The registered tasks train with
``ame_symmetric_ppo_runner_cfg`` / ``delta_ppo_runner_cfg``, which add the
AME tuning guide's symmetry augmentation and shared encoder.

The encoder rides in through :class:`AmeModelCfg` — its extra fields flow
into ``AmeModel.__init__`` as kwargs via the runner's config dict.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

from mjlab.rl import (
  RslRlModelCfg,
  RslRlOnPolicyRunnerCfg,
  RslRlPpoAlgorithmCfg,
)

from ame.scan import MAP_SHAPE

NUM_MINI_BATCHES = 16
"""Minibatches per PPO epoch for the symmetry-augmented tasks.

Symmetry doubles each minibatch, and the CNN activations on it are the
largest torch allocation.  With the default 1024 envs, 16 minibatches gives
an augmented minibatch of 3072 samples and a ~9.6 GB training process (RTX
5080, measured); 8 minibatches needs ~2.7 GB more at the same speed.  On a
card with room to spare, raise ``scene.num_envs`` first and scale this with
it (2048 envs / 32 keeps the same minibatch).
"""


@dataclass
class AmeModelCfg(RslRlModelCfg):
  """Model cfg + AME encoder knobs (delivered to ``AmeModel`` as kwargs)."""

  map_group: str = "height_map"
  map_shape: tuple[int, int, int] = MAP_SHAPE
  mha_dim: int = 64
  num_heads: int = 16
  cnn_downsample: bool = True
  attach_global: bool = False
  """ame1 checkpoint config; ``True`` reproduces ame2 (global max-pool ctx)."""
  share_encoder: bool = False
  """Share map_cnn/mha between actor and critic (AME guide recommendation)."""


@dataclass
class PpoWithSymmetryCfg(RslRlPpoAlgorithmCfg):
  """PPO cfg extended with rsl-rl's symmetry hook.

  ``RslRlPpoAlgorithmCfg`` declares no ``symmetry_cfg`` field, so setting the
  attribute on an instance is silently dropped by ``asdict()`` and never
  reaches the algorithm.  Declaring it here is what actually turns symmetry
  augmentation on.
  """

  symmetry_cfg: dict | None = None


@dataclass
class DoubleCriticPpoCfg(PpoWithSymmetryCfg):
  """:class:`ame.double_critic.DoubleCriticPPO`: one value head per reward group
  (group 2 = ``reward_group_terms``, group 1 = every other term), per-group GAE
  and normalisation, ``A = w1 * A1 + w2 * A2`` (``advantage_weights``)."""

  reward_group_terms: tuple[str, ...] = ("foothold",)
  advantage_weights: tuple[float, float] = (1.0, 0.25)
  class_name: str = "ame.double_critic:DoubleCriticPPO"


@dataclass
class DeltaModelCfg(RslRlModelCfg):
  """Model cfg + DELTA encoder knobs (delivered to ``DeltaModel`` as kwargs).

  Defaults follow the paper's Table I (L=3, D=64, N_h=4, K=8, scout 3x3,
  final 9x9 with 3x3 center, gamma=0.25, FFN 256).  The three ablation
  switches mirror its Table VI and default to the full model.
  """

  map_group: str = "height_map"
  map_shape: tuple[int, int, int] = MAP_SHAPE
  embed_dim: int = 64
  num_layers: int = 3
  num_heads: int = 4
  """DELTA's own setting.  The AME guide's "doesn't work with fewer heads" was
  measured on AME's DENSE attention (one softmax over all map tokens); DELTA
  attends per-head over its own 8 sampled points — a different regime, and 16
  heads measured 3x update compute + 3.7x activation memory here.  Stay honest
  to the paper first; revisit heads only if sampling coverage proves limiting."""
  num_points: int = 8
  scout_patch: int = 3
  final_patch: int = 9
  final_center: int = 3
  offset_scale: float = 0.25
  ffn_hidden: int = 256
  enc_hidden: int = 64
  learned_offsets: bool = True
  scout_refine: bool = True
  adaptive_patch: bool = True
  share_encoder: bool = True
  """Guide: sharing the encoder between actor and critic speeds convergence,
  because the critic loss carries the better supervision signal."""


def delta_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """The AME recipe with the DELTA encoder swapped in — nothing else moves."""
  cfg = ame_ppo_runner_cfg()
  cfg.actor = DeltaModelCfg(
    class_name="ame.delta:DeltaModel",
    hidden_dims=(512, 256, 128),
    activation="elu",
    obs_normalization=False,
    distribution_cfg={
      "class_name": "GaussianDistribution",
      "init_std": 1.0,
      "std_type": "scalar",
    },
  )
  cfg.critic = DeltaModelCfg(
    class_name="ame.delta:DeltaModel",
    hidden_dims=(512, 256, 128),
    activation="elu",
    obs_normalization=False,
  )
  cfg.experiment_name = "delta_g1"
  # Symmetry augmentation (guide: "It helps improve the motion style a lot").
  # It doubles every minibatch; the minibatch count is chosen by memory (see
  # ``NUM_MINI_BATCHES``) — update time barely depends on it.
  cfg.algorithm.num_mini_batches = NUM_MINI_BATCHES
  cfg.algorithm = PpoWithSymmetryCfg(
    **dataclasses.asdict(cfg.algorithm),
    symmetry_cfg={
      "data_augmentation_func": "ame.symmetry:mirror_obs_actions",
      "use_data_augmentation": True,
      "use_mirror_loss": False,
    },
  )
  # At desired_kl 0.01 the adaptive-KL controller pinned DELTA at the 1e-5
  # lr floor (while AME rode at ~1e-4); tracking plateaued and the curriculum
  # never promoted.  The attention + deformable-sampling policy is more
  # KL-sensitive per parameter step; widen the target so the controller can
  # settle at a working rate instead of the floor.
  cfg.algorithm.desired_kl = 0.02
  return cfg


def ame_symmetric_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """The dense AME encoder under the full training recipe.

  Everything except the encoder matches :func:`delta_ppo_runner_cfg`, so the
  two tasks are a clean dense-vs-deformable A/B: symmetry augmentation,
  desired_kl 0.02, ``NUM_MINI_BATCHES`` minibatches, and the actor/critic
  encoder shared per the AME tuning guide.  Rewards, map noise and the guard
  terminations come from the env side (:func:`ame.env_cfg.ame_rough_env_cfg`).
  """
  cfg = ame_ppo_runner_cfg()
  for side in (cfg.actor, cfg.critic):
    assert isinstance(side, AmeModelCfg)
    side.share_encoder = True
  cfg.algorithm.desired_kl = 0.02
  cfg.algorithm.num_mini_batches = NUM_MINI_BATCHES
  cfg.algorithm = PpoWithSymmetryCfg(
    **dataclasses.asdict(cfg.algorithm),
    symmetry_cfg={
      "data_augmentation_func": "ame.symmetry:mirror_obs_actions",
      "use_data_augmentation": True,
      "use_mirror_loss": False,
    },
  )
  return cfg


def double_critic_ppo_runner_cfg(
  reward_group_terms: tuple[str, ...] = ("foothold",),
  advantage_weights: tuple[float, float] = (1.0, 0.25),
) -> RslRlOnPolicyRunnerCfg:
  """:func:`ame_symmetric_ppo_runner_cfg` with the BeamDojo double critic
  (:class:`DoubleCriticPpoCfg`); every other PPO / model setting identical.
  Needs an env whose reward manager has the ``reward_group_terms``."""
  cfg = ame_symmetric_ppo_runner_cfg()
  alg = dataclasses.asdict(cfg.algorithm)
  alg.pop("class_name")
  cfg.algorithm = DoubleCriticPpoCfg(
    **alg,
    reward_group_terms=tuple(reward_group_terms),
    advantage_weights=(float(advantage_weights[0]), float(advantage_weights[1])),
  )
  return cfg


GOAL_SYMMETRY_FUNC = "ame.symmetry:mirror_obs_actions_goal"


def goal_double_critic_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """:func:`double_critic_ppo_runner_cfg` with the goal task's mirror
  (:func:`ame.symmetry.mirror_obs_actions_goal`); nothing else changes."""
  cfg = double_critic_ppo_runner_cfg()
  sym = cfg.algorithm.symmetry_cfg
  assert sym is not None
  cfg.algorithm.symmetry_cfg = {**sym, "data_augmentation_func": GOAL_SYMMETRY_FUNC}
  return cfg


FOOTHOLD_V2_GROUP_TERMS = ("foothold_v2",)
"""The FootholdV2-Progress task's group-2 terms; ``progress_shortfall`` stays in
group 1 with every other term."""


def foothold_v2_double_critic_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """:func:`double_critic_ppo_runner_cfg` with ``foothold_v2`` as the group-2
  term; advantage weights (1.0, 0.25) and everything else unchanged."""
  return double_critic_ppo_runner_cfg(reward_group_terms=FOOTHOLD_V2_GROUP_TERMS)


@dataclass
class AmpDoubleCriticPpoCfg(DoubleCriticPpoCfg):
  """:class:`ame.amp.AmpDoubleCriticPPO`: the double critic plus AMP, with
  AMP_mjlab's default AMP settings (see :mod:`ame.amp`).  The style reward is
  mixed into group 1; group 2 and ``advantage_weights`` are unchanged."""

  amp_motion_dir: str = "~/ref/amp_mjlab_npz/amp"
  amp_reward_coef: float = 0.1
  amp_task_reward_lerp: float = 0.75
  amp_discr_hidden_dims: tuple[int, ...] = (1024, 512, 256)
  amp_replay_buffer_size: int = 100_000
  amp_grad_pen_lambda: float = 10.0
  class_name: str = "ame.amp:AmpDoubleCriticPPO"


def amp_runner_cfg(cfg: RslRlOnPolicyRunnerCfg) -> RslRlOnPolicyRunnerCfg:
  """A double-critic runner cfg with its algorithm swapped for
  :class:`AmpDoubleCriticPpoCfg`; every PPO / double-critic field is kept."""
  alg = dataclasses.asdict(cfg.algorithm)
  alg.pop("class_name")
  cfg.algorithm = AmpDoubleCriticPpoCfg(**alg)
  return cfg


def amp_foothold_v2_double_critic_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """:func:`foothold_v2_double_critic_ppo_runner_cfg` + AMP."""
  return amp_runner_cfg(foothold_v2_double_critic_ppo_runner_cfg())


def amp_double_critic_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """:func:`double_critic_ppo_runner_cfg` (group 2 = ``foothold``) + AMP."""
  return amp_runner_cfg(double_critic_ppo_runner_cfg())


@dataclass
class AmpV2DoubleCriticPpoCfg(AmpDoubleCriticPpoCfg):
  """:class:`ame.amp.AmpV2DoubleCriticPPO`: the discriminator on AMP_mjlab's
  schedule (own Adam, fixed lr 1e-3, 5 epochs x 4 minibatches of N*T/4 per
  iteration) and ``amp_task_reward_lerp`` 0.5 (group 1 = 0.5 style + 0.5 task)."""

  amp_task_reward_lerp: float = 0.5
  amp_disc_learning_rate: float = 1.0e-3
  amp_disc_num_learning_epochs: int = 5
  amp_disc_num_mini_batches: int = 4
  class_name: str = "ame.amp:AmpV2DoubleCriticPPO"


def ampv2_double_critic_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """:func:`double_critic_ppo_runner_cfg` (group 2 = ``foothold``) + AMPv2."""
  cfg = double_critic_ppo_runner_cfg()
  alg = dataclasses.asdict(cfg.algorithm)
  alg.pop("class_name")
  cfg.algorithm = AmpV2DoubleCriticPpoCfg(**alg)
  return cfg


@dataclass
class AmpV2ProductDoubleCriticPpoCfg(AmpV2DoubleCriticPpoCfg):
  """:class:`ame.amp.AmpV2ProductDoubleCriticPPO`: AMPv2 with group 1 =
  ``W * k_lin * k_yaw * r_style + other terms`` (SMP-style product) instead of
  the lerp mix; the style reward unscaled (``amp_reward_coef`` 1.0, in [0, 1]).
  ``amp_task_reward_lerp`` is unused by this class."""

  amp_reward_coef: float = 1.0
  amp_product_task_terms: tuple[str, ...] = ("track_linear_velocity", "track_angular_velocity")
  amp_product_weight: float = 24.0
  class_name: str = "ame.amp:AmpV2ProductDoubleCriticPPO"


def ampv2_product_double_critic_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """:func:`double_critic_ppo_runner_cfg` (group 2 = ``foothold``) + AMPv2-Product."""
  cfg = double_critic_ppo_runner_cfg()
  alg = dataclasses.asdict(cfg.algorithm)
  alg.pop("class_name")
  cfg.algorithm = AmpV2ProductDoubleCriticPpoCfg(**alg)
  return cfg


FOOTHOLD_STANCE_GROUP_TERMS = ("foothold_stance",)
"""The FH10Stance task's group-2 term (replaces ``foothold``)."""


def ampv2_product_fh10stance_double_critic_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """:func:`ampv2_product_double_critic_ppo_runner_cfg` with ``foothold_stance``
  as the group-2 term; advantage weights (1.0, 0.25) and everything else unchanged."""
  cfg = ampv2_product_double_critic_ppo_runner_cfg()
  cfg.algorithm.reward_group_terms = FOOTHOLD_STANCE_GROUP_TERMS
  return cfg


@dataclass
class CondAmpV2ProductDoubleCriticPpoCfg(AmpV2ProductDoubleCriticPpoCfg):
  """:class:`ame.cond_amp.CondAmpV2ProductDoubleCriticPPO`: AMPv2-Product (every
  AR025 setting unchanged) with one discriminator conditioned on the routed
  motion groups and the grouped expert data in ``condamp_data_dir``."""

  condamp_data_dir: str = "~/ref/amp_groups"
  condamp_command_name: str = "twist"
  class_name: str = "ame.cond_amp:CondAmpV2ProductDoubleCriticPPO"


def condamp_v2_product_double_critic_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """:func:`ampv2_product_double_critic_ppo_runner_cfg` (AR025's) with the
  conditioned AMP algorithm; nothing else changes."""
  cfg = ampv2_product_double_critic_ppo_runner_cfg()
  alg = dataclasses.asdict(cfg.algorithm)
  alg.pop("class_name")
  cfg.algorithm = CondAmpV2ProductDoubleCriticPpoCfg(**alg)
  return cfg


def condamp_h_kit32_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """CondAMP-H's runner with only the expert dataset changed: ``amp_groups`` plus the
  32 foot-locked KIT clips and their 32 ``_M`` mirrors, all labelled gap
  (notes/condamp_kit32_plan.md)."""
  cfg = condamp_v2_product_double_critic_ppo_runner_cfg()
  cfg.algorithm.condamp_data_dir = "~/ref/amp_groups_kit32"
  return cfg


@dataclass
class CondAmpTurnV2ProductDoubleCriticPpoCfg(CondAmpV2ProductDoubleCriticPpoCfg):
  """:class:`CondAmpV2ProductDoubleCriticPpoCfg` with the ``"turn"`` rule set
  (:data:`ame.cond_amp_rules.RULES`): standing split by ``|wz| < / >= 0.3`` into
  standing and turn_in_place, for both routing and expert-window labels."""

  condamp_rules: str = "turn"


def condamp_h_kit32_turn_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """:func:`condamp_h_kit32_runner_cfg` with only the standing / turn_in_place split:
  the ``"turn"`` rule set and the same data relabelled with it
  (``~/ref/amp_groups_kit32_turn``; notes/condamp_turn_plan.md)."""
  cfg = condamp_h_kit32_runner_cfg()
  alg = dataclasses.asdict(cfg.algorithm)
  alg["condamp_data_dir"] = "~/ref/amp_groups_kit32_turn"
  cfg.algorithm = CondAmpTurnV2ProductDoubleCriticPpoCfg(**alg)
  return cfg


@dataclass
class GoalCondAmpPpoCfg(CondAmpTurnV2ProductDoubleCriticPpoCfg):
  """:class:`ame.goal_cond_amp.GoalCondAmpDoubleCriticPPO`: CondAMP routed by the
  measured velocity, ``amp_style_weight * r_style`` added to group 1, no product.
  ``amp_enabled = False`` runs without AMP and without motion data."""

  condamp_rules: str = "goal"
  condamp_command_name: str = "goal"
  amp_product_task_terms: tuple[str, ...] = ()
  amp_enabled: bool = True
  amp_style_weight: float = 5.0
  vel_window_s: float = 1.0
  class_name: str = "ame.goal_cond_amp:GoalCondAmpDoubleCriticPPO"


def goal_condamp_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """:func:`condamp_h_kit32_turn_runner_cfg` (same PPO, networks and discriminator)
  with :class:`GoalCondAmpPpoCfg`, the goal mirror and the arm-fixed dataset
  ``~/ref/amp_groups_goal_v1`` (the KIT32-Turn clips, arms only moved clear of the
  hip / thigh capsules; tools_local/amp_groups/arm_fix.py)."""
  cfg = condamp_h_kit32_turn_runner_cfg()
  alg = dataclasses.asdict(cfg.algorithm)
  for key in ("class_name", "condamp_rules", "condamp_command_name", "amp_product_task_terms"):
    alg.pop(key)
  alg["condamp_data_dir"] = "~/ref/amp_groups_goal_v1"  # arm-only fix: hands >= 10 mm off the hip / thigh capsules
  alg["symmetry_cfg"] = {
    **alg["symmetry_cfg"],
    "data_augmentation_func": "ame.symmetry:mirror_obs_actions_goal_enc",
  }
  cfg.algorithm = GoalCondAmpPpoCfg(**alg)
  return cfg


def ame_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  return RslRlOnPolicyRunnerCfg(
    actor=AmeModelCfg(
      class_name="ame.models:AmeModel",
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=False,
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": 1.0,
        "std_type": "scalar",
      },
    ),
    critic=AmeModelCfg(
      class_name="ame.models:AmeModel",
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=False,
    ),
    algorithm=RslRlPpoAlgorithmCfg(
      value_loss_coef=1.0,
      use_clipped_value_loss=True,
      clip_param=0.2,
      entropy_coef=0.008,
      num_learning_epochs=5,
      num_mini_batches=4,
      learning_rate=1.0e-3,
      schedule="adaptive",
      gamma=0.99,
      lam=0.95,
      desired_kl=0.01,
      max_grad_norm=1.0,
    ),
    # Both networks attend the same map group next to their proprio group.
    obs_groups={
      "actor": ("actor", "height_map"),
      "critic": ("critic", "height_map"),
    },
    experiment_name="ame_g1",
    save_interval=200,
    num_steps_per_env=24,
    max_iterations=10_000,
    wandb_project="ame_mjlab",
  )


__all__ = [
  "FOOTHOLD_STANCE_GROUP_TERMS",
  "FOOTHOLD_V2_GROUP_TERMS",
  "AmpDoubleCriticPpoCfg",
  "AmpV2DoubleCriticPpoCfg",
  "AmpV2ProductDoubleCriticPpoCfg",
  "CondAmpV2ProductDoubleCriticPpoCfg",
  "condamp_v2_product_double_critic_ppo_runner_cfg",
  "condamp_h_kit32_runner_cfg",
  "CondAmpTurnV2ProductDoubleCriticPpoCfg",
  "condamp_h_kit32_turn_runner_cfg",
  "GoalCondAmpPpoCfg",
  "goal_condamp_runner_cfg",
  "amp_double_critic_ppo_runner_cfg",
  "amp_foothold_v2_double_critic_ppo_runner_cfg",
  "amp_runner_cfg",
  "ampv2_double_critic_ppo_runner_cfg",
  "ampv2_product_double_critic_ppo_runner_cfg",
  "ampv2_product_fh10stance_double_critic_ppo_runner_cfg",
  "GOAL_SYMMETRY_FUNC",
  "NUM_MINI_BATCHES",
  "AmeModelCfg",
  "DeltaModelCfg",
  "DoubleCriticPpoCfg",
  "PpoWithSymmetryCfg",
  "ame_ppo_runner_cfg",
  "ame_symmetric_ppo_runner_cfg",
  "delta_ppo_runner_cfg",
  "double_critic_ppo_runner_cfg",
  "foothold_v2_double_critic_ppo_runner_cfg",
  "goal_double_critic_ppo_runner_cfg",
]
