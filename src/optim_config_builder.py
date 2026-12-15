# Copyright (c) 2026, RTE (https://www.rte-france.com)
#
# See AUTHORS.txt
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
#
# SPDX-License-Identifier: MPL-2.0
#
# This file is part of the Antares project.
"""Build optim-config.yml from the study type and the models a study uses.

The resolution mode comes from the study type. Sequential studies get a ``resolution`` block with one block over
the whole horizon, the format GemsPy reads; Benders studies keep ``resolution-mode``, the key antares-solver reads
(see src/models/optim_config_yml_schema/optim_config.py). Per-model settings come from rules: each rule looks at the
study and returns ModelConfig entries; entries for the same model are merged, and conflicting values raise.
A new study feature (scenario scope, non-cyclic storage, ...) adds a rule or a resolution-mode entry.
"""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import TypeVar

from src.models.optim_config_yml_schema import (
    DecompositionEntry,
    Location,
    ModelConfig,
    ModelDecomposition,
    OptimConfig,
    OutOfBoundsConstraint,
    OutOfBoundsMode,
    OutOfBoundsProcessing,
    Resolution,
    ResolutionMode,
)
from src.study_type import StudyType


@dataclass(frozen=True)
class StudyContext:
    study_type: StudyType
    library_id: str
    # Full model ids ("<library_id>.<model>") of the components in system.yml.
    used_model_ids: frozenset[str]


ModelConfigRule = Callable[[StudyContext], Iterable[ModelConfig]]

_RESOLUTION_MODES: dict[StudyType, ResolutionMode] = {
    StudyType.OPERATIONAL_SINGLE_SCENARIO: ResolutionMode.SEQUENTIAL_SUBPROBLEMS,
    # Temporary workaround until Benders is integrated in antares-modeler and GemsPy: one scenario is solved as a
    # single problem (capacities and operation together). Switch to BENDERS_DECOMPOSITION then.
    StudyType.INVESTMENT_SINGLE_SCENARIO: ResolutionMode.SEQUENTIAL_SUBPROBLEMS,
    # Solved on the hybrid study; systems/ alone solves scenario 0 only.
    StudyType.OPERATIONAL_MULTI_SCENARIO: ResolutionMode.SEQUENTIAL_SUBPROBLEMS,
    StudyType.INVESTMENT_MULTI_SCENARIO: ResolutionMode.BENDERS_DECOMPOSITION,
}

# Capacity variable of each model of pypsa_models.yml that a Benders master decides.
BENDERS_CAPACITY_VARIABLES: dict[str, str] = {
    "generator": "p_nom",
    "generator_ramp": "p_nom",
    "link": "p_nom",
    "link_ramp": "p_nom",
    "link_multiport": "p_nom",
    "link_multiport_ramp": "p_nom",
    "storage_unit": "p_nom",
    "storage_unit_non_cyclic": "p_nom",
    "store": "e_nom",
    "store_non_cyclic": "e_nom",
    "line": "s_nom_opt",
    "line_modular": "n_mod",
    "transformer": "s_nom_opt",
    "transformer_modular": "n_mod",
}

# Capacity models with no operational cost: their only objective contribution is capital_objective.
CAPITAL_COST_ONLY_MODELS = frozenset({"line", "line_modular", "transformer", "transformer_modular"})

# Constraints on master variables only, in the master. capacity_min repeats the capacity's lower bound, so the
# capacity stays in a master row even without capital cost (a fixed capacity): Xpansion fails to read a master
# column that appears only in BOUNDS. The bounds of the installed modules must be in the master, or Benders could
# choose a capacity that makes the subproblems infeasible.
BENDERS_MASTER_MODEL_CONSTRAINTS: dict[str, tuple[str, ...]] = {
    **{model: ("capacity_min",) for model in BENDERS_CAPACITY_VARIABLES},
    "line_modular": ("capacity_min", "capacity_max"),
    "transformer_modular": ("capacity_min", "capacity_max"),
}

# Global constraints on capacities only: their constraint holds master variables only.
BENDERS_MASTER_CONSTRAINT_MODELS = (
    "global_constraint_capacity_max",
    "global_constraint_capacity_eq",
    "global_constraint_capacity_min",
)

# Constraints on the previous time step that PyPSA does not wrap around the horizon (ramp limits, non-cyclic
# storage balances): dropped at the first time step, whatever the resolution mode.
FIRST_TIME_STEP_DROPPED_CONSTRAINTS: dict[str, tuple[str, ...]] = {
    "generator_ramp": ("ramp_up", "ramp_down"),
    "link_ramp": ("ramp_up", "ramp_down"),
    "link_multiport_ramp": ("ramp_up", "ramp_down"),
    "storage_unit_non_cyclic": ("state_of_charge_balance",),
    "store_non_cyclic": ("energy_balance",),
}


def benders_capacity_configs(library_id: str) -> list[ModelConfig]:
    """Benders split of each capacity model: capacity in master and subproblems, capital cost in master."""
    capacity_configs = [
        ModelConfig(
            id=f"{library_id}.{model}",
            model_decomposition=ModelDecomposition(
                variables=[DecompositionEntry(id=variable, location=Location.MASTER_AND_SUBPROBLEMS)],
                constraints=[
                    DecompositionEntry(id=constraint, location=Location.MASTER)
                    for constraint in BENDERS_MASTER_MODEL_CONSTRAINTS.get(model, ())
                ]
                or None,
                objective_contributions=[DecompositionEntry(id="capital_objective", location=Location.MASTER)]
                + (
                    []
                    if model in CAPITAL_COST_ONLY_MODELS
                    else [DecompositionEntry(id="operational_objective", location=Location.SUBPROBLEMS)]
                ),
            ),
        )
        for model, variable in BENDERS_CAPACITY_VARIABLES.items()
    ]
    master_constraint_configs = [
        ModelConfig(
            id=f"{library_id}.{model}",
            model_decomposition=ModelDecomposition(
                binding_constraints=[DecompositionEntry(id="constraint_expression", location=Location.MASTER)]
            ),
        )
        for model in BENDERS_MASTER_CONSTRAINT_MODELS
    ]
    return capacity_configs + master_constraint_configs


def _benders_decomposition_rule(context: StudyContext) -> list[ModelConfig]:
    if _RESOLUTION_MODES[context.study_type] is not ResolutionMode.BENDERS_DECOMPOSITION:
        return []
    return benders_capacity_configs(context.library_id)


def first_time_step_drop_configs(library_id: str, used_model_ids: Iterable[str]) -> list[ModelConfig]:
    """Drop the previous-time-step constraints of FIRST_TIME_STEP_DROPPED_CONSTRAINTS at the first time step.

    The empty model-decomposition is required: antares-modeler 10.2 rejects a listed model without the key.
    """
    used = set(used_model_ids)
    return [
        ModelConfig(
            id=f"{library_id}.{model}",
            model_decomposition=ModelDecomposition(),
            out_of_bounds_processing=OutOfBoundsProcessing(
                constraints=[OutOfBoundsConstraint(id=c, mode=OutOfBoundsMode.DROP) for c in constraints]
            ),
        )
        for model, constraints in FIRST_TIME_STEP_DROPPED_CONSTRAINTS.items()
        if f"{library_id}.{model}" in used
    ]


def _first_time_step_drop_rule(context: StudyContext) -> list[ModelConfig]:
    return first_time_step_drop_configs(context.library_id, context.used_model_ids)


MODEL_CONFIG_RULES: tuple[ModelConfigRule, ...] = (_benders_decomposition_rule, _first_time_step_drop_rule)


def _resolution_config(mode: ResolutionMode, n_timesteps: int) -> OptimConfig:
    """OptimConfig with no model settings yet. A single block over the whole horizon solves the same problem as
    PyPSA's single optimisation."""
    if mode is ResolutionMode.BENDERS_DECOMPOSITION:
        return OptimConfig(resolution_mode=mode)
    return OptimConfig(resolution=Resolution(mode=mode, block_length=n_timesteps))


def build_optim_config(
    study_type: StudyType,
    library_id: str,
    used_model_ids: Iterable[str],
    n_timesteps: int,
    rules: Iterable[ModelConfigRule] = MODEL_CONFIG_RULES,
) -> OptimConfig:
    context = StudyContext(study_type, library_id, frozenset(used_model_ids))
    optim_config = _resolution_config(_RESOLUTION_MODES[study_type], n_timesteps)
    for rule in rules:
        for model_config in rule(context):
            add_model_config(optim_config, model_config)
    return optim_config


def build_hybrid_optim_config(library_id: str, used_model_ids: Iterable[str]) -> OptimConfig:
    """optim-config.yml of the hybrid Antares study, whatever the study type.

    antares-solver's hybrid loader refuses sequential-subproblems as soon as a model has a
    scenario-independent variable, which every capacity model has (see src/antares_hybrid_writer.py).
    """
    optim_config = OptimConfig(resolution_mode=ResolutionMode.BENDERS_DECOMPOSITION)
    for model_config in benders_capacity_configs(library_id) + first_time_step_drop_configs(library_id, used_model_ids):
        add_model_config(optim_config, model_config)
    return optim_config


def add_model_config(optim_config: OptimConfig, model_config: ModelConfig) -> None:
    """Add model_config to optim_config, merged with any entry for the same model id."""
    existing = next((m for m in optim_config.models if m.id == model_config.id), None)
    if existing is None:
        optim_config.models.append(model_config.model_copy(deep=True))
        return
    if model_config.model_decomposition is not None:
        if existing.model_decomposition is None:
            existing.model_decomposition = ModelDecomposition()
        for section in ("variables", "constraints", "binding_constraints", "objective_contributions"):
            merged = _merge_by_id(
                getattr(existing.model_decomposition, section),
                getattr(model_config.model_decomposition, section),
                f"{model_config.id} model-decomposition {section}",
            )
            setattr(existing.model_decomposition, section, merged)
    if model_config.out_of_bounds_processing is not None:
        constraints = _merge_by_id(
            existing.out_of_bounds_processing.constraints if existing.out_of_bounds_processing else None,
            model_config.out_of_bounds_processing.constraints,
            f"{model_config.id} out-of-bounds-processing constraints",
        )
        existing.out_of_bounds_processing = OutOfBoundsProcessing(constraints=constraints or [])


_Entry = TypeVar("_Entry", DecompositionEntry, OutOfBoundsConstraint)


def _merge_by_id(current: list[_Entry] | None, new: list[_Entry] | None, where: str) -> list[_Entry] | None:
    """Union of two entry lists keyed by id; the same id with two different values raises ValueError."""
    if new is None:
        return current
    merged = {entry.id: entry for entry in current or []}
    for entry in new:
        if entry.id in merged and merged[entry.id] != entry:
            raise ValueError(
                f"Conflicting optim-config.yml settings for {where} '{entry.id}': {merged[entry.id]} vs {entry}"
            )
        merged.setdefault(entry.id, entry.model_copy())
    return list(merged.values())
