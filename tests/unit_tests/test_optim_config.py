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

from pathlib import Path
from typing import Any

import pytest
import yaml
from gems_craft.optim_config.parsing import load_optim_config
from pypsa import Network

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
    ScenarioScope,
)
from src.optim_config_builder import (
    BENDERS_CAPACITY_VARIABLES,
    BENDERS_MASTER_CONSTRAINT_MODELS,
    FIRST_TIME_STEP_DROPPED_CONSTRAINTS,
    StudyContext,
    add_model_config,
    build_hybrid_optim_config,
    build_optim_config,
)
from src.pypsa_converter import PyPSAStudyConverter
from src.study_type import StudyType, classify_study

LIBRARY_ID = "pypsa_models"
LIBRARY_PATH = Path(__file__).parents[2] / "resources" / "pypsa_models" / "pypsa_models.yml"
ALL_CAPACITY_MODEL_IDS = {f"{LIBRARY_ID}.{model}" for model in BENDERS_CAPACITY_VARIABLES}
ALL_BENDERS_MODEL_IDS = ALL_CAPACITY_MODEL_IDS | {f"{LIBRARY_ID}.{model}" for model in BENDERS_MASTER_CONSTRAINT_MODELS}
USED_MODEL_IDS = {f"{LIBRARY_ID}.generator", f"{LIBRARY_ID}.bus", f"{LIBRARY_ID}.load"}


def _benders_entry(model: str, variable: str) -> dict[str, Any]:
    return {
        "id": f"{LIBRARY_ID}.{model}",
        "model-decomposition": {
            "variables": [{"id": variable, "location": "master-and-subproblems"}],
            "constraints": [{"id": "capacity_min", "location": "master"}],
            "objective-contributions": [
                {"id": "capital_objective", "location": "master"},
                {"id": "operational_objective", "location": "subproblems"},
            ],
        },
    }


def _branch_entry(model: str, variable: str, master_constraints: tuple[str, ...]) -> dict[str, Any]:
    """Lines and transformers: no operational cost."""
    decomposition: dict[str, Any] = {"variables": [{"id": variable, "location": "master-and-subproblems"}]}
    decomposition["constraints"] = [{"id": c, "location": "master"} for c in master_constraints]
    decomposition["objective-contributions"] = [{"id": "capital_objective", "location": "master"}]
    return {"id": f"{LIBRARY_ID}.{model}", "model-decomposition": decomposition}


# Benders split written whatever the models used in the study: every capacity model, plus the global
# constraints on capacities in the master.
BENDERS_TEMPLATE = {
    "resolution-mode": "benders-decomposition",
    "models": [
        _benders_entry(model, variable)
        for model, variable in [
            ("generator", "p_nom"),
            ("generator_ramp", "p_nom"),
            ("link", "p_nom"),
            ("link_ramp", "p_nom"),
            ("link_multiport", "p_nom"),
            ("link_multiport_ramp", "p_nom"),
            ("storage_unit", "p_nom"),
            ("storage_unit_non_cyclic", "p_nom"),
            ("store", "e_nom"),
            ("store_non_cyclic", "e_nom"),
        ]
    ]
    + [
        _branch_entry("line", "s_nom_opt", ("capacity_min",)),
        _branch_entry("line_modular", "n_mod", ("capacity_min", "capacity_max")),
        _branch_entry("transformer", "s_nom_opt", ("capacity_min",)),
        _branch_entry("transformer_modular", "n_mod", ("capacity_min", "capacity_max")),
    ]
    + [
        {
            "id": f"{LIBRARY_ID}.{model}",
            "model-decomposition": {"binding-constraints": [{"id": "constraint_expression", "location": "master"}]},
        }
        for model in BENDERS_MASTER_CONSTRAINT_MODELS
    ],
}


def _decomposition(variable: str, location: Location) -> ModelConfig:
    return ModelConfig(
        id=f"{LIBRARY_ID}.store",
        model_decomposition=ModelDecomposition(variables=[DecompositionEntry(id=variable, location=location)]),
    )


# --- schema ---


N_TIMESTEPS = 24
SEQUENTIAL_RESOLUTION = {"mode": "sequential-subproblems", "block-length": N_TIMESTEPS}


def test_schema_writes_kebab_case_keys_and_leaves_unset_fields_out(tmp_path: Path) -> None:
    optim_config = OptimConfig(
        resolution=Resolution(mode=ResolutionMode.SEQUENTIAL_SUBPROBLEMS, block_length=N_TIMESTEPS),
        models=[
            ModelConfig(
                id=f"{LIBRARY_ID}.store",
                out_of_bounds_processing=OutOfBoundsProcessing(
                    constraints=[OutOfBoundsConstraint(id="energy_balance", mode=OutOfBoundsMode.DROP)]
                ),
            )
        ],
        scenario_scope=ScenarioScope(include=["0-2"]),
    )
    optim_config.to_yml(tmp_path / "optim-config.yml")

    assert yaml.safe_load((tmp_path / "optim-config.yml").read_text(encoding="utf-8")) == {
        "resolution": SEQUENTIAL_RESOLUTION,
        "models": [
            {
                "id": f"{LIBRARY_ID}.store",
                "out-of-bounds-processing": {"constraints": [{"id": "energy_balance", "mode": "drop"}]},
            }
        ],
        "scenario-scope": {"include": ["0-2"]},
    }


def test_schema_always_writes_models() -> None:
    assert OptimConfig(resolution_mode=ResolutionMode.BENDERS_DECOMPOSITION).to_dict() == {
        "resolution-mode": "benders-decomposition",
        "models": [],
    }


def test_schema_requires_block_length_in_sequential_mode() -> None:
    with pytest.raises(ValueError, match="block-length is required"):
        Resolution(mode=ResolutionMode.SEQUENTIAL_SUBPROBLEMS)


def test_schema_leaves_block_length_out_in_benders_mode() -> None:
    assert OptimConfig(resolution=Resolution(mode=ResolutionMode.BENDERS_DECOMPOSITION)).to_dict() == {
        "resolution": {"mode": "benders-decomposition"},
        "models": [],
    }


@pytest.mark.parametrize(
    "spellings",
    [
        {},
        {
            "resolution": Resolution(mode=ResolutionMode.SEQUENTIAL_SUBPROBLEMS, block_length=1),
            "resolution_mode": ResolutionMode.SEQUENTIAL_SUBPROBLEMS,
        },
    ],
)
def test_schema_requires_exactly_one_resolution_spelling(spellings: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="exactly one of resolution and resolution-mode"):
        OptimConfig(**spellings)


def test_add_model_config_merges_settings_of_the_same_model() -> None:
    optim_config = OptimConfig(resolution_mode=ResolutionMode.BENDERS_DECOMPOSITION)
    add_model_config(optim_config, _decomposition("e_nom", Location.MASTER_AND_SUBPROBLEMS))
    add_model_config(optim_config, _decomposition("e_nom", Location.MASTER_AND_SUBPROBLEMS))
    add_model_config(
        optim_config,
        ModelConfig(
            id=f"{LIBRARY_ID}.store",
            out_of_bounds_processing=OutOfBoundsProcessing(
                constraints=[OutOfBoundsConstraint(id="energy_balance", mode=OutOfBoundsMode.DROP)]
            ),
        ),
    )

    assert optim_config.to_dict()["models"] == [
        {
            "id": f"{LIBRARY_ID}.store",
            "model-decomposition": {"variables": [{"id": "e_nom", "location": "master-and-subproblems"}]},
            "out-of-bounds-processing": {"constraints": [{"id": "energy_balance", "mode": "drop"}]},
        }
    ]


def test_add_model_config_rejects_conflicting_settings() -> None:
    optim_config = OptimConfig(resolution_mode=ResolutionMode.BENDERS_DECOMPOSITION)
    add_model_config(optim_config, _decomposition("e_nom", Location.MASTER_AND_SUBPROBLEMS))
    with pytest.raises(ValueError, match="Conflicting optim-config.yml settings.*'e_nom'"):
        add_model_config(optim_config, _decomposition("e_nom", Location.SUBPROBLEMS))


# --- builder ---


@pytest.mark.parametrize(
    "study_type",
    [
        StudyType.OPERATIONAL_SINGLE_SCENARIO,
        StudyType.INVESTMENT_SINGLE_SCENARIO,
        StudyType.OPERATIONAL_MULTI_SCENARIO,
    ],
)
def test_builder_sequential_subproblems(study_type: StudyType) -> None:
    assert build_optim_config(study_type, LIBRARY_ID, USED_MODEL_IDS, N_TIMESTEPS).to_dict() == {
        "resolution": SEQUENTIAL_RESOLUTION,
        "models": [],
    }


def test_builder_multi_scenario_investment_reproduces_the_benders_template() -> None:
    optim_config = build_optim_config(StudyType.INVESTMENT_MULTI_SCENARIO, LIBRARY_ID, USED_MODEL_IDS, N_TIMESTEPS)
    assert optim_config.to_dict() == BENDERS_TEMPLATE


def test_hybrid_optim_config_is_the_benders_template() -> None:
    assert build_hybrid_optim_config(LIBRARY_ID, USED_MODEL_IDS).to_dict() == BENDERS_TEMPLATE


@pytest.mark.parametrize("study_type", list(StudyType))
def test_builder_drops_wrapped_constraints_of_the_used_models_only(study_type: StudyType) -> None:
    used = USED_MODEL_IDS | {f"{LIBRARY_ID}.store_non_cyclic"}
    models = {m["id"]: m for m in build_optim_config(study_type, LIBRARY_ID, used, N_TIMESTEPS).to_dict()["models"]}
    assert models[f"{LIBRARY_ID}.store_non_cyclic"]["out-of-bounds-processing"] == {
        "constraints": [{"id": "energy_balance", "mode": "drop"}]
    }
    assert all("out-of-bounds-processing" not in m for i, m in models.items() if i != f"{LIBRARY_ID}.store_non_cyclic")


def test_builder_applies_extra_rules() -> None:
    def drop_rule(context: StudyContext) -> list[ModelConfig]:
        return [
            ModelConfig(
                id=f"{LIBRARY_ID}.store",
                out_of_bounds_processing=OutOfBoundsProcessing(
                    constraints=[OutOfBoundsConstraint(id="energy_balance", mode=OutOfBoundsMode.DROP)]
                ),
            )
        ]

    optim_config = build_optim_config(
        StudyType.OPERATIONAL_SINGLE_SCENARIO, LIBRARY_ID, USED_MODEL_IDS, N_TIMESTEPS, rules=[drop_rule]
    )
    assert optim_config.to_dict()["models"] == [
        {
            "id": f"{LIBRARY_ID}.store",
            "out-of-bounds-processing": {"constraints": [{"id": "energy_balance", "mode": "drop"}]},
        }
    ]


def test_builder_ids_exist_in_the_model_library() -> None:
    """antares-modeler rejects an optim-config.yml that names an unknown model, variable or contribution."""
    library = yaml.safe_load(LIBRARY_PATH.read_text(encoding="utf-8"))["library"]
    models = {f"{library['id']}.{model['id']}": model for model in library["models"]}

    every_dropping_model = {f"{LIBRARY_ID}.{model}" for model in FIRST_TIME_STEP_DROPPED_CONSTRAINTS}
    optim_config = build_hybrid_optim_config(LIBRARY_ID, every_dropping_model)
    assert {model_config.id for model_config in optim_config.models} == ALL_BENDERS_MODEL_IDS | every_dropping_model
    for model_config in optim_config.models:
        model = models[model_config.id]
        decomposition = model_config.model_decomposition
        dropped = model_config.out_of_bounds_processing
        sections = {
            "variables": decomposition.variables if decomposition else None,
            "constraints": (decomposition.constraints if decomposition else None)
            or (dropped.constraints if dropped else None),
            "binding-constraints": decomposition.binding_constraints if decomposition else None,
            "objective-contributions": decomposition.objective_contributions if decomposition else None,
        }
        for section, entries in sections.items():
            library_ids = {item["id"] for item in model.get(section) or []}
            for entry in entries or []:
                assert entry.id in library_ids, f"{model_config.id}: unknown {section} id '{entry.id}'"


# --- study types ---


def _network(extendable: str | None, n_scenarios: int) -> Network:
    network = Network(snapshots=range(3))
    network.add("Bus", "a")
    network.add("Bus", "b")
    network.add("Load", "load", bus="a", p_set=10)
    network.add("Generator", "gen", bus="a", p_nom=50, marginal_cost=1, p_nom_extendable=extendable == "generators")
    network.add("Line", "line", bus0="a", bus1="b", x=0.1, s_nom=20, s_nom_extendable=extendable == "lines")
    if n_scenarios > 1:
        network.set_scenarios({f"s{i}": 1 / n_scenarios for i in range(n_scenarios)})
    return network


@pytest.mark.parametrize(
    ("extendable", "n_scenarios", "expected"),
    [
        (None, 1, StudyType.OPERATIONAL_SINGLE_SCENARIO),
        ("generators", 1, StudyType.INVESTMENT_SINGLE_SCENARIO),
        (None, 2, StudyType.OPERATIONAL_MULTI_SCENARIO),
        ("generators", 2, StudyType.INVESTMENT_MULTI_SCENARIO),
        ("lines", 1, StudyType.INVESTMENT_SINGLE_SCENARIO),
        ("lines", 2, StudyType.INVESTMENT_MULTI_SCENARIO),
    ],
)
def test_classify_study(extendable: str | None, n_scenarios: int, expected: StudyType) -> None:
    assert classify_study(_network(extendable, n_scenarios), n_scenarios) is expected


# --- GemsPy compatibility ---


@pytest.mark.parametrize(
    ("extendable", "n_scenarios"),
    [(None, 1), ("generators", 1), (None, 2)],
    ids=["operational_single_scenario", "investment_single_scenario", "operational_multi_scenario"],
)
def test_gemspy_loads_the_written_optim_config(extendable: str | None, n_scenarios: int, tmp_path: Path) -> None:
    """GemsPy forbids unknown keys: it must load the optim-config.yml of every study type it solves."""
    network = _network(extendable, n_scenarios)
    network.add("Store", "store", bus="a", e_nom=10, e_cyclic=False)
    PyPSAStudyConverter(network, tmp_path, ".tsv").to_gems_study()

    gemspy_config = load_optim_config(tmp_path / "systems" / "input" / "optim-config.yml")

    assert gemspy_config is not None
    assert gemspy_config.resolution.mode.value == "sequential-subproblems"
    assert gemspy_config.resolution.block_length == len(network.snapshots)
    assert [(m.id, [c.id for c in m.out_of_bounds_processing.constraints]) for m in gemspy_config.models] == [
        (f"{LIBRARY_ID}.store_non_cyclic", ["energy_balance"])
    ]
