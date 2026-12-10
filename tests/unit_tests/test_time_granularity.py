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
from pypsa import Network

from src.pypsa_converter import PyPSAStudyConverter

TIME_WEIGHT_PARAMS = {"hours_per_time_step", "objective_weighting"}


def _build_network(hours_per_time_step: float = 1.0, objective_weighting: float | None = None) -> Network:
    """One bus per storage flavour, covering every model that carries a time-granularity parameter."""
    n = Network(name="GranularityTest", snapshots=[i for i in range(4)])
    n.snapshot_weightings["stores"] = hours_per_time_step
    n.snapshot_weightings["generators"] = hours_per_time_step
    n.snapshot_weightings["objective"] = hours_per_time_step if objective_weighting is None else objective_weighting

    n.add("Bus", "bus1", v_nom=1)
    n.add("Bus", "bus2", v_nom=1)
    n.add("Load", "demand", bus="bus1", p_set=80, q_set=0)
    n.add("Generator", "gen", bus="bus1", p_nom=200, p_nom_extendable=False, marginal_cost=50)
    n.add("Link", "link", bus0="bus1", bus1="bus2", p_nom=50)
    n.add("Store", "store", bus="bus2", e_nom=100, standing_loss=0.05, e_cyclic=True, marginal_cost=10)
    n.add(
        "StorageUnit",
        "storage",
        bus="bus1",
        p_nom=10,
        max_hours=4,
        marginal_cost=10,
        cyclic_state_of_charge=True,
    )
    return n


def _convert(network: Network, study_dir: Path) -> dict[str, Any]:
    PyPSAStudyConverter(
        pypsa_network=network,
        study_dir=study_dir,
        series_file_format=".tsv",
    ).to_gems_study()
    system_yml: dict[str, Any] = yaml.safe_load((study_dir / "systems" / "input" / "system.yml").read_text())
    return system_yml


def _time_weights(system_yml: dict[str, Any], component_id: str) -> dict[str, Any]:
    """Return the time-granularity parameters of one component, keyed by parameter id."""
    (component,) = [c for c in system_yml["system"]["components"] if c["id"] == component_id]
    return {p["id"]: p for p in component["parameters"] if p["id"] in TIME_WEIGHT_PARAMS}


def test_time_weights_written_as_scalars(tmp_path: Path) -> None:
    """A constant 3-hourly granularity is written as a plain value on each component, not as a series."""
    study_dir = tmp_path / "granularity_study"
    system_yml = _convert(_build_network(hours_per_time_step=3.0), study_dir)

    for component_id in ("generator_gen", "store_store", "storage_unit_storage"):
        params = _time_weights(system_yml, component_id)
        assert set(params) == TIME_WEIGHT_PARAMS, f"{component_id} is missing a time-granularity parameter"
        for param in params.values():
            assert param["value"] == pytest.approx(3.0)
            assert param["time-dependent"] is False
            assert param["scenario-dependent"] is False

    series_dir = study_dir / "systems" / "input" / "data-series"
    written_series = [path.name for path in series_dir.glob("*")] if series_dir.exists() else []
    assert not [name for name in written_series if any(param in name for param in TIME_WEIGHT_PARAMS)]


def test_objective_weighting_is_independent(tmp_path: Path) -> None:
    """PyPSA allows the objective weighting to differ from the physical time step duration."""
    study_dir = tmp_path / "decoupled_study"
    system_yml = _convert(_build_network(hours_per_time_step=3.0, objective_weighting=156.0), study_dir)

    params = _time_weights(system_yml, "generator_gen")
    assert params["hours_per_time_step"]["value"] == pytest.approx(3.0)
    assert params["objective_weighting"]["value"] == pytest.approx(156.0)


def test_default_hourly_weightings(tmp_path: Path) -> None:
    """A network with the PyPSA default weightings keeps the hourly values (backward compatibility)."""
    study_dir = tmp_path / "hourly_study"
    system_yml = _convert(_build_network(), study_dir)

    params = _time_weights(system_yml, "generator_gen")
    assert params["hours_per_time_step"]["value"] == pytest.approx(1.0)
    assert params["objective_weighting"]["value"] == pytest.approx(1.0)


def test_only_models_with_time_dependent_terms_carry_the_parameters(tmp_path: Path) -> None:
    """Links only need the objective weighting; buses and loads need neither."""
    study_dir = tmp_path / "coverage_study"
    system_yml = _convert(_build_network(hours_per_time_step=3.0), study_dir)

    assert set(_time_weights(system_yml, "link_link")) == {"objective_weighting"}
    assert _time_weights(system_yml, "bus1") == {}
    assert _time_weights(system_yml, "load_demand") == {}


def test_time_varying_weightings_are_written_as_shared_series(tmp_path: Path) -> None:
    """A weighting that varies over snapshots is written once, and every component references that series."""
    study_dir = tmp_path / "varying_study"
    network = _build_network(hours_per_time_step=3.0)
    network.snapshot_weightings["objective"] = [1.0, 2.0, 3.0, 4.0]
    system_yml = _convert(network, study_dir)

    series_name = "GranularityTest_snapshot_weightings_objective"
    for component_id in ("generator_gen", "link_link", "store_store", "storage_unit_storage"):
        objective = _time_weights(system_yml, component_id)["objective_weighting"]
        assert objective["value"] == series_name
        assert objective["time-dependent"] is True
        assert objective["scenario-dependent"] is False
    assert _time_weights(system_yml, "generator_gen")["hours_per_time_step"]["value"] == pytest.approx(3.0)
    series_dir = study_dir / "systems" / "input" / "data-series"
    weighting_files = sorted(path.name for path in series_dir.glob("*snapshot_weightings*"))
    assert weighting_files == [f"{series_name}.tsv"]
    values = (series_dir / f"{series_name}.tsv").read_text().split()
    assert [float(v) for v in values] == pytest.approx([1.0, 2.0, 3.0, 4.0])


def test_each_model_reads_its_own_weighting_column(tmp_path: Path) -> None:
    """PyPSA reads `generators` for generators and `stores` for storage, so the two may differ."""
    network = _build_network(hours_per_time_step=3.0)
    network.snapshot_weightings["generators"] = 1.0
    system_yml = _convert(network, tmp_path / "differing_study")

    assert _time_weights(system_yml, "generator_gen")["hours_per_time_step"]["value"] == pytest.approx(1.0)
    assert _time_weights(system_yml, "store_store")["hours_per_time_step"]["value"] == pytest.approx(3.0)
    assert _time_weights(system_yml, "storage_unit_storage")["hours_per_time_step"]["value"] == pytest.approx(3.0)


def _parameter(system_yml: dict[str, Any], component_id: str, param_id: str) -> dict[str, Any]:
    (component,) = [c for c in system_yml["system"]["components"] if c["id"] == component_id]
    (param,) = [p for p in component["parameters"] if p["id"] == param_id]
    return dict(param)


def test_standing_efficiency_compounds_the_standing_loss_over_the_time_step(tmp_path: Path) -> None:
    """PyPSA keeps (1 - standing_loss) ** stores_weighting of the stored energy over one snapshot."""
    system_yml = _convert(_build_network(hours_per_time_step=3.0), tmp_path / "standing_study")

    store = _parameter(system_yml, "store_store", "standing_efficiency")
    assert store["value"] == pytest.approx(0.95**3)
    assert store["time-dependent"] is False
    assert _parameter(system_yml, "storage_unit_storage", "standing_efficiency")["value"] == pytest.approx(1.0)


def test_standing_efficiency_follows_a_time_varying_weighting(tmp_path: Path) -> None:
    study_dir = tmp_path / "standing_varying_study"
    network = _build_network()
    network.snapshot_weightings["stores"] = [1.0, 2.0, 3.0, 4.0]
    system_yml = _convert(network, study_dir)

    store = _parameter(system_yml, "store_store", "standing_efficiency")
    assert store["time-dependent"] is True
    values = (study_dir / "systems" / "input" / "data-series" / f"{store['value']}.tsv").read_text().split()
    assert [float(v) for v in values] == pytest.approx([0.95**h for h in (1.0, 2.0, 3.0, 4.0)])
    # No standing loss: the efficiency is 1 at every snapshot, so it stays a scalar.
    assert _parameter(system_yml, "storage_unit_storage", "standing_efficiency")["value"] == pytest.approx(1.0)


def test_standing_efficiency_in_a_multi_scenario_network(tmp_path: Path) -> None:
    network = _build_network(hours_per_time_step=2.0)
    network.set_scenarios({"low": 0.5, "high": 0.5})
    network.stores.loc[("high", "store"), "standing_loss"] = 0.1
    system_yml = _convert(network, tmp_path / "standing_scenarios_study")

    store = _parameter(system_yml, "store_store", "standing_efficiency")
    assert store["scenario-dependent"] is True


NAN, INF = float("nan"), float("inf")


@pytest.mark.parametrize(
    "weightings, match",
    [
        # nunique() ignores NaN, so a NaN must be rejected explicitly: in "objective" it would drop every cost.
        ({"objective": [NAN, 1.0, 1.0, 1.0]}, "snapshot_weightings.objective with NaN or infinite values"),
        ({"generators": [1.0, NAN, 1.0, 1.0]}, "snapshot_weightings.generators with NaN or infinite values"),
        (
            {"stores": [INF] * 4, "generators": [INF] * 4},
            "snapshot_weightings.generators with NaN or infinite values",
        ),
        ({"objective": [-INF] * 4}, "snapshot_weightings.objective with NaN or infinite values"),
        ({"stores": [0.0] * 4, "generators": [0.0] * 4}, "non-positive time step durations"),
        ({"stores": [-1.0] * 4, "generators": [-1.0] * 4}, "non-positive time step durations"),
        ({"objective": [-1.0] * 4}, "snapshot_weightings.objective with negative values"),
    ],
    ids=[
        "nan-objective",
        "nan-generators",
        "inf-physical",
        "inf-objective",
        "zero-step",
        "negative-step",
        "negative-objective",
    ],
)
def test_out_of_range_weightings_are_rejected(weightings: dict[str, list[float]], match: str, tmp_path: Path) -> None:
    network = _build_network()
    for column, values in weightings.items():
        network.snapshot_weightings[column] = values

    with pytest.raises(ValueError, match=match):
        PyPSAStudyConverter(
            pypsa_network=network,
            study_dir=tmp_path / "rejected_study",
            series_file_format=".tsv",
        )

    assert not (tmp_path / "rejected_study").exists(), "no output must be written when the check fails"


def test_weightings_that_really_vary_are_not_treated_as_constant(tmp_path: Path) -> None:
    """A relative variation far above rounding (5e-6 here) is kept as a time series, as PyPSA uses the exact values."""
    study_dir = tmp_path / "small_variation_study"
    network = _build_network()
    network.snapshot_weightings["objective"] = [100000.0, 100000.5, 100000.0, 100000.0]
    network.snapshot_weightings["stores"] = [1.0, 1.000005, 1.0, 1.0]
    system_yml = _convert(network, study_dir)

    objective = _time_weights(system_yml, "generator_gen")["objective_weighting"]
    assert objective["value"] == "GranularityTest_snapshot_weightings_objective"
    assert _time_weights(system_yml, "store_store")["hours_per_time_step"]["time-dependent"] is True
    assert _parameter(system_yml, "store_store", "standing_efficiency")["time-dependent"] is True


def test_floating_point_noise_in_weightings_is_accepted(tmp_path: Path) -> None:
    """Weightings that differ only by rounding (0.1 + 0.2 vs 0.3) are constant and equal, as for PyPSA."""
    noisy = 0.1 + 0.2  # 0.30000000000000004
    network = _build_network()
    network.snapshot_weightings["stores"] = [0.3, noisy, 0.3, 0.3]
    network.snapshot_weightings["generators"] = noisy
    network.snapshot_weightings["objective"] = [noisy, 0.3, 0.3, noisy]

    system_yml = _convert(network, tmp_path / "noisy_study")

    params = _time_weights(system_yml, "generator_gen")
    assert params["hours_per_time_step"]["value"] == pytest.approx(0.3)
    assert params["objective_weighting"]["value"] == pytest.approx(0.3)


def _minimal_network(component: str) -> Network:
    """A load plus a single component of the given type, so that only one physical column is read."""
    n = Network(name="GranularityScope", snapshots=[i for i in range(4)])
    n.add("Bus", "bus1", v_nom=1)
    n.add("Load", "demand", bus="bus1", p_set=10, q_set=0)
    if component == "Generator":
        n.add("Generator", "gen", bus="bus1", p_nom=100, p_nom_extendable=False, marginal_cost=50)
    elif component == "Store":
        n.add("Store", "store", bus="bus1", e_nom=100, e_cyclic=True)
    else:
        n.add("StorageUnit", "storage", bus="bus1", p_nom=10, max_hours=4, cyclic_state_of_charge=True)
    return n


@pytest.mark.parametrize(
    "component, component_id, source_column, other_column",
    [
        ("Generator", "generator_gen", "generators", "stores"),
        ("Store", "store_store", "stores", "generators"),
        ("StorageUnit", "storage_unit_storage", "stores", "generators"),
    ],
)
def test_weighting_column_no_component_reads_is_ignored(
    component: str, component_id: str, source_column: str, other_column: str, tmp_path: Path
) -> None:
    """PyPSA only reads `stores` for storage and `generators` for generators.

    A network without storage never reads `stores`, and one without generators never reads
    `generators`, so an inconsistent value in the unread column must not be rejected: it would refuse
    a network that PyPSA itself solves without complaint.
    """
    network = _minimal_network(component)
    network.snapshot_weightings[source_column] = 3.0
    network.snapshot_weightings[other_column] = 1.0  # never read for this network
    network.snapshot_weightings["objective"] = 3.0

    system_yml = _convert(network, tmp_path / "scope_study")
    assert _time_weights(system_yml, component_id)["hours_per_time_step"]["value"] == pytest.approx(3.0)


def test_time_varying_weighting_no_component_reads_is_ignored(tmp_path: Path) -> None:
    """A varying column no component reads is neither checked nor written as a series."""
    network = _minimal_network("Generator")
    network.snapshot_weightings["generators"] = 3.0
    network.snapshot_weightings["objective"] = 3.0
    network.snapshot_weightings["stores"] = [1.0, 2.0, 3.0, 4.0]  # never read: no storage

    study_dir = tmp_path / "scope_varying_study"
    system_yml = _convert(network, study_dir)
    assert _time_weights(system_yml, "generator_gen")["hours_per_time_step"]["value"] == pytest.approx(3.0)
    assert not list((study_dir / "systems" / "input").glob("data-series/*snapshot_weightings*"))
