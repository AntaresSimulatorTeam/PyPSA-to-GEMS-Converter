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

"""
Cross-checks PyPSA against the real Antares-Xpansion GEMS workflow (antares-problem-generator
+ benders, run via antares-xpansion-launcher) for INVESTMENT studies -- i.e. studies with at
least one extendable (p_nom_extendable=True) component. PyPSAStudyConverter routes those
through optim-config.yml + prepare_xpansion_runnable_study (settings.ini / weights.txt)
regardless of scenario count; non-investment multi-scenario studies use the antares-solver
hybrid path instead (see tests/e2e/test_hybrid_study_comparison.py).
"""

import logging
import time
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from pypsa import Network

from src.dependencies import (
    get_antares_xpansion_dir_name,
    get_antares_xpansion_launcher_bin,
)
from src.pypsa_converter import PyPSAStudyConverter
from src.utils import read_xpansion_out_json, run_xpansion_launcher

current_dir = Path(__file__).resolve().parents[2]
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


@pytest.fixture(scope="function", autouse=True)
def check_binaries() -> None:
    """Skip the test if the Antares Xpansion binaries are not present (the launcher bundles Antares)."""
    if not (current_dir / get_antares_xpansion_dir_name()).is_dir():
        pytest.skip(
            "Antares Xpansion binaries not found. "
            "Download from https://github.com/AntaresSimulatorTeam/antares-xpansion/releases"
        )


def _get_pypsa_total_objective(network: Network) -> float:
    objective = network.objective
    objective_constant = network.objective_constant
    assert objective is not None
    assert objective_constant is not None
    return objective + objective_constant


def _build_investment_test_network(scenario_weights: dict[str, float]) -> Network:
    """
    Topology (168 hourly snapshots = 1 Antares week):
      bus 1 --line12-- bus 2
        |                 |
      gen1, load1      gen2, load2

    Loads (deterministic, same in every scenario):
      load1: 60 + (h % 24) MW, load2: 40 + ((h + 6) % 24) MW.

    Candidates (all at their lower bounds in the optimum below):
      gen1: p_nom_extendable, p_nom_min=140, c_marg=45, c_cap=1000, p_max_pu=0.9
      gen2: p_nom_extendable, p_nom_min=100, c_marg=55, c_cap=900,  p_max_pu=0.9
      line12: s_nom_extendable, s_nom_min=200, c_cap=100

    Scenarios only differ by probability (scenario_weights must sum to 1). Time
    series are identical across scenarios, so the optimum does not depend on the
    weight vector — equal or unequal weights yield the same capacities and objective.

    Expected optimum (CBC / Xpansion, objective = CAPEX + expected OPEX, including
    PyPSA's objective_constant = Σ capital_cost · *_nom_min = 250_000):
      gen1.p_nom = 140, gen2.p_nom = 100, line12.s_nom = 200
      total objective ≈ 1_183_940
    """
    if abs(sum(scenario_weights.values()) - 1.0) > 1e-9:
        raise ValueError(f"scenario_weights must sum to 1, got {sum(scenario_weights.values())}")

    network = Network(name="Simple_Network", snapshots=range(168))

    network.add("Carrier", "AC", co2_emissions=0)
    network.add("Bus", "bus 1", v_nom=220, carrier="AC")
    network.add("Bus", "bus 2", v_nom=220, carrier="AC")

    network.add("Load", "load1", bus="bus 1", p_set=[60 + (i % 24) for i in range(168)], q_set=0)
    network.add("Load", "load2", bus="bus 2", p_set=[40 + ((i + 6) % 24) for i in range(168)], q_set=0)

    base_p_max = [0.9 for _ in range(168)]

    network.add(
        "Generator",
        "gen1",
        bus="bus 1",
        p_nom_extendable=True,
        p_nom_min=140,
        marginal_cost=45,
        p_nom=140,
        p_max_pu=base_p_max,
        capital_cost=1000,
    )
    network.add(
        "Generator",
        "gen2",
        bus="bus 2",
        p_nom_extendable=True,
        p_nom_min=100,
        marginal_cost=55,
        p_nom=100,
        p_max_pu=base_p_max,
        capital_cost=900,
    )
    network.add(
        "Line",
        "line12",
        bus0="bus 1",
        bus1="bus 2",
        x=0.1,
        r=0.01,
        s_nom=200,
        s_nom_extendable=True,
        s_nom_min=200,
        capital_cost=100,
    )
    network.set_scenarios(scenario_weights)
    return network


@pytest.mark.parametrize(
    "scenario_weights",
    [
        {"low": 0.5, "high": 0.5},
        {"dry": 0.3333333333333333, "normal": 0.3333333333333333, "wet": 0.3333333333333333},
        {"s1": 0.25, "s2": 0.25, "s3": 0.25, "s4": 0.25},
    ],
    ids=["two_scenarios", "three_scenarios", "four_scenarios"],
)
def test_2_stage_stochastic_investment_study_matches_pypsa(
    tmp_path: Path,
    scenario_weights: dict[str, float],
) -> None:
    """Convert an investment study with PyPSA scenario weights, run it through the real
    antares-xpansion-launcher, and check the Benders solution matches PyPSA's."""
    scenario_order = list(scenario_weights.keys())
    reference_scenario = scenario_order[0]
    study_name = f"test_2_stage_stochastic_{len(scenario_weights)}_scenarios"
    study_dir = tmp_path / study_name

    # Convert first: PyPSAStudyConverter deep-copies the network internally, so `network`
    # itself stays untouched here and can be optimized by PyPSA afterwards. Passing an
    # already-optimized network to the converter is not supported (it holds non-copyable
    # solver state), hence the ordering: convert, then optimize the same original object.
    network = _build_investment_test_network(scenario_weights)
    PyPSAStudyConverter(
        network,
        study_dir,
        ".tsv",
        solver_name="coin",
    ).to_gems_study()

    pypsa_start = time.perf_counter()
    status, condition = network.optimize(solver_name="cbc", include_objective_constant=True)
    pypsa_elapsed = time.perf_counter() - pypsa_start
    logger.info(
        "PyPSA stochastic solve (%s): status=%s condition=%s elapsed=%ss", study_name, status, condition, pypsa_elapsed
    )
    logger.info("PyPSA total objective: %s", _get_pypsa_total_objective(network))
    assert status == "ok"
    assert condition == "optimal"

    gems_root = study_dir / "systems"
    study_root = study_dir / network.name
    assert (gems_root / "input" / "optim-config.yml").exists()
    settings_ini = study_root / "user" / "expansion" / "settings.ini"
    assert settings_ini.exists()
    settings_text = settings_ini.read_text(encoding="utf-8")
    assert "yearly-weights" in settings_text
    weights_file = study_root / "user" / "expansion" / "weights" / "weights.txt"
    assert (study_root / "input" / "data-series" / "modeler-scenariobuilder.dat").exists()
    assert weights_file.exists()
    weights = [float(x) for x in weights_file.read_text(encoding="utf-8").splitlines() if x.strip()]
    assert len(weights) == len(scenario_weights)
    assert sum(weights) == pytest.approx(1.0)

    launcher_bin = get_antares_xpansion_launcher_bin(current_dir)
    xpansion_start = time.perf_counter()
    result = run_xpansion_launcher(study_root, launcher_bin, logger=logger)
    xpansion_elapsed = time.perf_counter() - xpansion_start
    logger.info(
        "Antares-Xpansion launcher (%s): returncode=%s elapsed=%ss", study_name, result.returncode, xpansion_elapsed
    )
    assert result.returncode == 0, (
        f"antares-xpansion-launcher failed (returncode={result.returncode}).\n"
        f"--- stdout (tail) ---\n{result.stdout[-6000:]}\n"
        f"--- stderr (tail) ---\n{result.stderr[-4000:]}"
    )

    # Read the optimum directly from the Antares-Xpansion out.json and compare with PyPSA.
    xpansion_solution = read_xpansion_out_json(study_root)["solution"]
    assert xpansion_solution["problem_status"] == "OPTIMAL"
    xpansion_values = xpansion_solution["values"]

    pypsa_objective = _get_pypsa_total_objective(network)
    pypsa_gen1 = float(network.generators.loc[(reference_scenario, "gen1"), "p_nom_opt"])
    pypsa_gen2 = float(network.generators.loc[(reference_scenario, "gen2"), "p_nom_opt"])
    logger.info(
        "PyPSA vs Antares-Xpansion (%s): objective %s / %s | gen1.p_nom %s / %s | gen2.p_nom %s / %s",
        study_name,
        pypsa_objective,
        xpansion_solution["overall_cost"],
        pypsa_gen1,
        xpansion_values["generator_gen1.p_nom"],
        pypsa_gen2,
        xpansion_values["generator_gen2.p_nom"],
    )

    assert xpansion_solution["overall_cost"] == pytest.approx(pypsa_objective)
    assert xpansion_values["generator_gen1.p_nom"] == pytest.approx(pypsa_gen1)
    assert xpansion_values["generator_gen2.p_nom"] == pytest.approx(pypsa_gen2)
    pypsa_line12 = float(network.lines.loc[(reference_scenario, "line12"), "s_nom_opt"])
    assert xpansion_values["line_line12.s_nom_opt"] == pytest.approx(pypsa_line12)


def _build_branch_expansion_network(branch: str) -> Network:
    """Two buses: a cheap generator on b1, an expensive one on b2 with a load of 60 MW in "low" and 140 MW in
    "high", linked by a fixed 20 MVA branch ("existing") and an extendable one ("branch"). Built alone, each
    scenario would choose its own extendable capacity (40 or 120 MVA); PyPSA chooses one for both.

    branch: "line", "transformer" (continuous capacity) or "line_modular", "transformer_modular" (30 MVA modules,
    at most 100 MVA, so the module limit binds).
    """
    network = Network(name=f"branch_expansion_{branch}", snapshots=range(168))
    network.add("Carrier", "AC")
    network.add("Bus", "b1", v_nom=220, carrier="AC")
    network.add("Bus", "b2", v_nom=220, carrier="AC")
    generator: dict[str, Any] = dict(p_nom_extendable=True, p_nom_min=200, p_nom_max=500, capital_cost=1)
    network.add("Generator", "cheap", bus="b1", marginal_cost=10, **generator)
    network.add("Generator", "dear", bus="b2", marginal_cost=100, **generator)
    network.add("Load", "load", bus="b2", p_set=100.0)
    component = "Transformer" if branch.startswith("transformer") else "Line"
    # A transformer's x is per unit of s_nom: s_nom > 0 keeps the reactance finite.
    capacity: dict[str, Any] = (
        dict(s_nom_mod=30, s_nom_max=100) if branch.endswith("_modular") else dict(s_nom_max=1000)
    )
    network.add(
        component,
        "branch",
        bus0="b1",
        bus1="b2",
        x=0.1,
        r=0.01,
        s_nom=100,
        s_nom_extendable=True,
        capital_cost=5000,
        **capacity,
    )
    # Fixed branch next to the extendable one: it must stay out of the Benders master, where its capacity would
    # appear only in BOUNDS and Xpansion could not read master.mps.
    network.add(component, "existing", bus0="b1", bus1="b2", x=0.1, r=0.01, s_nom=20)
    network.set_scenarios({"low": 0.5, "high": 0.5})
    network.loads_t.p_set = pd.DataFrame(
        {("low", "load"): 60.0, ("high", "load"): 140.0}, index=network.snapshots
    ).rename_axis(columns=["scenario", "name"])
    return network


@pytest.mark.parametrize("branch", ["line", "transformer", "line_modular", "transformer_modular"])
def test_extendable_branch_gets_one_capacity_for_all_scenarios(tmp_path: Path, branch: str) -> None:
    """The extendable branch capacity is a Benders master variable, one value for every scenario as in PyPSA; the
    fixed branch is not in the master."""
    network = _build_branch_expansion_network(branch)
    study_dir = tmp_path / network.name
    PyPSAStudyConverter(network, study_dir, ".tsv", solver_name="coin").to_gems_study()
    status, condition = network.optimize(solver_name="highs", include_objective_constant=True)
    assert (status, condition) == ("ok", "optimal")

    study_root = study_dir / network.name
    result = run_xpansion_launcher(study_root, get_antares_xpansion_launcher_bin(current_dir), logger=logger)
    assert result.returncode == 0, (
        f"antares-xpansion-launcher failed:\n{result.stdout[-6000:]}\n{result.stderr[-4000:]}"
    )
    solution = read_xpansion_out_json(study_root)["solution"]
    assert solution["problem_status"] == "OPTIMAL"

    branches = network.transformers if branch.startswith("transformer") else network.lines
    pypsa_capacity = float(branches.loc[("low", "branch"), "s_nom_opt"])  # the same in every scenario
    prefix = "transformer" if branch.startswith("transformer") else "line"
    if branch.endswith("_modular"):
        assert solution["values"][f"{prefix}_branch.n_mod"] * 30 == pytest.approx(pypsa_capacity)
    else:
        assert solution["values"][f"{prefix}_branch.s_nom_opt"] == pytest.approx(pypsa_capacity)
    assert not [variable for variable in solution["values"] if "existing" in variable]
    assert solution["overall_cost"] == pytest.approx(_get_pypsa_total_objective(network))


# Capacities in the Benders master with no capital cost: fixed components, and an extendable one with capital_cost 0.
NO_CAPITAL_COST_CASES = ["generator", "link", "store", "storage_unit", "zero_capital_cost"]


def _build_no_capital_cost_network(cases: list[str]) -> Network:
    """An extendable generator on b1 feeds a load on b2 (scenarios "low" and "high") through a fixed line, next to
    the components of `cases`: fixed ones (generator, link, store, storage_unit) and an extendable generator with
    capital_cost = 0 (zero_capital_cost)."""
    network = Network(name=f"no_capital_cost_{'_'.join(cases)}", snapshots=range(168))
    network.add("Carrier", "AC")
    network.add("Bus", "b1", v_nom=220, carrier="AC")
    network.add("Bus", "b2", v_nom=220, carrier="AC")
    network.add(
        "Generator", "cheap", bus="b1", marginal_cost=10, p_nom_extendable=True, p_nom_max=500, capital_cost=1000
    )
    # Expensive backup with p_nom_min above the peak load: every subproblem stays feasible, whatever the master chooses.
    network.add(
        "Generator",
        "backup",
        bus="b2",
        marginal_cost=1000,
        p_nom_extendable=True,
        p_nom_min=200,
        p_nom_max=500,
        capital_cost=1,
    )
    network.add("Line", "line12", bus0="b1", bus1="b2", x=0.1, r=0.01, s_nom=120)
    network.add("Load", "load", bus="b2", p_set=100.0)
    if "generator" in cases:
        network.add("Generator", "fixed", bus="b2", marginal_cost=100, p_nom=150)
    if "link" in cases:
        network.add("Link", "fixed", bus0="b1", bus1="b2", p_nom=30, efficiency=0.9, marginal_cost=1)
    if "store" in cases:
        network.add("Store", "fixed", bus="b2", e_nom=100, e_cyclic=True, marginal_cost=0.5)
    if "storage_unit" in cases:
        network.add("StorageUnit", "fixed", bus="b2", p_nom=30, max_hours=4, marginal_cost=0.5)
    if "zero_capital_cost" in cases:
        network.add(
            "Generator", "free", bus="b2", marginal_cost=50, p_nom_extendable=True, p_nom_max=40, capital_cost=0
        )
    network.set_scenarios({"low": 0.5, "high": 0.5})
    # Daily load profiles; at the peak of "high", the line alone (120 MVA) cannot supply the load.
    profile = [h % 24 for h in range(168)]
    network.loads_t.p_set = pd.DataFrame(
        {("low", "load"): [60.0 + p for p in profile], ("high", "load"): [110.0 + 2 * p for p in profile]},
        index=network.snapshots,
    ).rename_axis(columns=["scenario", "name"])
    return network


@pytest.mark.parametrize("cases", [[case] for case in NO_CAPITAL_COST_CASES] + [NO_CAPITAL_COST_CASES])
def test_capacities_without_capital_cost_in_benders_master(tmp_path: Path, cases: list[str]) -> None:
    """Fixed capacities and extendable ones with capital_cost = 0 stay in a master row (capacity_min), so Xpansion
    reads the master, and the result matches PyPSA."""
    network = _build_no_capital_cost_network(cases)
    study_dir = tmp_path / network.name
    PyPSAStudyConverter(network, study_dir, ".tsv", solver_name="coin").to_gems_study()
    status, condition = network.optimize(solver_name="highs", include_objective_constant=True)
    assert (status, condition) == ("ok", "optimal")

    study_root = study_dir / network.name
    result = run_xpansion_launcher(study_root, get_antares_xpansion_launcher_bin(current_dir), logger=logger)
    assert result.returncode == 0, (
        f"antares-xpansion-launcher failed:\n{result.stdout[-6000:]}\n{result.stderr[-4000:]}"
    )
    solution = read_xpansion_out_json(study_root)["solution"]
    assert solution["problem_status"] == "OPTIMAL"
    assert solution["overall_cost"] == pytest.approx(_get_pypsa_total_objective(network))
    pypsa_capacity = float(network.generators.loc[("low", "cheap"), "p_nom_opt"])
    assert solution["values"]["generator_cheap.p_nom"] == pytest.approx(pypsa_capacity)
