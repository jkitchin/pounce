"""Version 3 of the Gate-1 flash artifact records seeding provenance (gh#776).

Version 3 is version 2 plus two things: every comparison record says whether its
solve started from POUNCE's point (``start``), and ``comparison.cold`` carries the
unseeded exact arm of jkitchin/discopt#2395 with the time limit and hardware its
claim is stated for. On the zero-objective fixture a seeded exact certificate
closes at the root on POUNCE's own point, so only the unseeded arm is
independent evidence; v2 could not tell the two apart.
"""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import jsonschema
import pytest

_HERE = Path(__file__).parent
_EXAMPLES = _HERE.parent / "pounce/examples"


def _load_v2_test_module():
    # Reuse v2's artifact builder so the two versions are tested on the same data.
    spec = importlib.util.spec_from_file_location(
        "_flash_schema_v2_cases", _HERE / "test_flash_results_schema_v2.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_V2 = _load_v2_test_module()


def _schema(version: int = 3) -> dict:
    path = _EXAMPLES / f"flash_results_v{version}.schema.json"
    return json.loads(path.read_text(encoding="utf-8"))


_HARDWARE = {
    "cpu_count": 4,
    "machine": "x86_64",
    "processor": None,
    "system": "Linux",
    "python": "3.13.0",
}


def _cold_records() -> list[dict]:
    seeded = next(
        row
        for row in _V2._artifact()["comparison"]["records"]
        if row["method"] == "gdp"
    )
    rows = []
    for method in ("gdp", "sos1"):
        row = copy.deepcopy(seeded)
        row.update(method=method, start=None, wall_s=12.0)
        rows.append(row)
    return rows


def _artifact() -> dict:
    artifact = _V2._artifact()
    artifact["schema"] = "pounce-flash-results/3"
    for row in artifact["comparison"]["records"]:
        row["start"] = "pounce"
    artifact["comparison"]["cold"] = {
        "state": "complete",
        "discopt_issue": "jkitchin/discopt#2395",
        "time_limit_s": 60.0,
        "hardware": dict(_HARDWARE),
        "temperatures_k": [300.0],
        "methods": ["gdp", "sos1"],
        "records": _cold_records(),
        "reason": None,
    }
    return artifact


def _errors(artifact: dict) -> list[str]:
    validator = jsonschema.Draft7Validator(_schema())
    return [err.message for err in validator.iter_errors(artifact)]


def test_schema_is_valid_draft_7():
    jsonschema.Draft7Validator.check_schema(_schema())


def test_a_complete_version_3_artifact_validates():
    assert _errors(_artifact()) == []


def test_version_2_is_unchanged_and_still_validates_its_own_artifact():
    # v3 is additive: the v2 file and a v2 artifact are untouched by it.
    v2 = jsonschema.Draft7Validator(_schema(2))
    assert list(v2.iter_errors(_V2._artifact())) == []
    assert _schema(2)["properties"]["schema"] == {"const": "pounce-flash-results/2"}


def test_a_version_2_artifact_is_not_a_version_3_artifact():
    errors = _errors(_V2._artifact())
    assert any("pounce-flash-results/3" in message for message in errors)
    assert any("start" in message for message in errors)
    assert any("cold" in message for message in errors)


def test_every_record_must_state_its_start():
    artifact = _artifact()
    del artifact["comparison"]["records"][0]["start"]
    assert any("start" in message for message in _errors(artifact))


@pytest.mark.parametrize("start", ["oracle", "", True, 0])
def test_start_is_pounce_or_null(start):
    artifact = _artifact()
    artifact["comparison"]["records"][0]["start"] = start
    assert _errors(artifact)


def test_seeded_and_unseeded_records_both_validate_in_the_main_arm():
    artifact = _artifact()
    for row in artifact["comparison"]["records"]:
        row["start"] = None
    assert _errors(artifact) == []


def test_a_cold_record_cannot_be_seeded():
    artifact = _artifact()
    artifact["comparison"]["cold"]["records"][0]["start"] = "pounce"
    assert "'pounce' is not of type 'null'" in _errors(artifact)


def test_the_cold_arm_is_exact_methods_only():
    # Append rather than replace: replacing the only GDP record would also break the
    # "complete arm contains gdp" rule and pass for that reason instead.
    artifact = _artifact()
    local = next(
        row
        for row in _V2._artifact()["comparison"]["records"]
        if row["state"] == "local"
    )
    artifact["comparison"]["cold"]["records"].append(
        {**copy.deepcopy(local), "start": None}
    )
    errors = _errors(artifact)
    assert "'scholtes' is not one of ['gdp', 'sos1']" in errors
    assert "'local' is not one of ['failed', 'certified']" in errors


@pytest.mark.parametrize("method", ["gdp", "sos1"])
def test_a_complete_cold_arm_requires_both_exact_methods(method):
    artifact = _artifact()
    cold = artifact["comparison"]["cold"]
    cold["records"] = [row for row in cold["records"] if row["method"] != method]
    assert _errors(artifact), f"complete cold arm accepted without {method}"


def _fail(record: dict) -> None:
    record.update(
        state="failed",
        status="time_limit",
        gap_certified=False,
        objective=None,
        bound=None,
        gap=None,
        node_count=57,
        wall_s=60.0,
        point=None,
        source=None,
        lowered=None,
        oracle=None,
        error="time limit with no feasible point",
    )


def test_a_failed_cold_cell_is_recorded_not_dropped():
    # A time-limited cold solve is evidence too; the arm must be able to say so.
    artifact = _artifact()
    _fail(artifact["comparison"]["cold"]["records"][0])
    assert _errors(artifact) == []


@pytest.mark.parametrize("arm", ["records", "cold"])
@pytest.mark.parametrize("field", ["gap", "objective"])
def test_a_failed_cell_cannot_report_a_result(arm, field):
    # A consumer reading gap == 0 would take a timed-out cell as solved.
    artifact = _artifact()
    rows = artifact["comparison"]["records" if arm == "records" else "cold"]
    rows = rows if arm == "records" else rows["records"]
    record = next(row for row in rows if row["method"] == "gdp")
    _fail(record)
    assert _errors(artifact) == []
    record[field] = 0.0
    assert "0.0 is not of type 'null'" in _errors(artifact)


def test_a_complete_cold_arm_cannot_consist_of_unrun_cells():
    # Otherwise an arm could claim a finished 60 s run on stated hardware when
    # nothing was solved.
    artifact = _artifact()
    for record in artifact["comparison"]["cold"]["records"]:
        _fail(record)
        record.update(state="not_run", status="not_run", node_count=None, wall_s=None)
    errors = _errors(artifact)
    assert errors.count("'not_run' is not one of ['failed', 'certified']") == 2


@pytest.mark.parametrize("field", ["time_limit_s", "hardware"])
def test_a_complete_cold_arm_states_its_budget_and_machine(field):
    artifact = _artifact()
    artifact["comparison"]["cold"][field] = None
    assert _errors(artifact), f"complete cold arm accepted without {field}"


@pytest.mark.parametrize("key", ["cpu_count", "machine", "system", "python"])
def test_hardware_names_the_machine(key):
    artifact = _artifact()
    del artifact["comparison"]["cold"]["hardware"][key]
    assert any(key in message for message in _errors(artifact))


def test_a_nonpositive_time_limit_is_rejected():
    artifact = _artifact()
    artifact["comparison"]["cold"]["time_limit_s"] = 0
    assert _errors(artifact)


def test_the_cold_arm_cannot_be_omitted():
    artifact = _artifact()
    del artifact["comparison"]["cold"]
    assert any("cold" in message for message in _errors(artifact))


def _not_run_cold(reason: str = "cold arm not run") -> dict:
    return {
        "state": "not_run",
        "discopt_issue": "jkitchin/discopt#2395",
        "time_limit_s": None,
        "hardware": None,
        "temperatures_k": [250.0, 268.0, 300.0, 324.0, 350.0],
        "methods": ["gdp", "sos1"],
        "records": [],
        "reason": reason,
    }


def test_a_not_run_cold_arm_is_explicit_and_carries_no_records():
    artifact = _artifact()
    artifact["comparison"]["cold"] = _not_run_cold()
    assert _errors(artifact) == []

    artifact["comparison"]["cold"]["records"] = _cold_records()
    assert _errors(artifact), "a not_run cold arm accepted records"

    artifact["comparison"]["cold"] = _not_run_cold(reason="")
    assert _errors(artifact), "a not_run cold arm accepted an empty reason"


def test_an_unrun_comparison_cannot_carry_a_complete_cold_arm():
    artifact = _artifact()
    artifact["stamp"]["repositories"]["discopt"].update(
        comparison_run=False, reason="comparison environment unavailable"
    )
    artifact["comparison"].update(
        state="not_run", records=[], reason="comparison environment unavailable"
    )
    assert _errors(artifact), "an unrun comparison accepted a complete cold arm"

    artifact["comparison"]["cold"] = _not_run_cold()
    assert _errors(artifact) == []


def test_the_cold_arm_names_its_issue():
    artifact = _artifact()
    artifact["comparison"]["cold"]["discopt_issue"] = "jkitchin/discopt#1526"
    assert _errors(artifact)


_DISCOPT_1598 = _HERE / "data/discopt_1598_gate1_smoke_v2.json"


def test_the_real_discopt_1598_artifact_maps_onto_version_3():
    # The jkitchin/discopt#1598 Gate 1 artifact (discopt_benchmarks/results/issue1526/
    # pounce_gate1_smoke_v2.json at discopt cf4cd37), with its 168 kB of POUNCE leg
    # records dropped. Its 15 exact and Scholtes records were all seeded from POUNCE.
    artifact = json.loads(_DISCOPT_1598.read_text(encoding="utf-8"))
    assert len(artifact["comparison"]["records"]) == 15
    assert list(jsonschema.Draft7Validator(_schema(2)).iter_errors(artifact)) == []

    artifact["schema"] = "pounce-flash-results/3"
    for row in artifact["comparison"]["records"]:
        row["start"] = "pounce"
    artifact["comparison"]["cold"] = _not_run_cold()
    assert _errors(artifact) == []
