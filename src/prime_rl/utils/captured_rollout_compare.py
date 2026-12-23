"""Bind ordinary native token exports to retained sampler receipts and a pinned checker."""

import copy
import hashlib
import math
from pathlib import Path
from types import ModuleType, SimpleNamespace

from prime_rl.utils import parity_capture as capture
from prime_rl.utils.captured_rollout_data import checkpoint_identity, read_json, same_file
from prime_rl.utils.parity_smoke import write_json
from prime_rl.utils.rl_observation import file_identity, read_journals, sample_identity
from prime_rl.utils.sampling_evidence import SAMPLING_FIELDS


def load_checker(request):
    path = Path(request["comparator"]).resolve()
    source = path.read_bytes()
    capture.require(
        hashlib.sha256(source).hexdigest() == request["comparator_sha256"], "Numerical comparator source changed"
    )
    module = ModuleType("captured_rollout_pinned_checker")
    module.__file__ = str(path)
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module


def policy_from_file(path):
    policy = read_json(path)
    # A retained smoke request and a scoped comparator tolerance both preserve the
    # same reviewed numeric policy. The original file is retained and byte-pinned.
    if "tolerances" in policy:
        policy = policy["tolerances"]["rollout"]
    required = ("limits", "min_cases", "min_tokens_per_case", "logprob_floor", "rationale")
    capture.require(
        all(key in policy for key in required),
        "Tolerance file must contain the original rollout limits, coverage, floor and rationale",
    )
    capture.require(
        set(policy["limits"]) == {"mean_abs_delta", "p99_abs_delta", "max_abs_delta", "mean_sampled_action_k3_fp64"}
        and all(
            type(value) in (int, float) and math.isfinite(value) and value >= 0 for value in policy["limits"].values()
        )
        and all(type(policy[key]) is int and policy[key] > 0 for key in ("min_cases", "min_tokens_per_case"))
        and type(policy["logprob_floor"]) in (int, float)
        and math.isfinite(policy["logprob_floor"])
        and policy["logprob_floor"] < 0
        and isinstance(policy["rationale"], str)
        and bool(policy["rationale"].strip()),
        "Invalid original rollout tolerance policy; retain finite limits and positive coverage",
    )
    return {key: policy[key] for key in required}


def conventions(request, cases, checker):
    from prime_rl.utils.parity_capture import sampling_snapshot

    fallback = read_json(request["sampling_convention"]) if request.get("sampling_convention") else None
    if fallback is not None:
        capture.require(
            fallback["schema_version"] == 1
            and fallback["provenance"] == "derived_from_pinned_source"
            and fallback["review_reference"],
            "Describe and review a source-derived sampling convention explicitly",
        )
        capture.require(fallback["sources"], "Source-derived settings require their actual pinned source files")
        for path, pin in fallback["sources"].items():
            capture.require(same_file(file_identity(path), pin), "Sampling convention source changed: " + path)
    result = {}
    for case in cases:
        payload = case["request"]["start"]["payload"]
        evidence = payload.get("sampling_evidence")
        if evidence is None:
            capture.require(
                fallback is not None,
                'Retained sampling settings are not server-observed. Add "sampling_convention" to the --request JSON with reviewed pinned-source defaults; keep the existing captured tokens.',
            )
            evidence = fallback
        else:
            capture.require(
                evidence["schema_version"] == 1
                and evidence["provenance"] == "observed_server_resolved"
                and not evidence["unsupported_fields"],
                "Resolved sampling evidence contains unknown fields; inspect it before interpreting mismatch",
            )
            capture.require(
                set(evidence["parameters"]) == set(SAMPLING_FIELDS),
                "Require the complete resolved sampling field roster",
            )
        capture.require(
            evidence["logprobs_mode"] == "raw_logprobs",
            "Captured comparison needs raw full-vocabulary sampling log probabilities",
        )
        calls = case["calls"]
        capture.require(len(calls) == 1, "Require exactly one retained sampled call")
        client_sampling = calls[0]["sampling"]
        capture.require(
            client_sampling is not None or evidence["provenance"] == "observed_server_resolved",
            "Source-derived conventions require retained client-side sampling settings",
        )
        wire = dict(client_sampling) if client_sampling is not None else {}
        extra = wire.pop("extra_body", None) or {}
        capture.require(isinstance(extra, dict), "Client sampling extra_body must be an object")
        wire = {**extra, **{key: value for key, value in wire.items() if value is not None}}
        wire.pop("chat_template_kwargs", None)
        capture.require(
            all(key in evidence["parameters"] or value is None for key, value in wire.items()),
            "Unknown retained client sampling control; review its source before scoring",
        )
        if client_sampling is not None:
            capture.require(
                wire.get("temperature") == 1.0, "Client sampling temperature differs from native score temperature 1"
            )
        if evidence["provenance"] == "derived_from_pinned_source":
            evidence = copy.deepcopy(evidence)
            for key, value in wire.items():
                if key in evidence["parameters"] and value is not None:
                    evidence["parameters"][key] = value
            evidence["derivation"] = (
                "Pinned server defaults plus retained explicit client wire fields; not a server-observed receipt"
            )
        values = sampling_snapshot(SimpleNamespace(**evidence["parameters"]))
        for key, value in wire.items():
            if key in values and value is not None:
                capture.require(
                    value == values[key],
                    "Retained client setting differs from resolved/source-derived sampling setting: " + key,
                )
        result[case["case_id"]] = {
            "scoring": {
                "normalization": "full_vocabulary",
                "temperatures": [1.0] * len(case["token_ids"]),
                "resolved_processors": copy.deepcopy(checker.UNWARPED),
            },
            "generation": {
                "temperature": 1.0,
                "resolved_processors": copy.deepcopy(checker.UNWARPED),
                "request_receipt": "sha256:" + case["request"]["start"]["receipt"],
            },
            "evidence": evidence,
            "client_sampling_observation": "absent" if client_sampling is None else "retained",
        }
    return result


def trainer_records(rows, exports, cases, plan, config, semantics, checker):
    """Every export must follow its real forward and precede the first optimizer action."""
    from prime_rl.utils.native_bf16_completion import validate_functions, validate_process, validate_provider

    expected = {case["case_id"]: case for case in cases}
    capture.require(len(expected) == len(cases), "Duplicate retained case IDs")
    ranks = range(plan["runtime"]["trainer"]["effective_config"]["distributed_layout"]["processes"])
    capture.require(
        len(exports) == len(cases) and all(type(row["rank"]) is int and row["rank"] in ranks for row in exports),
        "Token export count/rank roster differs from the complete captured population",
    )
    native = [row for row in rows if row["event"].startswith("native_bf16_trainer_")]
    capture.require({row["payload"]["rank"] for row in native} == set(ranks), "Missing or unexpected trainer rank")
    records, acks, used, owners = [], [], set(), set()
    for rank in ranks:
        events = sorted((row for row in native if row["payload"]["rank"] == rank), key=lambda row: row["sequence"])
        loaded, closed = events[0], events[-1]
        first = loaded["payload"]
        owner = (loaded["host"], loaded["pid"])
        capture.require(
            owner not in owners and all((row["host"], row["pid"]) == owner for row in events),
            "Trainer rank owner changed or overlaps another rank",
        )
        owners.add(owner)
        capture.require(
            loaded["event"] == "native_bf16_trainer_loaded"
            and first["step"] == 0
            and closed["event"] == "native_bf16_trainer_closed"
            and closed["payload"]["step"] == 1,
            "Trainer lacks complete initial load/one-step closure",
        )
        load = first["state"]["load"]
        capture.require(
            load["kind"] == "native_trainer_initial_parent"
            and load["observation_id"] == plan["observation_id"]
            and "sha256:" + checkpoint_identity(load["parent"]) == plan["checkpoint"],
            "Trainer loaded a different checkpoint/attempt",
        )
        for row in events:
            payload = row["payload"]
            capture.require(
                payload["world_size"] == len(ranks)
                and all(payload[key] == first[key] for key in ("state", "provider", "functions")),
                "Trainer native runtime controls changed",
            )
            validate_process(payload["state"], config["native_bf16"], "trainer", rank, row["pid"])
            validate_provider(payload["provider"], config["native_bf16"])
            validate_functions(payload["functions"], config["native_bf16"])
        actions = [row for row in events if "optimizer" in row["event"]]
        capture.require(
            [row["event"] for row in actions]
            == ["native_bf16_trainer_optimizer_start", "native_bf16_trainer_optimizer_complete"]
            and all(row["payload"]["step"] == 1 for row in actions)
            and actions[-1]["sequence"] < closed["sequence"],
            "Trainer performed unexpected optimizer actions",
        )
        forwards = [row for row in events if "forward" in row["event"]]
        capture.require(forwards and len(forwards) % 2 == 0, "Trainer has missing forward boundaries")
        boundaries = {}
        for micro in range(len(forwards) // 2):
            start, end = forwards[2 * micro : 2 * micro + 2]
            capture.require(
                [start["event"], end["event"]]
                == ["native_bf16_trainer_forward_start", "native_bf16_trainer_forward_end"]
                and all(row["payload"]["step"] == 1 and row["payload"]["micro_step"] == micro for row in (start, end))
                and loaded["sequence"] < start["sequence"] < end["sequence"] < actions[0]["sequence"],
                "All captured scores must precede the first optimizer action",
            )
            boundaries[micro] = (start, end)
        engine = f"trainer-{rank}"
        acks.append(
            {
                "engine_id": engine,
                "requested_checkpoint": plan["checkpoint"],
                "loaded_checkpoint": plan["checkpoint"],
                "policy_version": 0,
                "cache_policy_version": None,
                "sequence": loaded["sequence"],
                "receipt": "sha256:" + loaded["receipt"],
            }
        )
        observations = [row for row in rows if row["event"] == "trainer_tokens" and row["payload"]["rank"] == rank]
        rank_exports = [row for row in exports if row["rank"] == rank]
        capture.require(len(observations) == len(rank_exports), "Token export/journal counts differ")
        by_index = {row["payload"]["export_sequence_idx"]: row for row in observations}
        capture.require(
            len(by_index) == len(observations) and set(by_index) == set(range(len(observations))),
            "Token export indexes are duplicated or missing",
        )
        for export in rank_exports:
            case_id = export["env_name"]
            capture.require(case_id in expected and case_id not in used, "Unexpected/duplicate exported case")
            used.add(case_id)
            case = expected[case_id]
            capture.require(
                export["token_ids"] == case["token_ids"]
                and export["loss_mask"] == case["loss_mask"]
                and export["position_ids"] == list(range(len(case["token_ids"]))),
                "Native export changed original tokens, masks or positions",
            )
            observed = by_index[export["export_sequence_idx"]]
            payload = observed["payload"]
            capture.require(
                payload["sample"]
                == sample_identity(export["token_ids"], export["loss_mask"], export["inference_logprobs"])
                == case["sample"],
                "Native transport changed captured sampled probabilities",
            )
            capture.require(
                all(
                    payload[key] == export[key]
                    for key in ("step", "export_step", "rank", "micro_step", "export_sequence_idx", "run_id")
                )
                and export["step"] == export["export_step"] == 1
                and export["run_id"] == "run_default"
                and (observed["host"], observed["pid"]) == owner,
                "Token receipt ownership/step differs",
            )
            start, end = boundaries[export["micro_step"]]
            capture.require(
                end["sequence"] < observed["sequence"] < actions[0]["sequence"],
                "Token export lies outside its pre-update forward",
            )
            weight = {
                "forward_checkpoint": plan["checkpoint"],
                "version_start": 0,
                "version_end": 0,
                "ack_sequence": loaded["sequence"],
                "sequence_start": start["sequence"],
                "sequence_end": end["sequence"],
            }
            records.append(
                checker.trainer_record_from_prime_export(
                    export,
                    case_id=case_id,
                    engine_id=engine,
                    scoring=semantics[case_id]["scoring"],
                    generation=semantics[case_id]["generation"],
                    weight_context=weight,
                    sampling_logprob_cast="float32",
                )
            )
    capture.require(used == expected.keys(), "Trainer omitted original captured cases")
    return records, acks


def sampler_records(cohort, semantics, checkpoint):
    records, acks = [], []
    for engine, state in cohort["engines"].items():
        initial = state["initial"]
        acks.append(
            {
                "engine_id": engine,
                "requested_checkpoint": checkpoint,
                "loaded_checkpoint": checkpoint,
                "policy_version": 0,
                "cache_policy_version": 0,
                "sequence": initial["sequence"],
                "receipt": "sha256:" + initial["receipt"],
            }
        )
    for group in cohort["groups"]:
        for case in group["cases"]:
            req = case["request"]
            initial = cohort["engines"][req["engine_id"]]["initial"]
            records.append(
                {
                    "case_id": case["case_id"],
                    "engine_id": req["engine_id"],
                    "token_ids": case["token_ids"],
                    "position_ids": list(range(len(case["token_ids"]))),
                    "scored_mask": case["loss_mask"],
                    "logprobs": case["sampling_logprobs"],
                    "logprob_path": "sample",
                    "scoring": semantics[case["case_id"]]["scoring"],
                    "generation": semantics[case["case_id"]]["generation"],
                    "weight_context": {
                        "forward_checkpoint": checkpoint,
                        "version_start": 0,
                        "version_end": 0,
                        "ack_sequence": initial["sequence"],
                        "sequence_start": req["start"]["sequence"],
                        "sequence_end": req["end"]["sequence"],
                    },
                }
            )
    return records, acks


def collect(root):
    from prime_rl.utils.captured_rollout_scoring import unchanged

    root = Path(root).resolve()
    request, plan = read_json(root / "request.json"), read_json(root / "plan.json")
    unchanged(plan)
    process = read_json(root / "processes.json")
    capture.require(
        process["status"] == "captured" and process["cleanup_completed"] is True,
        "Complete owned trainer cleanup before collecting scores",
    )
    cohort = read_json(root / "captured.json")
    cases = [case for group in cohort["groups"] for case in group["cases"]]
    checker = load_checker(request)
    semantics = conventions(request, cases, checker)
    fallback = read_json(request["sampling_convention"]) if request.get("sampling_convention") else None
    if fallback:
        capture.require(
            fallback["native_source_sha256"] == cohort["inputs"]["source"]["content_sha256"],
            "Source-derived convention does not bind the actual captured native source",
        )
    rows = read_journals(root / "observations")
    capture.require(
        {row["observation_id"] for row in rows} == {plan["observation_id"]},
        "Trainer journals belong to another scoring attempt",
    )
    directory = root / "trainer" / "run_default" / "token_exports" / "step_1"
    capture.require((directory / "STABLE").is_file(), "Native token exports are incomplete; wait for STABLE")
    export_paths = sorted(directory.glob("rank_*.jsonl"))
    pins = {
        str(path): file_identity(path) for path in [*export_paths, *sorted((root / "observations").glob("*.jsonl"))]
    }
    import json

    exports = []
    ranks = range(plan["runtime"]["trainer"]["effective_config"]["distributed_layout"]["processes"])
    for path in export_paths:
        rank = int(path.stem.removeprefix("rank_"))
        records = [json.loads(line) for line in path.read_text().splitlines()]
        capture.require(
            rank in ranks and all(row["rank"] == rank for row in records),
            "Token export filename/rank differs from the trainer roster",
        )
        exports.extend(records)
    train_config = read_json(root / "effective-configs.json")["trainer"]
    trained, train_ack = trainer_records(rows, exports, cases, plan, train_config, semantics, checker)
    sampled, sample_ack = sampler_records(cohort, semantics, plan["checkpoint"])
    identity = {
        "checkpoint": plan["checkpoint"],
        "tokenizer": plan["tokenizer"],
        "chat_template": plan["chat_template"],
        "policy_version": 0,
        "inputs": checker.input_digest(trained),
    }
    pair = {}
    for role, records, acks in (("trainer", trained, train_ack), ("sampler", sampled, sample_ack)):
        runtime = copy.deepcopy(plan["runtime"][role])
        runtime["capture_code"] = capture.file_digest(__file__)
        runtime["engine_ids"] = [ack["engine_id"] for ack in acks]
        runtime["effective_config"]["captured_scoring_scope"] = plan["scope"]
        runtime["effective_config"]["native_source_sha256"] = (
            plan["source"]["content_sha256"] if role == "trainer" else cohort["inputs"]["source"]["content_sha256"]
        )
        pair[role] = {
            "schema_version": 1,
            "kind": "prime_rl_parity_capture",
            "role": role,
            "mode": "rollout",
            "simulation": False,
            "alignment": checker.ALIGNMENT,
            "identity": identity,
            "runtime": runtime,
            "load_acknowledgments": acks,
            "records": records,
        }
    probes = {
        "schema_version": 1,
        "kind": "prime_rl_parity_probes",
        "cases": [
            {"case_id": case["case_id"], "loss_mask": case["loss_mask"], "comparison_mask": case["loss_mask"]}
            for case in cases
        ],
    }
    policy = policy_from_file(request["tolerance"])
    scoped = {
        "schema_version": 1,
        "kind": "prime_rl_parity_tolerance",
        **policy,
        "scope": checker.scope_of(pair["trainer"], pair["sampler"], probes),
    }
    result = checker.compare(pair["trainer"], pair["sampler"], probes, scoped)
    result["settings_evidence"] = sorted({item["evidence"]["provenance"] for item in semantics.values()})
    result["qualification"] = {
        "scope": "stationary_numeric_investigation",
        "sampling_settings": result["settings_evidence"],
        "client_sampling": sorted({item["client_sampling_observation"] for item in semantics.values()}),
        "request_attribution": "ambiguous" if cohort["ambiguous_request_attribution"] else "unique",
    }
    result["ambiguous_request_attribution"] = cohort["ambiguous_request_attribution"]
    result["policy_source"] = file_identity(request["tolerance"])
    result["retained_capture"] = cohort["files"]
    result["scoring_evidence"] = pins
    result["capture_scope"] = plan["scope"]
    result["settings_limitations"] = (
        "Server-observed settings and reviewed source-derived settings are distinct evidence. Absent client sampling observations are reported separately; server-resolved settings do not reconstruct the client request. Exact retained tokens are never regenerated or text-reencoded. Tokenizer/template assets are pinned for scoring; original text rendering is not requalified. Identical token/probability repetitions retain multiplicity; ambiguous request attribution limits per-engine conclusions. This stationary check does not qualify reloads, nonzero-LR updates or later learning stability."
    )
    capture.require(
        all(same_file(file_identity(path), pin) for path, pin in pins.items()),
        "Native scoring evidence changed while collecting",
    )
    unchanged(plan)
    for name, value in {
        **pair,
        "probes": probes,
        "scoped-tolerance": scoped,
        "sampling-evidence": semantics,
        "result": result,
    }.items():
        write_json(root / (name + ".json"), value)
    return result
