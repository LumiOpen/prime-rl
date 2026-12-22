"""Join captured text rollouts to their original stationary sampling receipts."""

import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from prime_rl.utils.parity_capture import require
from prime_rl.utils.rl_observation import (
    consistency_partitions,
    digest,
    file_identity,
    read_journals,
    sample_identity,
    verify_terminal_consistency,
)


def read_json(path):
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, f"Duplicate JSON key {key} in {path}")
            result[key] = value
        return result

    return json.loads(Path(path).read_text(), object_pairs_hook=pairs)


def checkpoint_identity(manifest):
    """Ignore location while retaining every checkpoint member's byte identity."""
    files = {name: {key: member[key] for key in ("sha256", "bytes")} for name, member in manifest["files"].items()}
    require(files and "config.json" in files, "Checkpoint manifest is empty or lacks its configuration")
    identity = digest(files)
    require(manifest.get("content_sha256", identity) == identity, "Checkpoint content manifest is inconsistent")
    return identity


def same_file(actual, expected):
    return all(actual[key] == expected[key] for key in ("sha256", "bytes"))


def trace_sample(raw):
    """Use native graph conversion only after rejecting its missing-logprob fallback."""
    from verifiers.v1.task import WireTaskData

    from prime_rl.orchestrator.trajectories import trace_to_samples
    from prime_rl.orchestrator.types import Rollout

    nodes = raw["nodes"]
    require(
        nodes and sum(node["sampled"] for node in nodes) == 1, "Scoring currently supports single-turn text rollouts"
    )
    for node in nodes:
        tokens, mask, logprobs = node["token_ids"], node["mask"], node["logprobs"]
        require(len(tokens) == len(mask), "Captured token/mask lengths differ")
        require(all(type(token) is int and token >= 0 for token in tokens), "Invalid captured token ID")
        require(all(type(selected) is bool for selected in mask), "Captured masks must be booleans")
        require(node["sampled"] or not any(mask), "Context-only nodes cannot contain sampled-token masks")
        require(len(logprobs) == sum(mask), "Missing or extra sampled probabilities; never replace them with zero")
        require(
            all(type(lp) in (int, float) and math.isfinite(lp) and lp <= 0 for lp in logprobs),
            "Invalid sampled log probability",
        )
        require(
            not any(node.get(key) for key in ("multi_modal_data", "routed_experts", "kept_tokens")),
            "Text-only full-vocabulary scoring does not support multimodal/routed/restricted samples",
        )
    trace = Rollout[WireTaskData].model_validate(raw)
    samples = trace_to_samples(trace)
    require(len(samples) == 1 and len(trace.branches) == 1, "Require one captured branch per rollout")
    sample = samples[0]
    require(sample.mask and not sample.mask[0] and any(sample.mask), "Require an unscored prompt before sampled tokens")
    first = sample.mask.index(True)
    require(all(sample.mask[first:]), "Initial scoring supports a contiguous sampled suffix")
    return sample


def captured_groups(inputs, events):
    """Keep the complete authored population, irrespective of reward/filter outcomes."""
    plan = inputs["plan"]["groups"]
    config = inputs["effective_config"]
    envs = {env["name"]: env for env in config["train"]["env"]}
    opened, arrivals, finished = {}, defaultdict(list), {}
    ids = set()
    for event in events:
        kind = event["kind"]
        if kind == "group_opened":
            key = event["group_id"]
            index = event["cohort_index"]
            require(
                key not in opened and type(index) is int and 0 <= index < len(plan), "Duplicate/unplanned cohort group"
            )
            require(
                {k: event[k] for k in ("env_name", "task_idx")} == plan[index],
                "Captured group differs from the authored task",
            )
            expected = envs[event["env_name"]].get("group_size") or config["group_size"]
            require(
                type(event["expected_rollouts"]) is int and event["expected_rollouts"] == expected,
                "Captured group size differs from its native configuration",
            )
            opened[key] = event
        elif kind in ("arrival", "group_finalized"):
            key = event["group_id"]
            require(
                key in opened and all(event[k] == opened[key][k] for k in ("env_name", "task_idx")),
                "Captured arrival/finalization changed its task",
            )
            if kind == "arrival":
                require(event["trace"]["id"] not in ids, "Duplicate captured rollout")
                ids.add(event["trace"]["id"])
                arrivals[key].append(event["trace"])
            else:
                require(key not in finished, "Duplicate group finalization")
                finished[key] = event
        elif kind == "unconsumed_arrival":
            raise ValueError("Captured cohort has unconsumed arrivals; retain this incomplete attempt")
    require(len(opened) == len(finished) == len(plan), "Capture omits authored groups; no partial population can pass")
    require(
        {row["cohort_index"] for row in opened.values()} == set(range(len(plan))), "Duplicate/missing cohort occurrence"
    )
    result = []
    for key, group in sorted(opened.items(), key=lambda item: item[1]["cohort_index"]):
        rows = arrivals[key]
        require(len(rows) == group["expected_rollouts"], "Captured group is incomplete")
        final_ids = [item["trace"]["id"] for item in finished[key]["rollouts"]]
        require(
            Counter(final_ids) == Counter(row["id"] for row in rows), "Finalized group differs from actual arrivals"
        )
        finals = {item["trace"]["id"]: item["trace"] for item in finished[key]["rollouts"]}
        cases = []
        for raw in rows:
            require(raw["task"]["data"]["idx"] == group["task_idx"], "Captured trace belongs to another authored task")
            sample = trace_sample(raw)
            final = trace_sample(finals[raw["id"]])
            require(
                (sample.token_ids, sample.mask, sample.logprobs) == (final.token_ids, final.mask, final.logprobs),
                "Finalization changed captured tokens, masks or probabilities",
            )
            require(
                len(sample.token_ids) <= inputs["effective_config"]["seq_len"],
                "Captured sample exceeds authored context; do not truncate it",
            )
            case = {
                "case_id": raw["id"],
                "group_id": key,
                "cohort_index": group["cohort_index"],
                "env_name": group["env_name"],
                "task_idx": group["task_idx"],
                "token_ids": sample.token_ids,
                "loss_mask": sample.mask,
                "sampling_logprobs": sample.logprobs,
                "calls": raw.get("calls", []),
                "trace_sha256": digest(raw),
            }
            case["sample"] = sample_identity(sample.token_ids, sample.mask, sample.logprobs)
            cases.append(case)
        result.append({**group, "cases": cases})
    return result


def stationary_requests(rows, parent):
    """Validate existing native closure/load intervals, without inventing A/B phases."""
    from prime_rl.utils.native_bf16 import validate_profile, validate_sampler_bindings
    from prime_rl.utils.native_bf16_completion import validate_functions, validate_provider
    from prime_rl.utils.parity_blas import validate_sampler_linear_controls, validate_state

    partitions = consistency_partitions(rows)
    require(partitions, "No native sampler engine evidence")
    requests, engines = defaultdict(list), {}
    for engine, records in partitions.items():
        terminal = verify_terminal_consistency(records)
        require(
            terminal["generations"] == [0], "Capture changed policy generation; use a separately scoped scoring attempt"
        )
        by_receipt = {row["receipt"]: row for row in records}
        initial = by_receipt[terminal["initial_receipt"]]
        native = initial["payload"].get("native_bf16")
        require(
            native and initial["payload"].get("native_bf16_initial_cache_reset") is True,
            "Sampler lacks native BF16 load/cache evidence",
        )
        require(len(native) == 1, "Initial scoring supports TP1 sampler replicas")
        physical = [row for row in records if row["event"].startswith("native_bf16_sampler_")]
        physical.sort(key=lambda row: row["sequence"])
        require(
            [row["event"] for row in physical] == ["native_bf16_sampler_loaded", "native_bf16_sampler_closed"],
            "Stationary native sampler load/closure is incomplete",
        )
        require(all(row["payload"]["state"] == native[0] for row in physical), "Sampler native controls changed")
        state = native[0]["process"]
        require(
            state["load"]["generation"] == 0 and state["load"]["owner"] == engine and state["load"]["complete"] is True,
            "Sampler native state does not bind its stationary engine",
        )
        require(state["recipe_sha256"] == digest(state["recipe"]), "Sampler native recipe digest differs")
        validate_profile(state["recipe"], "sampler", state["runtime"])
        validate_state(state["blas"], role="sampler", rank=0, load=state["load"])
        attention = native[0]["attention"]
        validate_provider(attention["provider"], state["recipe"])
        validate_functions({key: attention[key] for key in ("dense", "varlen")}, state["recipe"])
        validate_sampler_linear_controls(attention["linear_controls"])
        require(
            attention["layers"] == attention["model_config"]["num_hidden_layers"]
            and attention["linear_controls"]["checked_projection_modules"] == attention["layers"] * 7,
            "Sampler layer/projection coverage differs",
        )
        require(
            len({(row["host"], row["pid"]) for row in physical}) == 1
            and physical[0]["pid"] == state["pid"] == state["load"]["pid"],
            "Sampler native owner changed",
        )
        calls = physical[-1]["payload"]["calls"]
        require(
            set(calls) == {str(i) for i in range(native[0]["attention"]["layers"])}
            and all(call["tokens"] > 0 and call["dense"] + call["varlen"] > 0 for call in calls.values()),
            "Sampler lacks all-layer attention evidence",
        )
        closure = by_receipt[terminal["terminal_closure_receipt"]]["payload"]["native_bf16"]
        require(
            len(closure) == 1 and closure[0]["state"] == native[0] and closure[0]["receipt"] == physical[-1]["receipt"],
            "Sampler API closure does not bind its native closure",
        )
        native_starts = {
            row["payload"]["ordinary_start_receipt"]: row
            for row in records
            if row["event"] == "native_bf16_request_started"
        }
        native_ends = [row for row in records if row["event"] == "native_bf16_request_completed"]
        require(
            len(native_starts) == len(native_ends) == terminal["completed_requests"],
            "Sampler native request coverage is incomplete",
        )
        engines[engine] = {"terminal": terminal, "initial": initial, "native": native}
        for row in records:
            if row["event"] != "request_completed":
                continue
            payload = row["payload"]
            start = by_receipt[payload["start_receipt"]]
            require(start["event"] == "request_started", "Request completion has no matching start")
            require(
                payload["stable_worker_generations"] is True and len(payload["samples"]) == 1,
                "Capture has unstable/multiple-output request",
            )
            for worker in payload["workers"]:
                require(
                    checkpoint_identity(worker["checkpoint"]) == parent, "Sampler request used a different checkpoint"
                )
            observed = native_starts[start["receipt"]]
            ending = [item for item in native_ends if item["payload"]["native_start_receipt"] == observed["receipt"]]
            require(
                len(ending) == 1
                and {key: value for key, value in ending[0]["payload"].items() if key != "native_start_receipt"}
                == observed["payload"],
                "Sampler native request controls lack matching completion",
            )
            require(
                observed["payload"]["states"] == native and observed["payload"]["request_id"] == payload["request_id"],
                "Sampler request used different native controls",
            )
            validate_sampler_bindings(native, payload["workers"], recipe=state["recipe"], owner=engine, generation=0)
            require(
                start["sequence"] < observed["sequence"] < row["sequence"] < ending[0]["sequence"]
                and all(
                    (item["host"], item["pid"]) == (start["host"], start["pid"]) for item in (observed, row, ending[0])
                ),
                "Sampler request controls do not bracket its actual request",
            )
            sample = payload["samples"][0]
            requests[sample["sample_sha256"]].append({"engine_id": engine, "start": start, "end": row})
    return requests, engines


def load_capture(screen, observations):
    screen, observations = Path(screen).resolve(), Path(observations).resolve()
    paths = [
        screen / "inputs.json",
        screen / "result.json",
        screen / "events.jsonl",
        *sorted(observations.glob("*.jsonl")),
    ]
    pins = {str(path): file_identity(path) for path in paths}
    inputs, result = read_json(screen / "inputs.json"), read_json(screen / "result.json")
    require(result.get("cleanup_completed") is True, "Wait for native cohort cleanup before scoring retained data")
    event_path = screen / "events.jsonl"
    require(same_file(file_identity(event_path), result["events"]), "Captured cohort events changed")
    events = [json.loads(line) for line in event_path.read_text().splitlines()]
    groups = captured_groups(inputs, events)
    rows = read_journals(observations)
    requests, engines = stationary_requests(rows, checkpoint_identity(inputs["parent"]))
    source = inputs["source"]["files"]
    for engine in engines.values():
        state = engine["native"][0]
        require(
            state["process"]["source"]["source_sha256"] == source["src/prime_rl/utils/native_bf16.py"]["sha256"]
            and state["attention"]["adapter"]["source_sha256"]
            == source["src/prime_rl/inference/shared_fa2.py"]["sha256"],
            "Captured sampler source differs from the retained native inventory",
        )
    ambiguous = []
    multiplicity = {identity: len(candidates) for identity, candidates in requests.items()}
    for group in groups:
        for case in group["cases"]:
            candidates = requests.get(case["sample"]["sample_sha256"], [])
            require(candidates, "Captured rollout does not match an actual sampler token/probability receipt")
            # Identical repetitions remain separate cases. A multiset join preserves
            # their multiplicity; ambiguous replica attribution stays explicit.
            if multiplicity[case["sample"]["sample_sha256"]] > 1:
                ambiguous.append(case["case_id"])
            request = candidates.pop(0)
            start = request["start"]["payload"]
            if start.get("sampling_evidence"):
                require(
                    start["sampling_evidence"]["handler_sha256"]
                    == source["src/prime_rl/inference/vllm/serving_tokens.py"]["sha256"]
                    and start["sampling_evidence"]["capture_sha256"]
                    == source["src/prime_rl/utils/sampling_evidence.py"]["sha256"],
                    "Observed sampling handler differs from captured native source",
                )
            prefix = case["loss_mask"].index(True)
            require(
                start["prompt_token_ids"] == case["token_ids"][:prefix],
                "Sampler prompt differs from captured token prefix",
            )
            case["request"] = request
    require(not any(requests.values()), "Sampler contains requests absent from the captured population")
    require(
        pins == {str(path): file_identity(path) for path in paths}
        and set(observations.glob("*.jsonl")) == {path for path in paths if path.parent == observations},
        "Captured evidence changed while being read",
    )
    return {
        "inputs": inputs,
        "groups": groups,
        "engines": engines,
        "ambiguous_request_attribution": ambiguous,
        "files": pins,
    }
