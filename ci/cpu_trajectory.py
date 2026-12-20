"""Portable batch transport for the two-token CPU exercise, independent of Ray."""

import hashlib
import json
import re

from cpu_harness import VERSION

SCHEMA = "cpu-trajectory/v1"
LIMIT = 131072


def encode(record):
    return json.dumps(
        record, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode("ascii")


def receipt_digest(response):
    return hashlib.sha256(encode(response)).hexdigest()


def pack(request, response, behavior):
    producer, (version, checkpoint, rows, commands) = request
    executor, trace, (task, attempt, lease) = response
    return encode({
        "schema": SCHEMA,
        "task": task,
        "attempt": attempt,
        "lease": lease,
        "rollout": producer,
        "executor": executor,
        "model": version,
        "checkpoint": checkpoint,
        "prompts": rows,
        "actions": commands,
        "behavior": behavior,
        "receipt": trace,
    })


def consume(policy, payload, producer, executor, ticket, expected_receipt):
    """Use external authority for identity and leases, never rewards on the wire."""
    if type(payload) is not bytes or not 0 < len(payload) <= LIMIT:
        return "invalid"
    try:
        item = json.loads(payload.decode("ascii"))
        if not isinstance(item, dict) or item["schema"] != SCHEMA:
            return "invalid"
        if item["rollout"] != producer or item["executor"] != executor:
            return "retired"
        if type(item["attempt"]) is not int or (
            item["task"], item["attempt"], item["lease"]
        ) != ticket:
            return "wrong_attempt"
        version, checkpoint = item["model"], item["checkpoint"]
        trace = item["receipt"]
        if (type(version) is not int or version < 1
                or not re.fullmatch("[a-f0-9]{64}", checkpoint)
                or not isinstance(trace, list) or len(trace) != 4
                or trace[:3] != [VERSION, version, checkpoint]
                or type(trace[1]) is not int or not isinstance(trace[3], list)):
            return "invalid"
        rows, tokens = item["prompts"], item["actions"]
        if not isinstance(rows, list) or not isinstance(tokens, list):
            return "invalid"
        response = executor, trace, ticket
        if receipt_digest(response) != expected_receipt:
            return "invalid"
        batch = version, checkpoint, rows, tokens
        # Exact round-trip rejects extra fields, duplicate keys and noncanonical data.
        behavior = item["behavior"]
        if not isinstance(behavior, dict) or set(behavior) != {
            "schema", "version", "checkpoint", "token_logp"
        }:
            return "invalid_behavior"
        if payload != pack((producer, batch), response, behavior):
            return "invalid"
    except (KeyError, ValueError, TypeError, RecursionError):
        return "invalid"
    # Revalidate ordered training rows, tool math and on-policy log probabilities.
    return policy.update(batch, trace, behavior)
