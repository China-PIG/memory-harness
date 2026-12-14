"""Bounded regeneration of invalid final outputs; never repair partial JSON or use CoT."""

from copy import deepcopy

from ._http import MaaSRateLimitExhausted


VERSION = "validated-final-output-v1"


def retry_policy(values=None):
    values = {} if values is None else values
    if not isinstance(values, dict) or set(values) - {"attempts", "max_tokens"}:
        raise ValueError("output_retry supports attempts and max_tokens only")
    policy = dict(attempts=1, max_tokens=32768)
    policy.update(values)
    if type(policy["attempts"]) is not int or not 1 <= policy["attempts"] <= 3:
        raise ValueError("output_retry.attempts must be 1..3")
    if type(policy["max_tokens"]) is not int or policy["max_tokens"] < 1:
        raise ValueError("output_retry.max_tokens must be positive")
    return policy


class OutputValidationError(ValueError):
    def __init__(self, error, attempts, raw):
        super().__init__(str(error))
        self.attempts, self.raw = attempts, raw
        self.failure_type = attempts[-1]["failure_type"]


def validated_completion(model, messages, validate, *, validation_feedback=None, policy_override=None, retain_raw=False):
    """Retry format/empty/truncation failures only, recording every actual call.

    Calls use the same evidence and validator. By default requests are identical;
    an opt-in callback can append bounded validation feedback after invalid output.
    A retry can double the output limit up
    to an explicit ceiling, but cannot change a task label, rubric or evidence.
    HTTP/authentication/network failures remain errors, not format regenerations.
    """
    policy = retry_policy(policy_override if policy_override is not None else getattr(model, "output_retry", None))
    base = model.config.max_tokens
    if policy["attempts"] > 1 and policy["max_tokens"] < base:
        raise ValueError("Retry ceiling cannot be smaller than the initial output budget")
    attempts, raw = [], None
    current_messages = deepcopy(messages)
    for index in range(policy["attempts"]):
        offset = len(model.calls)
        limit = min(policy["max_tokens"], base * 2 ** index) if index else base
        error = None
        failure_type = "invalid_output"
        raw = None
        received = False
        try:
            options = dict(max_tokens=limit) if index else {}
            raw = model.complete(deepcopy(current_messages), **options)
            received = True
            latest = model.calls[-1] if len(model.calls) > offset else {}
            if latest.get("finish_reason") == "length":
                raise ValueError("Final output was truncated at the output-token limit")
            value = validate(raw)
        except MaaSRateLimitExhausted:
            raise
        except Exception as exc:
            error = exc
        latest = model.calls[-1] if len(model.calls) > offset else {}
        if error is None:
            attempts.append(dict(attempt=index + 1, status="validated", max_tokens=limit,
                                 finish_reason=latest.get("finish_reason")))
            if retain_raw:
                attempts[-1]["raw_response"] = raw
            return value, raw, attempts
        if latest.get("finish_reason") == "length":
            failure_type = "output_truncated"
        elif "Model returned empty content" in str(error):
            failure_type = "empty_content"
        elif not received:
            failure_type = "request_error"
        attempts.append(dict(attempt=index + 1, status="error", failure_type=failure_type,
            error=f"{type(error).__name__}: {error}", max_tokens=limit,
            finish_reason=latest.get("finish_reason"), output_tokens=latest.get("output_tokens")))
        if retain_raw:
            attempts[-1]["raw_response"] = raw
        if failure_type == "request_error":
            break
        if (validation_feedback is not None and failure_type == "invalid_output"
                and index + 1 < policy["attempts"]):
            # Keep the original evidence and rubric. Do not feed truncated responses
            # or model-written evidence back as authoritative source text.
            feedback = validation_feedback(error)
            if not isinstance(feedback, str) or not feedback.strip() or len(feedback) > 1600:
                raise ValueError("Validation feedback must be nonempty and at most 1600 characters")
            current_messages = [*deepcopy(messages), dict(role="user", content=feedback)]
            attempts[-1]["validation_feedback"] = feedback
    raise OutputValidationError(error, attempts, raw)
