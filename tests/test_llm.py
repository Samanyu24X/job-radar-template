"""LLM backends, the billing guard, and batched screening.

No test here runs the `claude` binary: `ClaudeCliBackend._parse` is fed recorded
`subprocess.CompletedProcess` objects, and `build_args` is asserted directly. The argv and
the billing guard are the two things worth pinning down hardest, because getting either
wrong costs real money quietly.
"""

from __future__ import annotations

import json
import subprocess

import pytest
from pydantic import ValidationError

from jobradar.config import Settings, load_prompt
from jobradar.llm import BackendUnavailable, LLMError, get_backend
from jobradar.llm.claude_cli import API_BILLING_ENV_VARS, ClaudeCliBackend
from jobradar.screen import (
    SCORE_FIELDS,
    ScreenResult,
    _parse_batch,
    build_batch_prompt,
    build_system_prompt,
    chunk,
    render_job,
    screen_jobs,
    screen_schema,
)
from jobradar.state import State


def _completed(
    payload: dict, *, returncode: int = 0, stderr: str = "",
) -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(
        args=["claude"], returncode=returncode, stdout=json.dumps(payload), stderr=stderr,
    )


#: A result envelope shaped like `claude -p --output-format json` returns.
def _envelope(structured=None, **over) -> dict:
    payload = {
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "result": "done",
        "session_id": "abc-123",
        "duration_ms": 4200,
        "num_turns": 1,
        "total_cost_usd": 0.0231,
        "model": "claude-haiku-5-5",
        "usage": {
            "input_tokens": 9000,
            "output_tokens": 1200,
            "cache_read_input_tokens": 7000,
            "cache_creation_input_tokens": 0,
        },
    }
    if structured is not None:
        payload["structured_output"] = structured
    payload.update(over)
    return payload


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    """Start every test with no billing credentials in the environment."""
    for var in API_BILLING_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.delenv("CLAUDE_CODE_SIMPLE", raising=False)
    monkeypatch.delenv("CLAUDE_CODE_OAUTH_TOKEN", raising=False)


class TestApiKeyGuard:
    """The guard that stops a stray key silently switching to metered billing.

    Claude Code's credential precedence puts ANTHROPIC_API_KEY above both
    CLAUDE_CODE_OAUTH_TOKEN and subscription OAuth, and in `-p` mode it is used whenever
    present, with no prompt. So this has to be an error, not a warning.
    """

    def test_api_key_blocks_the_cli_backend(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-whatever")
        with pytest.raises(BackendUnavailable) as exc:
            ClaudeCliBackend().preflight()
        message = str(exc.value)
        assert "ANTHROPIC_API_KEY" in message
        assert "billed" in message
        assert "unset" in message.lower()

    def test_auth_token_also_blocks(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "tok")
        with pytest.raises(BackendUnavailable):
            ClaudeCliBackend().preflight()

    def test_guard_runs_on_every_call_not_just_preflight(self, monkeypatch):
        """A key exported mid-run must not slip through."""
        backend = ClaudeCliBackend()
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-whatever")
        with pytest.raises(BackendUnavailable):
            backend.complete(system_prompt="s", user_prompt="u")

    def test_explicit_override_is_respected(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-whatever")
        backend = ClaudeCliBackend(allow_api_key_env=True)
        backend.check_no_api_billing_env()  # does not raise

    def test_no_key_means_no_complaint(self):
        ClaudeCliBackend().check_no_api_billing_env()

    def test_bare_mode_env_is_rejected(self, monkeypatch):
        """CLAUDE_CODE_SIMPLE means bare mode, which never reads subscription credentials."""
        monkeypatch.setenv("CLAUDE_CODE_SIMPLE", "1")
        monkeypatch.setattr(
            ClaudeCliBackend, "resolved_command", lambda self: "/usr/local/bin/claude"
        )
        with pytest.raises(BackendUnavailable) as exc:
            ClaudeCliBackend().preflight()
        assert "bare" in str(exc.value).lower()

    def test_missing_binary_explains_how_to_install(self, monkeypatch):
        monkeypatch.setattr(ClaudeCliBackend, "resolved_command", lambda self: None)
        with pytest.raises(BackendUnavailable) as exc:
            ClaudeCliBackend().preflight()
        message = str(exc.value)
        assert "PATH" in message
        assert "npm install -g @anthropic-ai/claude-code" in message


class TestArgv:
    """What actually gets executed."""

    def _args(self, tmp_path, **kwargs):
        sys_file = tmp_path / "system.txt"
        sys_file.write_text("system")
        schema_file = tmp_path / "schema.json"
        schema_file.write_text('{"type":"object"}')
        backend = ClaudeCliBackend(**kwargs.pop("backend_kwargs", {}))
        return backend.build_args(
            system_prompt_file=sys_file,
            schema_file=schema_file,
            model=kwargs.get("model", "claude-haiku-5-5"),
            max_budget_usd=kwargs.get("max_budget_usd"),
        )

    def test_never_passes_bare(self, tmp_path):
        """--bare doesn't read subscription credentials at all. It must never appear."""
        assert "--bare" not in self._args(tmp_path)

    def test_uses_print_mode_and_json_output(self, tmp_path):
        args = self._args(tmp_path)
        assert "-p" in args
        assert args[args.index("--output-format") + 1] == "json"

    def test_replaces_the_system_prompt(self, tmp_path):
        """--system-prompt-file replaces; --append-system-prompt would keep Claude Code's
        own large coding prompt as overhead on every call."""
        args = self._args(tmp_path)
        assert "--system-prompt-file" in args
        assert "--append-system-prompt" not in args
        assert "--append-system-prompt-file" not in args

    def test_disables_all_tools(self, tmp_path):
        """--tools "" removes the built-ins; --allowedTools would only pre-approve them."""
        args = self._args(tmp_path)
        assert args[args.index("--tools") + 1] == ""
        assert "--allowedTools" not in args
        assert "--allowed-tools" not in args

    def test_denies_mcp_tools_too(self, tmp_path):
        """--tools doesn't cover MCP tools, so they need denying separately."""
        args = self._args(tmp_path)
        assert args[args.index("--disallowed-tools") + 1] == "mcp__*"
        assert "--strict-mcp-config" in args

    def test_turn_limit_leaves_room_for_the_schema_turn(self, tmp_path):
        """--json-schema spends a second turn emitting validated JSON.

        At --max-turns 1 the run trips the limit and exits non-zero *while printing a
        complete, successful envelope* — which made failures intermittent, depending on
        how much the model happened to think.
        """
        args = self._args(tmp_path)
        assert int(args[args.index("--max-turns") + 1]) >= 2

    def test_turn_limit_cannot_be_set_below_two(self):
        assert ClaudeCliBackend(max_turns=1).max_turns == 2

    def test_unattended_permissions(self, tmp_path):
        args = self._args(tmp_path)
        assert args[args.index("--permission-mode") + 1] == "dontAsk"
        assert args[args.index("--permission-prompts") + 1] == "none"

    def test_schema_is_passed_inline(self, tmp_path):
        args = self._args(tmp_path)
        assert json.loads(args[args.index("--json-schema") + 1]) == {"type": "object"}

    def test_model_is_passed(self, tmp_path):
        args = self._args(tmp_path, model="claude-haiku-5-5")
        assert args[args.index("--model") + 1] == "claude-haiku-5-5"

    def test_budget_guard_is_passed(self, tmp_path):
        args = self._args(tmp_path, max_budget_usd=1.25)
        assert args[args.index("--max-budget-usd") + 1] == "1.25"

    def test_no_schema_means_no_flag(self, tmp_path):
        sys_file = tmp_path / "s.txt"
        sys_file.write_text("x")
        args = ClaudeCliBackend().build_args(
            system_prompt_file=sys_file, schema_file=None, model=None, max_budget_usd=None,
        )
        assert "--json-schema" not in args


class TestParsing:
    def test_parses_a_successful_envelope(self):
        payload = _envelope(structured={"results": []})
        result = ClaudeCliBackend()._parse(_completed(payload), model="claude-haiku-5-5")
        assert result.structured == {"results": []}
        assert result.cost_usd == pytest.approx(0.0231)
        assert result.input_tokens == 9000
        assert result.output_tokens == 1200
        assert result.cache_read_tokens == 7000
        assert result.total_tokens == 17200
        assert result.num_turns == 1
        assert result.duration_ms == 4200
        assert result.backend == "claude_cli"

    def test_subscription_cost_is_not_billed(self):
        """total_cost_usd from the CLI is a client-side estimate; the subscription pays."""
        result = ClaudeCliBackend()._parse(
            _completed(_envelope(structured={"results": []})), model="m",
        )
        assert result.cost_is_billed is False

    def test_missing_structured_output_is_reported_not_raised(self):
        """Documented: no `structured_output` field when nothing schema-valid came back."""
        result = ClaudeCliBackend()._parse(_completed(_envelope()), model="m")
        assert result.structured is None
        assert result.has_structured_output is False

    def test_is_error_raises(self):
        payload = _envelope(is_error=True, result="Credit balance too low")
        with pytest.raises(LLMError) as exc:
            ClaudeCliBackend()._parse(_completed(payload), model="m")
        assert "Credit balance too low" in str(exc.value)

    def test_nonzero_exit_with_usable_output_is_accepted(self):
        """`is_error` is authoritative; a bare non-zero exit is not.

        A run that stops at the turn limit still prints a complete, successful envelope.
        Failing on the exit code alone threw away perfectly good screening results.
        """
        result = ClaudeCliBackend()._parse(
            _completed(_envelope(structured={"results": []}), returncode=1), model="m",
        )
        assert result.structured == {"results": []}

    def test_nonzero_exit_with_nothing_usable_raises(self):
        payload = _envelope(result="", terminal_reason="error")
        payload.pop("structured_output", None)
        with pytest.raises(LLMError) as exc:
            ClaudeCliBackend()._parse(_completed(payload, returncode=1), model="m")
        assert "no usable output" in str(exc.value)

    def test_is_error_still_raises_even_on_exit_zero(self):
        payload = _envelope(structured={"results": []}, is_error=True, result="nope")
        with pytest.raises(LLMError):
            ClaudeCliBackend()._parse(_completed(payload, returncode=0), model="m")

    def test_empty_output_raises_with_stderr(self):
        proc = subprocess.CompletedProcess(
            args=["claude"], returncode=1, stdout="", stderr="Invalid API key",
        )
        with pytest.raises(LLMError) as exc:
            ClaudeCliBackend()._parse(proc, model="m")
        assert "Invalid API key" in str(exc.value)

    def test_non_json_output_raises_with_a_sample(self):
        proc = subprocess.CompletedProcess(
            args=["claude"], returncode=0, stdout="not json at all", stderr="",
        )
        with pytest.raises(LLMError) as exc:
            ClaudeCliBackend()._parse(proc, model="m")
        assert "isn't JSON" in str(exc.value)


class TestRegistry:
    def test_default_backend_is_the_cli(self, settings):
        assert settings.llm.backend == "claude_cli"
        assert get_backend(settings).name == "claude_cli"

    def test_unknown_backend_is_rejected(self, settings):
        with pytest.raises(BackendUnavailable):
            get_backend(settings, name="ollama")

    def test_config_rejects_an_unknown_backend(self):
        with pytest.raises(ValidationError):
            Settings.model_validate({
                "models": {"screen": "a", "deep": "b"},
                "email": {"to": "x@y.com", "from": "x@y.com"},
                "llm": {"backend": "openai"},
            })

class TestUsageSettings:
    def test_dollar_cap_is_gone_from_models(self, settings):
        """Replaced by a call-based usage cap; a dollar cap means nothing on a subscription."""
        assert not hasattr(settings.models, "max_monthly_usd")

    def test_usage_caps_exist_and_are_tunable(self, settings):
        usage = settings.llm.usage
        assert usage.max_calls_per_run > 0
        assert usage.max_calls_per_month > 0
        assert 1 <= usage.screen_batch_size <= 50

    def test_batch_size_is_in_the_requested_range(self, settings):
        assert 20 <= settings.llm.usage.screen_batch_size <= 25

    def test_bad_effort_is_rejected(self):
        with pytest.raises(ValidationError):
            Settings.model_validate({
                "models": {"screen": "a", "deep": "b"},
                "email": {"to": "x@y.com", "from": "x@y.com"},
                "llm": {"claude_cli": {"effort": "turbo"}},
            })


class TestUsageState:
    def test_calls_are_counted_per_month(self, tmp_path):
        state = State.load(tmp_path / "state.json")
        state.record_llm_call(estimated_usd=0.02, tokens=1000)
        state.record_llm_call(estimated_usd=0.03, tokens=2000)
        assert state.llm_calls_this_month() == 2
        assert state.llm_estimated_usd_this_month() == pytest.approx(0.05)
        assert state.llm_tokens_this_month() == 3000

    def test_usage_persists(self, tmp_path):
        path = tmp_path / "state.json"
        state = State.load(path)
        state.record_llm_call(estimated_usd=0.02, tokens=1000)
        state.save()
        assert State.load(path).llm_calls_this_month() == 1

    def test_remaining_respects_the_cap(self, tmp_path):
        state = State.load(tmp_path / "state.json")
        for _ in range(5):
            state.record_llm_call()
        assert state.llm_calls_remaining_this_month(400) == 395

    def test_a_failed_call_still_counts(self, tmp_path):
        """A call that reached the model consumed usage even if it returned nothing."""
        state = State.load(tmp_path / "state.json")
        state.record_llm_call()  # no cost, no tokens
        assert state.llm_calls_this_month() == 1


class TestPrompts:
    def test_system_prompt_embeds_profile_and_every_resume(self, profile, settings):
        prompt = build_system_prompt(profile, load_prompt("screen"), settings)
        assert "{{profile.md}}" not in prompt
        assert "{{resumes}}" not in prompt
        assert "MS Computer Science" in prompt
        assert "Document retrieval service" in prompt   # ai_ml-only project
        assert "Fleet Telemetry Dashboard" in prompt    # swe-only project

    def test_system_prompt_is_stable_across_calls(self, profile, settings):
        """Byte-identical prefix is what makes caching work — nothing per-run in here."""
        template = load_prompt("screen")
        assert build_system_prompt(profile, template, settings) == build_system_prompt(
            profile, template, settings
        )

    def test_job_rendering_includes_what_screening_needs(self, job_factory):
        job = job_factory(comp_min=150_000, comp_max=200_000)
        rendered = render_job(job)
        assert job.id in rendered
        assert job.company in rendered
        assert job.title in rendered
        assert "150,000" in rendered
        assert "date confidence" in rendered

    def test_long_descriptions_are_truncated_and_marked(self, job_factory):
        job = job_factory(description="x" * 20_000)
        rendered = render_job(job, description_limit=1000)
        assert "[description truncated]" in rendered
        assert len(rendered) < 3000

    def test_missing_description_is_called_out(self, job_factory):
        rendered = render_job(job_factory(description=""))
        assert "no description available" in rendered

    def test_batch_prompt_states_the_expected_count(self, job_factory):
        jobs = [job_factory(source_id=str(i), title=f"Role {i}") for i in range(5)]
        prompt = build_batch_prompt(jobs)
        assert "exactly 5 result" in prompt
        for job in jobs:
            assert job.id in prompt


class TestSchema:
    def test_schema_is_strict(self):
        schema = screen_schema(22, ["ai_ml", "swe"])
        item = schema["properties"]["results"]["items"]
        assert item["additionalProperties"] is False
        assert schema["additionalProperties"] is False
        for field in ("job_id", "scores", "recommended_resume", "one_line"):
            assert field in item["required"]

    def test_scores_are_bounded_zero_to_ten(self):
        props = screen_schema(22, ["ai_ml", "swe"])["properties"]["results"]["items"]["properties"]
        for field, spec in props["scores"]["properties"].items():
            assert spec["minimum"] == 0, field
            assert spec["maximum"] == 10, field

    def test_resume_choice_is_an_enum(self):
        props = screen_schema(22, ["ai_ml", "swe"])["properties"]["results"]["items"]["properties"]
        assert props["recommended_resume"]["enum"] == ["ai_ml", "swe"]

    def test_batch_size_bounds_the_array(self):
        assert screen_schema(22, ["ai_ml", "swe"])["properties"]["results"]["maxItems"] == 22


class TestBatching:
    def test_chunking(self, job_factory):
        jobs = [job_factory(source_id=str(i), title=f"R{i}") for i in range(50)]
        batches = chunk(jobs, 22)
        assert [len(b) for b in batches] == [22, 22, 6]

    def test_batching_is_what_keeps_call_count_sane(self, job_factory, settings):
        """150 jobs must cost a handful of calls, not 150."""
        jobs = [job_factory(source_id=str(i), title=f"R{i}") for i in range(150)]
        batches = chunk(jobs, settings.llm.usage.screen_batch_size)
        assert len(batches) <= settings.llm.usage.max_calls_per_run

    def test_zero_size_does_not_hang(self, job_factory):
        assert len(chunk([job_factory()], 0)) == 1


class FakeBackend:
    """Records calls and returns canned results."""

    name = "fake"

    def __init__(self, results):
        self._results = list(results)
        self.calls: list[dict] = []

    def complete(self, *, system_prompt, user_prompt, schema=None, model=None,
                 max_budget_usd=None):
        self.calls.append({"system": system_prompt, "user": user_prompt, "model": model})
        if not self._results:
            raise LLMError("no more canned results")
        out = self._results.pop(0)
        if isinstance(out, Exception):
            raise out
        return out

    def preflight(self):
        pass

    def describe(self):
        return self.name


def _result_for(jobs, **over):
    from jobradar.llm import LLMResult

    payload = {
        "results": [
            {
                "job_id": job.id,
                "disqualified": False,
                "disqualify_reason": None,
                "scores": dict.fromkeys(SCORE_FIELDS, 7),
                "recommended_resume": "ai_ml",
                "flags": ["ai_core"],
                "one_line": "Looks like a solid fit.",
            }
            for job in jobs
        ]
    }
    defaults = {
        "structured": payload, "cost_usd": 0.02, "cost_is_billed": False,
        "input_tokens": 9000, "output_tokens": 800, "cache_read_tokens": 7000,
        "duration_ms": 3000, "num_turns": 1, "backend": "fake",
    }
    defaults.update(over)
    return LLMResult(**defaults)


class TestScreenJobs:
    def test_screens_every_job_in_batches(self, settings, profile, job_factory, tmp_path):
        jobs = [job_factory(source_id=str(i), title=f"Role {i}") for i in range(30)]
        batches = chunk(jobs, settings.llm.usage.screen_batch_size)
        backend = FakeBackend([_result_for(b) for b in batches])
        state = State.load(tmp_path / "state.json")

        run = screen_jobs(
            jobs, settings=settings, profile=profile,
            prompt_template=load_prompt("screen"), backend=backend, state=state,
        )
        assert len(run.results) == 30
        assert run.calls_made == len(batches)
        assert run.jobs_missing_results == []

    def test_usage_is_recorded_in_state(self, settings, profile, job_factory, tmp_path):
        jobs = [job_factory(source_id=str(i), title=f"R{i}") for i in range(5)]
        backend = FakeBackend([_result_for(jobs)])
        state = State.load(tmp_path / "state.json")

        run = screen_jobs(
            jobs, settings=settings, profile=profile,
            prompt_template=load_prompt("screen"), backend=backend, state=state,
        )
        assert state.llm_calls_this_month() == 1
        assert state.llm_estimated_usd_this_month() == pytest.approx(0.02)
        assert run.total_tokens == 16800
        assert run.cache_read_tokens == 7000

    def test_usage_line_says_the_cost_is_not_billed(
        self, settings, profile, job_factory, tmp_path
    ):
        jobs = [job_factory(source_id="1")]
        run = screen_jobs(
            jobs, settings=settings, profile=profile,
            prompt_template=load_prompt("screen"),
            backend=FakeBackend([_result_for(jobs)]),
            state=State.load(tmp_path / "state.json"),
        )
        assert "not billed" in run.usage_line()

    def test_per_run_cap_stops_cleanly(self, settings, profile, job_factory, tmp_path):
        tight = settings.model_copy(deep=True)
        object.__setattr__(tight.llm.usage, "max_calls_per_run", 2)
        jobs = [job_factory(source_id=str(i), title=f"R{i}") for i in range(100)]
        batches = chunk(jobs, tight.llm.usage.screen_batch_size)
        backend = FakeBackend([_result_for(b) for b in batches])

        run = screen_jobs(
            jobs, settings=tight, profile=profile,
            prompt_template=load_prompt("screen"), backend=backend,
            state=State.load(tmp_path / "state.json"),
        )
        assert run.calls_made == 2
        assert run.stopped_early is not None
        assert "per-run" in run.stopped_early
        # Partial results are kept — a smaller digest beats no digest.
        assert run.results
        assert run.jobs_missing_results

    def test_monthly_cap_stops_before_calling(
        self, settings, profile, job_factory, tmp_path
    ):
        state = State.load(tmp_path / "state.json")
        for _ in range(settings.llm.usage.max_calls_per_month):
            state.record_llm_call()
        jobs = [job_factory(source_id=str(i), title=f"R{i}") for i in range(5)]
        backend = FakeBackend([_result_for(jobs)])

        run = screen_jobs(
            jobs, settings=settings, profile=profile,
            prompt_template=load_prompt("screen"), backend=backend, state=state,
        )
        assert run.calls_made == 0
        assert backend.calls == []
        assert "monthly" in run.stopped_early

    def test_a_failed_batch_is_retried_then_skipped(
        self, settings, profile, job_factory, tmp_path
    ):
        jobs = [job_factory(source_id=str(i), title=f"R{i}") for i in range(5)]
        backend = FakeBackend([LLMError("boom"), LLMError("boom again")])
        state = State.load(tmp_path / "state.json")

        run = screen_jobs(
            jobs, settings=settings, profile=profile,
            prompt_template=load_prompt("screen"), backend=backend, state=state,
        )
        assert run.batches_failed == 1
        assert run.results == {}
        # Both attempts consumed usage.
        assert state.llm_calls_this_month() == 2

    def test_missing_structured_output_is_retried(
        self, settings, profile, job_factory, tmp_path
    ):
        jobs = [job_factory(source_id=str(i), title=f"R{i}") for i in range(3)]
        backend = FakeBackend([
            _result_for(jobs, structured=None),
            _result_for(jobs),
        ])
        run = screen_jobs(
            jobs, settings=settings, profile=profile,
            prompt_template=load_prompt("screen"), backend=backend,
            state=State.load(tmp_path / "state.json"),
        )
        assert len(run.results) == 3
        assert run.calls_made == 2

    def test_same_system_prompt_on_every_call(
        self, settings, profile, job_factory, tmp_path
    ):
        """If this drifts, the cache never hits and every batch pays full price."""
        jobs = [job_factory(source_id=str(i), title=f"R{i}") for i in range(40)]
        batches = chunk(jobs, settings.llm.usage.screen_batch_size)
        backend = FakeBackend([_result_for(b) for b in batches])
        screen_jobs(
            jobs, settings=settings, profile=profile,
            prompt_template=load_prompt("screen"), backend=backend,
            state=State.load(tmp_path / "state.json"),
        )
        prompts = {call["system"] for call in backend.calls}
        assert len(prompts) == 1

    def test_empty_input_makes_no_calls(self, settings, profile, tmp_path):
        backend = FakeBackend([])
        run = screen_jobs(
            [], settings=settings, profile=profile,
            prompt_template=load_prompt("screen"), backend=backend,
            state=State.load(tmp_path / "state.json"),
        )
        assert run.calls_made == 0
        assert backend.calls == []


class TestParseBatch:
    def test_results_are_keyed_by_job_id(self, job_factory):
        jobs = [job_factory(source_id=str(i), title=f"R{i}") for i in range(3)]
        parsed = _parse_batch(_result_for(jobs), jobs)
        assert set(parsed) == {j.id for j in jobs}
        assert all(isinstance(v, ScreenResult) for v in parsed.values())

    def test_unknown_job_ids_are_dropped(self, job_factory):
        """Attaching a score to the wrong job is worse than dropping it."""
        jobs = [job_factory(source_id="1")]
        result = _result_for(jobs)
        result.structured["results"][0]["job_id"] = "not-a-real-id"
        assert _parse_batch(result, jobs) == {}

    def test_json_string_payload_is_handled(self, job_factory):
        jobs = [job_factory(source_id="1")]
        result = _result_for(jobs)
        result.structured = json.dumps(result.structured)
        assert len(_parse_batch(result, jobs)) == 1

    def test_garbage_payload_yields_nothing(self, job_factory):
        jobs = [job_factory(source_id="1")]
        result = _result_for(jobs)
        result.structured = "not json"
        assert _parse_batch(result, jobs) == {}

    def test_disqualification_is_captured(self, job_factory):
        jobs = [job_factory(source_id="1")]
        result = _result_for(jobs)
        result.structured["results"][0]["disqualified"] = True
        result.structured["results"][0]["disqualify_reason"] = "too_senior"
        parsed = _parse_batch(result, jobs)
        assert parsed[jobs[0].id].disqualified is True
        assert parsed[jobs[0].id].disqualify_reason == "too_senior"


class TestScreenCacheReuse:
    """The cache seen from `screen_jobs`: reuse must actually prevent LLM calls."""

    def test_second_run_makes_no_calls(self, settings, profile, job_factory, tmp_path):
        jobs = [job_factory(source_id=str(i), title=f"Role {i}") for i in range(5)]
        state = State.load(tmp_path / "state.json")
        template = load_prompt("screen")

        first = screen_jobs(
            jobs, settings=settings, profile=profile, prompt_template=template,
            backend=FakeBackend([_result_for(jobs)]), state=state,
        )
        assert first.calls_made == 1
        assert first.newly_screened == 5
        assert first.reused_from_cache == 0

        # A backend with no canned results: any call at all would raise.
        second = screen_jobs(
            jobs, settings=settings, profile=profile, prompt_template=template,
            backend=FakeBackend([]), state=state,
        )
        assert second.calls_made == 0
        assert second.reused_from_cache == 5
        assert len(second.results) == 5
        assert "reused from the screen cache" in second.usage_line()

    def test_cached_results_match_the_originals(
        self, settings, profile, job_factory, tmp_path
    ):
        jobs = [job_factory(source_id=str(i), title=f"Role {i}") for i in range(3)]
        state = State.load(tmp_path / "state.json")
        template = load_prompt("screen")
        first = screen_jobs(
            jobs, settings=settings, profile=profile, prompt_template=template,
            backend=FakeBackend([_result_for(jobs)]), state=state,
        )
        second = screen_jobs(
            jobs, settings=settings, profile=profile, prompt_template=template,
            backend=FakeBackend([]), state=state,
        )
        for job in jobs:
            a, b = first.results[job.id], second.results[job.id]
            assert (a.scores, a.recommended_resume, a.one_line) == (
                b.scores, b.recommended_resume, b.one_line
            )

    def test_only_new_jobs_are_screened(self, settings, profile, job_factory, tmp_path):
        """The steady-state case: yesterday's jobs plus a couple of new ones."""
        old = [job_factory(source_id=str(i), title=f"Old {i}") for i in range(20)]
        state = State.load(tmp_path / "state.json")
        template = load_prompt("screen")
        screen_jobs(
            old, settings=settings, profile=profile, prompt_template=template,
            backend=FakeBackend([_result_for(old)]), state=state,
        )

        fresh = [job_factory(source_id=f"n{i}", title=f"New {i}") for i in range(2)]
        backend = FakeBackend([_result_for(fresh)])
        run = screen_jobs(
            old + fresh, settings=settings, profile=profile, prompt_template=template,
            backend=backend, state=state,
        )
        assert run.calls_made == 1
        assert run.reused_from_cache == 20
        assert run.newly_screened == 2
        assert len(run.results) == 22
        # Only the two new jobs were in the prompt.
        prompt = backend.calls[0]["user"]
        assert all(j.id in prompt for j in fresh)
        assert not any(j.id in prompt for j in old)

    def test_an_edited_posting_is_rescreened(
        self, settings, profile, job_factory, tmp_path
    ):
        state = State.load(tmp_path / "state.json")
        template = load_prompt("screen")
        original = [job_factory(source_id="1", description="first wording " * 40)]
        screen_jobs(
            original, settings=settings, profile=profile, prompt_template=template,
            backend=FakeBackend([_result_for(original)]), state=state,
        )
        edited = [job_factory(source_id="1", description="rewritten entirely " * 40)]
        run = screen_jobs(
            edited, settings=settings, profile=profile, prompt_template=template,
            backend=FakeBackend([_result_for(edited)]), state=state,
        )
        assert run.calls_made == 1
        assert run.reused_from_cache == 0

    def test_version_bump_rescreens_everything(
        self, settings, profile, job_factory, tmp_path
    ):
        jobs = [job_factory(source_id=str(i), title=f"R{i}") for i in range(4)]
        state = State.load(tmp_path / "state.json")
        template = load_prompt("screen")
        screen_jobs(
            jobs, settings=settings, profile=profile, prompt_template=template,
            backend=FakeBackend([_result_for(jobs)]), state=state,
        )
        bumped = settings.model_copy(deep=True)
        object.__setattr__(bumped.llm, "screen_version", settings.llm.screen_version + 1)
        run = screen_jobs(
            jobs, settings=bumped, profile=profile, prompt_template=template,
            backend=FakeBackend([_result_for(jobs)]), state=state,
        )
        assert run.calls_made == 1
        assert run.reused_from_cache == 0

    def test_a_full_cache_hit_costs_no_usage(
        self, settings, profile, job_factory, tmp_path
    ):
        jobs = [job_factory(source_id=str(i), title=f"R{i}") for i in range(5)]
        state = State.load(tmp_path / "state.json")
        template = load_prompt("screen")
        screen_jobs(
            jobs, settings=settings, profile=profile, prompt_template=template,
            backend=FakeBackend([_result_for(jobs)]), state=state,
        )
        before = state.llm_calls_this_month()
        screen_jobs(
            jobs, settings=settings, profile=profile, prompt_template=template,
            backend=FakeBackend([]), state=state,
        )
        assert state.llm_calls_this_month() == before


class TestDryRunPersistsPaidWork:
    """A dry run must keep what it paid for, while still consuming no jobs.

    The first full local run spent 7 screening calls and then discarded every result,
    because state was only saved on send or --persist. Two separate costs were lost: the
    screen cache (which is what makes the next day cheap) and the usage counters (which
    were already consumed, so not saving them under-counts the month and lets the budget
    overspend).
    """

    def test_cache_and_usage_survive_without_marking_jobs(
        self, settings, profile, job_factory, tmp_path
    ):
        from jobradar.models import Status

        path = tmp_path / "state.json"
        state = State.load(path)
        jobs = [job_factory(source_id=str(i), title=f"Role {i}") for i in range(4)]

        run = screen_jobs(
            jobs, settings=settings, profile=profile,
            prompt_template=load_prompt("screen"),
            backend=FakeBackend([_result_for(jobs)]), state=state,
        )
        assert run.calls_made == 1

        # What a dry run now does: record that the jobs exist, save, mark nothing.
        state.record_seen(jobs)
        state.save()

        reloaded = State.load(path)
        assert len(reloaded.screen_cache) == 4, "screen cache must survive a dry run"
        assert reloaded.llm_calls_this_month() == 1, "usage must survive a dry run"
        # And nothing was consumed.
        assert all(reloaded.is_eligible(j) for j in jobs)
        assert all(
            reloaded.get(j.id).status == Status.NEW for j in jobs
        )

    def test_a_second_dry_run_reuses_the_cache(
        self, settings, profile, job_factory, tmp_path
    ):
        """The point of persisting: tomorrow's run costs nothing for today's jobs."""
        path = tmp_path / "state.json"
        jobs = [job_factory(source_id=str(i), title=f"Role {i}") for i in range(4)]

        state = State.load(path)
        screen_jobs(
            jobs, settings=settings, profile=profile,
            prompt_template=load_prompt("screen"),
            backend=FakeBackend([_result_for(jobs)]), state=state,
        )
        state.record_seen(jobs)
        state.save()

        later = State.load(path)
        run = screen_jobs(
            jobs, settings=settings, profile=profile,
            prompt_template=load_prompt("screen"),
            backend=FakeBackend([]), state=later,
        )
        assert run.calls_made == 0
        assert run.reused_from_cache == 4
