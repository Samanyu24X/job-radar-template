"""`--json` has to put the payload, and nothing else, on stdout.

`run --json` is documented in the README as machine-readable, but it printed two
progress lines before the array and the whole filter funnel after it, so `json.load`
on the raw output failed. `deep --json` did the same around its payload.

The fix points `sys.stdout` at stderr for the duration of a `--json` command and keeps
the real stream aside for the payload, so the test that matters is simply: does stdout
parse on its own?
"""

from __future__ import annotations

import json

import click
import pytest
from click.testing import CliRunner

from jobradar import cli


@pytest.fixture
def runner():
    return CliRunner()


@pytest.fixture
def app():
    """A stand-in with the same shape as the real commands: chatter, payload, chatter.

    Built here rather than invoking `run` so the test needs no network, no config and
    no fixtures — it is the stdout contract under test, not the pipeline.
    """

    @click.command()
    @click.option("--json", "as_json", is_flag=True)
    @cli._json_aware
    def app(as_json: bool) -> None:
        click.echo("Fetching from: boards, simplify…")
        if as_json:
            cli._emit_payload(json.dumps([{"id": "abc", "company": "Example"}]))
        else:
            click.echo("Example — Software Engineer")
        click.echo("FUNNEL")
        click.echo("  fetched... 9410")

    return app


class TestJsonGoesToStdoutAlone:
    def test_stdout_parses_as_json_with_nothing_else_in_it(self, runner, app):
        result = runner.invoke(app, ["--json"], catch_exceptions=False)

        assert result.exit_code == 0
        # The assertion that would have caught the bug.
        assert json.loads(result.stdout) == [{"id": "abc", "company": "Example"}]

    def test_the_human_output_still_happens_on_stderr(self, runner, app):
        result = runner.invoke(app, ["--json"], catch_exceptions=False)

        assert "Fetching from" in result.stderr
        assert "FUNNEL" in result.stderr
        # Chatter must not be on stdout even though it was still printed.
        assert "FUNNEL" not in result.stdout

    def test_without_json_everything_stays_on_stdout(self, runner, app):
        """The redirect must not leak into ordinary runs, which people read."""
        result = runner.invoke(app, [], catch_exceptions=False)

        assert "Fetching from" in result.stdout
        assert "FUNNEL" in result.stdout
        assert "Example — Software Engineer" in result.stdout

    def test_stdout_is_restored_afterwards(self, runner, app):
        """A command that redirected stdout must put it back, or it poisons the process."""
        import sys

        before = sys.stdout
        runner.invoke(app, ["--json"], catch_exceptions=False)
        assert sys.stdout is before
        assert cli._PAYLOAD_OUT is None


class TestTheRealCommandsAreWired:
    """The helper above proves the mechanism; this proves it is actually attached.

    Without these, someone could remove `@_json_aware` from `run` and every test here
    would still pass.
    """

    @pytest.mark.parametrize("name", ["run", "deep"])
    def test_a_command_with_a_json_flag_reserves_stdout(self, name):
        command = cli.main.commands[name]
        flags = {opt for param in command.params for opt in param.opts}
        assert "--json" in flags, f"{name} no longer has a --json flag"
        assert hasattr(command.callback, "__wrapped__"), (
            f"`{name}` takes --json but is not wrapped in @_json_aware, so its payload "
            f"would land on stdout mixed with progress output"
        )
