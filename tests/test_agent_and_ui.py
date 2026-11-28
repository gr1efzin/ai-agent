import os
import stat
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from dotenv import dotenv_values
from textual.widgets import Button, Input, Label, Markdown, RadioSet, RichLog

import agent
from call_function import call_function
from ui import AgentTUI, ApiKeyScreen, DirectoryPickerScreen, PromptInput


def _make_completion(
    *,
    content: str | None = None,
    tool_calls: list | None = None,
    prompt_tokens: int = 10,
    completion_tokens: int = 5,
):
    message = SimpleNamespace(
        role="assistant",
        content=content,
        tool_calls=tool_calls,
    )
    usage = SimpleNamespace(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
    )
    return SimpleNamespace(
        usage=usage,
        choices=[SimpleNamespace(message=message)],
    )


def _make_tool_call(call_id: str, name: str, arguments: str):
    return SimpleNamespace(
        id=call_id,
        type="function",
        function=SimpleNamespace(name=name, arguments=arguments),
    )


class FakeCompletions:
    def __init__(self, responses: list) -> None:
        self._responses = list(responses)
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        next_item = self._responses.pop(0)
        if isinstance(next_item, Exception):
            raise next_item
        return next_item


class FakeClient:
    def __init__(self, responses: list) -> None:
        self.chat = SimpleNamespace(completions=FakeCompletions(responses))


class AgentCoreTests(unittest.TestCase):
    def test_resolve_api_key_priority_and_save(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ws_dir = tmp_path / "workspace"
            cwd_dir = tmp_path / "cwd"
            xdg_dir = tmp_path / "xdg"
            ws_dir.mkdir()
            cwd_dir.mkdir()
            xdg_dir.mkdir()

            with (
                patch.dict(os.environ, {"XDG_CONFIG_HOME": str(xdg_dir)}, clear=False),
                patch.object(Path, "cwd", return_value=cwd_dir),
            ):
                os.environ.pop("LLM_API_KEY", None)

                missing = agent.resolve_api_key(working_directory=ws_dir)
                self.assertFalse(missing.is_configured)
                self.assertEqual(missing.source, "missing")

                global_path = agent.save_api_key("sk-global-123456", target="global")
                self.assertEqual(global_path, xdg_dir / "ai-agent" / ".env")
                mode = stat.S_IMODE(global_path.stat().st_mode)
                self.assertEqual(mode, 0o600)
                self.assertEqual(dotenv_values(global_path)["LLM_API_KEY"], "sk-global-123456")

                from_global = agent.resolve_api_key(working_directory=ws_dir)
                self.assertEqual(from_global.api_key, "sk-global-123456")
                self.assertEqual(from_global.source, "global .env")

                ws_path = agent.save_api_key("sk-work-987654", target="workspace", working_directory=ws_dir)
                self.assertEqual(ws_path, ws_dir / ".env")
                self.assertEqual(stat.S_IMODE(ws_path.stat().st_mode), 0o600)

                from_ws = agent.resolve_api_key(working_directory=ws_dir)
                self.assertEqual(from_ws.api_key, "sk-work-987654")
                self.assertEqual(from_ws.source, "workspace .env")

                with patch.dict(os.environ, {"LLM_API_KEY": "sk-env-555555"}):
                    from_env = agent.resolve_api_key(working_directory=ws_dir)
                    self.assertEqual(from_env.api_key, "sk-env-555555")
                    self.assertEqual(from_env.source, "env")

                    from_session = agent.resolve_api_key(
                        working_directory=ws_dir,
                        session_api_key="sk-session-777777",
                    )
                    self.assertEqual(from_session.api_key, "sk-session-777777")
                    self.assertEqual(from_session.source, "session")

    def test_resolve_and_save_llm_config_base_url_and_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ws_dir = tmp_path / "workspace"
            xdg_dir = tmp_path / "xdg"
            ws_dir.mkdir()
            xdg_dir.mkdir()

            with patch.dict(os.environ, {"XDG_CONFIG_HOME": str(xdg_dir)}, clear=False):
                for key in ("LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL"):
                    os.environ.pop(key, None)

                defaults = agent.resolve_llm_config(working_directory=ws_dir)
                self.assertEqual(defaults.base_url, "https://openrouter.ai/api/v1")
                self.assertEqual(defaults.model, "openrouter/free")

                agent.save_llm_config(
                    "workspace",
                    working_directory=ws_dir,
                    api_key="sk-custom-1234",
                    base_url="http://localhost:11434/v1",
                    model="llama3.2",
                )
                ws_cfg = agent.resolve_llm_config(working_directory=ws_dir)
                self.assertEqual(ws_cfg.api_key, "sk-custom-1234")
                self.assertEqual(ws_cfg.base_url, "http://localhost:11434/v1")
                self.assertEqual(ws_cfg.model, "llama3.2")
                self.assertEqual(ws_cfg.base_url_source, "workspace .env")

                with patch.dict(
                    os.environ,
                    {"LLM_BASE_URL": "https://api.openai.com/v1", "LLM_MODEL": "gpt-4o-mini"},
                ):
                    env_cfg = agent.resolve_llm_config(working_directory=ws_dir)
                    self.assertEqual(env_cfg.base_url, "https://api.openai.com/v1")
                    self.assertEqual(env_cfg.model, "gpt-4o-mini")

    def test_call_function_handles_invalid_json_and_unknown_tool(self) -> None:
        logs: list[str] = []
        bad_json = _make_tool_call("c1", "get_files_info", "{bad-json")
        res1 = call_function(bad_json, log_callback=logs.append)
        self.assertIn("Error: Invalid JSON arguments", res1["content"])
        self.assertEqual(len(logs), 1)

        unknown = _make_tool_call("c2", "no_such_tool", "{}")
        res2 = call_function(unknown, log_callback=logs.append)
        self.assertIn("Error: Unknown function: no_such_tool", res2["content"])

    def test_run_agent_turn_executes_tools_in_working_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            fake_client = FakeClient(
                [
                    _make_completion(
                        tool_calls=[
                            _make_tool_call(
                                "call_write",
                                "write_file",
                                '{"file_path": "sub/hello.txt", "content": "hi from agent"}',
                            )
                        ],
                        prompt_tokens=20,
                        completion_tokens=10,
                    ),
                    _make_completion(
                        tool_calls=[
                            _make_tool_call(
                                "call_read",
                                "get_file_content",
                                '{"file_path": "sub/hello.txt"}',
                            )
                        ],
                        prompt_tokens=30,
                        completion_tokens=8,
                    ),
                    _make_completion(
                        content="Created and verified `sub/hello.txt`.",
                        prompt_tokens=40,
                        completion_tokens=12,
                    ),
                ]
            )
            messages = agent.create_initial_messages()
            events: list[agent.AgentEvent] = []

            outcome = agent.run_agent_turn(
                client=fake_client,  # type: ignore[arg-type]
                messages=messages,
                user_prompt="Write hello.txt and verify it",
                working_directory=ws,
                on_event=events.append,
            )

            self.assertIsInstance(outcome, agent.AgentCompleted)
            assert isinstance(outcome, agent.AgentCompleted)
            self.assertEqual(outcome.content, "Created and verified `sub/hello.txt`.")
            self.assertEqual(outcome.iterations, 3)
            self.assertEqual(outcome.total_prompt_tokens, 90)
            self.assertEqual(outcome.total_completion_tokens, 30)
            self.assertEqual((ws / "sub" / "hello.txt").read_text(), "hi from agent")

            finished = [e for e in events if isinstance(e, agent.ToolCallFinished)]
            self.assertEqual([f.name for f in finished], ["write_file", "get_file_content"])
            self.assertFalse(any(f.is_error for f in finished))
            self.assertEqual(finished[1].result, "hi from agent")

    def test_run_agent_turn_rolls_back_on_error_and_respects_cancel(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cancel_event = threading.Event()
            cancel_event.set()
            fake_client = FakeClient([_make_completion(content="never called")])
            messages = agent.create_initial_messages()

            outcome = agent.run_agent_turn(
                client=fake_client,  # type: ignore[arg-type]
                messages=messages,
                user_prompt="Hello",
                working_directory=tmp,
                cancel_event=cancel_event,
            )
            self.assertIsInstance(outcome, agent.AgentCancelled)
            self.assertEqual(len(fake_client.chat.completions.calls), 0)

            err_client = FakeClient([RuntimeError("network blip"), _make_completion(content="Recovered")])
            events: list[agent.AgentEvent] = []
            outcome2 = agent.run_agent_turn(
                client=err_client,  # type: ignore[arg-type]
                messages=agent.create_initial_messages(),
                user_prompt="Retry please",
                working_directory=tmp,
                on_event=events.append,
            )
            self.assertIsInstance(outcome2, agent.AgentCompleted)
            self.assertTrue(any(isinstance(e, agent.AgentError) for e in events))


class TextualUITests(unittest.IsolatedAsyncioTestCase):
    async def test_launch_without_api_key_configure_key_and_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            start_dir = tmp_path / "project_a"
            other_dir = tmp_path / "project_b"
            xdg_dir = tmp_path / "xdg"
            start_dir.mkdir()
            other_dir.mkdir()
            xdg_dir.mkdir()

            with (
                patch.dict(os.environ, {"XDG_CONFIG_HOME": str(xdg_dir)}, clear=False),
                patch.object(Path, "cwd", return_value=start_dir),
            ):
                os.environ.pop("LLM_API_KEY", None)

                app = AgentTUI(working_directory=start_dir, verbose=False)
                async with app.run_test(size=(110, 32)) as pilot:
                    await pilot.pause()

                    key_btn = app.query_one("#btn-key", Button)
                    self.assertIn("unset", str(key_btn.label))

                    # Submitting a prompt without a key opens ApiKeyScreen
                    prompt = app.query_one("#prompt-input", PromptInput)
                    prompt.value = "Inspect files"
                    await pilot.click("#btn-send")
                    await pilot.pause()
                    self.assertIsInstance(app.screen, ApiKeyScreen)

                    # Save key to workspace .env via modal
                    key_input = app.screen.query_one("#api-key-input", Input)
                    key_input.value = "sk-test-workspace-key"
                    radio = app.screen.query_one("#key-target-radio", RadioSet)
                    radio._nodes[1].toggle()
                    await pilot.pause()
                    await pilot.click("#btn-key-apply")
                    await pilot.pause()

                    self.assertTrue((start_dir / ".env").is_file())
                    self.assertEqual(
                        dotenv_values(start_dir / ".env")["LLM_API_KEY"],
                        "sk-test-workspace-key",
                    )
                    self.assertIn("workspace", str(app.query_one("#btn-key", Button).label))

                    # Switch directory via DirectoryPickerScreen
                    await pilot.click("#btn-dir")
                    await pilot.pause()
                    self.assertIsInstance(app.screen, DirectoryPickerScreen)
                    dir_input = app.screen.query_one("#dir-path-input", Input)
                    dir_input.value = str(other_dir)
                    await pilot.click("#btn-dir-select")
                    await pilot.pause()

                    self.assertEqual(app.working_directory, other_dir.resolve())
                    self.assertIn("unset", str(app.query_one("#btn-key", Button).label))

                    # Configure session-only key, custom base URL, and model
                    await pilot.click("#btn-key")
                    await pilot.pause()
                    self.assertIsInstance(app.screen, ApiKeyScreen)
                    app.screen.query_one("#api-key-input", Input).value = "sk-session-only-9999"
                    app.screen.query_one("#base-url-input", Input).value = "https://api.openai.com/v1"
                    app.screen.query_one("#model-input", Input).value = "gpt-4o-mini"
                    await pilot.click("#btn-key-apply")
                    await pilot.pause()

                    self.assertEqual(app.session_api_key, "sk-session-only-9999")
                    self.assertEqual(app.session_base_url, "https://api.openai.com/v1")
                    self.assertEqual(app.session_model, "gpt-4o-mini")
                    self.assertIn("session", str(app.query_one("#btn-key", Button).label))

                    # Slash commands: /model, /base-url, /help, /dir
                    prompt.value = "/model claude-sonnet-4-5"
                    await pilot.press("enter")
                    await pilot.pause()
                    self.assertEqual(app.session_model, "claude-sonnet-4-5")

                    prompt.value = "/base-url http://localhost:11434/v1"
                    await pilot.press("enter")
                    await pilot.pause()
                    self.assertEqual(app.session_base_url, "http://localhost:11434/v1")

                    prompt.value = "/help"
                    await pilot.press("enter")
                    await pilot.pause()
                    self.assertEqual(len(app.query("#chat-scroll Markdown")), 1)

                    prompt.value = f"/dir {start_dir}"
                    await pilot.press("enter")
                    await pilot.pause()
                    self.assertEqual(app.working_directory, start_dir.resolve())

    async def test_prompt_run_live_logs_verbose_toggle_and_compact_size(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            (ws / "sample.py").write_text("print('ok')\n")

            fake_client = FakeClient(
                [
                    _make_completion(
                        tool_calls=[
                            _make_tool_call(
                                "t1",
                                "get_files_info",
                                '{"directory": "."}',
                            )
                        ],
                        prompt_tokens=25,
                        completion_tokens=11,
                    ),
                    _make_completion(
                        content="Found `sample.py` in the directory.",
                        prompt_tokens=42,
                        completion_tokens=14,
                    ),
                ]
            )

            with (
                patch.dict(os.environ, {"LLM_API_KEY": "sk-live-test-1234"}, clear=False),
                patch("ui.create_client", return_value=fake_client),
            ):
                app = AgentTUI(working_directory=ws, verbose=True)
                async with app.run_test(size=(80, 24)) as pilot:
                    await pilot.pause()

                    verbose_btn = app.query_one("#btn-verbose", Button)
                    self.assertIn("on", str(verbose_btn.label))

                    prompt = app.query_one("#prompt-input", PromptInput)
                    prompt.value = "List files here"
                    await pilot.click("#btn-send")

                    # Wait for background @work thread to complete
                    for _ in range(40):
                        await pilot.pause(0.05)
                        if not app.agent_running:
                            break

                    self.assertFalse(app.agent_running)
                    markdown_cards = app.query("#chat-scroll Markdown")
                    self.assertEqual(len(markdown_cards), 1)
                    self.assertEqual(len(app.query("#chat-scroll .tool-turn")), 1)

                    metrics = str(app.query_one("#metrics-label", Label).content)
                    self.assertIn("Iter 2/10", metrics)
                    self.assertIn("Tools 1", metrics)
                    self.assertIn("67+25 (92)", metrics)

                    log_viewer = app.query_one("#log-viewer", RichLog)
                    log_text = "\n".join(line.text for line in log_viewer.lines)
                    self.assertIn("get_files_info", log_text)
                    self.assertIn("sample.py", log_text)
                    self.assertIn("done in ", log_text)

                    # Toggle logs pane hidden & visible via button and /logs
                    await pilot.click("#btn-toggle-logs")
                    await pilot.pause()
                    self.assertTrue(app.query_one("#log-pane").has_class("hidden"))
                    prompt.value = "/logs"
                    await pilot.press("enter")
                    await pilot.pause()
                    self.assertFalse(app.query_one("#log-pane").has_class("hidden"))

                    # Prompt history recall with Up arrow (previous command was /logs, before that List files here)
                    prompt.focus()
                    await pilot.press("up")
                    await pilot.pause()
                    self.assertEqual(prompt.value, "/logs")
                    await pilot.press("up")
                    await pilot.pause()
                    self.assertEqual(prompt.value, "List files here")

                    # Toggle verbose off via button
                    await pilot.click("#btn-verbose")
                    await pilot.pause()
                    self.assertIn("off", str(app.query_one("#btn-verbose", Button).label))

                    # Clear logs and reset chat
                    await pilot.click("#btn-clear-logs")
                    await pilot.click("#btn-new-chat")
                    await pilot.pause()
                    self.assertEqual(len(app.messages), 1)

    def test_cli_main_preserves_one_shot_output(self) -> None:
        import io
        from contextlib import redirect_stdout
        import main as cli_main

        fake_client = FakeClient(
            [
                _make_completion(
                    tool_calls=[_make_tool_call("t1", "get_files_info", '{"directory": "."}')],
                    prompt_tokens=15,
                    completion_tokens=7,
                ),
                _make_completion(
                    content="All good!",
                    prompt_tokens=20,
                    completion_tokens=6,
                ),
            ]
        )
        stdout = io.StringIO()
        with (
            patch(
                "sys.argv",
                [
                    "ai-agent",
                    "Check files",
                    "--verbose",
                    "--base-url",
                    "https://api.openai.com/v1",
                    "--model",
                    "gpt-4o-mini",
                ],
            ),
            patch.dict(os.environ, {"LLM_API_KEY": "sk-cli-test"}, clear=False),
            patch("main.create_client", return_value=fake_client) as mock_create_client,
            redirect_stdout(stdout),
        ):
            cli_main.main()

        mock_create_client.assert_called_once_with("sk-cli-test", base_url="https://api.openai.com/v1")
        self.assertEqual(fake_client.chat.completions.calls[0]["model"], "gpt-4o-mini")
        output = stdout.getvalue()
        self.assertIn("User prompt: Check files", output)
        self.assertIn("Prompt tokens: 15", output)
        self.assertIn("Calling function: get_files_info", output)
        self.assertIn("Final response:\nAll good!", output)


if __name__ == "__main__":
    unittest.main()
