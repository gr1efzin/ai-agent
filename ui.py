import argparse
import json
import os
import sys
import threading
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

from openai.types.chat import ChatCompletionMessageParam
from rich.markup import escape
from textual import on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.events import Key
from textual.screen import ModalScreen
from textual.timer import Timer
from textual.widgets import (
    Button,
    DirectoryTree,
    Input,
    Label,
    Markdown,
    RadioButton,
    RadioSet,
    RichLog,
    Static,
)

from agent import (
    API_KEY_ENV_VAR,
    BASE_URL_ENV_VAR,
    MODEL_ENV_VAR,
    AgentCancelled,
    AgentCompleted,
    AgentError,
    AgentEvent,
    AgentMaxIterationsReached,
    LlmConfig,
    ToolCallFinished,
    ToolCallStarted,
    TurnStarted,
    UsageReported,
    create_client,
    create_initial_messages,
    get_global_env_path,
    mask_api_key,
    resolve_llm_config,
    run_agent_turn,
    save_llm_config,
)
from config import DEFAULT_BASE_URL, DEFAULT_MODEL, MAX_ITERS

MAX_LOG_RESULT_CHARS = 4_000
MAX_COMPACT_PREVIEW_CHARS = 120
MAX_INLINE_VERBOSE_LINES = 12
SPINNER_FRAMES = ("-", "\\", "|", "/")

TOOL_DISPLAY_NAMES = {
    "get_files_info": "List",
    "get_file_content": "Read",
    "write_file": "Write",
    "run_python_file": "Python",
}


@dataclass(frozen=True)
class ApiKeyModalResult:
    action: Literal["set", "clear"]
    api_key: str = ""
    base_url: str = ""
    model: str = ""
    target: Literal["session", "workspace", "global"] = "session"


class PromptInput(Input):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.prompt_history: list[str] = []
        self._history_index: int | None = None
        self._draft: str = ""

    def record_prompt(self, text: str) -> None:
        if text and (not self.prompt_history or self.prompt_history[-1] != text):
            self.prompt_history.append(text)
        self._history_index = None
        self._draft = ""

    def on_key(self, event: Key) -> None:
        if not self.prompt_history:
            return
        if event.key == "up":
            if self._history_index is None:
                self._draft = self.value
                self._history_index = len(self.prompt_history) - 1
            elif self._history_index > 0:
                self._history_index -= 1
            self.value = self.prompt_history[self._history_index]
            self.cursor_position = len(self.value)
            event.stop()
        elif event.key == "down" and self._history_index is not None:
            if self._history_index < len(self.prompt_history) - 1:
                self._history_index += 1
                self.value = self.prompt_history[self._history_index]
            else:
                self._history_index = None
                self.value = self._draft
            self.cursor_position = len(self.value)
            event.stop()


class WorkspaceDirTree(DirectoryTree):
    def __init__(self, path: str | Path, *, show_hidden: bool = False, **kwargs) -> None:
        self.show_hidden = show_hidden
        super().__init__(path, **kwargs)

    def filter_paths(self, paths: Iterable[Path]) -> Iterable[Path]:
        filtered: list[Path] = []
        for path in paths:
            try:
                if not path.is_dir():
                    continue
            except OSError:
                continue
            if not self.show_hidden and path.name.startswith("."):
                continue
            filtered.append(path)
        return filtered


class DirectoryPickerScreen(ModalScreen[Path | None]):
    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    CSS = """
    DirectoryPickerScreen {
        align: center middle;
        background: rgba(10, 10, 9, 0.75);
    }
    #dir-dialog {
        width: 82%;
        max-width: 96;
        height: 82%;
        max-height: 34;
        border: round #39FF14;
        background: #1C1B18;
        color: #ECEBE4;
        padding: 1 2;
    }
    #dir-title {
        text-style: bold;
        color: #39FF14;
        margin-bottom: 1;
    }
    #dir-shortcuts {
        height: auto;
        margin-bottom: 1;
    }
    #dir-shortcuts Button {
        margin-right: 1;
        min-width: 10;
        background: #272522;
        color: #ECEBE4;
        border: tall #33312E;
    }
    #dir-path-input {
        margin-bottom: 1;
        background: #141413;
        border: tall #33312E;
        color: #ECEBE4;
    }
    #dir-path-input:focus {
        border: tall #39FF14;
    }
    #dir-tree {
        height: 1fr;
        border: tall #33312E;
        background: #141413;
        margin-bottom: 1;
    }
    #dir-error {
        color: #E06C75;
        height: auto;
        margin-bottom: 1;
        display: none;
    }
    #dir-actions {
        height: auto;
        align-horizontal: right;
    }
    #dir-actions Button {
        margin-left: 1;
        background: #272522;
        color: #ECEBE4;
        border: tall #33312E;
    }
    #dir-actions #btn-dir-select {
        background: #39FF14;
        color: #141413;
        text-style: bold;
        border: tall #39FF14;
    }
    """

    def __init__(self, current_dir: Path) -> None:
        super().__init__()
        self.current_dir = current_dir.resolve()

    def compose(self) -> ComposeResult:
        with Vertical(id="dir-dialog"):
            yield Label("Working Directory", id="dir-title")
            with Horizontal(id="dir-shortcuts"):
                yield Button("Current", id="btn-jump-current")
                yield Button("Home (~)", id="btn-jump-home")
                yield Button("Parent (..)", id="btn-jump-parent")
                yield Button("Root (/)", id="btn-jump-root")
                yield Button("Show Hidden", id="btn-toggle-hidden")
            yield Input(
                value=str(self.current_dir),
                placeholder="Path to working directory...",
                id="dir-path-input",
            )
            yield WorkspaceDirTree(self.current_dir, id="dir-tree")
            yield Label("", id="dir-error")
            with Horizontal(id="dir-actions"):
                yield Button("Cancel", id="btn-dir-cancel")
                yield Button("Select", id="btn-dir-select")

    def on_mount(self) -> None:
        self.query_one("#dir-path-input", Input).focus()

    def action_cancel(self) -> None:
        self.dismiss(None)

    def _set_tree_root(self, target: Path) -> None:
        resolved = target.expanduser().resolve()
        if not resolved.is_dir():
            return
        tree = self.query_one("#dir-tree", WorkspaceDirTree)
        tree.path = resolved
        self.query_one("#dir-path-input", Input).value = str(resolved)
        self._clear_error()

    def _show_error(self, message: str) -> None:
        error_label = self.query_one("#dir-error", Label)
        error_label.update(message)
        error_label.display = True

    def _clear_error(self) -> None:
        error_label = self.query_one("#dir-error", Label)
        error_label.update("")
        error_label.display = False

    def _confirm_path(self) -> None:
        raw = self.query_one("#dir-path-input", Input).value.strip()
        if not raw:
            self._show_error("Enter or pick a directory path.")
            return
        candidate = Path(raw).expanduser()
        if not candidate.is_absolute():
            candidate = self.current_dir / candidate
        try:
            resolved = candidate.resolve()
        except OSError as exc:
            self._show_error(f"Invalid path: {exc}")
            return
        if not resolved.exists() or not resolved.is_dir():
            self._show_error(f"Directory does not exist: {resolved}")
            return
        self.dismiss(resolved)

    @on(DirectoryTree.DirectorySelected, "#dir-tree")
    def handle_tree_select(self, event: DirectoryTree.DirectorySelected) -> None:
        self.query_one("#dir-path-input", Input).value = str(event.path)
        self._clear_error()

    @on(Input.Submitted, "#dir-path-input")
    def handle_input_submitted(self) -> None:
        self._confirm_path()

    @on(Button.Pressed, "#btn-jump-current")
    def jump_current(self) -> None:
        self._set_tree_root(self.current_dir)

    @on(Button.Pressed, "#btn-jump-home")
    def jump_home(self) -> None:
        self._set_tree_root(Path.home())

    @on(Button.Pressed, "#btn-jump-parent")
    def jump_parent(self) -> None:
        tree = self.query_one("#dir-tree", WorkspaceDirTree)
        self._set_tree_root(Path(tree.path).parent)

    @on(Button.Pressed, "#btn-jump-root")
    def jump_root(self) -> None:
        anchor = self.current_dir.anchor or "/"
        self._set_tree_root(Path(anchor))

    @on(Button.Pressed, "#btn-toggle-hidden")
    def toggle_hidden(self) -> None:
        tree = self.query_one("#dir-tree", WorkspaceDirTree)
        tree.show_hidden = not tree.show_hidden
        btn = self.query_one("#btn-toggle-hidden", Button)
        btn.label = "Hide Hidden" if tree.show_hidden else "Show Hidden"
        tree.reload()

    @on(Button.Pressed, "#btn-dir-select")
    def select_dir(self) -> None:
        self._confirm_path()

    @on(Button.Pressed, "#btn-dir-cancel")
    def cancel_dir(self) -> None:
        self.dismiss(None)


class ApiKeyScreen(ModalScreen[ApiKeyModalResult | None]):
    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    CSS = """
    ApiKeyScreen {
        align: center middle;
        background: rgba(10, 10, 9, 0.75);
    }
    #key-dialog {
        width: 78;
        max-width: 92%;
        height: auto;
        border: round #39FF14;
        background: #1C1B18;
        color: #ECEBE4;
        padding: 1 2;
    }
    #key-title {
        text-style: bold;
        color: #39FF14;
        margin-bottom: 1;
    }
    #key-status {
        margin-bottom: 1;
        color: #8E8C84;
    }
    #key-input-row {
        height: auto;
        margin-bottom: 1;
    }
    #api-key-input {
        width: 1fr;
        background: #141413;
        border: tall #33312E;
        color: #ECEBE4;
    }
    #api-key-input:focus, #base-url-input:focus, #model-input:focus {
        border: tall #39FF14;
    }
    .provider-field-label {
        margin-top: 1;
        text-style: bold;
    }
    .provider-input {
        background: #141413;
        border: tall #33312E;
        color: #ECEBE4;
    }
    #btn-toggle-secret {
        margin-left: 1;
        min-width: 8;
        background: #272522;
        color: #ECEBE4;
        border: tall #33312E;
    }
    #key-target-label {
        margin-top: 1;
        text-style: bold;
    }
    #key-target-radio {
        margin-bottom: 1;
        background: #141413;
        border: tall #33312E;
    }
    #key-path-hint {
        color: #8E8C84;
        margin-bottom: 1;
    }
    #key-error {
        color: #E06C75;
        margin-bottom: 1;
        display: none;
    }
    #key-actions {
        height: auto;
        align-horizontal: right;
    }
    #key-actions Button {
        margin-left: 1;
        background: #272522;
        color: #ECEBE4;
        border: tall #33312E;
    }
    #key-actions #btn-key-apply {
        background: #39FF14;
        color: #141413;
        text-style: bold;
        border: tall #39FF14;
    }
    """

    def __init__(self, config: LlmConfig, working_directory: Path, has_session_key: bool) -> None:
        super().__init__()
        self.config = config
        self.working_directory = working_directory
        self.has_session_key = has_session_key

    def compose(self) -> ComposeResult:
        ws_env = self.working_directory / ".env"
        global_env = get_global_env_path()
        if self.config.is_configured:
            status_text = f"Active key: {self.config.masked_key} ({self.config.key_source})"
            key_placeholder = f"Leave blank to keep {self.config.masked_key}..."
        else:
            status_text = f"{API_KEY_ENV_VAR} is not set."
            key_placeholder = f"Enter {API_KEY_ENV_VAR}..."

        with Vertical(id="key-dialog"):
            yield Label("LLM Provider & API Key", id="key-title")
            yield Static(status_text, id="key-status")
            with Horizontal(id="key-input-row"):
                yield Input(
                    password=True,
                    placeholder=key_placeholder,
                    id="api-key-input",
                )
                yield Button("Show", id="btn-toggle-secret")
            yield Label(f"Base URL ({BASE_URL_ENV_VAR})", classes="provider-field-label")
            yield Input(
                value=self.config.base_url,
                placeholder=DEFAULT_BASE_URL,
                id="base-url-input",
                classes="provider-input",
            )
            yield Label(f"Model ({MODEL_ENV_VAR})", classes="provider-field-label")
            yield Input(
                value=self.config.model,
                placeholder=DEFAULT_MODEL,
                id="model-input",
                classes="provider-input",
            )
            yield Label("Save to", id="key-target-label")
            with RadioSet(id="key-target-radio"):
                yield RadioButton("Session only (memory)", value=True)
                yield RadioButton(f"Workspace .env ({ws_env})")
                yield RadioButton(f"Global config ({global_env})")
            yield Static(
                "Saved .env files use 0600 permissions.",
                id="key-path-hint",
            )
            yield Label("", id="key-error")
            with Horizontal(id="key-actions"):
                yield Button(
                    "Clear Session",
                    id="btn-key-clear",
                    disabled=not self.has_session_key,
                )
                yield Button("Cancel", id="btn-key-cancel")
                yield Button("Save", id="btn-key-apply")

    def on_mount(self) -> None:
        self.query_one("#api-key-input", Input).focus()

    def action_cancel(self) -> None:
        self.dismiss(None)

    def _selected_target(self) -> Literal["session", "workspace", "global"]:
        radio = self.query_one("#key-target-radio", RadioSet)
        idx = radio.pressed_index
        if idx == 1:
            return "workspace"
        if idx == 2:
            return "global"
        return "session"

    def _apply_key(self) -> None:
        key_value = self.query_one("#api-key-input", Input).value.strip()
        base_url = self.query_one("#base-url-input", Input).value.strip()
        model = self.query_one("#model-input", Input).value.strip()
        error_label = self.query_one("#key-error", Label)

        if not key_value and not self.config.is_configured:
            error_label.update(f"{API_KEY_ENV_VAR} cannot be empty.")
            error_label.display = True
            return
        if not base_url:
            error_label.update(f"{BASE_URL_ENV_VAR} cannot be empty.")
            error_label.display = True
            return
        if not model:
            error_label.update(f"{MODEL_ENV_VAR} cannot be empty.")
            error_label.display = True
            return

        self.dismiss(
            ApiKeyModalResult(
                action="set",
                api_key=key_value,
                base_url=base_url,
                model=model,
                target=self._selected_target(),
            )
        )

    @on(Input.Submitted, "#api-key-input")
    @on(Input.Submitted, "#base-url-input")
    @on(Input.Submitted, "#model-input")
    def handle_submit(self) -> None:
        self._apply_key()

    @on(Button.Pressed, "#btn-toggle-secret")
    def toggle_secret(self) -> None:
        key_input = self.query_one("#api-key-input", Input)
        key_input.password = not key_input.password
        btn = self.query_one("#btn-toggle-secret", Button)
        btn.label = "Hide" if not key_input.password else "Show"

    @on(Button.Pressed, "#btn-key-clear")
    def clear_session_key(self) -> None:
        self.dismiss(ApiKeyModalResult(action="clear"))

    @on(Button.Pressed, "#btn-key-apply")
    def apply_pressed(self) -> None:
        self._apply_key()

    @on(Button.Pressed, "#btn-key-cancel")
    def cancel_pressed(self) -> None:
        self.dismiss(None)


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    omitted = len(text) - limit
    return f"{text[:limit]}\n[...truncated {omitted} chars]"


def _format_args_compact(arguments: dict) -> str:
    if not arguments:
        return ""
    if list(arguments.keys()) == ["directory"]:
        return repr(arguments["directory"])
    if list(arguments.keys()) == ["file_path"]:
        return repr(arguments["file_path"])
    rendered = ", ".join(f"{k}={json.dumps(v, ensure_ascii=False)}" for k, v in arguments.items())
    if len(rendered) > MAX_COMPACT_PREVIEW_CHARS:
        return rendered[: MAX_COMPACT_PREVIEW_CHARS - 3] + "..."
    return rendered


def _format_tool_header(name: str, arguments: dict, *, verbose: bool) -> str:
    display_name = TOOL_DISPLAY_NAMES.get(name, name)
    if verbose:
        args_text = json.dumps(arguments, ensure_ascii=False)
        if len(args_text) > MAX_LOG_RESULT_CHARS:
            args_text = args_text[: MAX_LOG_RESULT_CHARS - 3] + "..."
        return f"{display_name}({args_text})"
    return f"{display_name}({_format_args_compact(arguments)})"


def _summarize_tool_result(name: str, result: str, duration_ms: float) -> str:
    lines = result.splitlines()
    if result.startswith("Error:"):
        first_line = lines[0] if lines else result
        return f"{first_line} ({duration_ms:.0f} ms)"
    if name == "get_files_info":
        count = len([line for line in lines if line.strip()])
        return f"{count} item(s) ({duration_ms:.0f} ms)"
    if name == "get_file_content":
        return f"{len(lines)} line(s), {len(result)} chars ({duration_ms:.0f} ms)"
    if name == "write_file":
        return f"{lines[0] if lines else result} ({duration_ms:.0f} ms)"
    if name == "run_python_file":
        first_line = lines[0] if lines else "exit 0"
        extra = f" (+{len(lines) - 1} lines)" if len(lines) > 1 else ""
        return f"{first_line}{extra} ({duration_ms:.0f} ms)"
    return f"{len(result)} chars ({duration_ms:.0f} ms)"


def _shorten_path(path: Path) -> str:
    try:
        home = Path.home()
        rel = path.relative_to(home)
        return f"~/{rel}" if str(rel) != "." else "~"
    except ValueError:
        return str(path)


class AgentTUI(App):
    TITLE = "ai-agent"

    BINDINGS = [
        Binding("ctrl+d", "choose_directory", "Directory"),
        Binding("ctrl+k", "configure_api_key", "API Key"),
        Binding("ctrl+v", "toggle_verbose", "Verbose"),
        Binding("ctrl+o", "toggle_logs", "Logs"),
        Binding("ctrl+t", "toggle_logs", "Logs", show=False),
        Binding("ctrl+l", "new_chat", "Clear"),
        Binding("escape", "stop_agent", "Stop"),
        Binding("ctrl+q", "quit", "Quit"),
    ]

    CSS = """
    Screen {
        background: #141413;
        color: #ECEBE4;
    }
    #main-split {
        height: 1fr;
    }
    #chat-pane {
        width: 1fr;
        height: 1fr;
    }
    #chat-scroll {
        height: 1fr;
        padding: 1 2 0 2;
    }
    #welcome-box {
        border: round #39FF14;
        background: #1C1B18;
        padding: 1 2;
        margin-bottom: 1;
        height: auto;
    }
    #welcome-meta {
        width: 1fr;
        height: auto;
    }
    #welcome-commands {
        margin-top: 1;
        color: #8E8C84;
        height: auto;
    }
    .user-turn {
        background: #22211E;
        padding: 0 1;
        margin: 1 0 0 0;
        height: auto;
    }
    .user-turn-text {
        color: #ECEBE4;
        padding: 0;
    }
    .tool-turn {
        padding: 0 1;
        margin-top: 1;
        height: auto;
    }
    .tool-call-line {
        color: #ECEBE4;
        height: auto;
    }
    .tool-result-line {
        color: #8E8C84;
        height: auto;
    }
    .assistant-turn {
        padding: 0 1;
        margin-top: 1;
        height: auto;
    }
    .assistant-badge {
        color: #39FF14;
        text-style: bold;
        height: auto;
    }
    .assistant-markdown {
        margin: 0 0 0 2;
        padding: 0;
        background: transparent;
    }
    .assistant-meta {
        color: #8E8C84;
        margin: 0 0 0 2;
        height: auto;
    }
    .system-note {
        color: #8E8C84;
        padding: 0 1;
        margin-top: 1;
        height: auto;
    }
    .error-note {
        color: #E06C75;
        padding: 0 1;
        margin-top: 1;
        height: auto;
    }
    #thinking-line {
        height: 1;
        padding: 0 2;
        color: #39FF14;
        display: none;
    }
    #composer {
        height: auto;
        border-top: solid #33312E;
        border-bottom: solid #33312E;
        padding: 0 2;
        margin: 0 2;
        background: #141413;
        align-vertical: middle;
    }
    #prompt-caret {
        width: 2;
        height: 1;
        color: #39FF14;
        text-style: bold;
    }
    #prompt-input {
        width: 1fr;
        height: 1;
        border: none;
        padding: 0;
        background: transparent;
        color: #ECEBE4;
    }
    #prompt-input:focus {
        border: none;
    }
    #btn-send, #btn-stop {
        height: 1;
        min-width: 0;
        border: none;
        background: transparent;
        color: #8E8C84;
        padding: 0 1;
    }
    #btn-send:hover {
        color: #39FF14;
    }
    #btn-stop {
        color: #E06C75;
        display: none;
    }
    #btn-stop.active {
        display: block;
    }
    #btn-send.hidden {
        display: none;
    }
    #status-bar {
        height: 1;
        padding: 0 2;
        margin-bottom: 0;
        background: #141413;
        color: #8E8C84;
        align-vertical: middle;
    }
    #status-bar Button {
        height: 1;
        min-width: 0;
        border: none;
        background: transparent;
        color: #8E8C84;
        padding: 0 1;
    }
    #status-bar Button:hover {
        color: #ECEBE4;
        background: #22211E;
    }
    #status-bar #btn-key.missing {
        color: #E5A93C;
        text-style: bold;
    }
    #status-bar #btn-verbose.active {
        color: #E5A93C;
    }
    #status-bar #btn-toggle-logs.active {
        color: #39FF14;
    }
    #status-spacer {
        width: 1fr;
    }
    #status-hint {
        color: #6B6962;
        height: 1;
    }
    #log-pane {
        width: 42%;
        min-width: 28;
        height: 1fr;
        border-left: solid #33312E;
        background: #181715;
    }
    #log-pane.hidden {
        display: none;
    }
    #log-header {
        height: 1;
        padding: 0 1;
        background: #1C1B18;
        border-bottom: solid #33312E;
        align-vertical: middle;
    }
    #log-title {
        color: #39FF14;
        text-style: bold;
        margin-right: 1;
    }
    #metrics-label {
        width: 1fr;
        color: #8E8C84;
    }
    #btn-clear-logs {
        height: 1;
        min-width: 0;
        border: none;
        background: transparent;
        color: #8E8C84;
        padding: 0 1;
    }
    #btn-clear-logs:hover {
        color: #ECEBE4;
    }
    #log-viewer {
        height: 1fr;
        padding: 0 1;
        background: #141413;
    }
    """

    def __init__(
        self,
        working_directory: Path | None = None,
        *,
        verbose: bool = False,
        base_url: str | None = None,
        model: str | None = None,
    ) -> None:
        super().__init__()
        self.working_directory: Path = (working_directory or Path.cwd()).resolve()
        self.verbose: bool = verbose
        self.session_api_key: str | None = None
        self.session_base_url: str | None = base_url
        self.session_model: str | None = model
        self.session_key_origin: str | None = None
        self.session_base_url_origin: str | None = None
        self.session_model_origin: str | None = None
        self.messages: list[ChatCompletionMessageParam] = create_initial_messages()
        self.agent_running: bool = False
        self._cancel_event: threading.Event | None = None
        self._unmounted: bool = False

        self._current_iter: int = 0
        self._tools_in_run: int = 0
        self._total_prompt_tokens: int = 0
        self._total_completion_tokens: int = 0
        self._turn_tool_names: list[str] = []
        self._active_tool_widgets: dict[str, tuple[Static, Static]] = {}
        self._spinner_index: int = 0
        self._spinner_timer: Timer | None = None
        self._thinking_text: str = "Working..."

    def compose(self) -> ComposeResult:
        with Horizontal(id="main-split"):
            with Vertical(id="chat-pane"):
                yield VerticalScroll(id="chat-scroll")
                yield Static("", id="thinking-line")
                with Horizontal(id="composer"):
                    yield Label("> ", id="prompt-caret")
                    yield PromptInput(
                        placeholder="Type a prompt or /help...",
                        id="prompt-input",
                    )
                    yield Button("send", id="btn-send")
                    yield Button("stop", id="btn-stop", disabled=True)
            with Vertical(id="log-pane", classes="" if self.verbose else "hidden"):
                with Horizontal(id="log-header"):
                    yield Label("Logs", id="log-title")
                    yield Label("Iter 0/10 | Tools 0 | Tokens 0", id="metrics-label")
                    yield Button("clear", id="btn-clear-logs")
                yield RichLog(
                    id="log-viewer",
                    wrap=True,
                    markup=True,
                    highlight=True,
                    auto_scroll=True,
                )
        with Horizontal(id="status-bar"):
            yield Button("", id="btn-dir")
            yield Button("", id="btn-key")
            yield Button("", id="btn-verbose")
            yield Button("", id="btn-toggle-logs")
            yield Button("clear", id="btn-new-chat")
            yield Static("", id="status-spacer")
            yield Label("/help | ^q quit", id="status-hint")

    def on_mount(self) -> None:
        self._mount_welcome_box()
        self._refresh_status_indicators()
        self._log_system(
            f"cwd={self.working_directory} verbose={'on' if self.verbose else 'off'}"
        )
        self.query_one("#prompt-input", PromptInput).focus()

    def on_unmount(self) -> None:
        self._unmounted = True
        if self._spinner_timer is not None:
            self._spinner_timer.stop()
        if self._cancel_event is not None:
            self._cancel_event.set()

    def _current_llm_config(self) -> LlmConfig:
        cfg = resolve_llm_config(
            working_directory=self.working_directory,
            session_api_key=self.session_api_key,
            session_base_url=self.session_base_url,
            session_model=self.session_model,
        )
        return LlmConfig(
            api_key=cfg.api_key,
            key_source=(
                self.session_key_origin
                if self.session_api_key and self.session_key_origin
                else cfg.key_source
            ),
            masked_key=cfg.masked_key,
            base_url=cfg.base_url,
            base_url_source=(
                self.session_base_url_origin
                if self.session_base_url and self.session_base_url_origin
                else cfg.base_url_source
            ),
            model=cfg.model,
            model_source=(
                self.session_model_origin
                if self.session_model and self.session_model_origin
                else cfg.model_source
            ),
        )

    def _format_welcome_meta(self) -> str:
        cfg = self._current_llm_config()
        short_dir = _shorten_path(self.working_directory)
        key_line = (
            f"[#7BB274]ok[/#7BB274]  key: {escape(cfg.masked_key)} ({escape(cfg.key_source)})"
            if cfg.is_configured
            else "[#E5A93C]![/#E5A93C]   key: unset - run /key or Ctrl+K"
        )
        return (
            f"[bold #39FF14]ai-agent[/bold #39FF14]  [dim]({escape(cfg.model)})[/dim]\n"
            f"[dim]cwd:[/dim] {escape(short_dir)}\n"
            f"[dim]api:[/dim] {escape(cfg.base_url)}\n"
            f"{key_line}"
        )

    def _mount_welcome_box(self) -> None:
        chat_scroll = self.query_one("#chat-scroll", VerticalScroll)
        commands_text = (
            "[dim]commands:[/dim] "
            "[#ECEBE4]/dir[/#ECEBE4] [dim](^d)[/dim] | "
            "[#ECEBE4]/key[/#ECEBE4] [dim](^k)[/dim] | "
            "[#ECEBE4]/verbose[/#ECEBE4] [dim](^v)[/dim] | "
            "[#ECEBE4]/logs[/#ECEBE4] [dim](^o)[/dim] | "
            "[#ECEBE4]/clear[/#ECEBE4] [dim](^l)[/dim] | "
            "[#ECEBE4]/help[/#ECEBE4]"
        )

        box = Vertical(id="welcome-box")
        chat_scroll.mount(box)
        box.mount(Static(self._format_welcome_meta(), id="welcome-meta"))
        box.mount(Static(commands_text, id="welcome-commands"))

    def _refresh_welcome_box(self) -> None:
        try:
            meta = self.query_one("#welcome-meta", Static)
        except Exception:
            return
        meta.update(self._format_welcome_meta())

    def _dir_chip_label(self) -> str:
        name = self.working_directory.name or str(self.working_directory)
        return name if len(name) <= 16 else name[:13] + "..."

    def _focus_prompt(self) -> None:
        if not self.agent_running:
            self.query_one("#prompt-input", PromptInput).focus()

    def _refresh_status_indicators(self) -> None:
        cfg = self._current_llm_config()

        dir_btn = self.query_one("#btn-dir", Button)
        dir_btn.label = f"dir: {self._dir_chip_label()}"

        key_btn = self.query_one("#btn-key", Button)
        if cfg.is_configured:
            key_btn.label = f"key: {cfg.key_source}"
            key_btn.remove_class("missing")
        else:
            key_btn.label = "key: unset"
            key_btn.add_class("missing")

        verbose_btn = self.query_one("#btn-verbose", Button)
        verbose_btn.label = f"verbose: {'on' if self.verbose else 'off'}"
        if self.verbose:
            verbose_btn.add_class("active")
        else:
            verbose_btn.remove_class("active")

        logs_btn = self.query_one("#btn-toggle-logs", Button)
        logs_visible = not self.query_one("#log-pane", Vertical).has_class("hidden")
        logs_btn.label = "logs: open" if logs_visible else "logs"
        if logs_visible:
            logs_btn.add_class("active")
        else:
            logs_btn.remove_class("active")

        self._refresh_welcome_box()

    def _update_metrics_label(self) -> None:
        total_tokens = self._total_prompt_tokens + self._total_completion_tokens
        label = self.query_one("#metrics-label", Label)
        label.update(
            f"Iter {self._current_iter}/{MAX_ITERS} | "
            f"Tools {self._tools_in_run} | "
            f"Tokens {self._total_prompt_tokens}+{self._total_completion_tokens} ({total_tokens})"
        )

    def _advance_spinner(self) -> None:
        if not self.agent_running:
            return
        self._spinner_index = (self._spinner_index + 1) % len(SPINNER_FRAMES)
        self._render_thinking_line()

    def _render_thinking_line(self) -> None:
        banner = self.query_one("#thinking-line", Static)
        glyph = SPINNER_FRAMES[self._spinner_index]
        total_tokens = self._total_prompt_tokens + self._total_completion_tokens
        details: list[str] = []
        if self._current_iter > 0:
            details.append(f"iter {self._current_iter}/{MAX_ITERS}")
        if self._tools_in_run > 0:
            details.append(f"{self._tools_in_run} tool(s)")
        if total_tokens > 0:
            details.append(f"{total_tokens} tokens")
        suffix = f" ({', '.join(details)})" if details else ""
        banner.update(
            f"[bold #39FF14]{glyph}[/bold #39FF14] {escape(self._thinking_text)}"
            f"[dim]{escape(suffix)} | esc to stop[/dim]"
        )

    def _set_running_state(self, running: bool) -> None:
        self.agent_running = running
        prompt_input = self.query_one("#prompt-input", PromptInput)
        send_btn = self.query_one("#btn-send", Button)
        stop_btn = self.query_one("#btn-stop", Button)
        thinking = self.query_one("#thinking-line", Static)

        prompt_input.disabled = running
        self.query_one("#btn-dir", Button).disabled = running
        self.query_one("#btn-new-chat", Button).disabled = running
        stop_btn.disabled = not running

        if running:
            send_btn.add_class("hidden")
            stop_btn.add_class("active")
            self._thinking_text = "Working..."
            self._spinner_index = 0
            self._render_thinking_line()
            thinking.display = True
            if self._spinner_timer is None:
                self._spinner_timer = self.set_interval(0.15, self._advance_spinner)
        else:
            send_btn.remove_class("hidden")
            stop_btn.remove_class("active")
            thinking.update("")
            thinking.display = False
            if self._spinner_timer is not None:
                self._spinner_timer.stop()
                self._spinner_timer = None
            prompt_input.focus()

    def _scroll_transcript(self) -> None:
        self.query_one("#chat-scroll", VerticalScroll).scroll_end(animate=False)

    def _append_user_turn(self, prompt: str) -> None:
        chat_scroll = self.query_one("#chat-scroll", VerticalScroll)
        block = Vertical(classes="user-turn")
        chat_scroll.mount(block)
        block.mount(
            Static(
                f"[bold #39FF14]>[/bold #39FF14] {escape(prompt)}",
                classes="user-turn-text",
            )
        )
        self._scroll_transcript()

    def _append_system_note(self, text: str, *, is_error: bool = False) -> None:
        chat_scroll = self.query_one("#chat-scroll", VerticalScroll)
        if is_error:
            chat_scroll.mount(
                Static(
                    f"[bold #E06C75]![/bold #E06C75] {escape(text)}",
                    classes="error-note",
                )
            )
        else:
            chat_scroll.mount(
                Static(
                    f"[#39FF14]*[/#39FF14] {escape(text)}",
                    classes="system-note",
                )
            )
        self._scroll_transcript()

    def _append_assistant_turn(self, content: str, metadata: str | None = None) -> None:
        chat_scroll = self.query_one("#chat-scroll", VerticalScroll)
        block = Vertical(classes="assistant-turn")
        chat_scroll.mount(block)
        block.mount(Label("assistant", classes="assistant-badge"))
        block.mount(Markdown(content, classes="assistant-markdown"))
        if metadata:
            block.mount(Static(escape(metadata), classes="assistant-meta"))
        self._scroll_transcript()

    def _append_tool_start(self, call_id: str, name: str, arguments: dict) -> None:
        chat_scroll = self.query_one("#chat-scroll", VerticalScroll)
        header = _format_tool_header(name, arguments, verbose=self.verbose)
        block = Vertical(classes="tool-turn")
        call_line = Static(
            f"[#E5A93C]*[/#E5A93C] [bold]{escape(header)}[/bold]",
            classes="tool-call-line",
        )
        result_line = Static("  [dim]| running...[/dim]", classes="tool-result-line")
        chat_scroll.mount(block)
        block.mount(call_line)
        block.mount(result_line)
        self._active_tool_widgets[call_id] = (call_line, result_line)
        self._scroll_transcript()

    def _update_tool_finish(self, event: ToolCallFinished) -> None:
        widgets = self._active_tool_widgets.pop(event.call_id, None)
        if widgets is None:
            return
        call_line, result_line = widgets
        marker = "[#E06C75]x[/#E06C75]" if event.is_error else "[#7BB274]+[/#7BB274]"
        header = _format_tool_header(event.name, event.arguments, verbose=self.verbose)
        call_line.update(f"{marker} [bold]{escape(header)}[/bold]")

        summary = _summarize_tool_result(event.name, event.result, event.duration_ms)
        if self.verbose or event.is_error:
            preview_lines = event.result.splitlines()[:MAX_INLINE_VERBOSE_LINES]
            extra_count = len(event.result.splitlines()) - len(preview_lines)
            detail_body = "\n".join(f"    {escape(line)}" for line in preview_lines)
            if extra_count > 0:
                detail_body += f"\n    [dim]... (+{extra_count} more lines in Logs)[/dim]"
            if detail_body:
                result_line.update(f"  [dim]|[/dim] {escape(summary)}\n{detail_body}")
            else:
                result_line.update(f"  [dim]|[/dim] {escape(summary)}")
        else:
            result_line.update(f"  [dim]|[/dim] {escape(summary)}")
        self._scroll_transcript()

    def _log_line(self, markup_line: str) -> None:
        log = self.query_one("#log-viewer", RichLog)
        ts = datetime.now().strftime("%H:%M:%S")
        log.write(f"[dim]{ts}[/dim] {markup_line}")

    def _log_system(self, message: str) -> None:
        self._log_line(f"[#39FF14][sys][/#39FF14] {escape(message)}")

    def action_choose_directory(self) -> None:
        if self.agent_running:
            self.notify("Wait for the active run to finish or press Esc to stop.", severity="warning")
            return
        self.push_screen(
            DirectoryPickerScreen(self.working_directory),
            callback=self._on_directory_picked,
        )

    def _on_directory_picked(self, selected: Path | None) -> None:
        if selected is None:
            self._focus_prompt()
            return
        resolved = selected.resolve()
        if resolved == self.working_directory:
            self._focus_prompt()
            return
        self.working_directory = resolved
        self.messages = create_initial_messages()
        self._refresh_status_indicators()
        self._log_system(f"cwd changed to {resolved} (new session)")
        self._append_system_note(
            f"cwd changed to {_shorten_path(resolved)} (new conversation)"
        )
        self._focus_prompt()

    def action_configure_api_key(self) -> None:
        cfg = self._current_llm_config()
        has_session_override = any(
            v is not None
            for v in (self.session_api_key, self.session_base_url, self.session_model)
        )
        self.push_screen(
            ApiKeyScreen(
                config=cfg,
                working_directory=self.working_directory,
                has_session_key=has_session_override,
            ),
            callback=self._on_api_key_configured,
        )

    def _on_api_key_configured(self, result: ApiKeyModalResult | None) -> None:
        if result is None:
            self._focus_prompt()
            return
        if result.action == "clear":
            self.session_api_key = None
            self.session_base_url = None
            self.session_model = None
            self.session_key_origin = None
            self.session_base_url_origin = None
            self.session_model_origin = None
            self._refresh_status_indicators()
            self._log_system("cleared session provider settings")
            self._append_system_note("Cleared session provider overrides.")
            self._focus_prompt()
            return

        if result.target == "session":
            if result.api_key:
                self.session_api_key = result.api_key
                self.session_key_origin = "session"
            self.session_base_url = result.base_url
            self.session_base_url_origin = "session"
            self.session_model = result.model
            self.session_model_origin = "session"
            self._refresh_status_indicators()
            self._log_system(
                f"updated session provider url={result.base_url} model={result.model}"
            )
            self._append_system_note(
                f"Updated session provider: {result.model} @ {result.base_url}"
            )
            self._focus_prompt()
            return

        try:
            saved_path = save_llm_config(
                target=result.target,
                working_directory=self.working_directory,
                api_key=result.api_key or None,
                base_url=result.base_url,
                model=result.model,
            )
        except OSError as exc:
            self.notify(f"Failed to save settings: {exc}", severity="error")
            self._log_line(f"[#E06C75][err][/#E06C75] failed saving settings: {escape(str(exc))}")
            self._focus_prompt()
            return

        origin_label = "workspace .env" if result.target == "workspace" else "global .env"
        if result.api_key:
            env_key = os.environ.get(API_KEY_ENV_VAR)
            if env_key and env_key.strip() != result.api_key:
                self.session_api_key = result.api_key
                self.session_key_origin = origin_label
            else:
                self.session_api_key = None
                self.session_key_origin = None

        env_url = os.environ.get(BASE_URL_ENV_VAR)
        if env_url and env_url.strip() != result.base_url:
            self.session_base_url = result.base_url
            self.session_base_url_origin = origin_label
        else:
            self.session_base_url = None
            self.session_base_url_origin = None

        env_model = os.environ.get(MODEL_ENV_VAR)
        if env_model and env_model.strip() != result.model:
            self.session_model = result.model
            self.session_model_origin = origin_label
        else:
            self.session_model = None
            self.session_model_origin = None

        self._refresh_status_indicators()
        self._log_system(
            f"saved provider settings to {saved_path} (url={result.base_url} model={result.model})"
        )
        self._append_system_note(f"Saved provider settings to {saved_path}.")
        self._focus_prompt()

    def action_toggle_verbose(self) -> None:
        self.verbose = not self.verbose
        self._refresh_status_indicators()
        state = "on" if self.verbose else "off"
        self._log_system(f"verbose={state}")
        self._append_system_note(f"Verbose output {state}.")
        self._focus_prompt()

    def action_toggle_logs(self) -> None:
        log_pane = self.query_one("#log-pane", Vertical)
        if log_pane.has_class("hidden"):
            log_pane.remove_class("hidden")
        else:
            log_pane.add_class("hidden")
        self._refresh_status_indicators()
        self._focus_prompt()

    def action_new_chat(self) -> None:
        if self.agent_running:
            self.notify("Press Esc to stop the active run before clearing.", severity="warning")
            return
        self.messages = create_initial_messages()
        self._current_iter = 0
        self._tools_in_run = 0
        self._total_prompt_tokens = 0
        self._total_completion_tokens = 0
        self._active_tool_widgets.clear()
        self._update_metrics_label()
        chat_scroll = self.query_one("#chat-scroll", VerticalScroll)
        for child in list(chat_scroll.children):
            if child.id != "welcome-box":
                child.remove()
        self._refresh_welcome_box()
        self._log_system("chat cleared")
        self._focus_prompt()

    def action_stop_agent(self) -> None:
        if not self.agent_running or self._cancel_event is None:
            return
        self._cancel_event.set()
        self._thinking_text = "Stopping..."
        self._render_thinking_line()
        self._log_line("[#E5A93C][stop][/#E5A93C] cancellation requested")

    @on(Button.Pressed, "#btn-dir")
    def pressed_dir(self) -> None:
        self.action_choose_directory()

    @on(Button.Pressed, "#btn-key")
    def pressed_key(self) -> None:
        self.action_configure_api_key()

    @on(Button.Pressed, "#btn-verbose")
    def pressed_verbose(self) -> None:
        self.action_toggle_verbose()

    @on(Button.Pressed, "#btn-toggle-logs")
    def pressed_toggle_logs(self) -> None:
        self.action_toggle_logs()

    @on(Button.Pressed, "#btn-new-chat")
    def pressed_new_chat(self) -> None:
        self.action_new_chat()

    @on(Button.Pressed, "#btn-stop")
    def pressed_stop(self) -> None:
        self.action_stop_agent()

    @on(Button.Pressed, "#btn-clear-logs")
    def pressed_clear_logs(self) -> None:
        self.query_one("#log-viewer", RichLog).clear()
        self._log_system("logs cleared")
        self._focus_prompt()

    @on(Button.Pressed, "#btn-send")
    def pressed_send(self) -> None:
        self._submit_prompt()

    @on(Input.Submitted, "#prompt-input")
    def submitted_prompt(self) -> None:
        self._submit_prompt()

    def _handle_slash_command(self, raw_command: str) -> bool:
        parts = raw_command.strip().split(maxsplit=1)
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        if cmd in ("/dir", "/cd"):
            if arg:
                candidate = Path(arg).expanduser()
                if not candidate.is_absolute():
                    candidate = self.working_directory / candidate
                if candidate.exists() and candidate.is_dir():
                    self._on_directory_picked(candidate)
                else:
                    self._append_system_note(
                        f"Directory not found: {candidate}", is_error=True
                    )
            else:
                self.action_choose_directory()
            return True

        if cmd in ("/key", "/provider"):
            self.action_configure_api_key()
            return True

        if cmd == "/model":
            if arg:
                self.session_model = arg
                self.session_model_origin = "session"
                self._refresh_status_indicators()
                self._log_system(f"model={arg}")
                self._append_system_note(f"Model set to {arg} for this session.")
            else:
                cfg = self._current_llm_config()
                self._append_system_note(f"Current model: {cfg.model} ({cfg.model_source})")
            return True

        if cmd in ("/base-url", "/url"):
            if arg:
                self.session_base_url = arg
                self.session_base_url_origin = "session"
                self._refresh_status_indicators()
                self._log_system(f"base_url={arg}")
                self._append_system_note(f"Base URL set to {arg} for this session.")
            else:
                cfg = self._current_llm_config()
                self._append_system_note(f"Current base URL: {cfg.base_url} ({cfg.base_url_source})")
            return True

        if cmd == "/verbose":
            self.action_toggle_verbose()
            return True

        if cmd in ("/logs", "/trace"):
            self.action_toggle_logs()
            return True

        if cmd in ("/clear", "/new"):
            self.action_new_chat()
            return True

        if cmd in ("/quit", "/exit"):
            self.exit()
            return True

        if cmd == "/help":
            help_md = (
                "Commands:\n"
                "- `/dir [path]` - pick or set working directory\n"
                "- `/key` (`/provider`) - set `LLM_API_KEY`, `LLM_BASE_URL`, and `LLM_MODEL`\n"
                "- `/model [name]` - view or set model for this session\n"
                "- `/base-url [url]` - view or set API base URL for this session\n"
                "- `/verbose` - toggle verbose tool args, outputs, and token counts\n"
                "- `/logs` - toggle the log pane\n"
                "- `/clear` - reset conversation\n"
                "- `/quit` - exit\n\n"
                "Keys: `Ctrl+D` dir, `Ctrl+K` key/provider, `Ctrl+V` verbose, "
                "`Ctrl+O` logs, `Ctrl+L` clear, `Esc` stop, `Ctrl+Q` quit"
            )
            self._append_assistant_turn(help_md)
            return True

        return False

    def _submit_prompt(self) -> None:
        if self.agent_running:
            return
        prompt_input = self.query_one("#prompt-input", PromptInput)
        prompt = prompt_input.value.strip()
        if not prompt:
            return

        if prompt.startswith("/"):
            prompt_input.record_prompt(prompt)
            prompt_input.value = ""
            if self._handle_slash_command(prompt):
                return
            self._append_system_note(
                f"Unknown command: {prompt.split()[0]}. Try /help.",
                is_error=True,
            )
            return

        cfg = self._current_llm_config()
        if not cfg.is_configured or not cfg.api_key:
            self.notify(
                f"{API_KEY_ENV_VAR} is not set.",
                severity="warning",
            )
            self.action_configure_api_key()
            return

        prompt_input.record_prompt(prompt)
        prompt_input.value = ""

        self._append_user_turn(prompt)
        self._current_iter = 0
        self._tools_in_run = 0
        self._total_prompt_tokens = 0
        self._total_completion_tokens = 0
        self._turn_tool_names = []
        self._active_tool_widgets.clear()
        self._update_metrics_label()
        self._set_running_state(True)

        self._log_line(
            f"[bold #39FF14]run started[/bold #39FF14] "
            f"[dim]dir={escape(str(self.working_directory))} model={escape(cfg.model)} url={escape(cfg.base_url)}[/dim]"
        )
        if self.verbose:
            self._log_line(f"[dim]prompt:[/dim] {escape(prompt)}")

        self._cancel_event = threading.Event()
        self._run_agent_worker(
            api_key=cfg.api_key,
            base_url=cfg.base_url,
            model=cfg.model,
            prompt=prompt,
            working_directory=self.working_directory,
            cancel_event=self._cancel_event,
        )

    @work(thread=True, exclusive=True)
    def _run_agent_worker(
        self,
        api_key: str,
        base_url: str,
        model: str,
        prompt: str,
        working_directory: Path,
        cancel_event: threading.Event,
    ) -> None:
        client = create_client(api_key, base_url=base_url)

        def on_event(event: AgentEvent) -> None:
            if self._unmounted:
                return
            try:
                self.call_from_thread(self._handle_agent_event, event)
            except RuntimeError:
                pass

        try:
            run_agent_turn(
                client=client,
                messages=self.messages,
                user_prompt=prompt,
                working_directory=working_directory,
                model=model,
                max_iters=MAX_ITERS,
                on_event=on_event,
                cancel_event=cancel_event,
            )
        except Exception as exc:  # noqa
            if not self._unmounted:
                try:
                    self.call_from_thread(self._handle_unexpected_worker_error, str(exc))
                except RuntimeError:
                    pass

    def _handle_unexpected_worker_error(self, message: str) -> None:
        self._log_line(f"[bold #E06C75][fatal][/bold #E06C75] {escape(message)}")
        self._append_system_note(message, is_error=True)
        self._set_running_state(False)

    def _handle_agent_event(self, event: AgentEvent) -> None:
        if isinstance(event, TurnStarted):
            self._current_iter = event.iteration
            self._thinking_text = "Working..."
            self._render_thinking_line()
            self._update_metrics_label()
            self._log_line(
                f"[bold #39FF14][iter {event.iteration}/{event.max_iters}][/bold #39FF14] calling model..."
            )

        elif isinstance(event, UsageReported):
            self._total_prompt_tokens += event.prompt_tokens
            self._total_completion_tokens += event.completion_tokens
            self._render_thinking_line()
            self._update_metrics_label()
            if self.verbose:
                self._log_line(
                    f"[magenta][tokens][/magenta] prompt={event.prompt_tokens} "
                    f"completion={event.completion_tokens} total={event.total_tokens}"
                )

        elif isinstance(event, ToolCallStarted):
            self._tools_in_run += 1
            self._turn_tool_names.append(event.name)
            display_name = TOOL_DISPLAY_NAMES.get(event.name, event.name)
            self._thinking_text = f"Running {display_name}..."
            self._render_thinking_line()
            self._update_metrics_label()
            self._append_tool_start(event.call_id, event.name, event.arguments)

            args_str = (
                json.dumps(event.arguments, ensure_ascii=False)
                if self.verbose
                else _format_args_compact(event.arguments)
            )
            self._log_line(
                f"[#E5A93C][call][/#E5A93C] [bold]{escape(event.name)}[/bold] "
                f"{escape(_truncate(args_str, MAX_LOG_RESULT_CHARS))}"
            )

        elif isinstance(event, ToolCallFinished):
            self._update_tool_finish(event)
            status_tag = "[#E06C75][err][/#E06C75]" if event.is_error else "[#7BB274][ok][/#7BB274]"
            self._log_line(
                f"{status_tag} [bold]{escape(event.name)}[/bold] ({event.duration_ms:.0f} ms, {len(event.result)} chars)"
            )
            if self.verbose or event.is_error:
                preview = _truncate(event.result, MAX_LOG_RESULT_CHARS)
                self._log_line(f"[dim]->[/dim] {escape(preview)}")

        elif isinstance(event, AgentError):
            self._log_line(
                f"[bold #E06C75][err iter {event.iteration}][/bold #E06C75] {escape(event.message)}"
            )

        elif isinstance(event, AgentCompleted):
            metadata = None
            if self.verbose or self._turn_tool_names:
                total_tokens = event.total_prompt_tokens + event.total_completion_tokens
                metadata = (
                    f"{event.iterations} iter(s) | "
                    f"{len(self._turn_tool_names)} tool(s) | "
                    f"{total_tokens} tokens"
                )
            self._append_assistant_turn(event.content, metadata=metadata)
            self._log_line(
                f"[bold #7BB274]done[/bold #7BB274] in {event.iterations} iter(s) "
                f"(prompt={event.total_prompt_tokens}, completion={event.total_completion_tokens})"
            )
            self._set_running_state(False)

        elif isinstance(event, AgentMaxIterationsReached):
            msg = f"Maximum iterations ({event.max_iters}) reached without a final response."
            self._append_system_note(msg, is_error=True)
            self._log_line(f"[bold #E06C75]stopped:[/bold #E06C75] {escape(msg)}")
            self._set_running_state(False)

        elif isinstance(event, AgentCancelled):
            msg = f"Stopped after iteration {event.iterations}."
            self._append_system_note(msg)
            self._log_line(f"[bold #E5A93C]cancelled:[/bold #E5A93C] {escape(msg)}")
            self._set_running_state(False)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="ai-agent-ui",
        description="Terminal UI for ai-agent",
    )
    parser.add_argument(
        "directory",
        nargs="?",
        default=None,
        help="Starting working directory (defaults to current directory)",
    )
    parser.add_argument(
        "--dir",
        "-d",
        dest="dir_flag",
        default=None,
        help="Starting working directory (overrides positional directory)",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable verbose tool and token logs on startup",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help=f"OpenAI-compatible API base URL (env: {BASE_URL_ENV_VAR}, default: {DEFAULT_BASE_URL})",
    )
    parser.add_argument(
        "--model",
        default=None,
        help=f"Model ID to use (env: {MODEL_ENV_VAR}, default: {DEFAULT_MODEL})",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    target = args.dir_flag or args.directory or os.getcwd()
    working_dir = Path(target).expanduser()
    if not working_dir.exists() or not working_dir.is_dir():
        print(
            f"Error: working directory does not exist or is not a directory: {working_dir}",
            file=sys.stderr,
        )
        sys.exit(2)

    app = AgentTUI(
        working_directory=working_dir.resolve(),
        verbose=args.verbose,
        base_url=args.base_url,
        model=args.model,
    )
    app.run()


if __name__ == "__main__":
    main()
