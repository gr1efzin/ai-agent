import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from dotenv import dotenv_values, load_dotenv, set_key
from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam

from call_function import available_functions, call_function, parse_tool_arguments
from config import DEFAULT_BASE_URL, DEFAULT_MODEL, MAX_ITERS
from prompts import system_prompt

API_KEY_ENV_VAR = "LLM_API_KEY"
BASE_URL_ENV_VAR = "LLM_BASE_URL"
MODEL_ENV_VAR = "LLM_MODEL"


@dataclass(frozen=True)
class ApiKeyStatus:
    api_key: str | None
    source: str
    masked: str

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)


@dataclass(frozen=True)
class LlmConfig:
    api_key: str | None
    key_source: str
    masked_key: str
    base_url: str
    base_url_source: str
    model: str
    model_source: str

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)


@dataclass(frozen=True)
class TurnStarted:
    iteration: int
    max_iters: int


@dataclass(frozen=True)
class UsageReported:
    iteration: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


@dataclass(frozen=True)
class ToolCallStarted:
    iteration: int
    call_id: str
    name: str
    arguments: dict


@dataclass(frozen=True)
class ToolCallFinished:
    iteration: int
    call_id: str
    name: str
    arguments: dict
    result: str
    is_error: bool
    duration_ms: float


@dataclass(frozen=True)
class AgentError:
    iteration: int
    message: str


@dataclass(frozen=True)
class AgentCompleted:
    content: str
    iterations: int
    total_prompt_tokens: int
    total_completion_tokens: int


@dataclass(frozen=True)
class AgentMaxIterationsReached:
    max_iters: int
    total_prompt_tokens: int
    total_completion_tokens: int


@dataclass(frozen=True)
class AgentCancelled:
    iterations: int
    total_prompt_tokens: int
    total_completion_tokens: int


AgentEvent = (
    TurnStarted
    | UsageReported
    | ToolCallStarted
    | ToolCallFinished
    | AgentError
    | AgentCompleted
    | AgentMaxIterationsReached
    | AgentCancelled
)


def mask_api_key(api_key: str | None) -> str:
    if not api_key:
        return "Not set"
    if len(api_key) <= 8:
        return "*" * len(api_key)
    return f"{api_key[:4]}...{api_key[-4:]}"


def get_global_env_path() -> Path:
    xdg_config = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg_config).expanduser() if xdg_config else Path.home() / ".config"
    return base / "ai-agent" / ".env"


def _read_value_from_env_file(env_path: Path, env_var: str) -> str | None:
    if not env_path.is_file():
        return None
    values = dotenv_values(env_path)
    value = values.get(env_var)
    return value.strip() if value and value.strip() else None


def _resolve_setting(
    env_var: str,
    *,
    working_directory: str | Path | None = None,
    session_value: str | None = None,
    default: str | None = None,
) -> tuple[str | None, str]:
    """Resolve a setting in order: session override, env var, workspace .env, global config, default."""
    if session_value and session_value.strip():
        return session_value.strip(), "session"

    env_val = os.environ.get(env_var)
    if env_val and env_val.strip():
        return env_val.strip(), "env"

    target_dir = Path(working_directory) if working_directory is not None else Path.cwd()
    ws_val = _read_value_from_env_file(target_dir.resolve() / ".env", env_var)
    if ws_val:
        return ws_val, "workspace .env"

    global_val = _read_value_from_env_file(get_global_env_path(), env_var)
    if global_val:
        return global_val, "global .env"

    if default is not None:
        return default, "default"
    return None, "missing"


def resolve_api_key(
    working_directory: str | Path | None = None,
    session_api_key: str | None = None,
) -> ApiKeyStatus:
    api_key, source = _resolve_setting(
        API_KEY_ENV_VAR,
        working_directory=working_directory,
        session_value=session_api_key,
    )
    return ApiKeyStatus(api_key=api_key, source=source, masked=mask_api_key(api_key))


def resolve_llm_config(
    working_directory: str | Path | None = None,
    *,
    session_api_key: str | None = None,
    session_base_url: str | None = None,
    session_model: str | None = None,
) -> LlmConfig:
    key_status = resolve_api_key(
        working_directory=working_directory,
        session_api_key=session_api_key,
    )
    base_url, base_url_source = _resolve_setting(
        BASE_URL_ENV_VAR,
        working_directory=working_directory,
        session_value=session_base_url,
        default=DEFAULT_BASE_URL,
    )
    model, model_source = _resolve_setting(
        MODEL_ENV_VAR,
        working_directory=working_directory,
        session_value=session_model,
        default=DEFAULT_MODEL,
    )
    return LlmConfig(
        api_key=key_status.api_key,
        key_source=key_status.source,
        masked_key=key_status.masked,
        base_url=base_url or DEFAULT_BASE_URL,
        base_url_source=base_url_source,
        model=model or DEFAULT_MODEL,
        model_source=model_source,
    )


def load_cli_env() -> str | None:
    load_dotenv()
    return resolve_api_key(working_directory=os.getcwd()).api_key


def load_cli_config(
    working_directory: str | Path | None = None,
    *,
    base_url: str | None = None,
    model: str | None = None,
) -> LlmConfig:
    load_dotenv()
    return resolve_llm_config(
        working_directory=working_directory or os.getcwd(),
        session_base_url=base_url,
        session_model=model,
    )


def save_llm_config(
    target: Literal["workspace", "global"],
    working_directory: str | Path | None = None,
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
) -> Path:
    updates: dict[str, str] = {}
    for env_var, value in (
        (API_KEY_ENV_VAR, api_key),
        (BASE_URL_ENV_VAR, base_url),
        (MODEL_ENV_VAR, model),
    ):
        if value is not None and value.strip():
            updates[env_var] = value.strip()

    if not updates:
        raise ValueError("At least one setting must be non-empty")

    if target == "workspace":
        base = Path(working_directory or os.getcwd()).resolve()
        env_path = base / ".env"
    elif target == "global":
        env_path = get_global_env_path()
    else:
        raise ValueError(f"Unsupported save target: {target}")

    env_path.parent.mkdir(parents=True, exist_ok=True)
    if not env_path.exists():
        env_path.touch(mode=0o600)
    else:
        os.chmod(env_path, 0o600)

    for env_var, value in updates.items():
        set_key(str(env_path), env_var, value)
    os.chmod(env_path, 0o600)
    return env_path


def save_api_key(
    api_key: str,
    target: Literal["workspace", "global"],
    working_directory: str | Path | None = None,
) -> Path:
    clean_key = api_key.strip()
    if not clean_key:
        raise ValueError("API key cannot be empty")
    return save_llm_config(
        target=target,
        working_directory=working_directory,
        api_key=clean_key,
    )


def create_client(api_key: str, base_url: str = DEFAULT_BASE_URL) -> OpenAI:
    return OpenAI(base_url=base_url, api_key=api_key)


def create_initial_messages() -> list[ChatCompletionMessageParam]:
    return [{"role": "system", "content": system_prompt}]


def run_agent_turn(
    client: OpenAI,
    messages: list[ChatCompletionMessageParam],
    user_prompt: str,
    working_directory: str | Path | None = None,
    *,
    model: str = DEFAULT_MODEL,
    max_iters: int = MAX_ITERS,
    on_event: Callable[[AgentEvent], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> AgentCompleted | AgentMaxIterationsReached | AgentCancelled:
    emit = on_event or (lambda _event: None)
    resolved_dir = str(Path(working_directory).resolve()) if working_directory else os.getcwd()

    messages.append({"role": "user", "content": user_prompt})
    total_prompt_tokens = 0
    total_completion_tokens = 0

    for iteration in range(1, max_iters + 1):
        if cancel_event is not None and cancel_event.is_set():
            result = AgentCancelled(
                iterations=iteration - 1,
                total_prompt_tokens=total_prompt_tokens,
                total_completion_tokens=total_completion_tokens,
            )
            emit(result)
            return result

        emit(TurnStarted(iteration=iteration, max_iters=max_iters))
        checkpoint = len(messages)

        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                tools=available_functions,
                temperature=0,
            )
            if not response.usage:
                raise RuntimeError("API response appears to be malformed")

            prompt_tokens = response.usage.prompt_tokens or 0
            completion_tokens = response.usage.completion_tokens or 0
            total_tokens = response.usage.total_tokens or (prompt_tokens + completion_tokens)
            total_prompt_tokens += prompt_tokens
            total_completion_tokens += completion_tokens
            emit(
                UsageReported(
                    iteration=iteration,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=total_tokens,
                )
            )

            message = response.choices[0].message
            messages.append(message)  # type: ignore[arg-type]

            if not message.tool_calls:
                if message.content:
                    completed = AgentCompleted(
                        content=message.content,
                        iterations=iteration,
                        total_prompt_tokens=total_prompt_tokens,
                        total_completion_tokens=total_completion_tokens,
                    )
                    emit(completed)
                    return completed
                continue

            for tool_call in message.tool_calls:
                if cancel_event is not None and cancel_event.is_set():
                    del messages[checkpoint:]
                    cancelled = AgentCancelled(
                        iterations=iteration,
                        total_prompt_tokens=total_prompt_tokens,
                        total_completion_tokens=total_completion_tokens,
                    )
                    emit(cancelled)
                    return cancelled

                if tool_call.type != "function":
                    continue

                parsed_args, _ = parse_tool_arguments(tool_call.function.arguments)
                emit(
                    ToolCallStarted(
                        iteration=iteration,
                        call_id=tool_call.id,
                        name=tool_call.function.name,
                        arguments=parsed_args,
                    )
                )

                started_at = time.perf_counter()
                result_message = call_function(
                    tool_call,
                    verbose=False,
                    working_directory=resolved_dir,
                    log_callback=lambda _msg: None,
                )
                duration_ms = (time.perf_counter() - started_at) * 1000.0

                content = result_message.get("content")
                if not content:
                    raise RuntimeError(
                        f"Empty function response for {tool_call.function.name}"
                    )

                emit(
                    ToolCallFinished(
                        iteration=iteration,
                        call_id=tool_call.id,
                        name=tool_call.function.name,
                        arguments=parsed_args,
                        result=content,
                        is_error=content.startswith("Error:"),
                        duration_ms=duration_ms,
                    )
                )
                messages.append(result_message)  # type: ignore[arg-type]

        except Exception as exc:  # noqa
            # Keep conversation valid for follow-up turns by rolling back incomplete tool calls.
            del messages[checkpoint:]
            emit(AgentError(iteration=iteration, message=str(exc)))

    max_reached = AgentMaxIterationsReached(
        max_iters=max_iters,
        total_prompt_tokens=total_prompt_tokens,
        total_completion_tokens=total_completion_tokens,
    )
    emit(max_reached)
    return max_reached
