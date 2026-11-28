import argparse
import os
import sys

from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam

from agent import (
    AgentCompleted,
    AgentError,
    AgentEvent,
    AgentMaxIterationsReached,
    ToolCallFinished,
    ToolCallStarted,
    UsageReported,
    create_client,
    create_initial_messages,
    load_cli_config,
    run_agent_turn,
)
from config import DEFAULT_BASE_URL, DEFAULT_MODEL, MAX_ITERS


def main() -> None:
    parser = argparse.ArgumentParser(description="ai-agent")
    parser.add_argument("user_prompt", type=str, help="User prompt")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose output")
    parser.add_argument(
        "--base-url",
        default=None,
        help=f"OpenAI-compatible API base URL (env: LLM_BASE_URL, default: {DEFAULT_BASE_URL})",
    )
    parser.add_argument(
        "--model",
        default=None,
        help=f"Model ID to use (env: LLM_MODEL, default: {DEFAULT_MODEL})",
    )
    args = parser.parse_args()

    cfg = load_cli_config(
        working_directory=os.getcwd(),
        base_url=args.base_url,
        model=args.model,
    )
    if not cfg.api_key:
        raise RuntimeError("LLM_API_KEY environment variable not set")

    client: OpenAI = create_client(cfg.api_key, base_url=cfg.base_url)
    messages: list[ChatCompletionMessageParam] = create_initial_messages()

    if args.verbose:
        print(f"User prompt: {args.user_prompt}\n")

    def handle_event(event: AgentEvent) -> None:
        if isinstance(event, UsageReported) and args.verbose:
            print("Prompt tokens:", event.prompt_tokens)
            print("Response tokens:", event.completion_tokens)
        elif isinstance(event, ToolCallStarted):
            if not args.verbose:
                print(f" - Calling function: {event.name}")
            else:
                print(f" - Calling function: {event.name}({event.arguments})")
        elif isinstance(event, ToolCallFinished) and args.verbose:
            print(f"-> {event.result}")
        elif isinstance(event, AgentError):
            print(f"Error in generate_content: {event.message}")

    outcome = run_agent_turn(
        client=client,
        messages=messages,
        user_prompt=args.user_prompt,
        working_directory=os.getcwd(),
        model=cfg.model,
        max_iters=MAX_ITERS,
        on_event=handle_event,
    )

    if isinstance(outcome, AgentCompleted):
        print("Final response:")
        print(outcome.content)
        return

    if isinstance(outcome, AgentMaxIterationsReached):
        print(f"Maximum iterations ({MAX_ITERS}) reached")
        sys.exit(1)


if __name__ == "__main__":
    main()
