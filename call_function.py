import json
import os
from collections.abc import Callable

from openai.types.chat import ChatCompletionToolUnionParam

from functions.get_file_content import get_file_content, schema_get_file_content
from functions.get_files_info import get_files_info, schema_get_files_info
from functions.run_python_file import run_python_file, schema_run_python_file
from functions.write_file import schema_write_file, write_file

available_functions: list[ChatCompletionToolUnionParam] = [
    schema_get_files_info,
    schema_get_file_content,
    schema_run_python_file,
    schema_write_file,
]

function_map: dict[str, Callable[..., str]] = {
    "get_file_content": get_file_content,
    "get_files_info": get_files_info,
    "write_file": write_file,
    "run_python_file": run_python_file,
}


def parse_tool_arguments(raw_arguments: str | None) -> tuple[dict, str | None]:
    """Parse JSON tool arguments, returning `(args_dict, error_message)`."""
    try:
        parsed = json.loads(raw_arguments or "{}")
    except json.JSONDecodeError as exc:
        return {}, f"Invalid JSON arguments: {exc}"
    if not isinstance(parsed, dict):
        return {}, "Tool arguments must decode to a JSON object"
    return parsed, None


def call_function(
    tool_call,
    verbose: bool = False,
    working_directory: str | None = None,
    log_callback: Callable[[str], None] | None = None,
) -> dict:
    """Execute a tool call inside `working_directory` and return a tool message."""
    function_name = tool_call.function.name
    function_args, parse_error = parse_tool_arguments(tool_call.function.arguments)

    emit = log_callback if log_callback is not None else print
    if not verbose:
        emit(f" - Calling function: {function_name}")
    else:
        emit(f" - Calling function: {function_name}({function_args})")

    if parse_error is not None:
        return {
            "role": "tool",
            "tool_call_id": tool_call.id,
            "content": f"Error: {parse_error}",
        }

    if function_name not in function_map:
        return {
            "role": "tool",
            "tool_call_id": tool_call.id,
            "content": f"Error: Unknown function: {function_name}",
        }

    call_args = dict(function_args)
    call_args["working_directory"] = working_directory or os.getcwd()

    try:
        result = function_map[function_name](**call_args)
    except TypeError as exc:
        result = f"Error: Invalid arguments for {function_name}: {exc}"

    return {
        "role": "tool",
        "tool_call_id": tool_call.id,
        "content": result,
    }
