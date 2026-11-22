import os
import subprocess

from openai.types.chat import ChatCompletionToolUnionParam


def run_python_file(working_directory: str, file_path: str, args: list[str] | None = None) -> str:
    try:
        abs_working_dir: str = os.path.abspath(working_directory)
        abs_file_path: str = os.path.normpath(os.path.join(abs_working_dir, file_path))
    
        if os.path.commonpath([abs_working_dir, abs_file_path]) != abs_working_dir:
            return f'Error: Cannot execute "{file_path}" as it is outside the permitted working directory'
        
        if not os.path.isfile(abs_file_path):
           return  f'Error: "{file_path}" does not exist or is not a regular file'
    
        if not file_path.endswith(".py"):
            return f'Error: "{file_path}" is not a Python file'
    
        command = ["python", abs_file_path]
        if args:
            command.extend(args)
    
        completed_process: subprocess.CompletedProcess[str] = subprocess.run(
            command,
            cwd=abs_working_dir,
            capture_output=True,
            text=True,
            timeout=30,
            check=False
        )
    
        output_parts: list[str] = []
        
        if completed_process.returncode != 0:
            output_parts.append(f"Process exited with code {completed_process.returncode}")
        
        if not completed_process.stdout and not completed_process.stderr:
            output_parts.append("No output produced")
        else:
            if completed_process.stdout:
                output_parts.append(f"STDOUT:\n{completed_process.stdout}")
            if completed_process.stderr:
                output_parts.append(f"STDERR:\n{completed_process.stderr}")
        
        return "\n".join(output_parts)
    except Exception as e: # noqa
        return f"Error: executing Python file: {e}"

schema_run_python_file: ChatCompletionToolUnionParam = {
    "type": "function",
    "function": {
        "name": "run_python_file",
        "description": "Runs the mentioned python file passed through arguements along with other commands (if provided)",
        "parameters": {
            "required" : ["file_path"],
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "Relative path of the file to work on",
                },
                "args": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional list of arguements passed along",
                }
            },
        },
    },
}