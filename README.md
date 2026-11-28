This project can be run as a one-shot CLI (`ai-agent`) or an interactive terminal UI (`ai-agent-ui`).

## Install locally

From the project directory:

```bash
uv tool install .
```

## Terminal UI (`ai-agent-ui`)

Start the terminal UI from any directory:

```bash
ai-agent-ui
```

You can also pass a working directory, provider endpoint, model, and `--verbose`:

```bash
ai-agent-ui /path/to/your-project --verbose
ai-agent-ui --base-url https://api.openai.com/v1 --model gpt-4o-mini
```

For development without a global install:

```bash
uv sync
uv run ai-agent-ui
```

### UI controls

- `Ctrl+D` or `/dir [path]` to change the working directory
- `Ctrl+K` or `/key` (`/provider`) to set `LLM_API_KEY`, `LLM_BASE_URL`, and `LLM_MODEL` (session-only, workspace `.env`, or `~/.config/ai-agent/.env`)
- `/model <name>` and `/base-url <url>` to switch model or provider endpoint for the session
- `Ctrl+V` or `/verbose` to toggle verbose tool arguments, output, and token counts
- `Ctrl+O` or `/logs` to toggle the log pane
- `Ctrl+L` or `/clear` to reset the conversation
- `Esc` to stop a running turn, `Ctrl+Q` or `/quit` to exit

## One-shot CLI (`ai-agent`)

Run a single prompt from any workspace:

```bash
ai-agent "Explain the files in this directory" --verbose
```

Or override the provider and model:

```bash
ai-agent "Explain this project" --base-url https://api.openai.com/v1 --model gpt-4o-mini
```

### Provider configuration

Both tools work with any OpenAI-compatible API endpoint using these environment variables (or `.env` entries):

- `LLM_API_KEY`: API key for your provider (required; for local servers like Ollama, any non-empty value such as `ollama` works)
- `LLM_BASE_URL`: OpenAI-compatible base URL (defaults to `https://openrouter.ai/api/v1`)
- `LLM_MODEL`: model ID to request (defaults to `openrouter/free`)

For example, create a `.env` file in the directory where the command is run (or configure via `/key` in `ai-agent-ui`):

```dotenv
LLM_API_KEY=your-api-key
LLM_BASE_URL=https://openrouter.ai/api/v1
LLM_MODEL=openrouter/free
```

Do not commit `.env` or share API keys.
For development without a global install:

```bash
uv sync
uv run ai-agent "Summarize this project"
```
