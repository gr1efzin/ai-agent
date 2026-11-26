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

You can also pass a working directory and `--verbose`:

```bash
ai-agent-ui /path/to/your-project --verbose
```

For development without a global install:

```bash
uv sync
uv run ai-agent-ui
```

### UI controls

- `Ctrl+D` or `/dir [path]` to change the working directory
- `Ctrl+K` or `/key` to set `LLM_API_KEY` (session-only, workspace `.env`, or `~/.config/ai-agent/.env`)
- `Ctrl+V` or `/verbose` to toggle verbose tool arguments, output, and token counts
- `Ctrl+O` or `/logs` to toggle the log pane
- `Ctrl+L` or `/clear` to reset the conversation
- `Esc` to stop a running turn, `Ctrl+Q` or `/quit` to exit

## One-shot CLI (`ai-agent`)

Run a single prompt from any workspace:

```bash
ai-agent "Explain the files in this directory" --verbose
```

Set `LLM_API_KEY` in the environment, in a `.env` file in the directory where `ai-agent` is run, or in `~/.config/ai-agent/.env`. Tool calls operate relative to the current working directory.

For example:

```bash
uv tool install /path/to/ai-agent
cd /path/to/your-project
export LLM_API_KEY="your-api-key"
ai-agent "Explain this project"
```

Or create a `.env` file in the directory where the command is run:

```dotenv
LLM_API_KEY=your-api-key
```

Do not commit `.env` or share API keys.
For development without a global install:

```bash
uv sync
uv run ai-agent "Summarize this project"
```
