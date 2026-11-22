This project can be run as a command-line tool.

## Install locally

From the project directory:

```bash
uv tool install .
```

Then run it from any workspace:

```bash
ai-agent "Explain the files in this directory" --verbose
```

Set `LLM_API_KEY` in the environment or in a `.env` file. The agent's
file tools use the directory where `ai-agent` is started as its working
directory.

For example:

``` 
uv tool install /path/to/ai-agent
cd /path/to/your-project
export LLM_API_KEY="you-api-key"
ai-agent "Explain this project"
```

Or create a `.env` file in the directory where the command is run:

```dotenv
LLM_API_KEY=their-api-key
```

Do not commit `.env` or share API keys.
For development without a global install:

```bash
uv sync
uv run ai-agent "Summarize this project"
```