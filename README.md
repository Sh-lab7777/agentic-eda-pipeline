# 🤖 Agentic AI Pipeline to Automate EDA

An autonomous AI agent, built on **Groq's free API** and its OpenAI-compatible
tool-calling format, that performs Exploratory Data Analysis (EDA) on any
CSV dataset — with no hardcoded analysis script. The agent decides for
itself which analyses to run, in what order, and writes a final markdown
report summarizing its findings.

> Uses Groq (https://console.groq.com) because it has a generous free tier
> and blazing-fast inference — great for a portfolio project with zero cost.

## How it works

Instead of writing a fixed EDA script, this project gives Claude a toolbox:

| Tool | What it does |
|---|---|
| `dataset_overview` | Shape, columns, dtypes, memory usage |
| `missing_value_report` | Missing value counts & percentages per column |
| `summary_statistics` | Descriptive stats for numeric & categorical columns |
| `correlation_analysis` | Correlation matrix + strongest pairs + heatmap image |
| `detect_outliers` | IQR-based outlier detection for a given column |
| `plot_distribution` | Histogram / bar chart for a given column |
| `save_final_report` | Saves the agent's markdown EDA report |

The agent is given a system prompt describing its goal, then runs in a loop:
it calls the LLM (via Groq) → the model requests a tool → the tool runs
locally → the result is sent back to the model → repeat, until the agent
calls `save_final_report` with its conclusions.

```
User → Agent → LLM (decides next tool) → Tool executes → Result → LLM
                                   ↑_______________________________|
                                   (loops until save_final_report is called)
```

## Project structure

```
agentic-eda-pipeline/
├── main.py                 # CLI entry point
├── src/
│   ├── agent.py             # Agent loop + tool schemas + system prompt
│   └── eda_tools.py         # The actual EDA functions (tool implementations)
├── data/
│   └── sample_dataset.csv   # Sample HR dataset to try the pipeline on
├── outputs/                 # Generated reports & plots land here
├── requirements.txt
└── .env.example
```

## Setup

1. **Clone the repo**
   ```bash
   git clone https://github.com/<your-username>/agentic-eda-pipeline.git
   cd agentic-eda-pipeline
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Add your Groq API key (free)**
   ```bash
   cp .env.example .env
   # then edit .env and paste your key from https://console.groq.com/keys
   ```
   Sign up is free and no credit card is required. The free tier is more
   than enough to run this pipeline.

## Usage

Run the agent on the included sample dataset:

```bash
python main.py --csv data/sample_dataset.csv
```

Or on your own CSV file:

```bash
python main.py --csv path/to/your_data.csv
```

You'll see the agent's reasoning and tool calls printed live in the
terminal. Once it finishes, check the `outputs/` folder for:

- `eda_report.md` — the final written analysis and recommendations
- `correlation_heatmap.png` — correlation heatmap (if generated)
- `distribution_<column>.png` — distribution plots for columns the agent investigated

## Example output

The sample dataset is a synthetic HR dataset (500 employees) with
intentionally injected missing values and salary outliers, so you can see
the agent catch and report on real data quality issues.

## Why "agentic"?

This isn't a fixed script that always runs the same 5 steps. The agent:
- Chooses which columns are worth investigating based on what it finds
- Decides how many tool calls it needs
- Adapts its report structure based on the actual data quality issues present

That's the core difference between a traditional automation script and an
**agentic** pipeline — the model is doing the planning, not just the
execution.

## Tech stack

- [Groq API](https://console.groq.com/docs) — free, fast LLM inference with OpenAI-compatible tool calling
- Model: `llama-3.3-70b-versatile`
- pandas / numpy — data manipulation
- matplotlib — visualizations
- python-dotenv — environment variable management

## License

MIT — free to use and modify.
