"""
agent.py
--------
The agentic core. This module wires up a Groq-hosted LLM with a set of EDA
"tools" (see eda_tools.py). The agent decides, on its own, which analyses
to run and in what order, then writes a final markdown report summarizing
its findings.

Groq (https://console.groq.com) offers a generous free tier and an
OpenAI-compatible tool-calling format, so this agent uses the official
`groq` Python SDK.
"""

import os
import json
from groq import Groq
from . import eda_tools

MODEL = "llama-3.3-70b-versatile"  # free-tier friendly, strong tool-use support on Groq

SYSTEM_PROMPT = """You are an autonomous data analyst agent. You have been given \
a set of tools to explore a tabular dataset (CSV file) that has already been loaded.

Your job:
1. Investigate the dataset using the available tools (overview, missing values, \
summary statistics, correlations, outliers, distributions of the most important \
columns).
2. Decide yourself which columns are worth a closer look (e.g. columns with many \
missing values, highly skewed distributions, or strong correlations).
3. Once you have gathered enough evidence, call `save_final_report` exactly once \
with a well-structured markdown report. The report must include:
   - A short dataset overview
   - Key data quality issues (missing values, outliers)
   - Key statistical insights and notable correlations
   - 3-5 concrete recommendations for a data scientist working with this data
4. Do not call `save_final_report` until you have used at least the overview, \
missing value, summary statistics, and correlation tools at least once.
5. Be efficient: don't call the same tool with the same arguments twice.
"""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "dataset_overview",
            "description": "Get shape, column names, dtypes, and memory usage of the dataset.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "missing_value_report",
            "description": "Get count and percentage of missing values per column.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "summary_statistics",
            "description": "Get descriptive statistics for numeric and categorical columns.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "correlation_analysis",
            "description": "Compute a correlation matrix for numeric columns and return the strongest correlated pairs, plus save a heatmap image.",
            "parameters": {
                "type": "object",
                "properties": {
                    "method": {
                        "type": "string",
                        "enum": ["pearson", "spearman", "kendall"],
                        "description": "Correlation method to use (default pearson).",
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "detect_outliers",
            "description": "Detect outliers in a specific numeric column using the IQR method.",
            "parameters": {
                "type": "object",
                "properties": {"column": {"type": "string", "description": "Name of the numeric column to check."}},
                "required": ["column"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "plot_distribution",
            "description": "Save a distribution plot (histogram for numeric, bar chart for categorical) for a specific column.",
            "parameters": {
                "type": "object",
                "properties": {"column": {"type": "string", "description": "Name of the column to plot."}},
                "required": ["column"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_final_report",
            "description": "Save the final EDA report as a markdown file. Call this exactly once, as the last step.",
            "parameters": {
                "type": "object",
                "properties": {
                    "markdown_content": {
                        "type": "string",
                        "description": "The full markdown-formatted EDA report.",
                    }
                },
                "required": ["markdown_content"],
            },
        },
    },
]


class EDAAgent:
    def __init__(self, api_key: str | None = None):
        self.client = Groq(api_key=api_key or os.environ.get("GROQ_API_KEY"))
        self.df = None

    def _execute_tool(self, name: str, tool_input: dict) -> dict:
        """Dispatch a tool call to the matching function in eda_tools.py."""
        if name == "dataset_overview":
            return eda_tools.dataset_overview(self.df)
        elif name == "missing_value_report":
            return eda_tools.missing_value_report(self.df)
        elif name == "summary_statistics":
            return eda_tools.summary_statistics(self.df)
        elif name == "correlation_analysis":
            method = tool_input.get("method", "pearson")
            return eda_tools.correlation_analysis(self.df, method=method)
        elif name == "detect_outliers":
            return eda_tools.detect_outliers(self.df, tool_input["column"])
        elif name == "plot_distribution":
            return eda_tools.plot_distribution(self.df, tool_input["column"])
        elif name == "save_final_report":
            return eda_tools.save_final_report(tool_input["markdown_content"])
        else:
            return {"error": f"Unknown tool: {name}"}

    def run_eda(self, csv_path: str, max_turns: int = 15) -> str:
        """Run the full agentic EDA loop on a CSV file. Returns the path to the final report."""
        print(f"[agent] Loading dataset from {csv_path} ...")
        self.df = eda_tools.load_dataset(csv_path)
        print(f"[agent] Loaded dataset with shape {self.df.shape}")

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"A dataset has been loaded from '{os.path.basename(csv_path)}'. "
                    "Explore it thoroughly using your tools and produce a final EDA report."
                ),
            },
        ]

        report_path = None
        for turn in range(max_turns):
            print(f"[agent] --- Turn {turn + 1} ---")
            response = self.client.chat.completions.create(
                model=MODEL,
                messages=messages,
                tools=TOOLS,
                tool_choice="auto",
                max_tokens=2000,
            )

            choice = response.choices[0]
            msg = choice.message
            tool_calls = msg.tool_calls

            # Append the assistant's message (with tool_calls, if any) to history
            messages.append(msg.model_dump(exclude_none=True))

            if not tool_calls:
                # Agent finished talking without using a tool this turn
                if msg.content:
                    print(f"[agent] {msg.content}")
                if report_path:
                    break
                # nudge the agent to keep going if it stopped early
                messages.append(
                    {
                        "role": "user",
                        "content": "Please continue your analysis and remember to call save_final_report when done.",
                    }
                )
                continue

            if msg.content:
                print(f"[agent] {msg.content.strip()}")

            for call in tool_calls:
                name = call.function.name
                try:
                    args = json.loads(call.function.arguments) if call.function.arguments else {}
                    if not isinstance(args, dict):
                        args = {}
                except json.JSONDecodeError:
                    args = {}

                print(f"[agent] -> calling tool: {name}({json.dumps(args)})")
                result = self._execute_tool(name, args)
                if name == "save_final_report":
                    report_path = result.get("report_saved_to")

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": json.dumps(result, default=str),
                    }
                )

            if report_path:
                print(f"[agent] Final report saved to {report_path}")
                break

        if not report_path:
            print("[agent] Warning: max turns reached without a final report being saved.")

        return report_path