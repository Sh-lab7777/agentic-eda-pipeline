"""
main.py
-------
CLI entry point for the Agentic AI EDA Pipeline.

Usage:
    python main.py --csv data/sample_dataset.csv
"""

import argparse
from dotenv import load_dotenv
from src.agent import EDAAgent

load_dotenv()  # loads GROQ_API_KEY from a local .env file if present


def main():
    parser = argparse.ArgumentParser(description="Run an autonomous AI agent to perform EDA on a CSV file.")
    parser.add_argument("--csv", type=str, default="data/sample_dataset.csv", help="Path to the CSV file to analyze.")
    parser.add_argument("--max-turns", type=int, default=15, help="Max agent turns before stopping.")
    args = parser.parse_args()

    agent = EDAAgent()
    report_path = agent.run_eda(args.csv, max_turns=args.max_turns)

    if report_path:
        print(f"\n✅ Done! Open the report here: {report_path}")
    else:
        print("\n⚠️ The agent did not produce a final report. Try increasing --max-turns.")


if __name__ == "__main__":
    main()
