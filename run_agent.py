"""
Main entry point for the XC functional discovery agent.

Usage:
    python run_agent.py [options]

Options:
    --max-iterations INT     Number of LLM iterations (default: 50)
    --model STR              Claude model ID (default: claude-opus-4-6)
    --run-scf                Enable Layer 3 self-consistent evaluation
    --basis STR              Basis set (default: aug-cc-pVDZ)
    --log-file STR           Path to JSONL log file (auto-generated if not set)
    --analyze LOG_FILE       Analyze an existing log file instead of running
"""

import argparse
import os
import sys


def run(args):
    from agent.loop import AgentLoop

    if args.model is None:
        args.model = "google/gemini-2.5-flash" if args.backend == "openrouter" else "llama3.1:8b"

    loop = AgentLoop(
        max_iterations=args.max_iterations,
        run_scf=args.run_scf,
        basis=args.basis,
        model=args.model,
        backend=args.backend,
        ollama_url=args.ollama_url,
        ollama_timeout=args.ollama_timeout,
        log_file=args.log_file,
        iteration_delay=args.iteration_delay,
    )
    best = loop.run()
    return best


def analyze(log_file: str):
    """Post-run analysis: trajectory plot + expression analysis."""
    from analysis.visualize import (
        plot_trajectory, load_best_from_log, analyze_expression, plot_enhancement_heatmap
    )
    from harness.parser import parse_expression

    print(f"Analyzing {log_file}")

    best = load_best_from_log(log_file)
    if best is None:
        print("No successful iterations found in log.")
        return

    print(f"\nBest expression: {best['expression']}")
    print(f"Best frozen MAE: {best['frozen_mae_kcal']:.3f} kcal/mol")

    # Expression analysis
    print("\n=== Expression Analysis ===")
    analysis = analyze_expression(best["expression"])
    for k, v in analysis.items():
        if k != "diff_from_pbe":
            print(f"  {k}: {v}")

    # Trajectory plot
    out_dir = os.path.dirname(log_file)
    base = os.path.splitext(os.path.basename(log_file))[0]

    plot_trajectory(log_file, output_path=os.path.join(out_dir, f"{base}_trajectory.png"))

    # Heatmap of best functional
    parse_result = parse_expression(best["expression"])
    if parse_result.success:
        plot_enhancement_heatmap(
            parse_result.callable_fn,
            title=f"Best F_xc (MAE={best['frozen_mae_kcal']:.2f} kcal/mol)",
            output_path=os.path.join(out_dir, f"{base}_heatmap.png"),
        )


def main():
    parser = argparse.ArgumentParser(description="XC Functional Discovery Agent")
    parser.add_argument("--max-iterations", type=int, default=50)
    parser.add_argument("--backend", default="openrouter", choices=["openrouter", "ollama"],
                        help="LLM backend to use")
    parser.add_argument("--model", default=None,
                        help="Model name (default: google/gemini-2.5-flash for openrouter, llama3.1:8b for ollama)")
    parser.add_argument("--ollama-url", default="http://localhost:11434",
                        help="Ollama base URL (default: http://localhost:11434)")
    parser.add_argument("--ollama-timeout", type=int, default=300,
                        help="Ollama request timeout in seconds (default: 300)")
    parser.add_argument("--iteration-delay", type=int, default=60,
                        help="Seconds to wait between iterations (default: 60, useful for free-tier rate limits)")
    parser.add_argument("--run-scf", action="store_true")
    parser.add_argument("--basis", default="aug-cc-pVDZ")
    parser.add_argument("--log-file", default=None)
    parser.add_argument("--analyze", default=None, metavar="LOG_FILE",
                        help="Analyze an existing log file")

    args = parser.parse_args()

    if args.analyze:
        analyze(args.analyze)
    else:
        # Check reference data exists
        data_dir = os.path.join(os.path.dirname(__file__), "data")
        baselines = os.path.join(data_dir, "baselines.json")
        if not os.path.exists(baselines):
            print("WARNING: Reference data not found.")
            print("Run: python generate_reference.py")
            print("before starting the agent loop.\n")
            if not os.path.exists(data_dir) or not any(
                f.endswith(".h5") for f in os.listdir(data_dir)
            ):
                print("No HDF5 files found in data/. Generating reference data first...")
                import subprocess
                ret = subprocess.run([sys.executable, "generate_reference.py"], cwd=os.path.dirname(__file__))
                if ret.returncode != 0:
                    print("Reference data generation failed. Exiting.")
                    sys.exit(1)

        run(args)


if __name__ == "__main__":
    main()
