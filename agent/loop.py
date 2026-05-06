"""
Phase 2.2–2.4 — Agent loop controller, conversation management, and logging.
"""

from __future__ import annotations
import json
import os
import re
import time
from datetime import datetime
from typing import List, Optional

from harness.feedback import evaluate, FeedbackObject
from molecules import TRAINING_SET, HOLDOUT_SET
from .backends import make_backend
from .prompts import SYSTEM_PROMPT, INITIAL_USER_PROMPT, format_iteration_prompt

LOGS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "logs")
os.makedirs(LOGS_DIR, exist_ok=True)

# Target MAE for early stopping (kcal/mol).
# Baselines on the CCSD(T)-HK reference (KS-τ consistent, 25-mol training):
#   LDA=313.8, SCAN=114.7, PBE=68.6. A single-pass smoke-test form with
#   zeta² modulation already reaches ~8.7 kcal/mol, so TARGET_MAE below that
#   demands actual iteration/structural improvement. Floor from inversion
#   basis error is ~1–2 kcal/mol, so going below ~3 chases noise.
TARGET_MAE = 5.0

# Maximum context history before summarizing early iterations
MAX_HISTORY_FULL = 20
KEEP_RECENT = 5


def parse_expression_tag(text: str) -> Optional[str]:
    """Extract the expression from <expression>...</expression> tags."""
    match = re.search(r"<expression>\s*(.*?)\s*</expression>", text, re.DOTALL | re.IGNORECASE)
    if match:
        expr = match.group(1).strip()
        # Collapse newlines in case the expression wrapped
        expr = " ".join(expr.split())
        return expr
    return None


def parse_reasoning_tag(text: str) -> Optional[str]:
    """Extract reasoning from <reasoning>...</reasoning> tags."""
    match = re.search(r"<reasoning>\s*(.*?)\s*</reasoning>", text, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return None


def parse_initial_params_tag(text: str) -> Optional[dict]:
    """Extract initial parameter guesses from <initial_params>...</initial_params> tags.
    Content should be a JSON object, e.g. {"a": 0.07, "b": 6.0}."""
    match = re.search(r"<initial_params>\s*(.*?)\s*</initial_params>", text, re.DOTALL | re.IGNORECASE)
    if not match:
        return None
    try:
        return json.loads(match.group(1).strip())
    except Exception:
        return None


def summarize_early_history(history: List[dict]) -> str:
    """Compact summary of early history entries."""
    summary_lines = ["[EARLY ITERATION SUMMARY]"]
    for i, msg in enumerate(history):
        if msg["role"] == "assistant":
            expr = parse_expression_tag(msg["content"]) or "?"
            summary_lines.append(f"  Iter {i//2}: proposed {expr}")
    return "\n".join(summary_lines)


class AgentLoop:
    def __init__(
        self,
        max_iterations: int = 50,
        run_scf: bool = False,
        basis: str = "aug-cc-pVDZ",
        model: str = "google/gemini-2.5-flash",
        backend: str = "openrouter",
        ollama_url: str = "http://localhost:11434",
        ollama_timeout: int = 300,
        log_file: Optional[str] = None,
        holdout_check_every: int = 10,
        frozen_mae_threshold_factor: float = 2.0,
        iteration_delay: int = 0,
    ):
        self.max_iterations = max_iterations
        self.run_scf = run_scf
        self.basis = basis
        self.model = model
        self.frozen_mae_threshold_factor = frozen_mae_threshold_factor
        self.holdout_check_every = holdout_check_every
        self.iteration_delay = iteration_delay

        self._backend = make_backend(backend, model, ollama_url, ollama_timeout=ollama_timeout)

        self.history: List[dict] = []
        self.best: Optional[dict] = None  # {iteration, expression, frozen_mae_kcal, feedback}

        # Training and holdout molecule lists
        self.training_molecules = sorted(TRAINING_SET)
        self.holdout_molecules  = sorted(HOLDOUT_SET)

        # Log file
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_file = log_file or os.path.join(LOGS_DIR, f"run_{timestamp}.jsonl")
        self._log_fh = open(self.log_file, "a")
        print(f"Logging to: {self.log_file}")

    def _llm_complete(self) -> str:
        """Call the configured LLM backend with the current conversation history."""
        return self._backend.complete(self.history, SYSTEM_PROMPT)

    def _update_best(self, iteration: int, expression: str, feedback: FeedbackObject):
        """Update running best if this result improves on it."""
        if feedback.frozen_mae_kcal is None:
            return
        import math
        if not math.isfinite(feedback.frozen_mae_kcal):
            return
        current_best_mae = self.best["frozen_mae_kcal"] if self.best else float("inf")
        if feedback.frozen_mae_kcal < current_best_mae:
            # Store the optimized expression (with values substituted) as the canonical best.
            # Also store the template so the LLM can see the form.
            best_expr = feedback.optimized_expression or expression
            self.best = {
                "iteration": iteration,
                "expression": best_expr,
                "form_template": expression if feedback.optimized_expression else None,
                "optimized_params": feedback.optimized_params,
                "frozen_mae_kcal": feedback.frozen_mae_kcal,
                "sc_mae_kcal": feedback.sc_mae_kcal,
            }
            print(f"  *** New best: {feedback.frozen_mae_kcal:.3f} kcal/mol ***")

    def _log_iteration(self, iteration: int, expression: Optional[str], feedback: Optional[FeedbackObject], extra: dict = {}):
        """Write a JSONL record for this iteration."""
        record = {
            "iteration": iteration,
            "timestamp": datetime.now().isoformat(),
            "expression": expression,
            "feedback": feedback.to_dict() if feedback else None,
            "best_so_far": self.best,
            **extra,
        }
        self._log_fh.write(json.dumps(record, default=str) + "\n")
        self._log_fh.flush()

    def _check_holdout(self, iteration: int, expression: str, parse_result):
        """Evaluate current best on held-out molecules and flag potential overfitting."""
        if parse_result is None or not parse_result.success:
            return
        import numpy as np
        from harness.frozen_density import evaluate_frozen_density
        ho_mae, _, _ = evaluate_frozen_density(parse_result.callable_fn, self.holdout_molecules)
        train_mae = self.best["frozen_mae_kcal"] if self.best else None
        overfit_flag = (
            train_mae is not None and
            np.isfinite(ho_mae) and
            np.isfinite(train_mae) and
            ho_mae > 1.5 * train_mae
        )
        msg = (
            f"Holdout check at iter {iteration}: "
            f"holdout MAE={ho_mae:.3f}, train MAE={train_mae:.3f}"
            + (" [OVERFIT WARNING]" if overfit_flag else "")
        )
        print(f"  {msg}")
        self._log_fh.write(json.dumps({
            "iteration": iteration, "holdout_check": True,
            "holdout_mae": ho_mae, "train_mae": train_mae,
            "overfit_warning": overfit_flag,
        }) + "\n")
        self._log_fh.flush()

    def _maybe_summarize_history(self):
        """Summarize early history if context is getting long."""
        if len(self.history) > MAX_HISTORY_FULL * 2:
            early = self.history[:-KEEP_RECENT * 2]
            recent = self.history[-KEEP_RECENT * 2:]
            summary = summarize_early_history(early)
            self.history = [{"role": "user", "content": summary}] + recent

    def run(self):
        """Main agent loop."""
        print(f"Starting agent loop: max_iterations={self.max_iterations}, model={self.model}")
        print(f"Training molecules: {len(self.training_molecules)}")
        print(f"Holdout molecules:  {len(self.holdout_molecules)}")

        # Seed the conversation
        self.history.append({"role": "user", "content": INITIAL_USER_PROMPT})

        consecutive_parse_failures = 0
        last_valid_expression: Optional[str] = None

        for i in range(self.max_iterations):
            print(f"\n--- Iteration {i+1}/{self.max_iterations} ---")

            # --- Get LLM proposal ---
            response = None
            for attempt in range(3):
                try:
                    response = self._llm_complete()
                except Exception as e:
                    print(f"  LLM call failed: {e}")
                    err = str(e).lower()
                    if any(w in err for w in ("api_key", "api key", "401", "403", "not_found", "404", "not found")):
                        print("  Unrecoverable error — check GEMINI_API_KEY and model name.")
                        break
                    time.sleep(5)
                    continue
                if response is None:
                    print(f"  LLM returned None (attempt {attempt+1}/3), retrying...")
                    time.sleep(5)
                    continue
                break
            else:
                print("  All LLM attempts failed, skipping iteration.")
                continue
            if response is None:
                break

            print(response)

            reasoning = parse_reasoning_tag(response)
            expression = parse_expression_tag(response)
            initial_params = parse_initial_params_tag(response)

            if expression is None:
                consecutive_parse_failures += 1
                print(f"  No <expression> tag found (failure #{consecutive_parse_failures})")
                # Re-prompt with parse error
                retry_msg = (
                    "ERROR: Your response did not contain a valid <expression>...</expression> block. "
                    "Please reformat your response with the expression inside those tags. "
                    "Only include mathematical expressions valid in Python/NumPy."
                )
                self.history.append({"role": "assistant", "content": response})
                self.history.append({"role": "user", "content": retry_msg})
                if consecutive_parse_failures >= 3 and last_valid_expression:
                    print(f"  Falling back to last valid expression: {last_valid_expression}")
                    expression = last_valid_expression
                    self.history.pop()  # remove retry message
                    self.history.pop()  # remove assistant response
                else:
                    continue
            else:
                consecutive_parse_failures = 0

            print(f"  Expression: {expression}")
            if reasoning:
                print(f"  Reasoning: {reasoning[:120]}{'...' if len(reasoning)>120 else ''}")

            # --- Evaluate ---
            feedback = evaluate(
                expression=expression,
                training_molecules=self.training_molecules,
                run_scf_layer=self.run_scf,
                frozen_mae_threshold_factor=self.frozen_mae_threshold_factor,
                basis=self.basis,
                initial_params=initial_params,
            )

            print(f"  Parse: {'OK' if feedback.parse_success else 'FAIL'}")
            if feedback.parse_success:
                passed = sum(1 for c in feedback.constraints if c["passed"])
                total  = len(feedback.constraints)
                print(f"  Constraints: {passed}/{total} passed")
                if feedback.frozen_mae_kcal is not None:
                    print(f"  Frozen MAE: {feedback.frozen_mae_kcal:.3f} kcal/mol (PBE: {feedback.pbe_frozen_mae:.3f})")

            # --- Update best ---
            self._update_best(i, expression, feedback)

            # --- Log ---
            self._log_iteration(i, expression, feedback, {"reasoning": reasoning})

            # --- Holdout check ---
            if (i + 1) % self.holdout_check_every == 0 and self.best:
                from harness.parser import parse_expression
                best_parse = parse_expression(self.best["expression"])
                self._check_holdout(i, self.best["expression"], best_parse)

            # --- Update conversation history ---
            prompt_text = format_iteration_prompt(i, feedback.to_prompt_text(), self.best)
            self.history.append({"role": "assistant", "content": response})
            self.history.append({"role": "user", "content": prompt_text})

            if expression and feedback.parse_success:
                last_valid_expression = expression

            # --- Summarize history if needed ---
            self._maybe_summarize_history()

            # --- Rate-limit delay ---
            if self.iteration_delay > 0 and i < self.max_iterations - 1:
                print(f"  Waiting {self.iteration_delay}s before next iteration...")
                time.sleep(self.iteration_delay)

            # --- Early stopping ---
            if (
                feedback.frozen_mae_kcal is not None and
                feedback.frozen_mae_kcal < TARGET_MAE and
                feedback.all_constraints_passed
            ):
                print(f"\nEarly stopping: MAE={feedback.frozen_mae_kcal:.3f} < target={TARGET_MAE}")
                break

        # --- Final report ---
        self._log_fh.close()
        print("\n=== RUN COMPLETE ===")
        if self.best:
            print(f"Best expression: {self.best['expression']}")
            print(f"Best frozen MAE: {self.best['frozen_mae_kcal']:.3f} kcal/mol")
        else:
            print("No valid result found.")

        return self.best
