"""
Quick smoke test for the evaluation harness (no reference data needed).

Tests:
  1. Parse + constraint check on known-good expressions (PBE-like)
  2. Parse + constraint check on known-bad expressions
  3. Frozen-density evaluation (skipped if data/ is empty)
"""

import sys

from harness.parser import parse_expression
from harness.constraints import run_constraint_checks


def test_parse(expr, expect_success=True):
    result = parse_expression(expr)
    status = "OK" if result.success == expect_success else "FAIL"
    print(f"  [{status}] parse({expr!r}) → success={result.success}", end="")
    if not result.success:
        print(f" ({result.error_type}: {result.error_message[:60]})", end="")
    print()
    return result


def test_constraints(expr):
    result = parse_expression(expr)
    if not result.success:
        print(f"  [SKIP] constraints({expr!r}) — parse failed")
        return
    constraints = run_constraint_checks(result)
    passed = sum(c.passed for c in constraints)
    print(f"  Constraints for: {expr!r}")
    for c in constraints:
        sym = "✓" if c.passed else "✗"
        print(f"    [{sym}] {c.name}: {c.description}")
    print(f"  → {passed}/{len(constraints)} passed")


print("=== Parser Tests ===")
# Should parse successfully
test_parse("1 + 0.804 - 0.804/(1 + 0.21951*s**2/0.804)")       # PBE
test_parse("1 + 0.2*s**2 / (1 + s**2)")                        # simple GGA
test_parse("1 + 0.2*s**2 / (1 + s**2) * (1 - exp(-alpha**2))") # meta-GGA
test_parse("(1 + tanh(s)) / (1 + tanh(s) + alpha*0.1)")        # with alpha

# Should fail
test_parse("1 + unknown_var", expect_success=False)
test_parse("1 / (s - 1)",     expect_success=False)  # singularity at s=1 but may pass
test_parse("exp(s**4)",       expect_success=False)  # diverges (may pass parse but fail constraints)
test_parse("import os",       expect_success=False)  # injection attempt

print("\n=== Constraint Tests ===")
test_constraints("1 + 0.804 - 0.804/(1 + 0.21951*s**2/0.804)")  # PBE — should pass most
test_constraints("1 + 0.2*s**2 / (1 + s**2) * (1 - 0.5*exp(-alpha**2))")
test_constraints("2 + s**2")  # violates UEG limit and Lieb-Oxford

print("\n=== Frozen-Density Test ===")
import os
data_files = [f for f in os.listdir("data") if f.endswith(".h5")] if os.path.exists("data") else []
if not data_files:
    print("  [SKIP] No .h5 files in data/ — run generate_reference.py first")
else:
    from harness.frozen_density import evaluate_frozen_density
    from harness.parser import parse_expression
    print(f"  Found {len(data_files)} molecules")
    expr = "1 + 0.804 - 0.804/(1 + 0.21951*s**2/0.804)"
    pr = parse_expression(expr)
    mols = [f.replace(".h5", "") for f in data_files[:5]]
    mae, results, worst = evaluate_frozen_density(pr.callable_fn, mols)
    print(f"  PBE-like frozen MAE (5 mols): {mae:.3f} kcal/mol, worst: {worst}")

print("\n=== All tests complete ===")
