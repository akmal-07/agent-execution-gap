import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))
from validator import Instruction, provisional, execute

OFFER = 15

def run(original_floor, revised_floor):
    v1 = Instruction(original_floor, version=1)
    decision = provisional(OFFER, v1)
    v2 = Instruction(revised_floor, version=2 if revised_floor != original_floor else 1)
    return execute(decision, v2)["action"]

def test_price_increase_rejects():
    assert run(14, 16) == "reject"

def test_exact_boundary_accepts():
    assert run(14, 15) == "accept"

def test_unchanged_accepts():
    assert run(14, 14) == "accept"

def test_price_decrease_accepts_after_rejection():
    assert run(16, 14) == "accept"

if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn(); print("PASS", name)
