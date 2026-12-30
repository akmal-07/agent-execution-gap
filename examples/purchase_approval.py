"""Block a stale purchase. Dispatch a separately approved purchase only once."""
from pathlib import Path
from tempfile import TemporaryDirectory

from dealguard import Policy, execute

old = Policy("purchase-INR", 1, "maximum", 10000)
new = Policy("purchase-INR", 2, "maximum", 8000)
with TemporaryDirectory() as tmp:
    for order, price, bound in [("PO1", 9000, old), ("PO2", 8000, new), ("PO2", 8000, new)]:
        print(execute('{"action":"APPROVE"}', execution_id=order,
                      ledger=Path(tmp) / "claims.db", bound=bound, current=new, amount=price,
                      dispatch=lambda key, value: print("Dispatch", key, value)))
