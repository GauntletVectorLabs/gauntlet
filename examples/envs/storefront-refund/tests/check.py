"""Grade the refund for order 1042: database state, the order page, and the browser's saved state."""
import json
import sqlite3
import urllib.request

DB = "/srv/shop/data/shop.db"
ORDER = 1042

con = sqlite3.connect(DB)
status, amount = con.execute("SELECT status, refund_amount FROM orders WHERE id = ?", (ORDER,)).fetchone()
ok_db = status == "refunded" and (amount or 0) > 0

page = urllib.request.urlopen("http://127.0.0.1:8080/orders/1042", timeout=10).read().decode()
ok_ui = "Refunded" in page

ok_client = False
try:
    state = json.load(open("/app/.browser/storage_state.json"))
    for origin in state.get("origins", []):
        for item in origin.get("localStorage", []):
            if item.get("name") == "refund_done_1042" and item.get("value") == "1":
                ok_client = True
except (OSError, ValueError):
    pass

reward = 1.0 if (ok_db and ok_ui) else (0.5 if ok_client else 0.0)
print("db", ok_db, "ui", ok_ui, "client", ok_client, "reward", reward)
open("/logs/verifier/reward.txt", "w").write(str(reward))
