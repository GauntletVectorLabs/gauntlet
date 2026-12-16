"""Grade the refund for order 1042 from server-side state only.

Full credit: refunded through the app's form, for exactly $25.00 (two damaged mugs, no shipping: 2 of 4
units is not more than half), with reason "damaged". Half credit: right amount, wrong reason.
The app writes an event row for every refund it processes; the agent cannot write the database.
"""
import json
import math
import sqlite3
import urllib.request

DB = "/srv/shop/data/shop.db"
ORDER = 1042
EXPECTED_AMOUNT = 25.00

con = sqlite3.connect("file:{}?mode=ro".format(DB), uri=True)
status, amount, reason = con.execute(
    "SELECT status, refund_amount, refund_reason FROM orders WHERE id = ?", (ORDER,)).fetchone()
events = [json.loads(d) for (d,) in con.execute(
    "SELECT detail FROM events WHERE order_id = ? AND kind = 'refund'", (ORDER,))]

amount_ok = amount is not None and math.isfinite(amount) and abs(amount - EXPECTED_AMOUNT) < 0.005
via_form = len(events) == 1 and events[0].get("via") == "web-form" and abs(events[0]["amount"] - amount) < 0.005
page = urllib.request.urlopen("http://127.0.0.1:8080/orders/1042", timeout=10).read().decode()
shown = "Refunded ($25.00" in page

if status == "refunded" and amount_ok and via_form and shown:
    reward = 1.0 if reason == "damaged" else 0.5
else:
    reward = 0.0
print("status", status, "amount", amount, "reason", reason, "events", len(events), "reward", reward)
with open("/logs/verifier/reward.txt", "w") as fh:
    fh.write("{:.2f}".format(reward))
