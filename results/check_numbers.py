"""Work out the paper's main numbers again from the saved results. Needs only Python.

Run: python results/check_numbers.py
"""

import csv
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent
WRONG_REFUSAL_INR = 550  # an assumption, not a measurement


def read(name):
    with open(HERE / name, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


decisions, calls = read("decisions.csv"), read("calls.csv")

right = sum(d["ai_decision"] == d["right_decision"] for d in decisions)
print(f"Right decisions: {right} of {len(decisions)} chats\n")

cost = defaultdict(list)
for d in decisions:
    if d["turns"] == "6":
        cost[d["system"]].append(float(d["model_cost_inr"]))
average = {system: sum(c) / len(c) for system, c in cost.items()}
print("Average cost of a six-message chat, in rupees")
for system, value in average.items():
    print(f"  {system:9} {value:.2f}   {value - average['A']:+.2f} compared with A")

saving = average["A"] - average["B-short"]
print(f"\nSaving with short text: {saving:.4f} a chat, {saving / average['A']:.1%}")
print(f"One wrong refusal wipes out {WRONG_REFUSAL_INR / saving:,.0f} chats of saving")

unique = {c["shared_call"]: c for c in calls}.values()  # systems share some calls
bill = sum(float(c["cost_inr"]) for c in unique)
thinking = sum(int(c["thinking_tokens"]) for c in unique) * 3.75 * 85 / 1e6
photos = sum(int(c["photo_tokens"]) for c in unique) * 0.75 * 85 / 1e6
print(f"\nWhole bill: {bill:.2f} rupees for {len(unique):,} calls")
print(f"  thinking {thinking / bill:.0%}, photos {photos / bill:.0%}")

waiting = [c for c in calls if (c["system"], c["turns"], c["step"]) == ("A", "6", "reply")]
spent = sum(float(c["cost_inr"]) for c in waiting) / len(cost["A"])
words = sum(int(c["output_tokens"]) for c in waiting) / len(waiting)
thought = sum(int(c["thinking_tokens"]) for c in waiting) / len(waiting)
share = spent / average["A"]
print(f"\nWaiting messages in a photo chat: {spent:.2f} rupees, {share:.0%} of its cost")
print(f"  each one is {words:.0f} tokens of answer after {thought:.0f} tokens of thinking")
