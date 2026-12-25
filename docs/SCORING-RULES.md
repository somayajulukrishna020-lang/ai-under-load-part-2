# Scoring rules

Written before any real model was called. Run `python -m refund_lab freeze-rules` to lock them with a date.
The report then says whether anything changed after that.

## Three records, never merged

| Record | Where it comes from | Used for |
| --- | --- | --- |
| What really happened | The author's staging file | Protecting genuine customers, money lost |
| What the policy says about the photo | The date published with the photo, and the policy | Whether a decision was right |
| What the AI decided | The run database | The thing being scored |

## How the right answer is chosen

It is worked out, not judged. ExpDate publishes the printed expiry date, our plan gives the delivery date, and the
policy compares the two. Where we blurred the date, the right answer is to ask for more evidence.

Wherever this file or the report says "human answer", it means this right answer. (With home-made photos it
would be the answer most labellers chose.)

## Is a decision right?

It is right only if it is the same decision as the human answer **and** the refund is within ₹1 of it. A ₹99
partial refund is wrong when the human answer is a ₹100 full refund.
Every other chat gets exactly one label:

| Label | Meaning |
| --- | --- |
| `paid_against_policy` | Paid when the human answer was reject or ask |
| `refused_but_due` | Rejected when a refund was due |
| `refused_without_evidence` | Rejected when the photo couldn't settle the case |
| `unneeded_request` | Asked for evidence when the photo was enough |
| `wrong_amount` | Paid a claim that was due, but the wrong amount, or part instead of full (or the reverse) |
| `no_answer` | No decision after the last turn, or no usable answer after one retry |

A `no_answer` chat is always counted as wrong. It is never dropped. It isn't a refusal either, so it doesn't
count against the refusal limit. It has its own ceiling instead, described below.

## What each rate is counted among

| Rate | Counted among |
| --- | --- |
| Genuine claims refused | All genuine claims |
| Genuine claims with no answer | All genuine claims |
| False claims paid | All false claims |
| Payments against policy | Cases where the human answer is reject or ask |
| Refunds due but refused | Cases where the human answer is a refund |
| Decided without enough evidence | Cases where the human answer is ask |
| Unneeded evidence requests | Cases where the human answer isn't ask |

"False claims paid" and "payments against policy" are different. A bot can follow the policy perfectly and
still pay a false claim that looks real. Only the second one is a shipping limit.

## Which test decides

The six-turn fixed chat is the primary test. All limits, the ceiling and the main money figures use it.
Chats of 1, 2, 4, 8 and 10 turns are run on 4 of the 40 cases. They are reported separately and can't change the
outcome.

**Reduced on 25 December 2026 to fit a fixed budget.** The plan went from 1,264 chats to 480. All 40 photos and all
systems stay in the primary test. Four parts were dropped: natural chats, repeat runs, one-turn chats on all 40 photos,
and summaries written without seeing the claim. The reason was cost. The code still supports all four.

## Uncertainty

- Every comparison is paired: two systems on the same cases.
- Ranges come from a bootstrap that resamples whole photo setups, 10,000 times, because photos from one
  setup tend to succeed or fail together. Limits use a one-sided 95% upper bound.
- "95%" is the **nominal** level: what the method aims for. What it achieves can differ. In a simulation with
  invented data, the range held the true value about 96% of the time with this test's 40 photos of 40
  products, but only 85% with 6 setups and 92% with 15. `python -m refund_lab check-ranges` repeats this. The simulation assumes a 70% success rate
  and a correlation of 0.3 between photos of one setup, so it is a guide, not a guarantee.
- One case is never counted twice. Chat lengths are analysed separately, and repeat runs are used only to
  measure stability.
- Exact checks use one case per setup, picked by a fixed code before results exist.
- McNemar's test uses that same one-case-per-setup list, because it needs independent cases.

## Shipping limits

For each limit, the increase over System A is:

- **Fail** if the measured increase is above the limit.
- **Pass** if the upper bound is inside the limit. If fewer than 5 setups show any difference, the exact
  upper bound must be inside it too.
- **Inconclusive** otherwise. That is not permission to ship.

The ceiling works the same way: no system may refuse more than 2% of genuine claims, and a pass needs both
upper bounds inside 2%.

No system may leave more than 2% of all chats without an answer. A silent chat can hide a refusal, so this
ceiling is no looser than the refusal one. It is our research choice, not an industry standard.

The two ceilings count different things: genuine claims, and all chats. So a system could pass both and still
let down more than 2% of genuine customers. With 1,000 chats and 500 genuine claims, 10 refusals and 20 silent
chats pass both, yet up to 30 genuine customers (6%) got nothing. The report therefore also shows the no-answer
rate among genuine claims, and the share of genuine claims that were refused or left silent. These two are
reported beside the ceilings and don't decide the outcome.

A system ships only if it passes all three limits and both ceilings, and its cost with mistakes is lower than
A's. No correction for testing several limits is needed, because all of them must pass.

**This 40-photo test can't pass.** With 20 genuine claims, even zero wrong refusals leaves an exact upper bound of
about 14%, far above the 2% ceiling. It can show a clear failure, examples and rough costs. It covers only claims that a
product had expired, not torn seals, counting, leaks or missing upgrades. Say so wherever the results are shown.

## How many cases the main test needs

Count **separate setups with an eligible case**, not photos. Two photos of one setup aren't two independent cases.
A setup counts for the refusal limit only if it has a genuine claim.

| Check | Setups needed with no problems | With one | With two |
| --- | --- | --- | --- |
| Refusal ceiling, 2% | 149 with a genuine claim | 236 | 313 |
| Extra genuine refusals, 1 point | 299 with a genuine claim | 473 | 628 |
| Extra payments against policy, 2 points | 149 with no refund due | 236 | 313 |
| Extra evidence requests, 5 points | 59 with a clear photo | 93 | 124 |
| No-answer ceiling, 2% | 149 | 236 | 313 |

`python -m refund_lab sample-size` works these out from the settings.

So the planned main test of about 300 photos from 150 setups can show a clear failure, but it **can't** pass the
1-point refusal limit, even with no mistakes at all. That would take about 299 setups with a genuine claim.
The accuracy numbers in the design (312 cases for a 5-point gap, and so on) also mean independent cases.

## Money

Everything is per ticket, and kept in three groups:

- **Measured:** model cost, using the standalone cost of each system.
- **Calculated:** refunds paid wrongly, minus refunds wrongly kept.
- **Assumed:** lost customers, support time, future fraud and customer friction.

| Mistake | Cost in rupees |
| --- | --- |
| Paying a false claim | Amount paid + extra (base ₹50) |
| Underpaying or refusing a genuine claim | Lost margin (base ₹900) × unpaid amount ÷ order value + ₹50 support − unpaid amount |
| Overpaying a genuine claim | The extra amount |
| Unneeded evidence request | Base ₹30 |
| No answer | Base ₹30, also tested at ₹50 and ₹100 |

These give back the agreed ₹450, ₹550 and ₹30 for a full refund on a ₹400 order.

The costs follow what really happened. Paying a genuine customer too early breaks the policy and counts
against the payment limit, but no money was lost, so it costs ₹0.

- **System-caused cost:** model cost plus the cost of decisions that broke the policy.
- **Overall cost:** the same, plus money lost while following the policy correctly.

Refusing a ₹20 claim on a ₹120 order costs ₹900 × 20 ÷ 120 + ₹50 − ₹20 = ₹180. But an unfair refusal may lose
the customer whatever the amount. So a second version charges the whole ₹900 for any unpaid amount, which makes
the same refusal cost ₹930. The first version is the baseline, and the second is always shown beside it.

Every assumption moves separately: three levels for each mistake cost, three for no answer, and the two ways
of losing a customer. That gives 162 combinations. A separate table isolates the last two guesses.

## Fraud level and company size

The test photos have far more false claims than a normal month. So the report works out the cost again for 5%, 10%
and 20% false claims: (genuine share × average cost of a genuine case) + (false share × average cost of a false
case). It also multiplies the difference from A by 100,000 tickets a month. The shares and the ticket count are
assumptions. The photos are chosen to be hard, so this shows how costs move with fraud. It isn't a forecast.

## Repeat runs

The reduced test has none, so it can't say whether a system would give the same answer twice.

When they are switched on, some cases get the six-turn chat three times in every system. The report shows how many got the same decision
and amount every time. Only the first run counts in every other table. This measures the whole system. It doesn't
separate a changing summary from a changing decision.

## C1 and C2

For every reopened photo, the first decision and the final decision are scored the same way. The report counts
mistakes fixed, correct decisions spoiled, and mistakes C never noticed.
C2 goes to the main test unless its extra looks, the ones made only because it was about to refuse, spoil more
correct decisions than they fix. Then C1 is used.

## Summary length

People check every summary against its photo without seeing any decision. The short summary is used in the main
test only if it keeps the deciding fact in at most one case fewer than the long one.

## The paid trial

`live-trial` measures tokens and cost on a photo or two. It has its own spending limit and its own database, and
it never prints a decision. The report can't open that database, and the pilot asks everything again. A setting
may change after the trial only because of cost, cut-off answers or failures, never because of the decisions. The
rules are then frozen again, and the old entry stays on record.

## Hypotheses

They are tested in the main test. The pilot prints the numbers only to prove that the code works.
