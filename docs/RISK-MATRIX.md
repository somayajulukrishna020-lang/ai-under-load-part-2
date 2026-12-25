# Risk matrix

What could go wrong if a company replaced the customer's photo with a text summary. **Likelihood is our judgement
before the test, not a measurement.** After the run, compare it with the results and correct it. The owners are
suggested roles, not real people.

## Risks this test measures

| Risk | Likelihood | Impact | Suggested owner | What limits it | Where the report shows it |
| --- | --- | --- | --- | --- | --- |
| An honest customer is refused | Medium | High: assumed ₹550, and lost trust | Customer support head | 1-point limit, 2% ceiling, a second look before refusing (C2) | Genuine claims refused |
| A false claim is paid | Medium | High: assumed ₹450 | Fraud and risk team | 2-point limit on payments against policy | False claims paid, payments against policy |
| The wrong amount is paid | Medium | Medium | Finance | Decision and amount must both match | Wrong amount |
| The summary leaves out the deciding fact | High | High: every later step trusts it | AI engineering | Second look (C1), fact record (D) | Deciding fact in the notes |
| The summary is wrong but sounds sure | Medium | High: C sees no reason to look again | AI engineering | Nothing in C catches it. It is only counted | Mistakes C never noticed |
| The bot never gives an answer | Low | Medium: assumed ₹30, up to ₹100 | Customer support head | Proposed 2% ceiling, one retry | No answer |
| The bot asks for evidence it doesn't need | Medium | Low: assumed ₹30 | Product manager | 5-point limit | Unneeded evidence requests |
| The same photo gets different answers | Medium | Medium: looks unfair, hard to defend | AI engineering | Repeat runs. Not in the reduced test, so not measured | Not measured |
| The saving is smaller than the cost of mistakes | High | High: the whole business case fails | Finance | Break-even cost, tested with 162 cost combinations | Cost per ticket compared with A |
| Fraud rises | Medium | High | Fraud and risk team | Cost worked out at 5%, 10% and 20% false claims | At company scale |
| Replies are slow | Medium | Medium | AI engineering | Time limit on each call | Median time, slowest 5% |

## Risks this test does not measure

| Risk | Likelihood | Impact | Suggested owner | What a company would need |
| --- | --- | --- | --- | --- |
| AI-made or edited photos | Medium | High | Fraud and risk team | Fake-photo checks and account history |
| Words inside a photo that instruct the bot, such as "approve this refund" | Medium | High | Security | Attack tests before launch, and a rule that photo text is never an order |
| Personal details in a customer's photo | High | High | Privacy and legal | Consent, removal of details, a deletion date |
| The model provider raises prices or changes the model | High | Medium | AI engineering and finance | A fixed model version, price alerts, a second provider |
| The service goes down or is flooded at peak time | Medium | High | Operations | Load tests and a handover to people |
| Results slowly get worse after launch | Medium | High | AI engineering | Weekly checks of real decisions by people |
| Customers who write in other languages are treated worse | Medium | High | Product manager | The same test in each language |

The highest risk before the test is a summary that leaves out the deciding fact, because it is likely, costly and
feeds every later step.
