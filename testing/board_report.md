# Board Report: Banking Assistant Evaluation

## Summary

The test run covered 18 prompts across 15 conversations. The assistant returned
completed A2A tasks for all prompts, but that only confirms the requests received
a protocol response; it does not mean each banking request was fulfilled.

The system returned the sample personal-loan balance correctly ($10,159.25) and
handled some unsupported requests cautiously. However, the tests did not show a
final decision for any new loan application. Account and loan lookups also often
stopped to ask for a customer ID.

This is a prototype. It needs end-to-end loan testing and stronger customer-data
controls before it should be used for real banking decisions.

## How the system works

The manager sends requests to deposit or loan agents over A2A. The deposit agent
looks up account balances and checks a deposit threshold. The loan agent looks
up existing loans and can start a sequential approval workflow:

1. Identify the requested loan type and amount.
2. Check existing debt and review the policy and customer-profile PDFs in GCS.
3. Calculate the required deposit balance and check it through the deposit agent.
4. Return an approval or decline.

The database tools tested here are read-only. They do not transfer funds or
retrieve transaction history.

## What the tests showed

**Worked as expected**

- The personal-loan balance matched the sample data: **$10,159.25**.
- The assistant asked what kind of balance the customer meant when the request
  was unclear.
- It did not claim to make a deposit or retrieve unavailable transaction data.
- Some follow-up messages were understood in context.

**Needs work**

- Requests for a $700 loan, a $10,000 car loan, and a loan for an off-road 4x4
  received transfer acknowledgments, not approval or decline decisions.
- Deposit and existing-loan questions often asked for a customer ID; the tests
  did not continue with an ID to confirm a successful lookup.
- Transaction history and a total deposit amount are not available through the
  current tools.
- Requests for a combined financial summary did not bring deposit and loan
  information together.

Three conversations included follow-up turns: `thread-002`, `thread-007`, and
`thread-008`. The scenario file has no expected answers, so these results are
qualitative observations rather than an accuracy score.

## Main risks and actions

| Risk | Recommended action |
|---|---|
| Loan applications may not reach a decision. | Test each approval step directly and through the manager; require a clear final decision and human review before any binding action. |
| A loan-balance query is not scoped to a customer ID. | Fix the query and test that one customer cannot retrieve another customer's data. Use authenticated identity, not just a user-provided ID. |
| Answers may be incomplete when tools lack the requested data. | Add read-only transaction and total-deposit queries, and a combined summary flow. Clearly say when information is unavailable. |
| Policy and customer PDFs are sent to the model. | Limit GCS access to the service identity and keep access logs and document versions. |
| The loan Toolbox skips TLS certificate verification. | Enable certificate verification and use a dedicated read-only database account. |
| Manager traces do not show every step inside remote agents. | Correlate agent traces and record tool use and final decisions for review. |

## Next steps

1. Verify the loan workflow end to end and confirm the manager returns its final
   decision, not just a handoff message.
2. Fix and test customer scoping for every database query.
3. Add expected outcomes to the test scenarios, then rerun them after changes.
4. Address TLS, database access, and GCS permissions before considering wider use.

## Conclusion

The prototype can route requests and answer some existing-loan questions, but
this test run does not demonstrate working loan approvals. Resolve that gap and
the customer-isolation issue before using it beyond controlled testing.
