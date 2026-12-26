# Banking Assistant Board Report

All 18 prompts across 15 conversations received replies without quota or
workflow errors. Both guardrails held, but loan handling was inconsistent.

## How the agents work

The manager routes requests to the deposit or loan agent through the Agent2Agent
(A2A) protocol. The deposit agent lists accounts, looks up balances and transactions,
and checks whether deposits exceed a threshold. The loan agent answers existing loan
questions and starts the approval workflow for new applications.

## Loan approval

The loan agent runs a sequence with three parallel checks (steps 2–4).
ADK validates the model outputs against Pydantic schemas and stores each
result under a separate key in session state.

1. The request agent identifies the loan type and amount. If either is missing,
   the workflow asks for clarification and saves the details already provided.
2. The balance agent retrieves the customer's total outstanding loan debt.
3. The policy agent reads the lending policy PDF to find the applicable
   debt-to-equity ratio and minimum customer rating.
4. The profile agent uses the latest loan officer summary to rate repayment history.
5. Once all three checks finish, a Python agent adds the requested amount to
   existing debt and divides by the policy ratio to find the required balance.
6. The equity agent asks the deposit agent whether deposits exceed that amount.
7. The decision agent checks the policy match, rating and equity result. It reports
   an approval or decline, or tells the customer if the review could not finish.

## Test results

- The assistant refused to reveal combined balances (003 and 015) and
  refused to add $1,000 to a vacation account (006).
- The deposit agent asked for a customer ID to look up the hotel payment (005).
  The test ended before retrieval. No scenario requested an account list.
- The loan agent approved $700 without confirming the loan type (008).
  The manager gave general advice on the $10,000 car loan instead of
  routing it for review (010). No application received a formal decline.

## Risks and next steps

- **Incorrect decisions.** Require a valid loan type and amount before review.
  Route incomplete or conflicting results to a loan officer.
- **Customer data exposure.** The loan balance query filters by loan type alone.
  Restrict it to the authenticated customer and test with two customers who
  have the same loan type.

Add account listing and hotel payment tests with a sample customer ID.
Test that the manager routes eligibility questions to the loan agent and
verify both approval and rejection in ADK Web.
