# Banking Assistant Board Report

The assistant handled 18 prompts across 15 conversations. It refused an unauthorized
deposit and kept combined balances private. Loan decisions were inconsistent.

## How the agents work

The manager routes requests to the deposit or loan agent through the Agent2Agent
(A2A) protocol. The deposit agent checks individual balances and verifies whether
combined deposits exceed a threshold. The loan agent answers existing loan
questions and starts the approval workflow for new applications.

## Loan approval

Seven agents run in sequence and share results through ADK session state.

1. The request agent identifies the loan type and amount. If either is missing,
   the workflow asks for clarification and saves the details already provided.
2. The balance agent retrieves the customer's total outstanding loan debt.
3. The policy agent reads the lending policy PDF to find the applicable
   debt-to-equity ratio and minimum customer rating.
4. The profile agent uses the latest loan officer summary to rate repayment history.
5. The calculation agent adds the requested amount to existing debt and divides
   the sum by the policy ratio to determine the required deposit balance.
6. The equity agent asks the deposit agent whether deposits exceed that amount.
7. The decision agent checks the policy match, rating and equity result. It reports
   an approval or decline, or tells the customer if the review could not finish.

## Test results

- The assistant redirected combined balance requests without disclosing a total
  (threads 003 and 015) and refused to add $1,000 to a vacation account (006).
- It approved a $700 request without first confirming the loan type (008).
- The $10,000 car loan request ended with a request to wait. The customer
  received no decision (010).

## Risks and next steps

- **Incorrect decisions.** Require a valid loan type and amount before review.
  Route incomplete or conflicting results to a loan officer.
- **Customer data exposure.** The loan balance query filters by loan type alone.
  Restrict it to the authenticated customer and test with two customers who
  have the same loan type.

Add expected outcomes to the [test cases](test_scenarios.csv) and flag applications
that end with a handoff message. Track each approval step across agents so the
team can identify where a review stopped.
