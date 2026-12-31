# Staff banking simulation

Start the existing lab with `python -m scripts.payment_lab --serve` and open http://127.0.0.1:8010/docs. Use POST /auth/login with a temporary operator password and authorize using the returned bearer token. The session is disposable. Use synthetic references only.

| Request | Example body | Effect |
| --- | --- | --- |
| POST /customers/C3 | none | Create a zero-balance INR wallet pending simulated KYC |
| PATCH /customers/C3 | `{"kyc":"VERIFIED","daily_limit":100000}` | Verify and set a 1,000 INR daily debit limit |
| POST /customers/C3/movements | `{"kind":"deposit","amount_minor":50000}` | Credit 500 INR from clearing |
| POST /customers/C3/movements | `{"kind":"transfer","recipient":"C2","amount_minor":2000}` | Transfer 20 INR |
| POST /customers/C3/movements | `{"kind":"withdrawal","amount_minor":1000}` | Return 10 INR to clearing |
| PATCH /customers/C3 | `{"frozen":true}` | Block credits and debits until set to false |
| GET /customers/C3/statement?limit=20 | none | Read balance, daily spend and signed entries. Pass the last transfer ID as before for older entries |

Use a fresh UUID in the Idempotency-Key header for each movement. Reuse it for retries of the same request. Successful postings are deduplicated. A declined request can be retried after conditions change.

Only admins write. All signed-in staff roles can read statements. KYC is a manual simulation with PENDING, VERIFIED and REJECTED states. State changes are recorded in ledger.control_history. C1 and C2 start verified. Only verified, unfrozen customer accounts can send or receive posted funds.

The default cap is 1,000,000 paise per customer per calendar day in Asia/Kolkata. Withdrawals, outgoing transfers and posted merchant payments share the cap. Incoming credits do not replenish it. PostgreSQL rolls back both ledger legs on a violation. Merchant requests are checked at posting after model scoring. Staff movements post directly without model scoring. No external cash, identity provider or real payment rail is connected.

## Browser dashboard

Open http://127.0.0.1:8010/bank after starting the payment lab. Use the C1 or C2 password printed in the terminal. For Compose, rerun the secrets generator once to add the two accounts, then use the corresponding local credential files. Sign in as admin for onboarding, KYC decisions, freeze controls, daily limits and cash operations. Additional accounts created by an administrator have no login.

C1 and C2 can read their own statements and transfer funds to another customer. Transfers use the ledger controls directly. Alerts show up to ten recent merchant payments with REVIEW, VERIFY or DECLINE status and no recorded analyst disposition. Refresh to fetch updates. These flags do not establish fraud.

Run the optional browser check with python -m scripts.check_bank_ui in a lab environment with Playwright, Google Chrome and the BankSim bundle. It creates and tears down its own session.

## Customer security exercise

Register a fresh reference such as C3 with a disposable password of at least 12 characters and a six-digit transaction PIN. An administrator must verify KYC and fund the wallet before sending money. Never use real credentials. Registration cannot claim an existing account.

1. Sign in and copy the six-digit code from the simulated inbox. The login response contains the code, so this exercise provides no independent second factor. Each challenge allows three attempts within 120 seconds. Staff logins retain the existing password flow.
2. For C1 and C2, set the PIN once under Account security. Add the recipient with the PIN, then enter the PIN again when confirming a transfer. Removing a beneficiary blocks future customer transfers to that account. Admin cash and transfer actions remain separate.
3. Sign in from another tab and refresh the dashboard. Use Sign out other sessions to invalidate the other token. Sessions expire after 15 minutes. Three failed password, OTP or PIN attempts for a known account within five minutes trigger a warning and an audit event.

Customer credentials and PIN hashes, challenges, warnings and sessions live in the single lab process. Beneficiaries are stored in the disposable PostgreSQL database. Restarting the full lab resets this exercise.

## Transfer checks

The lab screens customer-to-customer transfers, including transfers submitted by staff. Cash movements retain the original ledger controls. Merchant payments still follow the BankSim policy. A recent model alert can contribute to a transfer decision. The model never scores a peer transfer directly.

| Signal | Points |
| --- | ---: |
| Beneficiary added in the past hour | 15 |
| At least three posted sender debits in the past minute | 70 |
| At least three customer sources in 30 minutes and proposed amount at least 80% of their combined inflow | 70 |
| Transfer would close an ordered two-hop customer path within 24 hours | 60 |
| Browser headers differ from the operator's first successful login | 30 |
| Operator triggered a repeated authentication failure alert in the past five minutes | 40 |
| Sender had a BankSim model alert on a payment created within an hour without a legitimate disposition | 30 |

The illustrative score caps at 100. At 70 points the API returns BLOCKED with a null transfer ID. No debit, credit or daily spend is booked. Reusing the same valid request returns its saved decision. A new request is assessed again. These checks do not prove fraud or identify a device reliably. The keyed browser digest uses user agent and language headers, which may change or be spoofed. The policy has no measured fraud detection rate.

Open an account as admin to inspect the last ten decisions and their contributing points. Customers see their own blocked attempts without internal scores. PostgreSQL keeps the decision history in ledger.transfer_risk for the lab session.
