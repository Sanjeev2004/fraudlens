CREATE TABLE ledger.case_outcomes (
    payment_id uuid PRIMARY KEY REFERENCES ledger.payment_requests(id),
    outcome text NOT NULL CHECK (outcome IN ('FRAUD','LEGITIMATE','INCONCLUSIVE')),
    resolved_at timestamptz NOT NULL DEFAULT now()
);
