CREATE TABLE ledger.payment_requests (
    seq bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    id uuid NOT NULL UNIQUE,
    payload jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    published_at timestamptz,
    decision jsonb,
    status text NOT NULL DEFAULT 'PENDING'
        CHECK(status IN ('PENDING','POSTED','REVIEW','VERIFY','DECLINE','INSUFFICIENT_FUNDS')),
    transfer_id bigint UNIQUE REFERENCES ledger.transfers(id),
    CHECK ((status='PENDING')=(decision IS NULL)),
    CHECK ((status='POSTED')=(transfer_id IS NOT NULL)),
    CHECK (status<>'POSTED' OR decision->>'action' IS NOT DISTINCT FROM 'APPROVE')
);
CREATE INDEX payment_outbox ON ledger.payment_requests(seq) WHERE published_at IS NULL;
CREATE INDEX payment_review ON ledger.payment_requests(seq) WHERE status='REVIEW';
