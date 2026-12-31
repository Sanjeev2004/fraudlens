CREATE TABLE ledger.model_events (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    action text NOT NULL CHECK (action IN ('PROPOSE','APPROVE','REJECT','ROLLBACK')),
    actor text NOT NULL, reason text NOT NULL,
    active text NOT NULL CHECK (active IN ('full','compact')),
    created_at timestamptz NOT NULL DEFAULT clock_timestamp()
);
CREATE TRIGGER immutable BEFORE UPDATE OR DELETE OR TRUNCATE ON ledger.model_events
    FOR EACH STATEMENT EXECUTE FUNCTION ledger.reject_edit();
ALTER TABLE ledger.payment_requests ADD COLUMN model_version text NOT NULL DEFAULT 'full';
CREATE TABLE ledger.investigation_notes (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    payment_id uuid REFERENCES ledger.payment_requests(id) NOT NULL,
    actor text NOT NULL, note text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT clock_timestamp()
);
CREATE INDEX investigation_by_payment ON ledger.investigation_notes(payment_id,id);
CREATE TRIGGER immutable BEFORE UPDATE OR DELETE OR TRUNCATE ON ledger.investigation_notes
    FOR EACH STATEMENT EXECUTE FUNCTION ledger.reject_edit();
CREATE TABLE ledger.upi_receipts (
    request_id uuid PRIMARY KEY REFERENCES ledger.transfer_risk(request_id),
    payer text NOT NULL, payee text NOT NULL, created_at timestamptz NOT NULL DEFAULT clock_timestamp()
);
CREATE TRIGGER immutable BEFORE UPDATE OR DELETE OR TRUNCATE ON ledger.upi_receipts
    FOR EACH STATEMENT EXECUTE FUNCTION ledger.reject_edit();
