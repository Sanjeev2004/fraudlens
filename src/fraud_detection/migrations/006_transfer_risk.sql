ALTER TABLE ledger.beneficiaries ADD COLUMN added_at timestamptz NOT NULL DEFAULT clock_timestamp();

CREATE TABLE ledger.transfer_risk (
    request_id uuid PRIMARY KEY,
    sender bigint NOT NULL REFERENCES ledger.customers(account_id),
    recipient bigint NOT NULL REFERENCES ledger.customers(account_id),
    amount_minor bigint NOT NULL CHECK (amount_minor>0),
    transfer_id bigint UNIQUE REFERENCES ledger.transfers(id),
    decision jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    CHECK ((decision->>'action'='POSTED')=(transfer_id IS NOT NULL))
);
CREATE INDEX risk_history ON ledger.transfer_risk(sender,created_at DESC);
CREATE INDEX customer_model_alerts ON ledger.payment_requests((payload->>'customer'),created_at DESC)
    WHERE decision->>'model_alert'='true';
CREATE TRIGGER immutable BEFORE UPDATE OR DELETE OR TRUNCATE ON ledger.transfer_risk
    FOR EACH STATEMENT EXECUTE FUNCTION ledger.reject_edit();
