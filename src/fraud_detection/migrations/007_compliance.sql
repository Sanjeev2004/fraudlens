CREATE TABLE ledger.aml_cases (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    customer bigint NOT NULL REFERENCES ledger.customers(account_id),
    rule text NOT NULL,
    event_id uuid NOT NULL UNIQUE,
    evidence jsonb NOT NULL,
    opened_at timestamptz NOT NULL DEFAULT clock_timestamp()
);
CREATE INDEX aml_customer_history ON ledger.aml_cases(customer,opened_at DESC);
CREATE TABLE ledger.aml_reviews (
    case_id bigint PRIMARY KEY REFERENCES ledger.aml_cases(id),
    reviewer text NOT NULL CHECK (reviewer IN ('admin','analyst')),
    outcome text NOT NULL CHECK (outcome IN ('CLEARED','ESCALATED')),
    rationale text NOT NULL CHECK (length(trim(rationale)) BETWEEN 10 AND 1000),
    reviewed_at timestamptz NOT NULL DEFAULT clock_timestamp()
);
CREATE TRIGGER immutable BEFORE UPDATE OR DELETE OR TRUNCATE ON ledger.aml_cases
    FOR EACH STATEMENT EXECUTE FUNCTION ledger.reject_edit();
CREATE TRIGGER immutable BEFORE UPDATE OR DELETE OR TRUNCATE ON ledger.aml_reviews
    FOR EACH STATEMENT EXECUTE FUNCTION ledger.reject_edit();

-- Synthetic lab policy. Group cash activity by customer and direction.
CREATE FUNCTION ledger.monitor_cash() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE
    subject bigint;
    direction text;
    sample jsonb;
BEGIN
    IF NEW.reversal_of IS NOT NULL OR NEW.amount_minor >= 100000 THEN RETURN NEW; END IF;
    SELECT c.account_id, CASE WHEN c.account_id=NEW.sender THEN 'WITHDRAWAL' ELSE 'DEPOSIT' END
        INTO subject,direction FROM ledger.customers c
        JOIN ledger.accounts a ON a.id IN (NEW.sender,NEW.recipient) AND a.kind='clearing'
        WHERE c.account_id IN (NEW.sender,NEW.recipient);
    IF subject IS NULL THEN RETURN NEW; END IF;
    SELECT jsonb_build_object('count',count(*),'amount_minor',sum(t.amount_minor),
            'direction',direction,'transfer_ids',jsonb_agg(t.id ORDER BY t.id))
        INTO sample FROM ledger.transfers t
        JOIN ledger.accounts a ON a.kind='clearing' AND
          ((direction='DEPOSIT' AND t.sender=a.id AND t.recipient=subject)
           OR (direction='WITHDRAWAL' AND t.recipient=a.id AND t.sender=subject))
        WHERE t.created_at BETWEEN NEW.created_at-interval '24 hours' AND NEW.created_at
        AND t.amount_minor<100000 AND t.reversal_of IS NULL
        AND NOT EXISTS (SELECT FROM ledger.transfers rev WHERE rev.reversal_of=t.id)
        HAVING count(*)>=3 AND sum(t.amount_minor)>=100000;
    IF sample IS NOT NULL THEN
        INSERT INTO ledger.aml_cases(customer,rule,event_id,evidence)
        VALUES(subject,'SPLIT_CASH',NEW.request_id,sample);
    END IF;
    RETURN NEW;
END $$;
CREATE TRIGGER monitor_cash AFTER INSERT ON ledger.transfers
    FOR EACH ROW EXECUTE FUNCTION ledger.monitor_cash();

CREATE FUNCTION ledger.monitor_network() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF (NEW.decision->'points') ?| ARRAY['rapid_pass_through','three_account_cycle'] THEN
        INSERT INTO ledger.aml_cases(customer,rule,event_id,evidence)
        VALUES(NEW.sender,'NETWORK_FLOW',NEW.request_id,
            jsonb_build_object('amount_minor',NEW.amount_minor,'recipient',
                (SELECT reference FROM ledger.accounts WHERE id=NEW.recipient),
                'assessment',NEW.decision));
    END IF;
    RETURN NEW;
END $$;
CREATE TRIGGER monitor_network AFTER INSERT ON ledger.transfer_risk
    FOR EACH ROW EXECUTE FUNCTION ledger.monitor_network();
