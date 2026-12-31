CREATE TABLE ledger.loans (
    id uuid PRIMARY KEY,
    borrower bigint NOT NULL REFERENCES ledger.customers(account_id),
    principal bigint NOT NULL CHECK(principal>0),
    months int NOT NULL CHECK(months BETWEEN 1 AND 24),
    income bigint NOT NULL CHECK(income>0),
    obligations bigint NOT NULL CHECK(obligations>=0),
    grade text NOT NULL CHECK(grade IN ('LOW','MEDIUM','HIGH')),
    status text NOT NULL CHECK(status IN ('PENDING','REJECTED','ACTIVE','CLOSED')),
    created_at timestamptz NOT NULL DEFAULT now(),
    reason text,
    reviewed_at timestamptz,
    disbursement bigint UNIQUE REFERENCES ledger.transfers,
    CHECK((status IN ('ACTIVE','CLOSED'))=(disbursement IS NOT NULL))
);
CREATE UNIQUE INDEX one_open_loan ON ledger.loans(borrower) WHERE status IN ('PENDING','ACTIVE');
CREATE TABLE ledger.repayments (
    request_id uuid PRIMARY KEY,
    loan_id uuid NOT NULL REFERENCES ledger.loans,
    transfer_id bigint UNIQUE NOT NULL REFERENCES ledger.transfers
);
CREATE INDEX loan_history ON ledger.repayments(loan_id);
CREATE TRIGGER immutable BEFORE UPDATE OR DELETE OR TRUNCATE ON ledger.repayments
    FOR EACH STATEMENT EXECUTE FUNCTION ledger.reject_edit();

CREATE OR REPLACE FUNCTION ledger.monitor_cash() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE
    subject bigint;
    direction text;
    sample jsonb;
BEGIN
    IF NEW.reversal_of IS NOT NULL OR NEW.amount_minor >= 100000 THEN RETURN NEW; END IF;
    SELECT c.account_id, CASE WHEN c.account_id=NEW.sender THEN 'WITHDRAWAL' ELSE 'DEPOSIT' END
        INTO subject,direction FROM ledger.customers c
        JOIN ledger.accounts a ON a.id IN (NEW.sender,NEW.recipient) AND a.kind='clearing' AND a.reference<>'loan_funding'
        WHERE c.account_id IN (NEW.sender,NEW.recipient);
    IF subject IS NULL THEN RETURN NEW; END IF;
    SELECT jsonb_build_object('count',count(*),'amount_minor',sum(t.amount_minor),
            'direction',direction,'transfer_ids',jsonb_agg(t.id ORDER BY t.id))
        INTO sample FROM ledger.transfers t
        JOIN ledger.accounts a ON a.kind='clearing' AND a.reference<>'loan_funding' AND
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
