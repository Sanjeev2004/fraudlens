CREATE TABLE ledger.customers (
    account_id bigint PRIMARY KEY REFERENCES ledger.accounts,
    kyc text NOT NULL DEFAULT 'PENDING' CHECK (kyc IN ('PENDING','VERIFIED','REJECTED')),
    frozen boolean NOT NULL DEFAULT false,
    daily_limit bigint NOT NULL DEFAULT 1000000 CHECK (daily_limit > 0)
);
CREATE TABLE ledger.daily_debits (
    account_id bigint REFERENCES ledger.customers,
    day date NOT NULL,
    spent bigint NOT NULL,
    PRIMARY KEY (account_id,day)
);
CREATE TABLE ledger.control_history (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    account_id bigint NOT NULL REFERENCES ledger.customers,
    changed_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    state jsonb NOT NULL
);
CREATE FUNCTION ledger.log_controls() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    INSERT INTO ledger.control_history(account_id,state) VALUES(NEW.account_id,to_jsonb(NEW));
    RETURN NEW;
END $$;
CREATE TRIGGER record_controls AFTER INSERT OR UPDATE ON ledger.customers
    FOR EACH ROW EXECUTE FUNCTION ledger.log_controls();
CREATE TRIGGER immutable BEFORE UPDATE OR DELETE OR TRUNCATE ON ledger.control_history
    FOR EACH STATEMENT EXECUTE FUNCTION ledger.reject_edit();

-- Runs after book. Any violation rolls back both legs and the daily counter.
CREATE FUNCTION ledger.check_controls() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE customer ledger.customers%ROWTYPE;
total bigint;
BEGIN
    FOR customer IN SELECT * FROM ledger.customers WHERE account_id IN (NEW.sender,NEW.recipient)
        ORDER BY account_id FOR UPDATE LOOP
        IF customer.frozen OR customer.kyc <> 'VERIFIED' THEN
            RAISE EXCEPTION 'account restricted' USING ERRCODE='23514';
        END IF;
        IF customer.account_id = NEW.sender THEN
            INSERT INTO ledger.daily_debits AS d VALUES
                (NEW.sender,(NEW.created_at AT TIME ZONE INTERVAL '+05:30')::date,NEW.amount_minor)
            ON CONFLICT(account_id,day) DO UPDATE SET spent=d.spent+excluded.spent
            RETURNING spent INTO total;
            IF total > customer.daily_limit THEN
                RAISE EXCEPTION 'daily limit exceeded' USING ERRCODE='23514';
            END IF;
        END IF;
    END LOOP;
    RETURN NEW;
END $$;
CREATE TRIGGER enforce_controls AFTER INSERT ON ledger.transfers
    FOR EACH ROW EXECUTE FUNCTION ledger.check_controls();
