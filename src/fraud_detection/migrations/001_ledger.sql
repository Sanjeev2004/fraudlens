CREATE TABLE ledger.accounts (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    reference text NOT NULL UNIQUE CHECK (length(trim(reference)) BETWEEN 1 AND 100),
    currency text NOT NULL CHECK (currency ~ '^[A-Z]{3}$'),
    kind text NOT NULL CHECK (kind IN ('wallet','clearing')),
    balance_minor bigint NOT NULL DEFAULT 0,
    UNIQUE (id,currency),
    CHECK (kind='clearing' OR balance_minor>=0)
);

CREATE TABLE ledger.transfers (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    request_id uuid NOT NULL UNIQUE,
    sender bigint NOT NULL,
    recipient bigint NOT NULL,
    currency text NOT NULL,
    amount_minor bigint NOT NULL CHECK (amount_minor>0),
    reversal_of bigint UNIQUE REFERENCES ledger.transfers(id),
    created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    CHECK (sender<>recipient),
    FOREIGN KEY (sender,currency) REFERENCES ledger.accounts(id,currency),
    FOREIGN KEY (recipient,currency) REFERENCES ledger.accounts(id,currency)
);
CREATE INDEX transfers_sender_history ON ledger.transfers(sender,created_at DESC);
CREATE INDEX transfers_recipient_history ON ledger.transfers(recipient,created_at DESC);

CREATE FUNCTION ledger.apply_transfer() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
    IF NEW.reversal_of IS NOT NULL AND NOT EXISTS (
        SELECT FROM ledger.transfers WHERE id=NEW.reversal_of AND reversal_of IS NULL
        AND sender=NEW.recipient AND recipient=NEW.sender
        AND currency=NEW.currency AND amount_minor=NEW.amount_minor
    ) THEN
        RAISE EXCEPTION 'invalid reversal' USING ERRCODE='23514';
    END IF;
    -- Compatible with FK key-share locks. Always acquire both rows in ID order.
    PERFORM id FROM ledger.accounts WHERE id IN (NEW.sender,NEW.recipient)
        ORDER BY id FOR NO KEY UPDATE;
    UPDATE ledger.accounts SET balance_minor=balance_minor-NEW.amount_minor
        WHERE id=NEW.sender AND (kind='clearing' OR balance_minor>=NEW.amount_minor);
    IF NOT FOUND THEN
        RAISE EXCEPTION 'insufficient funds' USING ERRCODE='23514';
    END IF;
    UPDATE ledger.accounts SET balance_minor=balance_minor+NEW.amount_minor
        WHERE id=NEW.recipient;
    RETURN NEW;
END $$;
CREATE TRIGGER book AFTER INSERT ON ledger.transfers
    FOR EACH ROW EXECUTE FUNCTION ledger.apply_transfer();

CREATE FUNCTION ledger.reject_edit() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION 'use a reversal' USING ERRCODE='23514';
END $$;
CREATE TRIGGER immutable BEFORE UPDATE OR DELETE OR TRUNCATE ON ledger.transfers
    FOR EACH STATEMENT EXECUTE FUNCTION ledger.reject_edit();

-- Both legs are projections of one immutable amount, including for reversals.
CREATE VIEW ledger.entries AS
    SELECT id AS transfer_id, sender AS account_id, currency, -amount_minor AS delta_minor
        FROM ledger.transfers
    UNION ALL
    SELECT id, recipient, currency, amount_minor FROM ledger.transfers;
CREATE VIEW ledger.reconciliation AS
    SELECT a.id, a.currency, a.balance_minor,
           coalesce(sum(e.delta_minor),0) AS computed_minor,
           a.balance_minor-coalesce(sum(e.delta_minor),0) AS difference_minor
    FROM ledger.accounts a LEFT JOIN ledger.entries e ON a.id=e.account_id
    GROUP BY a.id;
