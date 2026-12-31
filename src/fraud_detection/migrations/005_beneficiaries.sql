CREATE TABLE ledger.beneficiaries (
    owner_id bigint REFERENCES ledger.customers(account_id),
    recipient_id bigint REFERENCES ledger.customers(account_id),
    PRIMARY KEY(owner_id, recipient_id),
    CHECK (owner_id <> recipient_id)
);
