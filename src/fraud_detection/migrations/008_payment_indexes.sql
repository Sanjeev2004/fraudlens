CREATE INDEX payment_customer_alerts ON ledger.payment_requests
    ((payload->>'customer'),seq DESC) WHERE status IN ('REVIEW','VERIFY','DECLINE');
CREATE INDEX transfers_pair_history ON ledger.transfers(sender,recipient,created_at DESC);
