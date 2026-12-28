# PostgreSQL wallet ledger lab

The notebook and integration tests use a disposable password-protected PostgreSQL
cluster on loopback. The cluster is removed on normal exit. The bundled server
is for isolated local testing. No Windows service is installed.

~~~powershell
uv pip install --python .venv/Scripts/python.exe -e ".[ledger-test,preprocessing]"
.venv/Scripts/python.exe -m pytest tests/test_ledger.py -q
.venv/Scripts/python.exe scripts/execute_notebooks.py notebooks/22_postgres_ledger.ipynb
~~~

## Entity relationships

~~~mermaid
erDiagram
    ACCOUNTS ||--o{ TRANSFERS : sends
    ACCOUNTS ||--o{ TRANSFERS : receives
    TRANSFERS o|--o| TRANSFERS : reverses
    TRANSFERS ||--|{ ENTRIES : projects
    ACCOUNTS ||--o{ ENTRIES : records
    ACCOUNTS ||--|| RECONCILIATION : checks
    ACCOUNTS {
        bigint id PK
        text reference UK
        text currency
        text kind
        bigint balance_minor
    }
    TRANSFERS {
        bigint id PK
        uuid request_id UK
        bigint sender FK
        bigint recipient FK
        bigint amount_minor
        text currency
        bigint reversal_of FK
        timestamptz created_at
    }
    ENTRIES {
        bigint transfer_id
        bigint account_id
        bigint delta_minor
    }
~~~

Each transfer projects exactly two signed legs in the entries view. A single
positive amount defines both, so net movement per currency is zero. Composite
foreign keys require both accounts to use that currency. The application must
supply integer minor units. The three-letter currency check only validates shape.

The transfer trigger locks both balances in ascending ID order before posting.
Wallet overdrafts abort the transaction. A clearing account represents external
funding in the lab. The request UUID is globally unique. Repeating a successful
request returns its original transfer ID. A changed payload fails. Failed attempts
roll back, so their keys are available again. Reversals move the full amount
back once and require funds in the original recipient wallet.

Use read committed connections. With autocommit enabled each post is atomic.
Inside an existing transaction the caller controls commit. Retry the entire
transaction with the same UUID after a transient concurrency failure.
Reconciliation compares cached balances with the signed journal, not an
external bank statement. Indexes support account history and request lookups.

## Boundaries

The migration runner uses a transaction advisory lock and checksums. Apply to
a dedicated lab database only. Tests use an owner account. A deployment would
need restricted roles, controlled funding rights, authenticated callers,
operational backups and separate external settlement checks. This ledger is
independent of the SQLite analyst queue and the offline decision simulator.
No historical fraud dataset is treated as a source of wallet funds.
