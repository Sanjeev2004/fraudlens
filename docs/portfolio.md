# Private recruiter demonstration

Run one disposable Compose project per invitation. Everyone with the same hostname and credentials sees the same session. A new browser tab does not isolate a visitor. Allocate a separate directory, project name, ports, hostnames and credentials for every concurrent invitation. The shared image tag assumes all invitations run the same build.

## Package

From the prepared Windows checkout run `python -m scripts.portfolio_bundle` with PyYAML installed. Keep the resulting archive private. It includes two trained model artifacts. Do not distribute the models or publish the archive. The IEEE endpoint intentionally excludes held-out sample rows. The packaged services use synthetic wallets. No raw datasets, local passwords, monitoring admin interfaces or database dumps are needed.

## Prepare a fresh host

Use a Linux x86-64 host with Docker Compose v2, Python 3 and host Caddy. Start with one invitation. Only expose HTTPS, HTTP for certificate issuance and restricted SSH. Keep database, broker, monitoring and application ports private. Verify the archive digest against the local build before extracting into a new owner-only directory. Never run untrusted joblib files.

```sh
sha256sum -c SHA256SUMS
python3 scripts/wallet_secrets.py
printf 'WALLET_PORT=18010\nSCORE_PORT=18000\n' > .env
docker compose -p invite01 config --quiet
docker compose -p invite01 build wallet
docker compose -p invite01 up -d --wait --wait-timeout 300
curl --fail http://127.0.0.1:18010/ready
curl --fail http://127.0.0.1:18000/health
```

The wallet runs as UID 10001. Ensure mounted secret files are readable by the container user while keeping their parent directory private on the host. Configure DNS for both hosts. Replace the placeholders in deploy/Caddyfile.example, generate the scoring password hash interactively with `caddy hash-password`, validate the host configuration and reload Caddy. The registration filter is an edge convenience, not a replacement for access controls. Before opening access use a host or provider access gate for invited visitors and limit request rates. Test the gate with an unauthenticated browser first.

## Walkthrough

Share the workspace URL ending in /workspace and only the intended credentials from artifacts/wallet-secrets via a private channel. Keep admin, PostgreSQL and monitoring credentials private. Use C1 for the banking walkthrough, set a temporary PIN under /bank and add C2 as a beneficiary. Use analyst for synthetic payment investigation and /compliance. The operator can seed payments and approve sample loans through the admin UI. Use the separate scoring hostname for the IEEE dashboard.

Stop the invitation with `docker compose -p invite01 down` in its own directory and remove its Caddy routes. The lab resets on shutdown. Do not reuse an invitation directory or its credentials. This package is for a guided portfolio demo only.
