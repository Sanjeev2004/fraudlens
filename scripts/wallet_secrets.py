"""Create local credentials once. Existing secrets are preserved."""
import secrets
from pathlib import Path

if __name__ == "__main__":
    folder = Path(__file__).resolve().parents[1] / "artifacts/wallet-secrets"
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    for role in ("postgres", "admin", "analyst", "auditor", "C1", "C2"):
        path = folder / role
        if not path.exists():
            with path.open("x", encoding="ascii") as stream:
                stream.write(secrets.token_urlsafe(32))
