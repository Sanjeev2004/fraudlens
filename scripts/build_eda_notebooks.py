"""Generate Phase 1 Data Audit & EDA notebooks matching 01_paysim_data_audit.ipynb."""

import json
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"


def _nb(cells: list[dict], prefix: str) -> dict:
    for i, cell in enumerate(cells):
        cell["id"] = f"{prefix}-{i:02d}"
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": ".venv (3.11.9)",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "codemirror_mode": {"name": "ipython", "version": 3},
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.11.9",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    nbformat.validate(nbformat.from_dict(nb))
    return nb


def _md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)}


def _code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.splitlines(True),
    }


def loader(dataset, names):
    return f"dataset = {dataset!r}\nnames = {names!r}\n" + '''from pathlib import Path

def resolve_csvs():
    roots = [Path.cwd(), Path.cwd().parent, Path('/content'),
             Path('/content/drive/MyDrive/FINTECH'), Path('/content/drive/MyDrive')]
    folders = [folder for root in roots for folder in
               (root / 'data' / dataset, root / dataset, root)]
    paths = [next((folder / name for folder in folders if (folder / name).is_file()), None)
             for name in names]
    missing = [name for name, path in zip(names, paths) if path is None]
    if missing and Path('/content').is_dir():
        print('Select from FINTECH/data/' + dataset + ':', ', '.join(missing))
        print('If the upload picker is unavailable, put those files in /content and rerun.')
        try:
            from google.colab import files
            files.upload()
        except (ImportError, RuntimeError, NotImplementedError) as exc:
            print('Upload unavailable:', exc)
        paths = [path or Path.cwd() / name for name, path in zip(names, paths)]
    missing = [name for name, path in zip(names, paths) if not path or not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {missing}. Put files in {Path.cwd()} or mount Drive with "
                                f"MyDrive/FINTECH/data/{dataset}/ and rerun.")
    return paths

'''


def build_banksim() -> dict:
    cells = [
        _md(
            "# BankSim — Data Audit & Exploratory Data Analysis\n"
            "\n"
            "Phase 1 structured audit matching `01_paysim_data_audit.ipynb`.\n"
            "Files: `data/banksim/bs140513_032310.csv` (transactions) and "
            "`data/banksim/bsNET140513_032310.csv` (customer–merchant network edges).\n"
        ),
        _md("## 1. Import libraries"),
        _code(
            "from pathlib import Path\n"
            "import numpy as np\n"
            "import pandas as pd\n"
            "import matplotlib.pyplot as plt\n"
            "import seaborn as sns\n"
            "\n"
            "pd.set_option('display.max_columns', None)\n"
            "pd.set_option('display.width', 150)\n"
            "pd.set_option('display.float_format', '{:,.2f}'.format)\n"
            "sns.set_theme(style='whitegrid')\n"
        ),
        _md("## 2. Load dataset & strip single-quote wrappers"),
        _code(
            loader('banksim', ('bs140513_032310.csv', 'bsNET140513_032310.csv'))
            + "tx_path, net_path = resolve_csvs()\n"
            "\n"
            "df = pd.read_csv(tx_path)\n"
            "net = pd.read_csv(net_path)\n"
            "\n"
            "# Raw BankSim categoricals are wrapped in single quotes (e.g. 'es_transportation')\n"
            "for frame in (df, net):\n"
            "    for col in frame.select_dtypes(include=['object', 'string']).columns:\n"
            "        frame[col] = frame[col].astype(str).str.strip(\"'\")\n"
            "\n"
            "print('Transactions shape:', df.shape)\n"
            "print('Network edges shape:', net.shape)\n"
            "df.head()\n"
        ),
        _md("## 3. Basic data understanding"),
        _code(
            "display(df.info())\n"
            "display(df.describe().T)\n"
            "display(df.nunique().rename('unique_values').to_frame())\n"
            "print('Target distribution (%):')\n"
            "display((df['fraud'].value_counts(normalize=True) * 100).round(3))\n"
        ),
        _md("## 4. Data quality checks"),
        _code(
            "quality = pd.DataFrame({'dtype': df.dtypes, 'missing': df.isna().sum()})\n"
            "quality['missing_pct'] = quality['missing'] / len(df) * 100\n"
            "quality['constant'] = df.nunique(dropna=False).le(1)\n"
            "quality['blank_strings'] = 0\n"
            "for col in df.select_dtypes(include=['object', 'string']).columns:\n"
            "    quality.loc[col, 'blank_strings'] = df[col].str.strip().eq('').sum()\n"
            "display(quality)\n"
            "\n"
            "checks = {\n"
            "    'Duplicate transaction rows': int(df.duplicated().sum()),\n"
            "    'Invalid fraud label': int((~df['fraud'].isin([0, 1])).sum()),\n"
            "    'Negative amount': int(df['amount'].lt(0).sum()),\n"
            "    'Zero amount': int(df['amount'].eq(0).sum()),\n"
            "    'Non-finite amount': int((~np.isfinite(df['amount'])).sum()),\n"
            "    'Duplicate network rows': int(net.duplicated().sum()),\n"
            "}\n"
            "pd.Series(checks, name='rows').to_frame().assign(\n"
            "    pct=lambda s: (s['rows'] / len(df) * 100).map('{:.5f}%'.format)\n"
            ")\n"
        ),
        _md("## 5. Financial & network consistency checks"),
        _code(
            "print('Amount quantiles by fraud label:')\n"
            "display(df.groupby('fraud')['amount'].quantile([0, .25, .5, .75, .95, .99, 1]).unstack())\n"
            "\n"
            "# Check if zipcodeOri and zipMerchant are constant (zero variance)\n"
            "print('Unique zipcodeOri:', df['zipcodeOri'].nunique(), '| Unique zipMerchant:', df['zipMerchant'].nunique())\n"
            "\n"
            "# Verify bsNET aligns with transaction table\n"
            "print('Network rows vs transaction rows:', len(net), 'vs', len(df))\n"
            "print('Fraud sum match:', int(net['fraud'].sum()), 'vs', int(df['fraud'].sum()))\n"
            "print('Amount sum diff:', abs(net['Weight'].sum() - df['amount'].sum()))\n"
        ),
        _md("## 6. Fraud distribution analysis (category, age, gender, step)"),
        _code(
            "by_cat = df.groupby('category').agg(\n"
            "    transactions=('fraud', 'size'), frauds=('fraud', 'sum'),\n"
            "    total_amount=('amount', 'sum'), median_amount=('amount', 'median')\n"
            ")\n"
            "by_cat['fraud_pct'] = 100 * by_cat['frauds'] / by_cat['transactions']\n"
            "display(by_cat.sort_values('fraud_pct', ascending=False))\n"
            "\n"
            "fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))\n"
            "by_cat['fraud_pct'].sort_values().tail(10).plot.barh(ax=axes[0], color='#c76554', title='Top 10 Fraud Categories (%)')\n"
            "df.groupby('age')['fraud'].mean().mul(100).plot.bar(ax=axes[1], color='#5f8545', title='Fraud Rate by Age Bucket (%)')\n"
            "df.groupby('step')['fraud'].mean().mul(100).plot(ax=axes[2], color='#263e32', title='Fraud Rate Over Time (step)')\n"
            "plt.tight_layout()\n"
            "plt.show()\n"
        ),
        _md("## 7. Data leakage review\n\n"
            "| Fields | Use before authorization |\n"
            "|---|---|\n"
            "| `step`, `amount`, `category`, `age`, `gender` | Candidate features. Treat `step` as simulation time. |\n"
            "| `customer`, `merchant` | Use only for **past-only** rolling velocity/risk aggregations (`step_prev < step`). |\n"
            "| `zipcodeOri`, `zipMerchant` | Check variance first (drop if constant). |\n"
            "| `bsNET` graph degrees | Compute strictly from historical steps inside train split only. |\n"
            "| `fraud` | Training target only. |\n\n"
            "Use a **chronological split** on `step` so future transactions never leak into merchant/customer risk scores."),
        _md("## 8. Key findings and observations\n\n"
            "- Which columns are constant and should be dropped?\n"
            "- Which categories have extreme fraud concentration (`es_leisure`, `es_travel`, etc.)?\n"
            "- Does `amount` strongly separate fraud from legitimate transactions?\n"
            "- Does `fraud` rate drift across `step` (0–179)?\n"
            "- Which historical customer/merchant features will you engineer leak-free?\n"),
    ]
    return _nb(cells, "banksim-eda")


def build_ieee() -> dict:
    cells = [
        _md(
            "# IEEE-CIS Fraud Detection — Data Audit & EDA (Chunked Low-RAM)\n"
            "\n"
            "Phase 1 structured audit matching `01_paysim_data_audit.ipynb`.\n"
            "Uses **chunked streaming (`chunksize=50_000`)** so the 651.7 MB × 394-column\n"
            "`train_transaction.csv` runs cleanly without hitting out-of-memory errors.\n"
        ),
        _md("## 1. Import libraries"),
        _code(
            "from pathlib import Path\n"
            "import numpy as np\n"
            "import pandas as pd\n"
            "import matplotlib.pyplot as plt\n"
            "import seaborn as sns\n"
            "\n"
            "pd.set_option('display.max_columns', 50)\n"
            "pd.set_option('display.width', 150)\n"
            "sns.set_theme(style='whitegrid')\n"
        ),
        _md("## 2. Load `train_identity` & scan `train_transaction` in chunks"),
        _code(
            loader('ieee-fraud-detection', ('train_transaction.csv', 'train_identity.csv'))
            + "tx_path, id_path = resolve_csvs()\n"
            "\n"
            "ident = pd.read_csv(id_path, low_memory=True)\n"
            "id_set = set(ident['TransactionID'].tolist())\n"
            "print('train_identity shape:', ident.shape)\n"
            "id_missing = (ident.isna().mean() * 100).sort_values(ascending=False)\n"
            "\n"
            "# Load compact core columns into memory for fast EDA + compute exact missingness across all 394 cols\n"
            "core_cols = [\n"
            "    'TransactionID', 'isFraud', 'TransactionDT', 'TransactionAmt',\n"
            "    'ProductCD', 'card1', 'card4', 'card6', 'addr1', 'dist1',\n"
            "    'P_emaildomain', 'R_emaildomain', 'M1', 'M4', 'C1', 'D1',\n"
            "]\n"
            "core_chunks = []\n"
            "miss_counts = None\n"
            "total_rows = 0\n"
            "for chunk in pd.read_csv(tx_path, chunksize=50_000, low_memory=True):\n"
            "    if miss_counts is None:\n"
            "        miss_counts = pd.Series(0, index=chunk.columns, dtype='int64')\n"
            "    miss_counts += chunk.isna().sum()\n"
            "    total_rows += len(chunk)\n"
            "    core_chunks.append(chunk[core_cols].copy())\n"
            "\n"
            "df = pd.concat(core_chunks, ignore_index=True)\n"
            "tx_missing = (miss_counts / total_rows * 100).sort_values(ascending=False)\n"
            "print('Full train_transaction rows:', total_rows, '| cols:', len(miss_counts))\n"
            "df.head()\n"
        ),
        _md("## 3. Basic data understanding"),
        _code(
            "df['has_identity'] = df['TransactionID'].isin(id_set).astype('int8')\n"
            "df['day'] = np.floor((df['TransactionDT'] - df['TransactionDT'].min()) / 86400).astype('int32')\n"
            "df['hour'] = np.floor((df['TransactionDT'] / 3600) % 24).astype('int8')\n"
            "df['email_both'] = df['P_emaildomain'].notna() & df['R_emaildomain'].notna()\n"
            "df['email_match'] = np.where(\n"
            "    df['email_both'], (df['P_emaildomain'] == df['R_emaildomain']).astype('int8'), -1\n"
            ")\n"
            "display(df[['TransactionDT', 'TransactionAmt', 'isFraud', 'has_identity', 'day', 'hour']].describe().T)\n"
            "print('Target distribution (%):')\n"
            "display((df['isFraud'].value_counts(normalize=True) * 100).round(3))\n"
        ),
        _md("## 4. Data quality & missingness checks"),
        _code(
            "checks = {\n"
            "    'Duplicate TransactionID': int(df['TransactionID'].duplicated().sum()),\n"
            "    'Invalid isFraud label': int((~df['isFraud'].isin([0, 1])).sum()),\n"
            "    'Negative TransactionAmt': int(df['TransactionAmt'].lt(0).sum()),\n"
            "    'Zero TransactionAmt': int(df['TransactionAmt'].eq(0).sum()),\n"
            "    'Non-finite TransactionAmt': int((~np.isfinite(df['TransactionAmt'])).sum()),\n"
            "    'Tx cols > 50% missing': int((tx_missing > 50).sum()),\n"
            "    'Tx cols > 80% missing': int((tx_missing > 80).sum()),\n"
            "    'ID cols > 50% missing': int((id_missing > 50).sum()),\n"
            "}\n"
            "display(pd.Series(checks, name='count').to_frame())\n"
            "\n"
            "tx_missing.head(20)[::-1].plot.barh(figsize=(8, 5.5), color='#5f8545', title='Top 20 Missing Tx Columns (%)')\n"
            "plt.tight_layout()\n"
            "plt.show()\n"
        ),
        _md("## 5. Identity, ProductCD, card & email signal checks"),
        _code(
            "print('Fraud rate by has_identity:')\n"
            "display(df.groupby('has_identity')['isFraud'].agg(['count', 'sum', 'mean']).assign(pct=lambda d: d['mean']*100))\n"
            "\n"
            "print('Fraud rate by email_match (-1=missing, 0=mismatch, 1=match):')\n"
            "display(df.groupby('email_match')['isFraud'].agg(['count', 'sum', 'mean']).assign(pct=lambda d: d['mean']*100))\n"
            "\n"
            "print('Fraud rate by ProductCD:')\n"
            "display(df.groupby('ProductCD')['isFraud'].agg(['count', 'sum', 'mean']).assign(pct=lambda d: d['mean']*100).sort_values('pct', ascending=False))\n"
            "\n"
            "print('Fraud rate by card6:')\n"
            "display(df.groupby(df['card6'].fillna('MISSING'))['isFraud'].agg(['count', 'sum', 'mean']).assign(pct=lambda d: d['mean']*100))\n"
        ),
        _md("## 6. Fraud distribution over time & amount"),
        _code(
            "by_day = df.groupby('day')['isFraud'].agg(['count', 'mean'])\n"
            "fig, ax1 = plt.subplots(figsize=(11, 4.2))\n"
            "ax1.bar(by_day.index, by_day['count'], color='#dce5d2')\n"
            "ax1.set_xlabel('Day since dataset start')\n"
            "ax1.set_ylabel('Transactions / day')\n"
            "ax2 = ax1.twinx()\n"
            "ax2.plot(by_day.index, by_day['mean'] * 100, color='#c76554', linewidth=1.6)\n"
            "ax2.set_ylabel('Fraud rate (%)', color='#c76554')\n"
            "ax1.set_title('IEEE-CIS: Daily Volume & Fraud Rate Drift')\n"
            "plt.tight_layout()\n"
            "plt.show()\n"
            "\n"
            "fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4))\n"
            "df.groupby('hour')['isFraud'].mean().mul(100).plot(marker='o', ax=ax1, color='#263e32', title='Fraud Rate by Hour (%)')\n"
            "np.log1p(df.loc[df['isFraud'].eq(0), 'TransactionAmt']).hist(bins=50, density=True, alpha=.55, ax=ax2, label='Legit', color='#5f8545')\n"
            "np.log1p(df.loc[df['isFraud'].eq(1), 'TransactionAmt']).hist(bins=50, density=True, alpha=.60, ax=ax2, label='Fraud', color='#c76554')\n"
            "ax2.set_title('log1p(TransactionAmt) Distribution')\n"
            "ax2.legend()\n"
            "plt.tight_layout()\n"
            "plt.show()\n"
        ),
        _md("## 7. Data leakage review\n\n"
            "| Fields | Use before authorization |\n"
            "|---|---|\n"
            "| `TransactionID` | Join key only — **exclude from model features**. |\n"
            "| `TransactionDT` | Sort key for **chronological split**; derive cyclical `hour` / `day_of_week`. |\n"
            "| `TransactionAmt`, `ProductCD`, `card*`, `addr*`, `P_/R_emaildomain`, `M*`, `Device*` | Valid authorization-time features. |\n"
            "| Missingness & `has_identity` | Strong signal — keep NaN for boosters and add `missing_count`. |\n"
            "| `D*` (time deltas) | Check future/drift sensitivity under chronological splits. |\n"
            "| `isFraud` | Training target only. |\n\n"
            "Always split **chronologically by `TransactionDT`** (70/15/15) so holiday volume spikes and drift match real deployment."),
        _md("## 8. Key findings and observations\n\n"
            "- Fraud rate WITH identity vs WITHOUT identity (3.7× difference).\n"
            "- Highest-risk `ProductCD` (`C`), `card6` (`credit`), and peak fraud hour (`07:00`).\n"
            "- Counterintuitive email domain finding: `match` vs `mismatch`.\n"
            "- Memory takeaway: stream/downcast to `float32` or convert to Parquet before full-dataset training.\n"),
    ]
    return _nb(cells, "ieee-eda")


def aml_loader():
    base = loader('ibm-aml', ('HI-Small_Trans.csv',))
    marker = "    if missing and Path('/content').is_dir():"
    return base.replace(marker, marker + '''
        import hashlib
        import tempfile
        from urllib.request import urlopen

        print("Downloading IBM AML HI-Small from Kaggle (476 MB)...")
        url = ("https://www.kaggle.com/api/v1/datasets/download/"
               "ealtman2019/ibm-transactions-for-anti-money-laundering-aml/HI-Small_Trans.csv")
        expected = "b19d39f515523373f991b689c07e11e7b0b95c17a2c27a87d91584ae16c5b040"
        dest = Path('/content') / names[0]
        try:
            with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
                part = Path(tmp) / names[0]
                digest = hashlib.sha256()
                with urlopen(url, timeout=90) as response, part.open('wb') as output:
                    while block := response.read(1024 * 1024):
                        digest.update(block)
                        output.write(block)
                if digest.hexdigest() != expected:
                    raise ValueError("Downloaded file differs from the audited CSV")
                part.replace(dest)
            return [dest]
        except (OSError, ValueError) as exc:
            print("Kaggle download failed:", exc)
''')


def build_ibm_aml() -> dict:
    cells = [
        _md(
            "# IBM AML (`HI-Small_Trans.csv`) — Data Audit & EDA\n"
            "\n"
            "Phase 1 structured audit matching `01_paysim_data_audit.ipynb`.\n"
            "Note: the raw CSV header repeats `Account` twice — renamed cleanly on load to\n"
            "`From Account` and `To Account`.\n"
        ),
        _md("## 1. Import libraries"),
        _code(
            "from pathlib import Path\n"
            "import numpy as np\n"
            "import pandas as pd\n"
            "import matplotlib.pyplot as plt\n"
            "import seaborn as sns\n"
            "\n"
            "pd.set_option('display.max_columns', None)\n"
            "pd.set_option('display.width', 150)\n"
            "sns.set_theme(style='whitegrid')\n"
        ),
        _md("## 2. Load dataset with explicit column names & compact dtypes"),
        _code(
            aml_loader()
            + "aml_path, = resolve_csvs()\n"
            "cols = [\n"
            "    'Timestamp', 'From Bank', 'From Account', 'To Bank', 'To Account',\n"
            "    'Amount Received', 'Receiving Currency', 'Amount Paid',\n"
            "    'Payment Currency', 'Payment Format', 'Is Laundering',\n"
            "]\n"
            "df = pd.read_csv(aml_path, header=0, names=cols, dtype={\n"
            "    'From Bank': 'string', 'From Account': 'string',\n"
            "    'To Bank': 'string', 'To Account': 'string',\n"
            "    'Receiving Currency': 'category', 'Payment Currency': 'category',\n"
            "    'Payment Format': 'category', 'Amount Received': 'float32',\n"
            "    'Amount Paid': 'float32', 'Is Laundering': 'int8',\n"
            "}, low_memory=False)\n"
            "print('Shape:', df.shape)\n"
            "df.head()\n"
        ),
        _md("## 3. Basic data understanding"),
        _code(
            "display(df.info())\n"
            "print('Timestamp range:', df['Timestamp'].min(), '->', df['Timestamp'].max())\n"
            "print('Target distribution (%):')\n"
            "display((df['Is Laundering'].value_counts(normalize=True) * 100).round(4))\n"
            "display(df[['Amount Received', 'Amount Paid']].describe().T)\n"
        ),
        _md("## 4. Data quality checks"),
        _code(
            "quality = pd.DataFrame({'dtype': df.dtypes, 'missing': df.isna().sum()})\n"
            "quality['missing_pct'] = quality['missing'] / len(df) * 100\n"
            "display(quality)\n"
            "\n"
            "checks = {\n"
            "    'Invalid Is Laundering label': int((~df['Is Laundering'].isin([0, 1])).sum()),\n"
            "    'Negative Amount Paid': int(df['Amount Paid'].lt(0).sum()),\n"
            "    'Negative Amount Received': int(df['Amount Received'].lt(0).sum()),\n"
            "    'Zero Amount Paid': int(df['Amount Paid'].eq(0).sum()),\n"
            "    'Same bank transfers': int(df['From Bank'].eq(df['To Bank']).sum()),\n"
            "    'Self transfers (same bank+account)': int((df['From Bank'].eq(df['To Bank']) & df['From Account'].eq(df['To Account'])).sum()),\n"
            "    'Cross-currency transfers': int((df['Receiving Currency'].astype(str) != df['Payment Currency'].astype(str)).sum()),\n"
            "}\n"
            "pd.Series(checks, name='rows').to_frame().assign(\n"
            "    pct=lambda s: (s['rows'] / len(df) * 100).map('{:.4f}%'.format)\n"
            ")\n"
        ),
        _md("## 5. Laundering distribution by format, bank hop & currency"),
        _code(
            "by_fmt = df.groupby('Payment Format', observed=True).agg(\n"
            "    transfers=('Is Laundering', 'size'), laundering=('Is Laundering', 'sum')\n"
            ")\n"
            "by_fmt['laundering_pct'] = 100 * by_fmt['laundering'] / by_fmt['transfers']\n"
            "display(by_fmt.sort_values('laundering_pct', ascending=False))\n"
            "\n"
            "df['is_cross_bank'] = (df['From Bank'] != df['To Bank']).astype('int8')\n"
            "print('Laundering rate by is_cross_bank:')\n"
            "display(df.groupby('is_cross_bank')['Is Laundering'].agg(['count', 'sum', 'mean']).assign(pct=lambda d: d['mean']*100))\n"
            "\n"
            "by_curr = df.groupby('Payment Currency', observed=True).agg(\n"
            "    transfers=('Is Laundering', 'size'), laundering=('Is Laundering', 'sum')\n"
            ")\n"
            "by_curr['laundering_pct'] = 100 * by_curr['laundering'] / by_curr['transfers']\n"
            "display(by_curr.sort_values('laundering', ascending=False).head(10))\n"
            "\n"
            "fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2))\n"
            "by_fmt['transfers'].div(1e6).plot.bar(ax=ax1, color='#c8d8b8', title='Volume by Payment Format (M)')\n"
            "by_fmt['laundering_pct'].sort_values(ascending=False).plot.bar(ax=ax2, color='#c76554', title='Laundering Rate by Format (%)')\n"
            "plt.tight_layout()\n"
            "plt.show()\n"
        ),
        _md("## 6. Daily trend & amount anomaly check"),
        _code(
            "day_str = df['Timestamp'].str.slice(0, 10)\n"
            "by_day = df.assign(day=day_str).groupby('day')['Is Laundering'].agg(['count', 'sum', 'mean'])\n"
            "display(by_day)\n"
            "by_day['mean'].mul(100).plot(figsize=(10, 3.8), marker='o', color='#263e32', title='Daily Laundering Rate (%)')\n"
            "plt.xticks(rotation=35)\n"
            "plt.tight_layout()\n"
            "plt.show()\n"
        ),
        _md("## 7. Data leakage review\n\n"
            "| Fields | Use before flagging |\n"
            "|---|---|\n"
            "| `Timestamp` | Chronological split key; extract `hour`, `day_of_week`. |\n"
            "| `From Bank`, `To Bank`, `Payment Format`, currencies | Valid transfer-time features (`is_cross_bank`, `is_cross_currency`). |\n"
            "| `From Account`, `To Account` | Graph/velocity keys — compute **past-only** fan-in/fan-out counts inside train history. |\n"
            "| `Amount Paid`, `Amount Received` | Valid request amounts; verify conversion ratio when cross-currency. |\n"
            "| `Is Laundering` | Training target only. |\n\n"
            "Always evaluate chronologically (`2022/09/01` → `2022/09/18`) and report **AP / PR-AUC** due to the ~0.10% laundering rate."),
        _md("## 8. Key findings and observations\n\n"
            "- Duplicate `Account` header fixed to `From Account` / `To Account`.\n"
            "- Which `Payment Format` accounts for the majority of laundering (`ACH`)?\n"
            "- Cross-bank vs same-bank laundering rate gap.\n"
            "- Highest-risk currencies (`Saudi Riyal`, `Euro`, `US Dollar`).\n"
            "- Graph/velocity features to engineer for Phase 2.\n"),
    ]
    return _nb(cells, "ibm-aml-eda")


def main() -> None:
    NB_DIR.mkdir(parents=True, exist_ok=True)
    outputs = {
        "02_banksim_data_audit.ipynb": build_banksim(),
        "03_ieee_cis_data_audit.ipynb": build_ieee(),
        "04_ibm_aml_data_audit.ipynb": build_ibm_aml(),
    }
    for name, nb in outputs.items():
        path = NB_DIR / name
        path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print("Created & validated:", path)


if __name__ == "__main__":
    main()
