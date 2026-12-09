"""Entry point for the hosted dashboard (Streamlit Community Cloud).

The hosted app does not re-run the ~7-minute pipeline. It downloads the verified
pipeline outputs (integrity gate passed, parity 16/16) from the `dashboard-data`
branch, pinned to one commit, and then runs `app/app.py` on them unchanged.
Run locally with: streamlit run app/cloud_app.py
"""

import io
import os
import runpy
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

DATA_COMMIT = "6ce21fe3a061b415373af1792fb4bbb52ed90236"  # dashboard-data branch
ZIP_URL = (
    "https://codeload.github.com/sroy0211/Analytics-Cup-2.0-PCPLS-Passing-Lane-Suppression"
    f"/zip/{DATA_COMMIT}"
)
BASE = Path(tempfile.gettempdir()) / f"pcpls_dashboard_{DATA_COMMIT[:7]}"


def ensure_data() -> Path:
    if (BASE / "outputs" / "metrics" / "gate_status.json").exists():
        return BASE
    with urllib.request.urlopen(ZIP_URL, timeout=120) as r:
        blob = r.read()
    tmp = Path(tempfile.mkdtemp(prefix="pcpls_dl_"))
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        zf.extractall(tmp)
    root = next(tmp.iterdir())  # <repo>-<commit>/
    if not BASE.exists():
        try:
            shutil.move(str(root), str(BASE))  # atomic enough for concurrent first visitors
        except OSError:
            pass
    shutil.rmtree(tmp, ignore_errors=True)
    return BASE


os.environ["PCPLS_BASE_DIR"] = str(ensure_data())
runpy.run_path(str(Path(__file__).with_name("app.py")), run_name="__main__")
