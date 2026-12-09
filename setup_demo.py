"""Set up and run the educational demo; keep API keys local to this machine."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import venv

ROOT = Path(__file__).resolve().parent
ENV = ROOT / ".env"
VENV = ROOT / ".venv"


def run(*args: str) -> None:
    subprocess.run(args, cwd=ROOT, check=True)


def credentials_ready(python: Path) -> bool:
    check = (
        "from app.config import settings; "
        "raise SystemExit(0 if all(s.strip() and "
        "not s.strip().lower().startswith(('your_', 'paste_')) for s in "
        "(settings.groq_api_key, settings.pinecone_api_key)) else 3)"
    )
    status = subprocess.run((str(python), "-c", check), cwd=ROOT).returncode
    if status not in (0, 3):
        raise RuntimeError("Could not read the chatbot configuration.")
    return status == 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-ingest", action="store_true", help="Reuse vectors already loaded into Pinecone.")
    args = parser.parse_args()
    if sys.version_info < (3, 11):
        parser.exit(1, "Use Python 3.11 or newer.\n")

    if not ENV.exists():
        shutil.copyfile(ROOT / ".env.example", ENV)
    python = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.is_file():
        print("Creating the local Python environment...", flush=True)
        venv.EnvBuilder(with_pip=True).create(VENV)
    run(str(python), "-m", "pip", "install", "-r", "requirements.txt")

    if not credentials_ready(python):
        print("Fill in GROQ_API_KEY and PINECONE_API_KEY in .env. Do not share the keys.", flush=True)
        if os.name == "nt":
            try:
                subprocess.Popen(("notepad.exe", str(ENV)))
            except OSError:
                print(f"Open {ENV} with your editor.", flush=True)
        input("Save .env, then press Enter here: ")
        if not credentials_ready(python):
            parser.exit(1, "Keys are still missing. Save .env and rerun this script.\n")

    if not args.skip_ingest:
        run(str(python), "ingest.py", "--pdf", "docs/demo-reference.pdf")
    print("Open http://127.0.0.1:8000 after the server starts. Press Ctrl+C to stop.", flush=True)
    run(str(python), "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "8000")


if __name__ == "__main__":
    try:
        main()
    except (subprocess.CalledProcessError, RuntimeError) as exc:
        raise SystemExit(f"Setup stopped: {exc}") from None
    except KeyboardInterrupt:
        raise SystemExit(0) from None
