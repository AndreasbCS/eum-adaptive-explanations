"""Integrated web application and project CLI for Spyder and the terminal."""
import json
import os
import socket
import subprocess
import sys
from functools import partial
from getpass import getpass
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
CONFIG = Path.home() / ".adaptive-explanations" / "openai.json"
HOST, PORT = "127.0.0.1", 8766
DEFAULT_MODEL = "gpt-4.1-mini"
DEFAULT_BUDGET = 24


def dialogue_budget():
    """Explicit opt-in budget; existing launcher default remains 24."""
    try:
        value = int(os.environ.get("ADAPTIVE_EXPLANATIONS_BUDGET", str(DEFAULT_BUDGET)))
    except ValueError:
        raise RuntimeError("ADAPTIVE_EXPLANATIONS_BUDGET must be an integer in [1,128].") from None
    if not 1 <= value <= 128:
        raise RuntimeError("ADAPTIVE_EXPLANATIONS_BUDGET must be an integer in [1,128].")
    return value


def configure_openai(config_path=CONFIG):
    """Load private settings, or save them once on the first launch."""
    if config_path.exists():
        try:
            settings = json.loads(config_path.read_text(encoding="utf-8"))
            key = settings["api_key"]
            model = settings["model"]
            if not isinstance(key, str) or not key.strip():
                raise ValueError()
            if not isinstance(model, str) or not model.strip():
                raise ValueError()
        except (OSError, ValueError, KeyError, TypeError):
            # Do not print the JSON or a parsing exception containing secret data.
            raise RuntimeError(
                f"Invalid OpenAI configuration in {config_path}. "
                "Correct the file or remove it to configure again."
            ) from None
        key, model = key.strip(), model.strip()
    else:
        key = os.getenv("OPENAI_API_KEY", "").strip()
        if not key:
            print("First launch: configure OpenAI once.")
            key = getpass("OpenAI API key (Enter for option-only mode): ").strip()
        if not key:
            print("No API key saved. Starting in option-only mode.")
            os.environ.pop("OPENAI_API_KEY", None)
            return False

        model = os.getenv("OPENAI_MODEL", "").strip() or DEFAULT_MODEL
        config_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        # Exclusive creation avoids overwriting an existing configuration.
        # On POSIX, the file is private (0600) from creation.
        # Windows inherits the permissions of the user's profile directory.
        fd = os.open(config_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump({"api_key": key, "model": model}, f, indent=2)
            f.write("\n")
        print(f"OpenAI configuration saved to {config_path}")

    # The existing application uses environment variables internally.
    os.environ["OPENAI_API_KEY"] = key
    os.environ["OPENAI_MODEL"] = model
    print(f"OpenAI enabled; model: {model}")
    return True


def port_in_use():
    try:
        with socket.create_connection((HOST, PORT), timeout=0.3):
            return True
    except OSError:
        return False


def serve():
    if port_in_use():
        print(f"Port {PORT} is already in use. Stop the previous server first.")
        return

    budget = dialogue_budget()
    configure_openai()
    # Imports and app construction happen after configuration, in the server
    # process. The original factory, backends, interface and port are unchanged.
    import uvicorn
    from adaptive_explanations.scenarios.factory import make_scenario
    from adaptive_explanations.web.api import create_app

    uvicorn.run(
        create_app(
            scenario_factory=partial(
                make_scenario, backend="shap", qbaf_backend="qbaf-py", budget=budget
            )
        ),
        host=HOST,
        port=PORT,
    )


def main():
    # Keep the no-argument integrated startup and its Windows child process.
    # All public CLI commands, including the reference web server, retain their parser.
    if sys.argv[1:] and sys.argv[1] != "--serve":
        from adaptive_explanations.__main__ import main as project_main
        return project_main()
    if port_in_use():
        print(f"Port {PORT} is already in use. Stop the previous server first.")
        return
    if os.name == "nt" and "--serve" not in sys.argv[1:]:
        process = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "--serve"],
            cwd=str(PROJECT),
            env=os.environ.copy(),
            creationflags=subprocess.CREATE_NEW_CONSOLE,
        )
        print(f"Server starting in a separate console (PID {process.pid}).")
        print(f"Once startup completes, open http://{HOST}:{PORT}/workspace")
        print("Stop the server with Ctrl+C in that console.")
    else:
        serve()


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError) as exc:
        # Configuration errors contain a path but never the secret value.
        print(f"Launcher error: {exc}", file=sys.stderr)
        if os.name == "nt" and "--serve" in sys.argv[1:] and sys.stdin.isatty():
            input("Press Enter to close this window.")
        sys.exit(1)
