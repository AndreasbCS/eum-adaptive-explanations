"""Generate optional forwarding scripts for existing local Spyder shortcuts."""
from pathlib import Path
from run_experiments import COMMANDS

ROOT = Path(__file__).resolve().parents[2]


def scripts():
    yield "run_web_integrated.py", (
        'from run_app import dialogue_budget, main\n'
        'if __name__ == "__main__":\n'
        '    import runpy\n'
        '    runpy.run_module("run_app", run_name="__main__")\n'
    )
    yield "run_project.py", (
        'from adaptive_explanations.__main__ import main\n'
        'if __name__ == "__main__":\n'
        '    main()\n'
    )
    for command, (module, stem, _) in COMMANDS.items():
        if stem == "run_experiments":
            continue
        yield stem + ".py", (
            'import sys\n'
            f'from {module} import *\n'
            'if __name__ == "__main__":\n'
            '    from run_experiments import main as dispatch\n'
            f'    dispatch([{command!r}, *sys.argv[1:]])\n'
        )


def install(root=ROOT):
    """Refuse collisions before creating any files. Repeated installs are safe."""
    pending = []
    for name, text in scripts():
        path = root / name
        if path.exists():
            if path.read_text(encoding="utf-8") != text:
                raise FileExistsError(f"Existing script differs. Refusing to replace {path}.")
        else:
            pending.append((path, text))
    for path, text in pending:
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
    return len(pending)


if __name__ == "__main__":
    print(f"Created {install()} local compatibility launchers.")
