"""Hook PreToolUse: última barrera antes de `kaggle competitions submit`.

Claude Code le pasa por stdin un JSON con el comando que va a ejecutar. Si es un envío a Kaggle, comprueba que:
  1. el fichero está en submissions/ y existe;
  2. el experimento (nombre del fichero) tiene fila en EXPERIMENTS.md;
  3. el mensaje del envío lleva la CV («... | CV 0,8712 | ...»).
Si algo falla, sale con código 2: Claude Code bloquea el comando y le enseña a Claude el motivo (stderr).
Cualquier otro comando pasa sin tocarlo (código 0). El permiso «ask» de settings.json sigue pidiendo tu OK.
"""
import json
import re
import shlex
import sys
from pathlib import Path

event = json.load(sys.stdin)
cmd = event.get("tool_input", {}).get("command", "")
if "competitions submit" not in cmd:
    sys.exit(0)

root = Path(event.get("cwd", "."))
try:
    args = shlex.split(cmd)
except ValueError:
    print("No puedo leer el comando de envío.", file=sys.stderr)
    sys.exit(2)


def value(*flags):
    for f in flags:
        if f in args and args.index(f) + 1 < len(args):
            return args[args.index(f) + 1]
    return ""


path, msg = value("-f", "--file"), value("-m", "--message")
problems = []
if not path.startswith("submissions/") or not (root / path).exists():
    problems.append(f"el fichero «{path}» no está en submissions/ o no existe")
exp = Path(path).stem
experiments = (root / "EXPERIMENTS.md").read_text(encoding="utf-8") if (root / "EXPERIMENTS.md").exists() else ""
if exp and f"| {exp} |" not in experiments:
    problems.append(f"«{exp}» no tiene fila en EXPERIMENTS.md")
if not re.search(r"CV \d[.,]\d+", msg):
    problems.append("el mensaje no lleva la CV (formato: «<exp> | CV 0,8712 | <commit>»)")

if problems:
    print("Envío bloqueado por guard_submit: " + "; ".join(problems), file=sys.stderr)
    sys.exit(2)
sys.exit(0)
