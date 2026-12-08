"""Read source for candidate Trainer calls. Project code stays inert."""
import ast
import json
import os
from pathlib import Path


def candidates(documents):
    names, modules, trainers = set(), set(), set()
    result = []
    for location, source in documents:
        try:
            tree = ast.parse(source)
        except SyntaxError:
            # A notebook cell may contain IPython magics.
            try:
                tree = ast.parse("\n".join("" if l.lstrip().startswith(("%", "!")) else l for l in source.splitlines()))
            except SyntaxError:
                continue
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module in ("transformers", "transformers.trainer"):
                names.update(a.asname or a.name for a in node.names if a.name == "Trainer")
            if isinstance(node, ast.Import):
                modules.update(a.asname or a.name for a in node.names if a.name == "transformers")
        for node in sorted(ast.walk(tree), key=lambda n: getattr(n, "lineno", 0)):
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                value = node.value
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                call = ast.unparse(value.func) if isinstance(value, ast.Call) else ""
                if call in names or call in {m + ".Trainer" for m in modules}:
                    trainers.update(ast.unparse(t) for t in targets)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "train":
                receiver = ast.unparse(node.func.value)
                if receiver not in trainers:
                    continue
                result.append(dict(location=location, line=node.lineno, receiver=receiver,
                                   excerpt=ast.unparse(node)[:160]))
    return result


def scan(path):
    path = Path(path).expanduser()
    if path.is_file() and path.suffix == ".ipynb" and path.stat().st_size <= 12 * 1024**2:
        cells = json.loads(path.read_bytes())["cells"]
        return candidates((f"Cell {i}", "".join(cell["source"])) for i, cell in enumerate(cells, 1)
                          if cell.get("cell_type") == "code")[:100]
    if not path.is_dir():
        raise ValueError("Choose a Python project folder or an .ipynb notebook under 12 MiB.")
    result = []
    count = 0
    for root, dirs, files in os.walk(path):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d not in
                         ("venv", "env", "__pycache__", "build", "dist", "node_modules"))
        for name in sorted(files):
            file = Path(root) / name
            if file.suffix != ".py" or file.is_symlink() or file.stat().st_size > 256 * 1024:
                continue
            try:
                source = file.read_text(encoding="utf-8-sig")
            except UnicodeError:
                continue
            result.extend(candidates([(file.relative_to(path).as_posix(), source)]))
            count += 1
            if count >= 500 or len(result) >= 100:
                return result[:100]
    return result
