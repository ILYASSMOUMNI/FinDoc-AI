"""Repair the PP-StructureV3 OCR-box fallback in the isolated Colab environment."""
import ast
from importlib.metadata import distribution


def repair(source):
    lines = source.splitlines(keepends=True)
    marker = "# FinDoc: normalize layout boxes before appending OCR regions."
    if marker in source:
        return source
    positions = []
    for method in ast.walk(ast.parse(source)):
        if isinstance(method, ast.FunctionDef) and method.name == "standardized_data":
            for node in ast.walk(method):
                if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
                    if ast.unparse(node.value.func) == "layout_det_res['boxes'].append":
                        positions.append(node.lineno - 1)
    if not positions:
        raise RuntimeError("Unexpected PaddleX layout parser; inspect installed source.")
    for index in sorted(positions, reverse=True):
        indent = lines[index][:len(lines[index])-len(lines[index].lstrip())]
        lines[index:index] = [
            indent + marker + "\n",
            indent + 'if isinstance(layout_det_res["boxes"], np.ndarray):\n',
            indent + '    layout_det_res["boxes"] = list(layout_det_res["boxes"])\n',
        ]
    updated = "".join(lines)
    compile(updated, "<paddlex-layout-parser>", "exec")
    return updated


if __name__ == "__main__":
    dist = distribution("paddlex")
    if dist.version != "3.3.10":
        raise RuntimeError("This repair targets paddlex 3.3.10.")
    path = dist.locate_file("paddlex/inference/pipelines/layout_parsing/pipeline_v2.py")
    original = path.read_text(encoding="utf8")
    updated = repair(original)
    if updated != original:
        tmp = path.with_suffix(".findoc.tmp")
        tmp.write_text(updated, encoding="utf8")
        tmp.replace(path)
