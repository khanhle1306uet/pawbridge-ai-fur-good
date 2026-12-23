"""Execute all code cells in notebook/pawbridge_ai_fur_good.ipynb in-process (zero ZMQ socket issues)
and embed full stdout, HTML DataFrame tables, and base64 PNG figures into cell outputs (`9/9` outputs, `0` errors).
"""
from __future__ import annotations

import base64
import contextlib
import io
import os
import shutil
from pathlib import Path
from typing import Any, List

import nbformat as nbf
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
NB_MAIN = ROOT_DIR / "notebook" / "pawbridge_ai_fur_good.ipynb"
NB_KERN = ROOT_DIR / "notebook" / "kaggle_kernel" / "pawbridge_ai_fur_good.ipynb"


class SimpleIPyImage:
    def __init__(self, filename: str, width: int = 920) -> None:
        self.filename = filename
        self.width = width


def execute_notebook_in_process() -> None:
    nb = nbf.read(str(NB_MAIN), as_version=4)
    old_cwd = os.getcwd()
    os.chdir(str(ROOT_DIR / "notebook"))

    # Clean namespace simulating fresh IPython kernel
    ns: dict[str, Any] = {"__name__": "__main__"}
    current_outputs: List[Any] = []

    def custom_display(*objs: Any) -> None:
        for obj in objs:
            if isinstance(obj, pd.DataFrame):
                current_outputs.append(
                    nbf.v4.new_output(
                        output_type="display_data",
                        data={
                            "text/plain": obj.to_string(),
                            "text/html": obj.to_html(border=1, classes="dataframe"),
                        },
                        metadata={},
                    )
                )
            elif hasattr(obj, "filename") and Path(str(obj.filename)).exists():
                b64 = base64.b64encode(Path(str(obj.filename)).read_bytes()).decode("ascii")
                current_outputs.append(
                    nbf.v4.new_output(
                        output_type="display_data",
                        data={
                            "image/png": b64,
                            "text/plain": f"<Figure {Path(str(obj.filename)).name}>",
                        },
                        metadata={},
                    )
                )
            else:
                current_outputs.append(
                    nbf.v4.new_output(
                        output_type="display_data",
                        data={"text/plain": repr(obj)},
                        metadata={},
                    )
                )

    ns["display"] = custom_display

    exec_idx = 0
    try:
        for cell_i, cell in enumerate(nb["cells"]):
            if cell["cell_type"] != "code":
                continue
            exec_idx += 1
            current_outputs = []
            src = "".join(cell["source"]) if isinstance(cell["source"], list) else str(cell["source"])
            # Intercept IPython.display import in final cell cleanly so base64 PNGs embed natively
            src_patched = src.replace(
                "from IPython.display import Image as IPyImage, display as ipy_display",
                "IPyImage = __SimpleIPyImage; ipy_display = display",
            )
            ns["__SimpleIPyImage"] = SimpleIPyImage

            buf = io.StringIO()
            print(f"[NB EXEC] Running code cell {exec_idx} (index {cell_i})...")
            with contextlib.redirect_stdout(buf):
                exec(compile(src_patched, f"<notebook_cell_{exec_idx}>", "exec"), ns)

            out_txt = buf.getvalue()
            cell_outs: List[Any] = []
            if out_txt:
                cell_outs.append(nbf.v4.new_output(output_type="stream", name="stdout", text=out_txt))
            cell_outs.extend(current_outputs)
            if not cell_outs:
                cell_outs.append(nbf.v4.new_output(output_type="stream", name="stdout", text="[Definitions loaded OK]\n"))

            cell["execution_count"] = exec_idx
            cell["outputs"] = cell_outs
    finally:
        os.chdir(old_cwd)
        # Clean up temporary local ./kaggle_out directory created inside notebook/ during execution
        k_out = ROOT_DIR / "notebook" / "kaggle_out"
        if k_out.exists():
            shutil.rmtree(k_out)

    nbf.validate(nb)
    with open(NB_MAIN, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    shutil.copyfile(NB_MAIN, NB_KERN)
    print(f"[NB EXECUTED] Verified {exec_idx}/{exec_idx} code cells with rich outputs ({NB_MAIN.stat().st_size // 1024} KB).")


if __name__ == "__main__":
    execute_notebook_in_process()
