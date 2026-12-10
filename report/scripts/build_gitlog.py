"""Write tables/gitlog.tex: the project's commit history, oldest first."""
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
log = subprocess.run(["git", "log", "--reverse", "--format=%h|%ad|%s", "--date=short"],
                     cwd=REPO, capture_output=True, text=True, check=True).stdout.strip().splitlines()


def esc(s):
    for a, b in (("\\", r"\textbackslash{}"), ("%", r"\%"), ("&", r"\&"), ("#", r"\#"), ("_", r"\_"), ("$", r"\$")):
        s = s.replace(a, b)
    return s


rows = []
for ln in log:
    h, d, msg = ln.split("|", 2)
    rows.append(rf"\code{{{h}}} & {d} & {esc(msg)} \\")
body = "\n".join(rows)
(HERE.parent / "tables" / "gitlog.tex").write_text(
    "\\begingroup\\footnotesize\n\\begin{longtable}{llp{10.2cm}}\n"
    "\\caption{Commit history of the project repository (oldest first).}\\label{tab:gitlog}\\\\\n"
    "\\toprule\n\\textbf{Commit} & \\textbf{Date} & \\textbf{Message} \\\\\n\\midrule\n\\endfirsthead\n"
    "\\toprule\n\\textbf{Commit} & \\textbf{Date} & \\textbf{Message} \\\\\n\\midrule\n\\endhead\n"
    "\\bottomrule\n\\endfoot\n" + body + "\n\\end{longtable}\n\\endgroup\n")
print(len(rows), "commits")
