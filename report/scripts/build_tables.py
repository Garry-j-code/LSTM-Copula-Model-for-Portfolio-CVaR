"""Convert the markdown tables of the project's results pages into LaTeX tables.

Run from anywhere:  python3 build_tables.py
Reads  ../docs/results/*/README.md
Writes ../tables/<id>.tex  (one full table environment each, to be \\input).

Numbers are copied as printed on the results pages; nothing is recomputed.
"""

import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / "docs" / "results"
OUT = HERE.parent / "tables"

# ---------------------------------------------------------------- parsing

def parse_tables(path: Path) -> dict[tuple[str, int], tuple[list[str], list[list[str]]]]:
    """Map (nearest heading text, n-th table under it) -> (header, rows)."""
    out, heading, count, block = {}, "", {}, []

    def flush():
        nonlocal block
        if len(block) >= 3:
            rows = [[c.strip() for c in ln.strip().strip("|").split("|")] for ln in block]
            header, body = rows[0], rows[2:]
            n = count.get(heading, 0)
            count[heading] = n + 1
            out[(heading, n)] = (header, body)
        block = []

    for ln in path.read_text().splitlines():
        if ln.startswith("|"):
            block.append(ln)
            continue
        flush()
        if ln.startswith("#"):
            heading = ln.lstrip("#").strip()
    flush()
    return out


# ---------------------------------------------------------------- formatting

SYMBOLS = {"nu": r"$\nu$", "lam": r"$\lambda$", "mu": r"$\mu$", "omega": r"$\omega$",
           "alpha": r"$\alpha$", "beta": r"$\beta$", "alpha+beta": r"$\alpha+\beta$"}


def esc(s: str) -> str:
    s = s.replace("\\", r"\textbackslash{}")
    for a, b in (("%", r"\%"), ("&", r"\&"), ("#", r"\#"), ("_", r"\_")):
        s = s.replace(a, b)
    return s


HEADERS = {"Kupiec p": "Kupiec $p$", "Christoffersen ind p": "Chr.\\ ind.\\ $p$",
           "Christoffersen cc p": "Chr.\\ cc $p$", "Z2": "$Z_2$", "Z2 p": "$Z_2$ $p$",
           "p": "$p$", "FZ0 diff": "FZ0 diff.", "n": "$n$"}


TOKEN = re.compile(r"nu\\_hat|\bnu\b|\blam\b|\b(?:z|r)\^2|\bz\b|DM t-stat|t-stat")
TOKEN_MAP = {r"nu\_hat": r"$\hat\nu$", "nu": r"$\nu$", "lam": r"$\lambda$", "z^2": "$z^2$", "r^2": "$r^2$",
             "z": "$z$", "DM t-stat": "DM $t$", "t-stat": "$t$"}


def header_cell(h: str) -> str:
    h = h.strip()
    if h in HEADERS:
        return HEADERS[h]
    if h in SYMBOLS:
        return SYMBOLS[h]
    h = TOKEN.sub(lambda m: TOKEN_MAP[m.group(0)], esc(h))
    return re.sub(r" p$", " $p$", h)


SCI = re.compile(r"^(-?\d+(?:\.\d+)?)e([+-]\d+)$")
NUMERIC = re.compile(r"^[+\-]?\d|^\$")


def cell(v: str) -> str:
    v = v.strip()
    if m := SCI.match(v):
        mant, exp = f"{float(v):.2e}".split("e")
        return rf"${mant}\times10^{{{int(exp)}}}$"
    v = esc(v)
    v = re.sub(r"\b([BF]\d)-t\b", r"\1-$t$", v)
    v = v.replace(" - ", " $-$ ").replace("(-", "($-$").replace("(+", "(+")
    if v.startswith("-") and len(v) > 1 and v[1].isdigit():
        v = "$-$" + v[1:]
    return v


def build(header, rows, *, keep=None, drop=(), split_level=False, rename=None,
          caption="", label="", note="", longtable=None, size="scriptsize", spec=None):
    rename = rename or {}
    if split_level:                       # "B1, 95%"  ->  "B1" | "95%"
        first = header[0].split()
        header = [first[0], first[-1]] + header[1:]
        rows = [[r[0].rsplit(", ", 1)[0], r[0].rsplit(", ", 1)[1]] + r[1:] for r in rows]
    cols = [i for i, h in enumerate(header)
            if h not in drop and (keep is None or h in keep)]
    head = [rename.get(header[i], header_cell(header[i])) for i in cols]
    body = [[cell(r[i]) for i in cols] for r in rows]
    # left-align text columns, right-align numeric ones
    align = ""
    for j, i in enumerate(cols):
        numeric = all(NUMERIC.match(r[i].strip()) for r in rows if r[i].strip())
        align += "r" if numeric and j > 0 else "l"
    align = spec or align
    use_long = longtable if longtable is not None else len(rows) > 24
    lines = []
    cap = rf"\caption{{{caption}}}\label{{{label}}}"
    top = " & ".join(rf"\textbf{{{h}}}" for h in head) + r" \\"
    if use_long:
        lines += [rf"\begingroup\{size}\setlength{{\tabcolsep}}{{3.5pt}}",
                  rf"\begin{{longtable}}{{{align}}}", cap + r"\\", r"\toprule", top, r"\midrule", r"\endfirsthead",
                  r"\toprule", top, r"\midrule", r"\endhead", r"\bottomrule", r"\endfoot"]
        lines += [" & ".join(r) + r" \\" for r in body]
        lines += [r"\end{longtable}"]
        if note:
            lines += [rf"\vspace{{-1.2em}}{{\footnotesize {note}\par}}"]
        lines += [r"\endgroup"]
    else:
        lines += [r"\begin{table}[H]", r"\centering", rf"\{size}", r"\setlength{\tabcolsep}{4pt}", cap,
                  r"\resizebox{\ifdim\width>\textwidth\textwidth\else\width\fi}{!}{%",
                  rf"\begin{{tabular}}{{{align}}}", r"\toprule", top, r"\midrule"]
        lines += [" & ".join(r) + r" \\" for r in body]
        lines += [r"\bottomrule", r"\end{tabular}}"]
        if note:
            lines += [rf"\par\vspace{{2pt}}{{\footnotesize {note}}}"]
        lines += [r"\end{table}"]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- specs

BT_NOTE = (r"Kupiec and Christoffersen $p$-values test the number of breaches and their clustering; "
           r"a small $p$-value rejects the model. $Z_2>0$ means CVaR is too small on breach days. "
           r"$Z_2$ $p$-values are Monte Carlo ($10{,}000$ replications), so the smallest possible value is about $10^{-4}$. "
           r"FZ0 is the joint VaR--CVaR score (lower is better).")
FZ_NOTE = (r"$a-b<0$ means model $a$ has the lower FZ0 (is better). The $t$-statistic is a Diebold--Mariano "
           r"statistic with Newey--West errors.")
DM_NOTE = (r"Cells show the NLL difference with the Diebold--Mariano $t$-statistic in parentheses. "
           r"A difference $a-b<0$ means $a$ is better.")


def period_specs(tag, folder, label_name, window_desc, stress=True):
    S = []
    S.append(dict(id=f"{tag}_nll", file=folder, h="Marginal forecasts", n=0,
                  cap=f"Mean negative log-likelihood per day of each asset's marginal forecast, {window_desc} (lower is better).",
                  lab=f"tab:{tag}-nll", opts=dict(size="small")))
    S.append(dict(id=f"{tag}_dm", file=folder, h="Marginal forecasts", n=1,
                  cap=f"Pairwise comparison of marginal forecasts, {window_desc}.",
                  lab=f"tab:{tag}-dm", opts=dict(note=DM_NOTE)))
    S.append(dict(id=f"{tag}_diag", file=folder, h="Filter diagnostics", n=0,
                  cap=f"Number of the ten assets whose test rejects at 5\\%, {window_desc} (fewer is better).",
                  lab=f"tab:{tag}-diag", opts=dict(size="small")))
    S.append(dict(id=f"{tag}_primary", file=folder, h="Primary comparison, full period", n=0,
                  cap=f"Pre-registered primary comparison, F2-$t$ against B3-$t$ on FZ0, {window_desc}.",
                  lab=f"tab:{tag}-primary", opts=dict(size="small", split_level=True, note="Negative values favour F2-$t$.")))
    S.append(dict(id=f"{tag}_bt", file=folder, h="Portfolio backtests, full period", n=0,
                  cap=f"Portfolio VaR/CVaR backtests, {window_desc}.",
                  lab=f"tab:{tag}-bt", opts=dict(split_level=True, drop=("days",), note=BT_NOTE)))
    S.append(dict(id=f"{tag}_fz", file=folder, h="FZ0 comparisons, full period", n=0,
                  cap=f"Diebold--Mariano comparisons of FZ0, {window_desc}.",
                  lab=f"tab:{tag}-fz", opts=dict(split_level=True, note=FZ_NOTE)))
    if stress:
        S.append(dict(id=f"{tag}_primary_stress", file=folder, h="Primary comparison, Feb-Apr 2020 stress window", n=0,
                      cap="Primary comparison, F2-$t$ against B3-$t$ on FZ0, February--April 2020 (62 days).",
                      lab=f"tab:{tag}-primary-stress", opts=dict(size="small", split_level=True, note="Negative values favour F2-$t$.")))
        S.append(dict(id=f"{tag}_bt_stress", file=folder, h="Portfolio backtests, Feb-Apr 2020 stress window", n=0,
                      cap="Portfolio VaR/CVaR backtests, February--April 2020 stress window (62 days).",
                      lab=f"tab:{tag}-bt-stress", opts=dict(split_level=True, drop=("days",), note=BT_NOTE)))
        S.append(dict(id=f"{tag}_fz_stress", file=folder, h="FZ0 comparisons, Feb-Apr 2020 stress window", n=0,
                      cap="Diebold--Mariano comparisons of FZ0, February--April 2020 stress window.",
                      lab=f"tab:{tag}-fz-stress", opts=dict(split_level=True, note=FZ_NOTE)))
    return S


SPECS = []
SPECS += period_specs("sel", "selection", "selection", "selection period (2015--2018, 1{,}010 days)", stress=False)
SPECS += period_specs("test", "test", "test", "test period (2019--June 2026, 1{,}883 days)")
SPECS += period_specs("swap", "test_swap", "swap", "test period with DBC in place of USO")

SPECS += [
    dict(id="dist_raw", file="distribution_checks", h="1. Raw returns", n=0,
         cap="Raw daily log returns (\\%), training sample 2008--2016.", lab="tab:dist-raw",
         opts=dict(size="small", drop=("start",),
                   note="Jarque--Bera tests normality; LB(10) $r^2$ is a Ljung--Box test on squared returns (small $p$: volatility clustering).")),
    dict(id="dist_garch", file="distribution_checks", h="2. GARCH(1,1) with normal errors", n=0,
         cap="GARCH(1,1) with normal errors, fitted on the training sample.", lab="tab:dist-garch",
         opts=dict(size="small", note="$z$ are the standardized residuals; LB(10) $z^2$: large $p$ means no clustering is left.")),
    dict(id="dist_shock", file="distribution_checks", h="3. Shock distribution fitted to z", n=0,
         cap="Log-likelihoods of the normal, Student-$t$ and Hansen skewed-$t$ fitted to the standardized GARCH residuals.",
         lab="tab:dist-shock",
         opts=dict(size="small", rename={"normal_ll": "normal LL", "t_nu": r"$t$: $\nu$", "t_ll": r"$t$ LL",
                                         "skewt_nu": r"skew-$t$: $\nu$", "skewt_lambda": r"skew-$t$: $\lambda$",
                                         "skewt_ll": r"skew-$t$ LL", "lr_stat": "LR stat", "lr_pvalue": "LR $p$"},
                   note="The likelihood-ratio test compares the skewed-$t$ with the Student-$t$ ($H_0:\\lambda=0$, $\\chi^2_1$).")),
    dict(id="f0val", file="lstm_F0", h="Validation log-likelihood", n=0,
         cap="First LSTM (F0) against GARCH(1,1)-skewed-$t$ on the 2017--2018 validation sample.", lab="tab:f0val",
         opts=dict(size="small", keep=("asset", "best epoch", "val NLL LSTM", "seed sd", "val NLL GARCH", "LSTM - GARCH",
                                       "DM t-stat", "nu LSTM", "lam LSTM", "nu GARCH", "lam GARCH"),
                   note="NLL is the mean negative log-likelihood per day; ``seed sd'' is the standard deviation of the per-seed means.")),
    dict(id="f0val_diag", file="lstm_F0", h="Residual diagnostics (validation)", n=0,
         cap="Residual diagnostics of the first F0 LSTM and GARCH on the validation sample ($p$-values).", lab="tab:f0val-diag",
         opts=dict(size="small")),
    dict(id="wf_pooled", file="walkforward_F0", h="Pooled over all scored years", n=0,
         cap="Walk-forward F0 LSTM against GARCH, pooled over the scored years 2013--2018.", lab="tab:wf-pooled",
         opts=dict(size="small")),
    dict(id="wf_year", file="walkforward_F0", h="Per scored year", n=0,
         cap="Walk-forward F0 LSTM against GARCH, per scored year.", lab="tab:wf-year",
         opts=dict(size="small", keep=("asset, scored year", "best epoch", "NLL LSTM", "NLL GARCH", "LSTM - GARCH", "DM t-stat",
                                       "nu LSTM", "lam LSTM", "nu GARCH", "lam GARCH"), longtable=False)),
    dict(id="wf_diag", file="walkforward_F0", h="Residual diagnostics, all scored years", n=0,
         cap="Residual diagnostics of the walk-forward forecasts, pooled over 2013--2018 ($p$-values).", lab="tab:wf-diag",
         opts=dict(size="small")),
    dict(id="paper_nll", file="paper_setup", h="Marginal forecasts on the test sample", n=0,
         cap="Reference-paper design: marginal NLL on the 554-day test sample.", lab="tab:paper-nll", opts=dict(size="small")),
    dict(id="paper_bt", file="paper_setup", h="Portfolio backtests", n=0,
         cap="Reference-paper design: portfolio VaR/CVaR backtests on the 554-day test sample.", lab="tab:paper-bt",
         opts=dict(split_level=True, drop=("days",), note=BT_NOTE)),
    dict(id="paper_fz", file="paper_setup", h="FZ0 comparisons", n=0,
         cap="Reference-paper design: FZ0 comparisons.", lab="tab:paper-fz", opts=dict(size="small", split_level=True, note=FZ_NOTE)),
    dict(id="td_lr", file="tail_drift", h="2. Do the residuals still follow the shape in use?", n=0,
         cap="Year-by-year likelihood-ratio test of the residuals against the tail shape in use.", lab="tab:td-lr",
         opts=dict(size="small",
                   note="``Heavier tails'' counts rejections where the year's own fit has a smaller $\\nu$ than the one in use.")),
    dict(id="td_asset", file="tail_drift", h="2. Do the residuals still follow the shape in use?", n=1,
         cap="Number of years (of 14) in which the likelihood-ratio test rejects, per asset.", lab="tab:td-asset",
         opts=dict(size="small")),
    dict(id="td_tails", file="tail_drift", h="3. How often the PIT lands in each tail", n=0,
         cap="Share of PIT values in each tail, all assets pooled (nominal: 1\\% and 5\\%).", lab="tab:td-tails",
         opts=dict(size="small")),
]


def main():
    OUT.mkdir(exist_ok=True)
    cache = {}
    missing = []
    for s in SPECS:
        path = RESULTS / s["file"] / "README.md"
        tabs = cache.setdefault(path, parse_tables(path))
        key = (s["h"], s["n"])
        if key not in tabs:
            missing.append((s["id"], key))
            continue
        header, rows = tabs[key]
        (OUT / f"{s['id']}.tex").write_text(
            build(header, rows, caption=s["cap"], label=s["lab"], **s["opts"]))
    # tail-drift year tables: the bold labels are not headings, so index them by order
    tabs = cache.get(RESULTS / "tail_drift" / "README.md") or parse_tables(RESULTS / "tail_drift" / "README.md")
    sect1 = [v for (h, n), v in tabs.items() if h.startswith("1. The shape in use")]
    names = [("F0", "nu"), ("F0", "lambda"), ("GARCH", "nu"), ("GARCH", "lambda")]
    for (model, par), (header, rows) in zip(names, sect1[:4]):
        sym = r"$\nu$" if par == "nu" else r"$\lambda$"
        (OUT / f"td_{model.lower()}_{par}.tex").write_text(
            build(header, rows, caption=f"{model}: {sym} in use in each calendar year (a new fit each year for the LSTM; the mean of the monthly fits for GARCH).",
                  label=f"tab:td-{model.lower()}-{par}", size="scriptsize", longtable=False))
    if missing:
        print("MISSING:", missing)
    print(f"wrote {len(list(OUT.glob('*.tex')))} tables to {OUT}")


if __name__ == "__main__":
    main()
