"""Static checks for the papers when no LaTeX is installed (Overleaf does the real compile):
every \\cite key exists in refs.bib, every \\ref has a \\label, every figure / \\input file exists, every macro from
numbers.tex that is used is defined, and environments are balanced.

    python papers/check_papers.py
"""

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAPERS = sorted(HERE.glob("paper*.tex"))
BIB = set(re.findall(r"@\w+\{([^,]+),", (HERE / "refs.bib").read_text(encoding="utf-8")))
NUMBERS = set(re.findall(r"\\newcommand\{\\(\w+)\}", (HERE / "numbers.tex").read_text(encoding="utf-8")))
PREAMBLE = (HERE / "preamble.tex").read_text(encoding="utf-8")
DEFINED = NUMBERS | set(re.findall(r"\\newcommand\{\\(\w+)\}", PREAMBLE))
KNOWN_UPPER = {"IEEEauthorblockN", "IEEEauthorblockA", "IEEEkeywords", "TODO"}


def expand_inputs(text):
    def repl(m):
        f = HERE / (m.group(1) if m.group(1).endswith(".tex") else m.group(1) + ".tex")
        return f.read_text(encoding="utf-8") if f.exists() and f.name not in ("preamble.tex", "numbers.tex") else ""
    return re.sub(r"\\input\{([^}]+)\}", repl, text)


def check(path):
    raw = path.read_text(encoding="utf-8")
    errs = []
    for m in re.findall(r"\\input\{([^}]+)\}", raw):
        f = HERE / (m if m.endswith(".tex") else m + ".tex")
        if not f.exists():
            errs.append(f"missing input {m}")
    text = expand_inputs(raw)
    body = re.sub(r"(?<!\\)%.*", "", text)
    flags = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}", (HERE / "numbers.tex").read_text(encoding="utf-8")))
    body = re.sub(r"\\ifnum\\(\w+)=1(.*?)\\else",                       # drop branches LaTeX will skip
                  lambda m: r"\else" if flags.get(m.group(1)) == "0" else m.group(0), body, flags=re.S)
    for keys in re.findall(r"\\cite\{([^}]+)\}", body):
        for k in keys.split(","):
            if k.strip() not in BIB:
                errs.append(f"unknown citation {k.strip()}")
    labels = set(re.findall(r"\\label\{([^}]+)\}", body))
    for r in re.findall(r"\\ref\{([^}]+)\}", body):
        if r not in labels:
            errs.append(f"undefined reference {r}")
    for g in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", body):
        if not (HERE / "figures" / g).exists():
            errs.append(f"missing figure figures/{g}")
    for mac in set(re.findall(r"\\([A-Z][A-Za-z]+)\{\}", body)):
        if mac not in DEFINED and mac not in KNOWN_UPPER:
            errs.append(f"undefined macro \\{mac}")
    for mac in set(re.findall(r"\\(T(?:One|Two|Three)\w+|Trig\w+|Judge\w+|Live\w+|Sys\w+|N[A-Z]\w+)", body)):
        if mac not in DEFINED:
            errs.append(f"undefined number macro \\{mac}")
    for env in set(re.findall(r"\\begin\{([^}]+)\}", body)):
        b, e = body.count(f"\\begin{{{env}}}"), body.count(f"\\end{{{env}}}")
        if b != e:
            errs.append(f"environment {env}: {b} begin vs {e} end")
    depth = 0
    for ch in re.sub(r"\\[{}]", "", body):
        depth += (ch == "{") - (ch == "}")
        if depth < 0:
            break
    if depth != 0:
        errs.append(f"unbalanced braces ({depth:+d})")
    cites = len(set(k.strip() for ks in re.findall(r"\\cite\{([^}]+)\}", body) for k in ks.split(",")))
    return errs, cites, len(re.findall(r"\\begin\{(?:figure|table)\*?\}", body))


def main():
    bad = 0
    for p in PAPERS:
        errs, cites, floats = check(p)
        print(f"{p.name}: {cites} references cited, {floats} figures/tables, {'OK' if not errs else 'PROBLEMS'}")
        for e in errs:
            print(f"   - {e}")
        bad += len(errs)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
