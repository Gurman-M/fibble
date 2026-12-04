import pandas as pd

from fibble.latex import booktabs, escape


def test_escape_specials_and_symbols():
    assert escape("50% & S2_x #1") == r"50\% \& S2\_x \#1"
    assert escape("Δ vs k=20") == r"$\Delta$ vs k=20"
    assert escape("8 µs") == r"8 $\mu$s"
    assert escape("+0.017 [-0.003, +0.035]") == "+0.017 [$-$0.003, +0.035]"
    assert escape("|B| ≥ 3") == r"\textbar{}B\textbar{} $\geq$ 3"
    assert escape("–") == "--"


def test_booktabs_structure_and_alignment():
    df = pd.DataFrame({"Strategy": ["S1 random", "S2 max info"], "Mean": ["4.093", "3.463"]})
    tex = booktabs(df)
    lines = tex.strip().splitlines()
    assert lines[1] == r"\begin{tabular}{lr}"
    assert lines[2:4] == [r"\toprule", r"Strategy & Mean \\"]
    assert r"S1 random & 4.093 \\" in lines
    assert lines[-2:] == [r"\bottomrule", r"\end{tabular}"]
