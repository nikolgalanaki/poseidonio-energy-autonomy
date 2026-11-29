"""Ελληνική μορφή αριθμών στα σχήματα: κόμμα δεκαδικών, τελεία χιλιάδων, «−».

Καλείται μία φορά ανά script με install(): πριν από κάθε αποθήκευση σχήματος
μετατρέπει τις ετικέτες των αξόνων και τα κείμενα (τίτλοι, υπομνήματα,
σχόλια, ετικέτες ράβδων). Οι άξονες με τίτλο «Έτος» μένουν χωρίς τελεία χιλιάδων.
"""
import re

from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, ScalarFormatter
from matplotlib.text import Text

# Όχι σε ονόματα όπως «RCP4.5».
_DEC = re.compile(r"(?<![A-Za-z]\d)(?<=\d)\.(?=\d)")
_MINUS = re.compile(r"(?<![\w)])-(?=\d)")


def gr_num(x: float, dec: int = 0, thousands: bool = True) -> str:
    s = f"{x:,.{dec}f}" if thousands else f"{x:.{dec}f}"
    s = s.replace(",", "§").replace(".", ",").replace("§", ".")
    return s.replace("-", "−")


def _decimals(locs) -> int:
    for d in range(4):
        if all(abs(round(v, d) - v) < 1e-9 * max(1.0, abs(v)) for v in locs):
            return d
    return 3


def _axis(axis, label: str) -> None:
    if not isinstance(axis.get_major_formatter(), ScalarFormatter):
        return  # κατηγορικοί άξονες ή ήδη ορισμένες ετικέτες
    thousands = label.strip() != "Έτος"

    def f(x, pos):
        d = _decimals(axis.get_majorticklocs())
        return gr_num(0.0 if abs(x) < 1e-12 else x, d, thousands)

    axis.set_major_formatter(FuncFormatter(f))


def greek_fig(fig: Figure) -> None:
    for ax in fig.axes:
        _axis(ax.xaxis, ax.get_xlabel())
        _axis(ax.yaxis, ax.get_ylabel())
    for t in fig.findobj(Text):
        s = t.get_text()
        if s:
            t.set_text(_MINUS.sub("−", _DEC.sub(",", s)))


_orig = Figure.savefig


def _savefig(self, *a, **k):
    greek_fig(self)
    return _orig(self, *a, **k)


def install() -> None:
    Figure.savefig = _savefig
