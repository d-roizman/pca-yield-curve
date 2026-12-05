python3 -c '
from pathlib import Path
p = Path("README.md")
s = p.read_text()
s = s.replace("\\mathrm{", "\\mathrm{")
s = s.replace("rank $k$", "rank $k$")
s = s.replace("$e_j = (X - \\hat{X}_k)_{:,j}$", "$`e_j = (X - \\hat{X}_k)_{:,j}`$")
p.write_text(s)
'
git add README.md
git commit -m "Fix MathJax macros and inline math in README"
git push