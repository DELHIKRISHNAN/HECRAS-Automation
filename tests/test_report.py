"""The texts must agree with the result files."""

import re

from rivermae.config import ROOT
from rivermae.evaluate.report import fill, numbers


def test_readme_and_cv_are_up_to_date() -> None:
    for name, template in (
        ("README.md", "README.template.md"),
        ("report/cv_bullets.md", "cv_bullets.template.md"),
    ):
        expected = fill(ROOT / "report" / template)
        assert (ROOT / name).read_text(encoding="utf-8") == expected, (
            f"{name} is old. Run scripts/build_report.py"
        )


def test_every_number_is_used() -> None:
    texts = "".join(path.read_text("utf-8") for path in (ROOT / "report").glob("*.template.md"))
    assert set(re.findall(r"\{(\w+)\}", texts)) == set(numbers())


def test_links_in_the_readme_exist() -> None:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    links = [link for link in re.findall(r"\]\(([^)]+)\)", text) if "://" not in link]
    assert links and all((ROOT / link).exists() for link in links)
