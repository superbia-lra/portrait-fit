"""Keep the packaged skill routes executable with no dependency on local examples."""
from pathlib import Path
import re
import shlex
from portrait_fit import cli

ROOT=Path(__file__).resolve().parents[1]/"portrait-fit"
SKILL=(ROOT/"SKILL.md").read_text(encoding="utf-8")


def test_phrases_and_links_to_the_new_guidance():
    description=SKILL.split("---")[1]
    assert "神韵" in description and "辨识度" in description and "眼神" in description
    assert "(references/likeness.md)" in SKILL
    assert "(references/tissue.md)" in SKILL
    assert "(references/traits.md)" in SKILL and "--lip-study" in SKILL
    assert all(word in description for word in ("软组织","个体脸型","笑起来不像"))
    for page in [ROOT/"SKILL.md",*(ROOT/"references").glob("*.md")]:
        for link in re.findall(r"\]\(([^)]+\.md)\)",page.read_text(encoding="utf8")):
            assert (page.parent/link).is_file(),link


def test_command_table_is_runnable_and_has_no_silent_selection():
    lines=[line for line in SKILL.splitlines() if line.startswith("|")]
    found=set()
    for row in lines:
        keys=re.findall(r"`((?:new|status|look|look-review|refine|tissue|traits|review|revise|compare|adopt|rollback|check|capture|export) --project [^`]+)`",row)
        for item in keys:
            args=cli._parse(shlex.split(item))
            found.add(args.verb)
            if "只看" in row:
                assert args.verb in {"review","check","compare"}
            if "精修" in row:
                assert args.verb not in {"adopt","rollback"}
    assert found=={"new","review","look","look-review","check","refine","tissue","traits","compare","revise","capture","export","adopt","rollback"}


def test_cues_disclosed_and_reset_guidance_is_available():
    guide=(ROOT/"references"/"likeness.md").read_text(encoding="utf-8")
    editing=(ROOT/"references"/"editing.md").read_text(encoding="utf-8")
    assert all(key in guide for key in ("--only","--feedback","--classic","未选","都不像","熟悉","回查","左右","保留"))
    assert all(key in editing for key in ("Local","Detail","Edit","Reset","Pose","Expr","另存"))
    assert "likeness_review" in SKILL and "blind_review" in SKILL
    assert "tissue_review" in SKILL and "tissue_depth_regions" in SKILL
    assert all(key in editing for key in ("Volume","Tissue","Motion"))
    tissue=(ROOT/"references"/"tissue.md").read_text(encoding="utf-8")
    assert all(key in tissue for key in ("--v02","--feedback","下颊","眶下","造型推测","颧前","分组","颏垫"))
    for cmd in ("refine --project P --version v001 --v02", "new --project P --photos A --v02",
                "tissue --project P --version v002"):
        assert cli._parse(shlex.split(cmd)).verb==cmd.split()[0]

def test_layered_review_is_available_on_both_paths():
    manual=(ROOT/"references"/"appearance.md").read_text(encoding="utf-8")
    assert "(references/appearance.md)" in SKILL
    assert all(x in SKILL for x in ("皮肤毛发","滑动对比","look.blend","--check-id","look-review"))
    assert all(x in manual for x in ("--style","--anchor","--stubble","--beard","--before","--check-id","--views"))
    for row in manual.splitlines():
        if row.startswith("python -B scripts/portrait.py "):
            args=cli._parse(shlex.split(row)[3:])
            assert args.verb in {"doctor","look","look-review"}
    script=(ROOT/"开始建模.cmd").read_text(encoding="utf-8")
    assert "--appearance" in script

