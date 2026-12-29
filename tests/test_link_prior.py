"""Synthetic normalized residuals. No detector, photos or evaluation points."""
from copy import deepcopy
import json
from itertools import permutations

import pytest

from portrait_fit import link_prior as prior


def row(i, smile, cheek, **changes):
    data = dict(index=i, group=f"day {i}", smile=smile, yaw=3., jaw=.10,
                squint=.08, purse=0., values={"cheek": cheek})
    data.update(changes)
    return data


def line(slope=.6, offset=0.):
    return [row(i, s, offset+slope*s) for i, s in enumerate((.1, .4, .8))]


def test_single_and_unknown_sessions_cannot_train_or_receive():
    rows = line()
    assert prior.learn([]) == prior.learn(rows[:1]) == {}
    assert prior.learn([dict(r, group="one") for r in rows]) == {}
    assert prior.learn([rows[0], dict(rows[1], group="  Day 0 ")]) == {}
    for label in ("", "   ", "UNKNOWN ", None):
        target = dict(rows[2], group=label, values={"cheek": .1})
        assert prior.learn([rows[0], target]) == {}
        assert prior.adjust(prior.learn(rows[:2]), dict(target, smile=.3)) == target["values"]
    assert prior.adjust({}, rows[0]) == rows[0]["values"]


def test_hold_out_entire_group_and_never_apply_own_slope():
    rows = line()
    target = row(5, .3, .10, group=" DAY 2 ")
    trained = prior.learn(rows+[target], exclude=target["group"])
    assert trained == prior.learn(rows[:2])
    assert trained["cheek"]["groups"] == 2
    assert prior.adjust(trained, target)["cheek"] == pytest.approx(.105)
    assert prior.adjust(prior.learn(rows), target) == target["values"]
    assert not prior.learn(rows[:2], exclude="day 1")


def test_excluded_payload_is_never_read_and_lost_support_disables_adjustment():
    rows = line()
    reserved = {"index": 8, "group": "reserved"}
    profile = prior.learn(rows+[reserved], exclude=" RESERVED ")
    assert profile == prior.learn(rows)
    target = row(8, .5, .1)
    profile["cheek"].pop("support")
    assert prior.adjust(profile, target) == target["values"]


def test_many_groups_depending_on_a_single_contrast_keep_the_two_group_weight():
    rows = [row(i, s, .4*s) for i, s in enumerate((.1, .62, .65, .69))]
    learned = prior.learn(rows)["cheek"]
    assert learned["groups"] == 4 and learned["pairs"] == 3
    assert learned["weight"] == prior.learn(rows[:2])["cheek"]["weight"]


def test_aliases_and_burst_repetition_cannot_supply_extra_votes():
    rows = line()
    copies = [dict(rows[1], index=20+i, group=" Day 1 ") for i in range(50)]
    assert prior.learn(rows+copies+[rows[1]]) == prior.learn(rows)
    # Two different group names on one source index invalidate the index.
    assert not prior.learn([rows[0], dict(rows[1], index=0)])
    assert not prior.learn([*rows[:2], dict(rows[0], group="other")], exclude="other")
    # Distinct exposures in one session still represent one session.
    burst = [row(i+50, s, .6*s, group="day 1") for i, s in enumerate((.34, .40, .47))]
    combined = prior.learn(rows+burst)["cheek"]
    assert combined["groups"] == combined["pairs"] == 3
    assert combined["slope"] == pytest.approx(.6)
    assert combined["weight"] == prior.learn(rows)["cheek"]["weight"]


def test_signed_values_zero_missing_and_constant_offset():
    rows = line()
    for r in rows:
        r["values"]["lid"] = -.4*r["smile"]
    rows[0]["values"]["width"] = 0.
    rows[1]["values"]["width"] = .15
    rows[0]["values"]["alone"] = .1
    rows[1]["values"]["broken"] = float("nan")
    rows[2]["values"]["broken"] = .35
    profile = prior.learn(rows)
    assert set(profile) == {"cheek", "lid", "width"}
    assert profile["width"]["slope"] == pytest.approx(.5)
    assert profile["lid"]["slope"] == pytest.approx(-.4)
    assert profile["cheek"]["slope"] == pytest.approx(prior.learn(line(offset=.27))["cheek"]["slope"])
    target = row(8, .3, .0, values={"cheek": 0., "lid": -.06, "other": .71})
    result = prior.adjust(profile, target)
    assert result == pytest.approx({"cheek": 0., "lid": -.0645, "other": .71})
    assert result is not target["values"]


@pytest.mark.parametrize("change", [
    {"yaw": 33.}, {"jaw": .50}, {"squint": .47}, {"purse": -.5},
    {"yaw": -10.}, {"jaw": .29}, {"squint": .24}, {"purse": -.17},
    {"yaw": float("nan")}, {"smile": 1.01}, {"smile": .19},
])
def test_speech_turn_squint_and_too_little_contrast_do_not_train(change):
    a, b = line()[:2]
    assert prior.learn([a, dict(b, **change)]) == {}


def test_all_speaking_or_only_camera_differences_do_not_train():
    assert not prior.learn([dict(r, jaw=.65) for r in line()])
    assert not prior.learn([dict(r, yaw=y) for r, y in zip(line(), (-22., 0., 22.))])
    assert not prior.learn(line(slope=0., offset=.45))


@pytest.mark.parametrize("values", [(.10, .43, .12), (.1, .11, .8), (.1, .2, -.9)])
def test_reversed_or_outlying_session_is_not_a_personal_slope(values):
    rows = [dict(r, values={"cheek": v}) for r, v in zip(line(), values)]
    assert not prior.learn(rows)
    assert not prior.learn(rows+[dict(rows[0], index=i+40) for i in range(20)])


def test_conflicting_burst_and_unstable_leave_one_session_out():
    a, b, c = line()
    assert not prior.learn([a, b, dict(b, index=5, values={"cheek": -.1})])
    # Pair slopes .30, .50, .65. Removing the last session changes the
    # median by 40%, even though no pair differs from the median by 60%.
    assert not prior.learn([dict(a, values={"cheek": .0}), dict(b, values={"cheek": .09}),
                            dict(c, values={"cheek": .35})])


def test_swapped_slopes_change_relative_amplitude_only_with_matching_sign():
    target = row(7, .5, .24)
    high, low, reverse = [prior.learn(line(slope=x)) for x in (.8, .25, -.6)]
    assert high["cheek"]["groups"] == 3
    assert prior.adjust(high, target)["cheek"] > .24 > prior.adjust(low, target)["cheek"]
    assert prior.adjust(reverse, target) == target["values"]
    assert prior.adjust(high, dict(target, smile=.95)) == target["values"]
    assert prior.adjust(high, dict(target, yaw=24.)) == target["values"]
    assert prior.adjust(high, dict(target, jaw=.52)) == target["values"]


def test_separate_camera_ranges_do_not_license_extrapolation():
    rows = [row(i, s, .5*s, yaw=y) for i, (s, y) in enumerate(
        [(.0, -10.), (.25, -10.), (.65, 10.), (.9, 10.)])]
    profile = prior.learn(rows)
    assert profile["cheek"]["pairs"] == 2
    for smile in (.45, .8):
        target = row(8, smile, .08, yaw=-10.)
        assert prior.adjust(profile, target) == target["values"]


@pytest.mark.parametrize("sign", [-1., 1.])
def test_relative_and_absolute_caps(sign):
    rows = [row(0, .2, 0.), row(1, .4, sign*.5), row(2, .6, sign)]
    profile = prior.learn(rows)
    for current in (.001, .25, .999, 1.):
        target = row(8, .55, sign*current)
        changed = prior.adjust(profile, target)["cheek"]
        assert current < abs(changed) or abs(changed) == 1.
        assert .85 <= changed/(sign*current) <= 1.15
        assert abs(changed) <= 1.


def test_order_invariance_json_and_read_only():
    rows = line()
    target = row(6, .5, .18)
    old = deepcopy((rows, target))
    profile = prior.learn(rows)
    restored = json.loads(json.dumps(profile, allow_nan=False))
    for ordering in permutations(rows):
        assert prior.learn(ordering) == restored
    assert prior.adjust(profile, target) == prior.adjust(restored, target)
    assert profile == restored
    assert (rows, target) == old


def edge_row(i, x, y, a="lower", b="malar", **changes):
    values = {f"{region}.{s}": v for region, v in ((a, x), (b, y)) for s in ("R", "L")}
    return row(i, .3, 0., values=values, **changes)


def edge_line(a="lower", b="malar", sign=1.):
    return [edge_row(i, sign*x, sign*(.5*x+.1), a, b)
            for i, x in enumerate((.1, .45, .85))]


@pytest.mark.parametrize("a,b", [("lower", "malar"), ("malar", "buccal"),
                                 ("buccal", "alar"), ("alar", "rise"), ("buccal", "rise")])
@pytest.mark.parametrize("sign", [-1., 1.])
def test_adjacent_response_with_nonzero_intercept_without_smile_contrast(a, b, sign):
    rows = edge_line(a, b, sign)
    target = edge_row(5, sign*.50, sign*.25, a, b)
    target["values"].update({"width.R": .40, "upper.L": .24})
    original = deepcopy((rows, target))
    assert not prior.learn(rows)
    profile = prior.learn_pairs(rows)
    fit = profile[f"{a}>{b}.mean"]
    assert (fit["slope"], fit["intercept"]) == pytest.approx((.5, sign*.1))
    assert fit["groups"] == fit["pairs"] == 3
    restored = json.loads(json.dumps(profile, allow_nan=False))
    assert restored == prior.learn_pairs(reversed(rows))
    out = prior.couple(restored, target)
    for s in ("L", "R"):
        assert out[f"{a}.{s}"] == pytest.approx(sign*.47)
        assert out[f"{b}.{s}"] == pytest.approx(sign*.265)
    assert out["width.R"] == .40 and out["upper.L"] == .24
    assert set(out) == set(target["values"])
    assert (rows, target) == original and profile == restored


@pytest.mark.parametrize("a,b", [("lower", "alar"), ("upper", "malar"),
                                 ("width", "buccal"), ("malar", "rise")])
def test_nonadjacent_lid_or_horizontal_motion_cannot_create_a_link(a, b):
    assert not prior.learn_pairs(edge_line(a, b))


def test_pair_group_exclusion_aliases_and_support():
    a, b, c = edge_line()
    copies = [dict(c, index=i+20, group=" DAY 2 ") for i in range(40)]
    assert not prior.learn_pairs([c, *copies])
    assert not prior.learn_pairs([a, dict(b, group="unknown")])
    assert not prior.learn_pairs([a, dict(b, index=a["index"])])
    profile = prior.learn_pairs([a, b, c])
    assert profile == prior.learn_pairs([*copies, a, b, c])
    assert prior.learn_pairs([a, b, c, *copies], exclude="day 2") == prior.learn_pairs([a, b])
    for changes in (dict(group=" DAY 2 "), dict(group="unknown"), dict(jaw=.60),
                    dict(yaw=-16.), dict(squint=.46), dict(purse=.4)):
        target = edge_row(6, .5, .25, **changes)
        assert prior.couple(profile, target) == target["values"]
    for x, y in ((.95, .27), (.4, .1), (.0, .27), (.4, -.3)):
        target = edge_row(6, x, y)
        assert prior.couple(profile, target) == target["values"]


def test_pair_rejects_speech_angle_mismatch_small_or_conflicting_changes():
    a, b, c = edge_line()
    for other in (dict(c, jaw=.6), dict(c, yaw=23.), dict(c, squint=.31),
                  edge_row(1, .14, .36), edge_row(1, .65, .18), edge_row(1, .7, .03)):
        assert not prior.learn_pairs([a, other])
    assert not prior.learn_pairs([a, b, edge_row(2, .85, .16)])
    # Two internally consistent slopes with incompatible absolute offsets.
    shifted = [edge_row(i+3, x, .5*x+.4, yaw=20.) for i, x in enumerate((.1, .45, .85))]
    assert not prior.learn_pairs([a, b, c, *shifted])


def test_unoriented_gain_preserves_bilateral_ratio_and_requires_both_sides():
    rows = edge_line()
    for r in rows:
        r["values"]["lower.L"] += .05
        r["values"]["lower.R"] -= .05
    flip = lambda r: dict(r, values={k[:-1]+("R" if k[-1]=="L" else "L"): v
                                   for k, v in r["values"].items()})
    profile = prior.learn_pairs(rows)
    assert set(profile) == {"lower>malar.mean"}
    assert prior.learn_pairs([flip(r) for r in rows]) == profile
    target = edge_row(7, .50, .25)
    target["values"].update({"lower.R": .4, "lower.L": .6, "malar.R": .2, "malar.L": .3})
    out = prior.couple(profile, target)
    assert out == pytest.approx({"lower.R": .376, "lower.L": .564,
                                 "malar.R": .212, "malar.L": .318})
    assert prior.couple(profile, flip(target)) == flip(dict(target, values=out))["values"]
    for replacement in (0., -.3, None):
        bad = deepcopy(target)
        if replacement is None:
            del bad["values"]["malar.L"]
        else:
            bad["values"]["malar.L"] = replacement
        assert prior.couple(profile, bad) == bad["values"]
    for r in rows:
        del r["values"]["lower.L"]
    assert not prior.learn_pairs(rows)


def test_known_orientation_allows_distinct_slopes_and_partial_sides():
    rows = edge_line()
    for r in rows:
        r["oriented"] = True
        r["values"]["malar.L"] = .3*r["values"]["lower.L"]
    profile = prior.learn_pairs(rows)
    assert profile["lower>malar.R"]["slope"] == pytest.approx(.5)
    assert profile["lower>malar.L"]["slope"] == pytest.approx(.3)
    target = edge_row(9, .50, .25, oriented=True)
    out = prior.couple(profile, target)
    assert out["malar.L"] < .25 < out["malar.R"]
    del target["values"]["lower.L"]
    partial = prior.couple(profile, target)
    assert partial["malar.R"] == out["malar.R"] and partial["malar.L"] == .25
    assert prior.couple(profile, dict(target, oriented=False)) == target["values"]


def test_two_neighbors_cannot_amplify_or_chain_opposing_corrections():
    rows = edge_line()
    for r in rows:
        for s in ("R", "L"):
            r["values"][f"buccal.{s}"] = r["values"][f"malar.{s}"]
    profile = prior.learn_pairs(rows)
    target = edge_row(8, .50, .25)
    target["values"].update({"buccal.R": .17, "buccal.L": .17})
    out = prior.couple(profile, target)
    assert out["malar.R"] == out["malar.L"] == .25
    assert out["lower.R"] == pytest.approx(.47)
    # The weakest two malar values differ by .175. Their contrast is
    # too small, so the remaining two comparisons share the same pivot.
    assert profile["malar>buccal.mean"]["weight"] == pytest.approx(.10)
    assert out["buccal.L"] == pytest.approx(.178)


def test_pair_ten_percent_limit_and_unit_cap_preserve_shared_gain():
    profile = prior.learn_pairs([edge_row(i, x, x) for i, x in enumerate((.0, .5, 1.))])
    target = edge_row(9, .88, .05)
    out = prior.couple(profile, target)
    assert out["lower.L"] == pytest.approx(.88*.9)
    assert out["malar.R"] == pytest.approx(.05*1.1)
    target["values"].update({"malar.R": .99, "malar.L": .1})
    out = prior.couple(profile, target)
    assert out["malar.R"] == 1.
    assert out["malar.L"] == pytest.approx(.1/.99)
