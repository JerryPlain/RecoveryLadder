"""An episode depends on its own name alone, and its perturbation stays within the paper's ranges and fills them."""
import numpy as np
import pytest

from recoveryladder import episodes, perturb

OBJECTS = ["plate_1", "akita_black_bowl_1", "cream_cheese_1", "wine_bottle_1"]


def test_a_seed_depends_on_the_episode_alone():
    mine = episodes.seed(0, "val", 7, "perturbation")
    assert mine == episodes.seed(0, "val", 7, "perturbation")
    others = {episodes.seed(0, "val", 8, "perturbation"), episodes.seed(0, "test", 7, "perturbation"),
              episodes.seed(1, "val", 7, "perturbation"), episodes.seed(0, "val", 7, "noise")}
    assert mine not in others and len(others) == 4


def test_the_start_states_are_drawn_at_random():
    starts = [episodes.start_state(0, "val", i) for i in range(300)]
    assert set(starts) <= set(range(episodes.START_STATES)) and len(set(starts)) > 40
    assert starts != [i % episodes.START_STATES for i in range(300)]
    assert starts != [episodes.start_state(0, "test", i) for i in range(300)]


def test_the_splits_of_the_swapped_scenes_do_not_overlap():
    train, val, test = (set(episodes.SWAP_SEEDS[s]) for s in ("train", "val", "test"))
    assert not (train & val or train & test or val & test) and set(episodes.SWAP_SEEDS["dev"]) == train | val


def test_the_perturbation_fills_its_ranges():
    chi, upsilon = perturb.MAGNITUDES[0]
    assert perturb.sample(123, chi, upsilon, OBJECTS) == perturb.sample(123, chi, upsilon, sorted(OBJECTS, reverse=True))
    draws = [perturb.sample(s, chi, upsilon, OBJECTS) for s in range(2000)]
    for joint, factor in perturb.ARM:
        x = np.array([arm[joint] for arm, _ in draws])
        assert 0.98 * factor * chi < np.abs(x).max() <= factor * chi and abs(x.mean()) < 0.05 * factor * chi
    xy = np.array([objects[name] for _, objects in draws for name in OBJECTS])
    assert 0.98 * upsilon < np.abs(xy).max() <= upsilon


def test_a_rejected_draw_is_repeated_for_the_objects_only():
    chi, upsilon = perturb.MAGNITUDES[0]
    (arm, objects), (arm_again, others) = (perturb.sample(7, chi, upsilon, OBJECTS, rejected=k) for k in (0, 1))
    assert arm == arm_again and objects != others


def test_only_new_or_deeper_interpenetration_counts():
    before = {("bowl", "plate"): 0.0005, ("bowl", "table"): 0.0001}
    assert perturb.new_overlap(before, before) == perturb.new_overlap(before, {}) == 0.0
    assert perturb.new_overlap(before, {("bowl", "plate"): 0.0035}) == pytest.approx(0.003)
    assert perturb.new_overlap(before, {**before, ("bottle", "bowl"): 0.002}) == pytest.approx(0.002)
