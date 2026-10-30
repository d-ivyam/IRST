from stress_tests import BASE, SWEEPS, setting_key, settings


def test_settings_change_one_factor_at_a_time_and_share_the_baseline():
    all_settings = settings()
    assert all_settings[0] == BASE
    assert len(all_settings) == 1 + sum(len(v) - 1 for v in SWEEPS.values())   # 12
    assert len({setting_key(s) for s in all_settings}) == len(all_settings)
    for s in all_settings[1:]:
        assert sum(s[k] != BASE[k] for k in BASE) == 1
