"""Dashboard file boundaries. All malformed inputs are confined to temporary studies."""

import os

import pandas as pd
import pytest

from dashboard import data

TRIAL = "RBDS003runT25"
FORCE = "time,raw_n,force_n,bw\n"
STEPS = "strike,toe_off,gct_ms,flight_ms,step_ms,stride_ms,peak_n,impulse_ns,side\n"
TRIALS = (
    "trial,participant,speed,split,contacts,cadence,mean_gct_ms,peak_n,"
    "asymmetry_pct,threshold_n,baseline_n,sync_r,clock_format,"
    "interpolated_landmark_frames,duration_s\n"
)
ROW = "RBDS003runT25,3,2.5,test,1,165,250,1220,,20,0,0.99,rounded,0,30\n"
EVENTS = (
    "trial,participant,speed,method,status,ref_strike,ref_toe_off,pred_strike,"
    "pred_toe_off,ref_gct_ms,pred_gct_ms,strike_error_ms,toe_off_error_ms,gct_error_ms\n"
)


@pytest.fixture
def study(tmp_path):
    results = tmp_path / "results"
    results.mkdir()
    study = data.Study(tmp_path, results, tmp_path / "processed")
    study.trial_dir(TRIAL).mkdir(parents=True)
    return study


def test_cache_tracks_contents_and_never_shares_caller_mutations(study):
    file = study.trial_dir(TRIAL) / "force.csv"
    file.write_text(FORCE + "0,10,10,0.1\n")
    stamp = file.stat()
    frame = study.signal(TRIAL, "force")
    frame.loc[0, "force_n"] = 123
    assert study.signal(TRIAL, "force").force_n.tolist() == [10]
    file.write_text(FORCE + "0,11,11,0.1\n")
    os.utime(file, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    assert study.signal(TRIAL, "force").force_n.tolist() == [11]
    file.unlink()
    assert study.signal(TRIAL, "force").empty


@pytest.mark.parametrize(
    "content",
    [
        b"",
        b"time,raw_n,force_n,bw\n0,12,broken,0.01",
        b"time,raw_n,force_n,bw\n0,12,inf,0.01",
        b"time,raw_n,force_n,bw\n0,12,,0.01",
        b"time,raw_n,force_n,bw\n0,12,12",
        b"time,raw_n,force_n,bw\n0,12,12,0.01,2",
        b"time,raw_n,force_n,bw\n0,12,12,0.01\n0,12,12,0.01",
        b"time,raw_n,force_n,bw\n1,12,12,0.01\n0,12,12,0.01",
        b'time,raw_n,force_n,bw\n0,12,"12,0.01',
        b"time,raw_n,force_n,bw\n0,12,12\x00,0.01",
        b"time,raw_n,force_n,bw\n0,12,\xff,0.01",
        b"time,raw_n,force_n,bw,bw\n0,12,12,0.01,0.02",
        b"time,force_n\n0,12",
    ],
)
def test_malformed_recording_has_local_diagnostic_and_recovers(study, content):
    path = study.trial_dir(TRIAL) / "force.csv"
    path.write_bytes(content)
    with pytest.raises(data.StudyDataError) as caught:
        study.signal(TRIAL, "force")
    assert caught.value.path == path
    assert "force.csv" in str(caught.value)
    assert TRIAL in str(caught.value)
    assert path.read_bytes() == content
    path.write_text(FORCE + "0,0,0,0\n")
    assert study.signal(TRIAL, "force").force_n.tolist() == [0]


def test_unavailable_steps_and_neighbor_measurements_remain_distinct(study):
    file = study.trial_dir(TRIAL) / "steps.csv"
    assert study.signal(TRIAL, "steps").empty
    file.write_text(STEPS)
    assert "strike" in study.signal(TRIAL, "steps").columns
    file.write_text(STEPS + "0.1,0.35,250,,,,1250,90,?\n")
    row = study.signal(TRIAL, "steps").iloc[0]
    assert pd.isna(row.flight_ms)
    assert pd.isna(row.stride_ms)
    assert row.gct_ms == 250
    file.write_text(STEPS + "0.35,0.1,250,,,,1250,90,L\n")
    with pytest.raises(ValueError, match="steps.csv"):
        study.signal(TRIAL, "steps")


@pytest.mark.parametrize(
    "rows",
    [
        ROW + ROW,
        ROW.replace(",3,", ",4,"),
        ROW.replace("2.5", "3.5"),
        ROW.replace(TRIAL, "../elsewhere"),
        ROW.replace("165", "bad"),
        ROW.replace("test", "1"),
        ROW.replace("test", "unknown"),
    ],
)
def test_invalid_manifest_cannot_route_to_another_recording(study, rows):
    (study.results / "trials.csv").write_text(TRIALS + rows)
    with pytest.raises(ValueError, match="trials.csv"):
        study.table("trials")


def test_long_participant_alias_and_unavailable_cadence_survive(study):
    alias = "runner-" + "a" * 120
    row = ROW.replace(",3,", f",{alias},").replace("165", "")
    (study.results / "trials.csv").write_text(TRIALS + row)
    trial = study.table("trials").iloc[0]
    assert trial.participant == alias
    assert trial.trial == TRIAL
    assert pd.isna(trial.cadence)


def test_unpaired_events_do_not_supply_zero_or_incomplete_matched_measurements(study):
    file = study.results / "events.csv"
    missed = "RBDS003runT25,3,2.5,network,missed,0.1,0.35,,,250,,,,\n"
    extra = "RBDS003runT25,3,2.5,rules,false,,,0.2,0.45,,250,,,\n"
    file.write_text(EVENTS + missed + extra)
    events = study.table("events")
    assert events.pred_gct_ms.isna().tolist() == [True, False]
    assert events.ref_gct_ms.isna().tolist() == [False, True]
    file.write_text(EVENTS + missed.replace("missed", "matched"))
    with pytest.raises(ValueError, match="events.csv"):
        study.table("events")


def test_single_false_detection_has_a_text_status(study):
    row = "RBDS003runT25,3,2.5,network,false,,,0.1,0.35,,250,,,\n"
    (study.results / "events.csv").write_text(EVENTS + row)
    assert study.table("events").status.tolist() == ["false"]


def test_duplicate_method_match_cannot_replace_an_event_in_the_inspector(study):
    row = "RBDS003runT25,3,2.5,network,matched,0.1,0.35,0.1,0.35,250,250,0,0,0\n"
    (study.results / "events.csv").write_text(EVENTS + row + row)
    with pytest.raises(data.StudyDataError, match="events.csv"):
        study.table("events")


def test_unrecognized_method_cannot_silently_disappear_from_charts(study):
    row = "RBDS003runT25,3,2.5,typo,matched,0.1,0.35,0.1,0.35,250,250,0,0,0\n"
    (study.results / "events.csv").write_text(EVENTS + row)
    with pytest.raises(data.StudyDataError, match="events.csv"):
        study.table("events")


def test_invalid_model_state_is_not_rendered_as_a_contact(study):
    path = study.trial_dir(TRIAL) / "movement.csv"
    columns = (
        "time,L_heel_height,L_toe_height,L_knee_angle,L_ankle_vy,L_foot_ay,"
        "R_heel_height,R_toe_height,R_knee_angle,R_ankle_vy,R_foot_ay,"
        "reference,network,position,rules,probability,scored\n"
    )
    for suffix in ("2,0,1,0.8,True", "1,0,1,2.0,True", "1,0,1,0.8,unknown"):
        path.write_text(columns + "0,0,0,150,1,2,0,0,140,3,4,1," + suffix)
        with pytest.raises(data.StudyDataError, match="movement.csv"):
            study.signal(TRIAL, "movement")


def test_undefined_timing_and_precision_survive_when_no_predictions_exist(study):
    path = study.results / "summary.csv"
    path.write_text(
        "method,matched,missed,false,f1,strike_mae_ms,toe_off_mae_ms,gct_mae_ms,"
        "gct_rmse_ms,cadence_mae,precision,recall,tn,fp,fn,tp\n"
        "network,0,5,0,0,,,,,6,,0,10,0,5,0\n"
    )
    result = study.table("summary").iloc[0]
    assert pd.isna(result.gct_mae_ms)
    assert pd.isna(result.precision)
    assert result.f1 == 0


@pytest.mark.parametrize("invalid", ["", "[1,2]", "{", '{"paths": {}}'])
def test_configuration_failure_names_the_bad_file(tmp_path, invalid):
    path = tmp_path / "configs/study.json"
    path.parent.mkdir()
    path.write_text(invalid)
    with pytest.raises(ValueError, match="study.json"):
        data.Study.load(tmp_path)


@pytest.mark.parametrize(
    "invalid",
    ['{"architecture": "bad"}', '{"config": {"match": []}}', '{"force_hz": NaN}'],
)
def test_absent_run_metadata_is_distinct_from_invalid_metadata(study, invalid):
    assert study.run == {}
    (study.results / "run.json").write_text(invalid)
    with pytest.raises(ValueError, match="run.json"):
        _ = study.run


def test_optional_video_metadata_does_not_hide_invalid_settings(tmp_path):
    file = tmp_path / "quality.json"
    assert data.read_json(file, optional=True) == {}
    file.write_text('{"settings": {"assumed_leg_m": "unknown"}}')
    with pytest.raises(data.StudyDataError, match="quality.json"):
        data.read_json(file, optional=True)
