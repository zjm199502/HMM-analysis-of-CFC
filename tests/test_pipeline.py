import numpy as np
import pandas as pd
import pytest

from hmm_cfc.cli import main
from hmm_cfc.io import load_motion_index, random_groups
from hmm_cfc.metrics import animal_metrics, compare_groups, empirical_transitions
from hmm_cfc.model import ModelConfig, choose_k, select_n_states
from hmm_cfc.pipeline import AnalysisConfig, export_results, run_analysis
from hmm_cfc.preprocess import PreprocessConfig, bin_motion, make_sequences

FAST = dict(n_restarts=3, n_jobs=1, k_max=5)


def synthetic_motion(n_animals=8, seconds=240, fps=30, seed=0):
    """Frame-level motion index generated from a known 3-state process
    (freezing: zeros, low: ~Poisson(15), high: ~Poisson(200)), 1 s state blocks."""
    rng = np.random.default_rng(seed)
    T = np.array([[0.90, 0.08, 0.02], [0.15, 0.70, 0.15], [0.05, 0.20, 0.75]])
    rates = [0.0, 15.0, 200.0]
    cols, truth = {}, {}
    for a in range(n_animals):
        s = [rng.integers(3)]
        for _ in range(seconds - 1):
            s.append(rng.choice(3, p=T[s[-1]]))
        s = np.array(s)
        frames = np.repeat(s, fps)
        x = np.where(frames == 0, (rng.random(frames.size) < 0.05) * rng.integers(1, 4, frames.size),
                     rng.poisson(np.take(rates, frames)))
        cols[f"M{a + 1}"] = x
        truth[f"M{a + 1}"] = s
    return pd.DataFrame(cols).astype(float), truth


def test_load_without_header(tmp_path):
    df, _ = synthetic_motion(3, 10)
    f = tmp_path / "noheader.xlsx"
    df.to_excel(f, header=False, index=False)
    out = load_motion_index(f)
    assert list(out.columns) == ["Mouse_01", "Mouse_02", "Mouse_03"]
    assert out.shape == df.shape


def test_load_with_header_csv(tmp_path):
    df, _ = synthetic_motion(3, 10)
    f = tmp_path / "header.csv"
    df.to_csv(f, index=False)
    out = load_motion_index(f)
    assert list(out.columns) == ["M1", "M2", "M3"]
    np.testing.assert_allclose(out.to_numpy(), df.to_numpy())


def test_binning_shape():
    df, _ = synthetic_motion(2, 20)
    b = bin_motion(df, PreprocessConfig(bin_s=2.0, dequantize=False))
    assert b.shape == (10, 2)
    assert b.index[1] == 2.0


def test_random_groups_balanced():
    g = random_groups([f"m{i}" for i in range(19)], 2, seed=1)
    counts = pd.Series(g).value_counts()
    assert sorted(counts.tolist()) == [9, 10]
    assert g == random_groups([f"m{i}" for i in range(19)], 2, seed=1)


def test_choose_k_rules():
    t = pd.DataFrame({"BIC": [100, 50, 41, 40, 42], "AIC": [100, 50, 41, 39, 38]},
                     index=[2, 3, 4, 5, 6])
    assert choose_k(t, "bic") == 5
    assert choose_k(t, "aic") == 6
    assert choose_k(t, "bic_elbow", 0.05) == 4  # within 3 of min (5% of span 60)


def test_recovers_three_states():
    df, truth = synthetic_motion()
    _, _, X, L, animals = make_sequences(df, PreprocessConfig())
    sel = select_n_states(X, L, ModelConfig(criterion="bic", **FAST))
    assert sel.best.n_states == 3
    res = run_analysis(df, AnalysisConfig(model=ModelConfig(**FAST), fixed_k=None))
    assert res.n_states == 3
    acc = np.mean([np.mean(res.paths[a] == truth[a]) for a in animals])
    assert acc > 0.9
    assert res.names[0] == "Freezing"


def test_metrics_simple():
    paths = {"a": np.array([0, 0, 1, 1, 1, 0]), "b": np.array([1, 1, 1, 1, 0, 0])}
    m = animal_metrics(paths, 2, ["Freezing", "Active"], bin_s=1.0)
    assert m.loc["a", "occupancy_Freezing"] == pytest.approx(0.5)
    assert m.loc["a", "mean_dwell_s_Freezing"] == pytest.approx(1.5)
    assert m.loc["a", "n_bouts_Active"] == 1
    T = empirical_transitions(paths, 2)
    np.testing.assert_allclose(T.sum(1), 1)


def test_compare_groups_detects_difference():
    rng = np.random.default_rng(0)
    m = pd.DataFrame({"occupancy_Freezing": np.r_[rng.normal(0.2, 0.03, 8), rng.normal(0.6, 0.03, 8)]},
                     index=[f"m{i}" for i in range(16)])
    groups = {f"m{i}": ("ctrl" if i < 8 else "shock") for i in range(16)}
    out = compare_groups(m, groups)
    assert out.loc["occupancy_Freezing", "p"] < 0.01


def test_cli_end_to_end(tmp_path):
    df, _ = synthetic_motion(6, 120)
    f = tmp_path / "data.xlsx"
    df.to_excel(f, header=False, index=False)
    out = tmp_path / "res"
    rc = main(["analyze", str(f), "-o", str(out), "--random-groups", "2", "--auto-k",
               "--kmax", "4", "--restarts", "2"])
    assert rc == 0
    sheets = pd.read_excel(out / "hmm_results.xlsx", sheet_name=None)
    for s in ["States", "Per-animal metrics", "Group comparison", "Model selection"]:
        assert s in sheets
    assert (out / "figures" / "state_raster.png").exists()
    assert (out / "parameters.json").exists()


def test_default_is_four_states():
    df, _ = synthetic_motion(4, 60)
    res = run_analysis(df, AnalysisConfig(model=ModelConfig(n_restarts=2, n_jobs=1)))
    assert res.n_states == 4 and res.selection is None
    assert res.names == ["Freezing", "Low activity", "Moderate activity", "High activity"]


def test_embedding_pca_and_animals():
    from hmm_cfc import embedding
    from hmm_cfc.pipeline import AnalysisConfig, run_analysis
    from hmm_cfc.model import ModelConfig
    df, _ = synthetic_motion(6, 120)
    res = run_analysis(df, AnalysisConfig(model=ModelConfig(n_restarts=2)))
    emb = embedding.embed_bins(res, "PCA", context_s=5)
    assert emb.coords.shape == (sum(res.lengths), 2)
    assert set(emb.labels) <= set(res.names) and 0 < sum(emb.explained) <= 1
    small = embedding.embed_bins(res, "PCA", max_points=100)
    assert len(small.labels) == 100 and small.n_total == sum(res.lengths)
    a = embedding.embed_animals(res.metrics, {k: "A" for k in res.animals[:3]})
    assert a.coords.shape == (6, 2) and a.labels.count("A") == 3
    b = embedding.relabel(a, ["x"] * 6)
    assert b.label_order == ["x"] and (b.coords == a.coords).all()
    from hmm_cfc import plots
    plots.plot_embedding(emb, "t", state_palette=True)
    plots.plot_embedding(a)
