"""POST HOC (v13): analysis of results/seeds_v13_units.csv (script 56).
Estimand: real-data skill minus the MEAN skill of surrogate-trained models over surrogate realisations, per test school.
Uncertainty: room-days of the test school are resampled with replacement and, in the same resample, the S surrogate seeds
are resampled with replacement and their mean recomputed (for the GRU the real-data training seeds are resampled too).
Also reported: the between-seed standard deviation of the contrast on the full test sample, the interval with the test
sample fixed (seed uncertainty only), the interval with seeds fixed (test-sample uncertainty only), and the contrast
computed from the first 2, 5, 10 and 20 seeds.
Outputs: results/seeds_v13_summary.csv, results/seeds_v13.txt"""
import numpy as np, pandas as pd
rng = np.random.default_rng(13); B = 2000
U = pd.read_csv("../results/seeds_v13_units.csv", dtype={"day": str}); U["school"] = U.room.str[:2]; U["unit"] = U.room + "_" + U.day
q = lambda v: np.round(np.percentile(v, [2.5, 97.5]), 3)
rows = []
for (h, model, school), g in U.groupby(["h", "model", "school"]):
    units = np.sort(g.unit.unique()); nu = len(units)
    def mat(w):
        d = g[g.world == w].pivot_table(index="seed", columns="unit", values="se", aggfunc="sum").reindex(columns=units); return d.values
    se0 = g[(g.world == "real")].drop_duplicates("unit").set_index("unit").se0.reindex(units).values
    R = mat("real")
    for w in ("phase", "iaaft"):
        Sg = mat(w); S = len(Sg); nr = len(R)
        sk = lambda M, iu: 1 - M[:, iu].sum(1) / se0[iu].sum()                       # skill per seed on a set of units
        al = np.arange(nu); per_seed = sk(R, al).mean() - sk(Sg, al); point = per_seed.mean()
        both, seeds_only, units_only = [], [], []
        for _ in range(B):
            iu = rng.integers(0, nu, nu); js = rng.integers(0, S, S); jr = rng.integers(0, nr, nr)
            both.append(sk(R[jr], iu).mean() - sk(Sg[js], iu).mean()); seeds_only.append(sk(R[jr], al).mean() - sk(Sg[js], al).mean()); units_only.append(sk(R, iu).mean() - sk(Sg, iu).mean())
        row = dict(minutes=h * 5, model=model, test=school, surrogate=w, seeds=S, real_seeds=nr, room_days=nu, skill_real=sk(R, al).mean(), skill_surrogate=sk(Sg, al).mean(),
                   contrast=point, lo=q(both)[0], hi=q(both)[1], sd_between_seeds=per_seed.std(ddof=1), seeds_lo=q(seeds_only)[0], seeds_hi=q(seeds_only)[1], units_lo=q(units_only)[0], units_hi=q(units_only)[1])
        for n in (2, 5, 10, 20):
            if S >= n: row[f"first{n}"] = sk(R, al).mean() - sk(Sg[:n], al).mean()
        rows.append(row)
T = pd.DataFrame(rows); T.to_csv("../results/seeds_v13_summary.csv", index=False)
pd.set_option("display.width", 320, "display.max_columns", 40, "display.max_rows", 200)
with open("../results/seeds_v13.txt", "w", encoding="utf-8") as f:
    s = T.round(3).to_string(index=False); print(s); f.write(s + "\n")
    r = T[T.model == "ridge"]; m = f"\nridge, phase surrogates: max |contrast| over horizons and schools = {r[r.surrogate == 'phase'].contrast.abs().max():.3f}; IAAFT: {r[r.surrogate == 'iaaft'].contrast.abs().max():.3f}"
    print(m); f.write(m + "\n")
