"""Print a compact Markdown summary of sedfit_results.csv (and sedfit_injection.csv if present)."""
import os, sys
import numpy as np
import pandas as pd

fn = sys.argv[1] if len(sys.argv) > 1 else 'data/vet/sedfit_results.csv'
d = pd.read_csv(fn)


def lim(x):
    return '>15' if not np.isfinite(x) else ('<=1' if x <= 1.0 else f'{x:.1f}')


print('### Single-giant fits (np = no A_V prior, dp = Bayestar19 prior)\n')
print('| source_id | name | floor | Teff np/dp | R np/dp | L np/dp | A_V np/dp | A_V map (1-sided?) | chi2/dof np, err scale | W3/W4 excess (sig) |')
print('|---|---|---|---|---|---|---|---|---|---|')
for _, r in d.iterrows():
    print(f"| {r.source_id} | {r['name'] if isinstance(r['name'], str) else ''} | {r.m2_floor_given} | {r.np_teff}±{r.np_teff_err} / {r.dp_teff}±{r.dp_teff_err} | "
          f"{r.np_radius} / {r.dp_radius} | {r.np_lum} / {r.dp_lum} | {r.np_av}±{r.np_av_err} / {r.dp_av}±{r.dp_av_err} | "
          f"{r.dust_av}±{r.dust_av_sig} ({'yes' if r.dust_prior_one_sided else 'no'}) | {r.np_chi2_A}/{r.np_dof}, {r.np_err_scale} | "
          f"{r.get('ir_excess_W3_sig', np.nan)} / {r.get('ir_excess_W4_sig', np.nan)} |")

for fam, lab in (('single', 'one MS companion'), ('pair', 'equal MS pair (total mass)')):
    print(f'\n### Mass limits, {lab}: Msun excluded above, 2σ / 3σ  [companion G-light fraction at the 3σ limit]\n')
    print('| source_id | floor | ZAMS np | ZAMS dp | mid-MS np | mid-MS dp | ZAMS dp+U_RGO | verdict (ZAMS, both variants) | verdict (mid-MS) |')
    print('|---|---|---|---|---|---|---|---|---|')
    for _, r in d.iterrows():
        cells = []
        for ph in ('zams', 'iams'):
            for v in ('np', 'dp'):
                k = f'{v}_{fam}_{ph}_'
                gf = r[k + 'gfrac3s']
                cells.append(f"{lim(r[k + 'lim2s'])} / {lim(r[k + 'lim3s'])}" + (f" [{gf:.3f}]" if np.isfinite(gf) else ''))
        ku = f'dpU_{fam}_zams_'
        u = f"{lim(r[ku + 'lim2s'])} / {lim(r[ku + 'lim3s'])}" if ku + 'lim2s' in r and pd.notna(r[ku + 'lim2s']) else 'n/a'
        print(f"| {r.source_id} | {r.m2_floor_given} | " + ' | '.join(cells) + f" | {u} | {r[f'verdict_{fam}_zams']} | {r[f'verdict_{fam}_iams']} |")

inj = os.path.join(os.path.dirname(fn), 'sedfit_injection.csv')
if os.path.exists(inj):
    j = pd.read_csv(inj)
    print('\n### Injection test\n')
    if 'source_id' not in j:
        j['source_id'] = d.source_id.iloc[0]
    print('| source_id | variant | injected M2 | G-light frac | N | median dchi2(A - best) | frac A rejected (>9) | median best M2 | frac injected M2 excluded at 2σ | median 3σ limit |')
    print('|---|---|---|---|---|---|---|---|---|---|')
    for (sid, v, m), g in j.groupby(['source_id', 'variant', 'm_inj']):
        l3 = g.lim3s.replace(np.inf, 99)
        exc = f"{(g.dchi2_at_inj > 4).mean():.2f}" if m > 0 else 'n/a'
        print(f"| {sid} | {v} | {m} | {g.gfrac_inj.iloc[0]:.3f} | {len(g)} | {g.dchi2_A.median():.2f} | {(g.dchi2_A > 9).mean():.2f} | {g.best_m2.median()} | {exc} | {lim(l3.median()) if l3.median() < 99 else '>15'} |")
