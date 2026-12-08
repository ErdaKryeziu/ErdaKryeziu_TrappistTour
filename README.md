# Trappist Tour

Projekt për lëndën "Dizajni dhe Analiza e Algoritmeve", bazuar në sfidën
SpOC: Trappist Tour të Agjencisë Evropiane të Hapësirës (ESA).

## Problemi

Një sondë hapësinore niset nga një largësi prej 10 AU rreth yllit TRAPPIST-1
dhe duhet t'i vizitojë të shtatë planetët e sistemit (b, c, d, e, f, g, h),
secilin saktësisht një herë. Rendi i vizitës është i lirë.

Në çdo planet sonda mund të bëjë një flyby (asistencë gravitacionale, pa kosto
karburanti). Në çdo kalim ndërmjet dy planetëve lejohet maksimumi një manovër
në hapësirë të thellë (DSM), që harxhon karburant.

Kufizimi: sonda nuk guxon të afrohet te ylli më pak se 834840 km.

## Objektivat

Problemi është multi-objektiv, me dy objektiva që bien ndesh:

1. Minimizimi i ΔV (karburantit të harxhuar).
2. Minimizimi i kohës totale të misionit (T).

Zgjidhja nuk është një rrugë e vetme, por një bashkësi zgjidhjesh që përafron
Pareto frontin. Cilësia matet me hypervolume, ku llogariten vetëm zgjidhjet
me ΔV < 2500 m/s dhe T < 4000 ditë.

## Vektori i vendimit (34 dimensione)

| Pjesa | Dimensione | Kuptimi |
|---|---|---|
| u, v, T0 | 3 | këndi i hyrjes në sistem dhe kohëzgjatja e legut të parë |
| 6 blloqe [beta, rp/rP, eta, T] | 24 | për secilin planet: flyby (beta, rp/rP), koha e DSM (eta) dhe kohëzgjatja e legut (T) |
| sekuenca s0..s6 | 7 | permutacion i numrave 0..6: rendi i vizitës së planetëve |

Kufizimet:

- eq: sekuenca duhet të jetë permutacion (eq = 0).
- ineq: sonda nuk guxon të afrohet shumë te ylli (ineq <= 0).

Një zgjidhje është e vlefshme (feasible) vetëm nëse të dyja plotësohen.

## Qasja

1. Baseline: random search.
2. NSGA-II, MOEA/D dhe NSPSO (pygmo), me random keys për sekuencën, penalizim
   për kufizimin e yllit dhe nisje të ngrohtë nga zgjidhja shembull e ESA-s.
3. CMA-ES me ε-kufizim për të përmirësuar frontin e kombinuar.
4. Zgjedhja e 100 zgjidhjeve finale me programim dinamik (kufiri i ESA-s).
5. Krahasim me hypervolume, renditje në leaderboard-in e SpOC 2022 dhe
   analizë e kompleksitetit.

## Struktura e repo-s

- src/ : kodi burimor (UDP zyrtare dhe funksionet ndihmëse)
- scripts/ : skriptat për mjedisin dhe eksperimentet
- notebooks/ : notebook-ët e Kaggle-it
- results/ : rezultatet e eksperimenteve
- report/ : raporti final

## Si ekzekutohet

Kodi zyrtar i problemit (src/trappist_udp.py) kërkon pykep 2.6, që nuk ka
paketë në PyPI. Prandaj përdoret një mjedis conda, i përshkruar te
environment.yml (Python 3.10, pykep 2.6, pygmo).

Në Kaggle (Internet = On):

    git clone https://github.com/ErdaKryeziu/ErdaKryeziu_TrappistTour.git
    cd ErdaKryeziu_TrappistTour
    bash scripts/setup_kaggle.sh
    MAMBA_ROOT_PREFIX=/kaggle/temp/mroot /kaggle/temp/mm/bin/micromamba run -n old python scripts/smoke_test.py
    MAMBA_ROOT_PREFIX=/kaggle/temp/mroot /kaggle/temp/mm/bin/micromamba run -n old python scripts/day2_sampling.py 1000

Eksperimentet (shembuj; secili argument shpjegohet në krye të skriptës):

    R="MAMBA_ROOT_PREFIX=/kaggle/temp/mroot /kaggle/temp/mm/bin/micromamba run -n old python"
    $R scripts/day3_nsga2.py 100000000 100 1 7 warm      # NSGA-II, 7 orë
    $R scripts/run_moo.py moead warm 1 36200000 7.5      # MOEA/D (ose nspso)
    $R scripts/eps_cmaes.py 0 4 1 6                      # CMA-ES, punëtori 0 nga 4
    python scripts/combine_fronts.py                     # fronti final (vetëm numpy)

Rezultati i pritur i smoke test-it për vektorin shembull (udp.example()):
ΔV = 2378.992 m/s dhe T = 3469.83 ditë.

## Rezultatet

### Baseline i rastësishëm (1000 zgjidhje, seed = 42)

Skripta: scripts/day2_sampling.py. Sekuenca gjenerohet si permutacion i
rastësishëm, ndërsa 27 numrat e tjerë uniformisht brenda kufijve.

- Të 1000 vlerësimet përfunduan pa gabime (0 death penalty, 0 përjashtime).
- 46 nga 1000 zgjidhje janë të vlefshme (të tjerat e shkelin largësinë nga ylli).
- Asnjë zgjidhje nuk bie brenda kutisë ΔV < 2500 m/s dhe T < 4000 ditë,
  pra hypervolume i random search është 0.
- ΔV mediana është 852857 m/s, ndërsa ΔV më e vogël midis të vlefshmeve
  është 18196 m/s (T = 8854 ditë).
- Koha totale T: min 2708, mediana 7037, max 11449 ditë.
- Përfundim: random search nuk e gjen zonën e mirë të hapësirës së kërkimit
  (zgjidhja shembull e ESA-s ka ΔV = 2379 m/s), prandaj duhen algoritme të
  mençur. Ky rezultat shërben si pikë krahasimi.

### Ekzekutimet e gjata (~36.2 milion vlerësime, warm start, 3 seed-e)

| Algoritmi | Seed 1 | Seed 2 | Seed 3 | Mesatarja ± devijimi |
|---|---|---|---|---|
| NSGA-II | 2 116 564 | 2 539 844 | 3 103 829 | 2 586 746 ± 495 301 |
| MOEA/D | 1 945 223 | 1 988 164 | 1 119 249 | 1 684 212 ± 489 743 |
| NSPSO | 64 155 | – | – | 64 155 |

NSGA-II pa warm start (seed 1): HV 9 808.

### Rezultati final

CMA-ES me ε-kufizim (4 procese × 6 orë) e përmirësoi frontin e kombinuar.
Fronti final me 100 zgjidhje (`results/final_front_100.csv`):

- **HV = 3 683 519**, që do të renditej **i 10-ti nga 20** në SpOC 2022
  (vendi 1: 5 870 437; vendi 10: 3 440 254; vendi 9: 4 161 633).
- ΔV minimale: 277 m/s; T minimale: 2 040 ditë.
- Një raund i dytë i CMA-ES (seed 2, 4 × 6 orë) e rriti HV-në vetëm deri në
  3 710 700 (+0.7%) për procesin më të mirë, pra metoda ka konvergjuar.

![Krahasimi final](results/final_comparison.png)

Detajet: `results/final_summary.csv`.

## Raporti

- [report/Raporti_TrappistTour_ErdaKryeziu.pdf](report/Raporti_TrappistTour_ErdaKryeziu.pdf)
- [report/Raporti_TrappistTour_ErdaKryeziu.docx](report/Raporti_TrappistTour_ErdaKryeziu.docx)

Ekzekutimet në Kaggle: `notebooks/02_kaggle_eksperimentet.ipynb`.
