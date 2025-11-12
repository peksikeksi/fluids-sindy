# Fluids-SINDy

Ovaj repo sadrži eksperimentalnu postavku za analizu Lorenc sistema pomoću Sparsity-Promoting Identification (SINDy) metodologije.

## Struktura projekta

- `figures/` – generisane slike iz Lorenc beležnika.
- `notebooks/` – Jupyter beležnici (`lorenz_sindy.ipynb` i izvršeni artefakti).
- `scripts/lorenz_sindy.py` – skript verzija Lorenc SINDy benchmarka (ekstrakt iz notebook-a).
- `scripts/` – samostalni skriptovi za OKID/ERA identifikaciju linearnih sistema.
  - `okid_lti.py`, `era_from_markov.py` – sintetički LTI pipeline.
  - `lorenz_okid.py` – OKID dataset zasnovan na linearizovanom Lorenc sistemu.
- `docs/era_okid.md` – detaljna metodologija i pretpostavke za OKID/ERA studije.
- `requirements.txt` – minimalni Python zavisnosti za pokretanje eksperimenata.

## Napomena o transparentnosti

Održavanje beleški, skriptova i vizuelizacija je delimično automatizovano uz pomoć AI alata (npr. kod asistenti i generisanje dokumentacije). Sav generisani sadržaj je manuelno pregledan i verifikovan pre uvrštavanja u repozitorijum.

## Okruženje i instalacija

Preporuka je da se koristi postojeće virtualno okruženje (`venv`) u korenu ili da se napravi novo:

```powershell
python -m venv venv
.\venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Glavne biblioteke su `numpy<2`, `scipy`, `matplotlib`, `pandas`, `pysindy<2` i `jupyterlab`.

## Pokretanje eksperimenata

Najbrži način da se reproduciraju rezultati je preko `nbconvert` izvršavanja beležnika:

```powershell
.\venv\python.exe -m jupyter nbconvert ^
  --to notebook --execute notebooks\lorenz_sindy.ipynb ^
  --output lorenz_sindy-executed.ipynb --output-dir notebooks
```

Ili izvršiti skript verziju direktno:

```powershell
python scripts\lorenz_sindy.py
```

## ERA/OKID linijske studije

- `scripts/okid_lti.py` generiše pobuđivanje, simulira poznati LTI sistem sa šumom i procenjuje Markovljeve parametre putem OKID algoritma. Artefakti se čuvaju u `data/okid_markov.npz`.
- `scripts/lorenz_okid.py` linearizuje Lorenc sistem u izabranoj tački trajektorije, diskretizuje ga i procenjuje Markovljeve parametre (`data/lorenz_okid_markov.npz`).
- `scripts/era_from_markov.py` koristi sačuvane Markovljeve parametre za izvođenje Eigensystem Realization Algorithm (ERA), konstruiše redukovani model i upoređuje rekonstruisane impulse sa referentnim.

Pokretanje (iz aktiviranog virtualnog okruženja):

```powershell
.\venv\Scripts\python.exe scripts\okid_lti.py
.\venv\Scripts\python.exe scripts\era_from_markov.py --markov-file data\okid_markov.npz
.\venv\Scripts\python.exe scripts\lorenz_okid.py
.\venv\Scripts\python.exe scripts\era_from_markov.py --markov-file data\lorenz_okid_markov.npz --save-path data\lorenz_era_model.npz
```

Detaljna metodologija i pretpostavke dokumentovane su u `docs/era_okid.md`.

## Rezultati i figure

### SINDy (Lorenc sistem)

- Parametri: `sigma=10`, `rho=28`, `beta=8/3`, simulacija 0–40 s sa korakom 0.01.
- SINDy konfiguracija: polinomijelna biblioteka stepena 3, `STLSQ(threshold=0.1, alpha=1e-5)`, numerička diferencijacija drugog reda.
- Rezime performansi (`scripts/lorenz_sindy.py`):
  - RMSE po kanalima ≈ `[10.90, 12.10, 12.64]`.
  - Relativna $L^2$ greška ≈ `7.43×10^{-1}` (chaotično ponašanje Lorenca otežava dugoročnu predikciju).
- Figure:
  - `figures/lorenz_trajektorija.png`, `lorenz_trajektorija_tacno.png`, `lorenz_trajektorija_sindy.png`, `lorenz_signali.png`.

### OKID/ERA – sintetički LTI oscilator

- Diskretni sistem reda 3 sa blagim prigušenjem (definisan u `scripts/okid_lti.py`).
- Pobuda: PRBS sekvenca dužine 2000 uzoraka; izlaz kontaminiran šumom σ = 0.02.
- Rezultati:
  - OKID relativna RMS greška izlaza: **12.6%**.
  - ERA (prag energije 0.999) → model reda 19, relativna greška Markovljevih parametara: **3.8%**.
  - Prvih šest singularnih vrednosti: `[4.54e-01, 2.33e-01, 3.72e-02, 1.46e-02, 3.82e-03, 3.75e-03]`.
- Figure (`scripts/plot_okid_era.py --label lti`):
  - `figures/lti_izlaz.png` – poređenje izlaza.
  - `figures/lti_markov.png` – norme Markovljevih parametara.
  - `figures/lti_singularne_vrednosti.png` – ERA singularne vrednosti.

### OKID/ERA – linearizovani Lorenc sistem

- Linearizacija oko stanja trajektorije u `t = 12 s`, diskretizovana sa `dt = 0.01` (`scripts/lorenz_okid.py`).
- Pobuda: PRBS na sve tri ulazne ose (`B = I`), posmatranje celog stanja (`C = I`), šum σ = 0.01.
- Rezultati:
  - Kontinuirani Jakobijan norma: `||A_c||_2 ≈ 17.0`, diskretne svojstvene vrednosti: `{0.882, 0.992 ± 0.064i}`.
  - OKID relativna RMS greška izlaza: **49.0%** (lokalna linearna aproksimacija).
  - ERA (prag energije 0.999) → model reda 60, relativna greška Markovljevih parametara: **10.3%**.
  - Prvih šest singularnih vrednosti: `[3.61e+01, 2.58e+01, 5.21e+00, 1.32e+00, 1.01e+00, 9.45e-01]`.
- Figure (`scripts/plot_okid_era.py --label lorenz_linearizacija`):
  - `figures/lorenz_linearizacija_izlaz.png`
  - `figures/lorenz_linearizacija_markov.png`
  - `figures/lorenz_linearizacija_singularne_vrednosti.png`

## Napomene i naredni koraci

1. Dalje ispitati uticaj odabira biblioteke termina i pragova na preciznost Lorenc identifikacije.
2. Eksperimentisati sa ručnim odabirom reda ERA modeli (posebno za Lorenc linearizaciju) i kraćim prozorima linearizacije radi smanjenja greške.
3. Razmotriti dodatne dataset-e ili poboljšanje SINDy inicijalizacije radi smanjenja dugoročne greške.



