# ERA i OKID – metodologija i pretpostavke

## Cilj

Proširenje SINDy studije linearnim identifikacionim metodama:

- **OKID (Observer/Kalman Filter Identification)** za procenu Markovljevih parametara iz ulazno-izlaznih podataka.
- **ERA (Eigensystem Realization Algorithm)** za dobijanje redukovanog linearno vremenski nepromenljivog (LTI) modela iz procenjenih Markovljevih parametara.

## Dataseti

1. **Sintetički LTI oscilator**  
   - Diskretizovani trodimenzionalni sistem sa slabim prigušenjem.  
   - Pobuda: PRBS signal (pseudo-random binary sequence) sa dodatim kratkim periodima nulte pobude radi šireg spektra.  
   - Šum: aditivni Gaussov šum na izlazu (σ = 0.02).  
   - Implementacija: `scripts/okid_lti.py`.

2. **Linearizovani Lorenc sistem**  
   - Jakobijan računat u tački trajektorije `t_ref = 12 s`.  
   - Diskretizacija sa `dt = 0.01`, pobuda na sve tri osi (`B = I`), posmatranje svih stanja (`C = I`).  
   - Implementacija: `scripts/lorenz_okid.py`.  
   - Napomena: linearna aproksimacija je lokalna i pokazuje veće rezidue zbog nelinearnih efekata izvan odabrane tačke.

## Pretpostavke

- Sistemi su modelovani kao diskretni LTI sa ograničenom dužinom impulsa (prvih `horizon` Markovljevih parametara).  
- Pobuda je dovoljno „persistently exciting“ da identifikacija Markovljevih parametara bude dobro uslovljena.  
- OKID implementacija koristi običnu najmanje-kvadrata regresiju nad pseudo-Toeplitz matricom (bez konstrukcije eksplicitnog posmatrača).  
- ERA blok Hankel matrice koriste isti broj blokova po kolonama i redovima (`block_rows`, `block_cols`) za konzistentnost; uslov `block_rows + block_cols <= N_markov` mora biti zadovoljen.

## Procedura

1. **Generisanje podataka** (`okid_lti.py`):
   - Definišu se matrice `A`, `B`, `C`, `D`.
   - Generiše se PRBS signal (`generate_prbs`).
   - Simulacija se vrši funkcijom `simulate_lti`; dodaje se šum na izlaz.
   - OKID (`estimate_markov_parameters`) formira Toeplitz matricu i rešava LS problem za svakodnevne Markovljeve parametre.
   - Procene, ulazi, izlazi i meta-podaci čuvaju se u `data/okid_markov.npz`.

2. **ERA rekonstrukcija** (`era_from_markov.py`):
   - Učitavaju se Markovljevi parametri.
   - Formiraju se Hankel matrice `H0` i `H1` (`build_block_hankel`).
   - SVD dekompozicija: biramo red preko praga energije (`energy_threshold`) ili fiksno (`order`).
   - Izvode se redukovane matrice `A_r`, `B_r`, `C_r`, `D_r`.
   - Računa se greška reprodukcije Markovljevih parametara (`rel_error`), zapisuje se u `data/era_model.npz`.

3. **Validacija**
   - Poređenje rekonstruisanih Markovljeve parametara i originalnih (`reproduce_markov`).
   - Opcionalno: simulacija impulsa i vizualizacija (TO DO).

## Rezultati (sintetički slučaj)

- OKID rezidual RMS: 12.6% relativne greške (horizon = 80, dužina uzorka = 2000, σ\_meas = 0.02).
- ERA relativna RMS greška pri reprodukciji Markovljeve sekvence: 3.81% sa automatski odabranim redom 19 (prag energije 0.999).
- Prvih šest singularnih vrednosti Hankel matrice: `[4.54e-01, 2.33e-01, 3.72e-02, 1.46e-02, 3.82e-03, 3.75e-03]`. Spori pad posle treće vrednosti sugeriše da bi ručna selekcija manjeg reda (npr. 3) mogla dati kompaktniji model uz male dodatne greške.
- Figure: `figures/lti_izlaz.png`, `figures/lti_markov.png`, `figures/lti_singularne_vrednosti.png`.

## Rezultati (linearizovani Lorenc)

- Linearizacija oko stanja `t = 12 s`; kontinuirani Jakobijan norma `||A_c||_2 ≈ 17.0`, diskretne sopstvene vrednosti ≈ `{0.882, 0.992 ± 0.064 i}`.
- OKID relativna RMS greška izlaza: 49.0% (horizon = 120, `samples = 3000`, σ\_meas = 0.01). Viša greška odražava činjenicu da globalno ponašanje nije LTI.
- ERA relativna greška Markovljevih parametara: 10.3% sa automatski odabranim redom 60 (prag energije 0.999). Prvih šest singularnih vrednosti: `[3.61e+01, 2.58e+01, 5.21e+00, 1.32e+00, 1.01e+00, 9.45e-01]`.
- Za kompaktniju reprezentaciju preporučuje se ručni izbor manjeg reda ili kraći prozor oko linearizacione tačke.
- Figure: `figures/lorenz_linearizacija_izlaz.png`, `figures/lorenz_linearizacija_markov.png`, `figures/lorenz_linearizacija_singularne_vrednosti.png`.

Napomena: figure se automatski generišu pozivom `python scripts\plot_okid_era.py --markov-file ...`.

## Sledeći koraci

1. Implementirati generator Jakobijin matrica za Lorenc sistem (koristeći postojeći `lorenz_sindy` kod) i pripremiti prozorovane dataset-e za OKID/ERA.
2. Dodati vizualizacije (spektar singularnih vrednosti, impulse response overlay) u `figures/`.
3. Integrisati rezultate u tekst rada: poređenje SINDy i ERA/OKID na istom linearnom prikazu Lorenca.

