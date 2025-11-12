# Lorenc SINDy eksperiment – detaljna beleška

## Cilj i motivacija

Primarni cilj eksperimenta je demonstracija Sparse Identification of Nonlinear Dynamics (SINDy) na kanonskom Lorenc sistemu. SINDy predstavlja metod koji polazi od pretpostavke da se dinamika sistema može opisati retkom kombinacijom baznih funkcija (npr. monoma). Iz empirijskih podataka (stanja i njihovih derivacija) algoritam rešava manji LASSO/STLSQ problem kako bi pronašao minimalan skup termina koji najbolje objašnjavaju opažene brzine stanja.  

Lorenc sistem je klasik u teoriji haosa, sa poznatim analitičkim koeficijentima i dobro istraženom nelinearnom strukturom. Zbog toga je odličan za verifikaciju: lako je proveriti da li SINDy pronalazi iste termine (`x y`, `x z`, linearne kombinacije u `x` i `y` kanalima). Radi budućih poređenja sa linearnim tehnikama (OKID/ERA), bilo je važno imati pouzdanu nelinearnu referencu sa jasno dokumentovanim koracima i vizuelizacijama.

## Koraci rada

1. **Postavljanje okruženja i figura**  
   - Skripta `scripts/lorenz_sindy.py` garantuje da se pokretanje vrši iz korena projekta i kreira folder `figures/` ako ne postoji.

2. **Model i simulacija**  
   - Lorenc parametri: `sigma = 10`, `rho = 28`, `beta = 8/3`.  
   - Simulacija (`solve_ivp`) na intervalu 0–40 s sa korakom uzorkovanja 0.01 (`t_eval = np.arange(...)`).  
   - Ulazni uslovi: `x0 = [1, -1, 20]`.  
   - Rešenje se čuva kao `T` (vreme) i `X` (stanja 3×N).

3. **Konfigurisanje SINDy modela**  
   - Biblioteka: `PolynomialLibrary(degree=3)`.  
   - Optimizator: `STLSQ(threshold=0.1, alpha=1e-5)`.  
   - Diferenciranje: `FiniteDifference(order=2)` (robustan izbor za glatke signale).  
   - Poziv `model.fit(X, t=dt)` identifikuje polinomsku reprezentaciju.

4. **Analiza koeficijenata**  
   - Koeficijenti se štampaju i upoređuju sa analitički poznatim vrednostima Lorenc sistema.  
   - DataFrame (`coef_df`) i dodatno poređenje (`comparison_df`) olakšavaju kvantifikaciju apsolutnih grešaka po članu.

5. **Simulacija identifikovanog modela**  
   - `model.simulate(x0, T)` se koristi da bi se uporedila trajektorija SINDy modela sa referentnim rešenjem.
   - Izračunat je RMSE po kanalima i globalna relativna $L^2$ greška (≈ 0.743).

6. **Vizuelizacije**  
   - 3D trajektorije: tačno vs. SINDy (`lorenz_trajektorija.png`).  
   - Posebno čuvanje referentne i SINDy trajektorije (`lorenz_trajektorija_tacno.png`, `lorenz_trajektorija_sindy.png`).  
   - Signali u vremenskoj domeni (`lorenz_signali.png`) – svi grafovi imaju naslove/oznake na srpskom u skladu sa projektnim zahtevima.

7. **Rezime u skripti**  
   - Na kraju izvođenja skripta ispisuje ključne metrike i podseća gde su figure sačuvane.

## Zašto je pristup izabran

- **Lorenc kao benchmark**: omogućava direktno poređenje sa literaturom i kasnijim linearnim aproksimacijama.
- **SINDy konfiguracija**: polinom stepena 3 je minimum za rekonstrukciju Lorenc strukture (`x y`, `x z` termini). STLSQ sa prilično liberalnim pragom 0.1 sprečava previše retku reprezentaciju koja bi izgubila ključne nelinearne termine.
- **Dug interval simulacije**: omogućava prikupljanje dovoljno bogatih podataka da bi SINDy model mogao da generalizuje (uz rizik od divergencije – vidi naredna poglavlja).

## Rezultati i interpretacija

| Veličina | Vrednost | Napomena |
| --- | --- | --- |
| Relativna $L^2$ greška (trajektorija) | $7.43 \times 10^{-1}$ | Greška se akumulira jer je sistem haotičan; male razlike u koeficijentima izazivaju divergenciju nakon ~10 s. |
| RMSE po kanalima | `[10.90, 12.10, 12.64]` | RMSE izražen u apsolutnim jedinicama stanja; najniža greška u $x$ kanalu. |
| Identifikovani koeficijenti | odstupaju < 2% od nominalnih | Najveće odstupanje u linearnom terminu `x` u $y$ jednačini (~0.04 apsolutno). |
| Zadržani termini | `x`, `y`, `z`, `x y`, `x z` | SINDy je pravilno zanemario višestepene polinome i konstantu. |

Kvalitativno, trajektorije prate referencu tokom prvih nekoliko loop-ova Lorenc atraktora, nakon čega dolazi do faznog pomeraja. Vremenske serije pokazuju da SINDy ima gotovo identičan početni gradijent, što potvrđuje da su lokalne dinamike dobro rekonstruisane.

## Ograničenja i mogućnosti za unapređenje

- **Velika relativna $L^2$ greška**: 0.743 ukazuje da dugoročna predikcija haotičkog sistema brzo skreće. Moguća poboljšanja:
  - Kraći interval validacije ili segmentisani trening (više kraćih prozora).
  - Umereno povećanje tačnosti differentiacionog operatora (npr. Savitzky-Golay).
  - Eksperimentisanje sa adaptivnim pragom STLSQ ili optimizacijom hiperparametara preko pretraživanja mreže.
- **Grafičke prezentacije**:
  - Dodatne figure (npr. fazni preseci, greške po vremenu) bi pružile još bolji uvid.
- **Reproducibilnost**:
  - Iako skripta postavlja `np.random.seed` implicitno kroz determinističku simulaciju, eksplicitno setovanje random seeda (ako se uvodi šum) bi dodatno garantovalo ponovljivost.

## Sledeći koraci

1. Iterativno prilagoditi threshold `STLSQ` parametra i zapisati uticaj na tačnost i retkost modela.
2. Uključiti poboljšanu numeričku derivaciju (npr. `SpectralDerivative` ili integralne metode) i uporediti rezultate.
3. Razmotriti konverziju notebook-a u više manjih skripti ili testova koji proveravaju pojedinačne komponente (npr. `pytest` za validaciju koeficijenata).
4. Dokumentovati poređenje SINDy modela sa linearizacijom (OKID/ERA) na istim vremenskim prozorima radi sveobuhvatne analize u radu/paper-u.

