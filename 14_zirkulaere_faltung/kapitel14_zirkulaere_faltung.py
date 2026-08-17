"""
Kapitel 14 - Zirkulaere Faltung und Filterung ueber die DFT
==================================================================
Zeigt den Unterschied zwischen linearer und zirkulaerer Faltung,
und wie man per Zero-Padding aus einer (schnellen) zirkulaeren
Faltung wieder das Ergebnis der linearen Faltung gewinnt - die
Grundlage der schnellen Faltung ueber die FFT.
"""
import os
import sys
import time
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from dap_utils.testsignal import testsignal_gitarre


def lineare_faltung(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Wie in Kapitel 7: das Ergebnis hat Laenge len(x)+len(h)-1."""
    N, M = len(x), len(h)
    y = np.zeros(N + M - 1)
    x_gepolstert = np.concatenate([np.zeros(M - 1), x, np.zeros(M - 1)])
    h_gespiegelt = h[::-1]
    for n in range(len(y)):
        y[n] = np.sum(x_gepolstert[n:n + M] * h_gespiegelt)
    return y


def zirkulaere_faltung(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Zirkulaere Faltung: beide Signale muessen dieselbe Laenge N
    haben. Statt am Rand mit Nullen aufzufuellen, 'wickelt' sich das
    Signal am Rand auf sich selbst zurueck (wie bei einem im Kreis
    angeordneten Signal) - genau das entspricht einer Multiplikation
    der beiden DFT-Spektren im Frequenzbereich."""
    N = len(x)
    assert len(h) == N, "Zirkulaere Faltung erfordert gleich lange Signale"
    y = np.zeros(N)
    for n in range(N):
        summe = 0.0
        for k in range(N):
            summe += x[k] * h[(n - k) % N]  # Modulo = "Wickeln" am Rand
        y[n] = summe
    return y


def zirkulaere_faltung_per_dft(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Dieselbe zirkulaere Faltung, aber ueber den Multiplikationssatz
    der DFT berechnet: Multiplikation im Frequenzbereich entspricht
    zirkulaerer Faltung im Zeitbereich."""
    X = np.fft.fft(x)
    H = np.fft.fft(h)
    return np.real(np.fft.ifft(X * H))


def schnelle_lineare_faltung(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Schnelle LINEARE Faltung ueber die DFT: Der Trick ist,
    beide Signale vorher mit Nullen auf mindestens die Laenge
    len(x)+len(h)-1 aufzufuellen (Zero-Padding). Dadurch 'trifft' die
    zirkulaere 'Wickel'-Ueberlappung nie auf echte Signalanteile, und
    das Ergebnis der zirkulaeren Faltung stimmt exakt mit der linearen
    Faltung ueberein - nur eben mit O(N log N) statt O(N*M) berechnet."""
    ziel_laenge = len(x) + len(h) - 1
    x_gepolstert = np.concatenate([x, np.zeros(ziel_laenge - len(x))])
    h_gepolstert = np.concatenate([h, np.zeros(ziel_laenge - len(h))])
    return zirkulaere_faltung_per_dft(x_gepolstert, h_gepolstert)


if __name__ == "__main__":
    # --- Zirkulaere vs. lineare Faltung: der Unterschied an einem kleinen Beispiel ---
    x = np.array([1.0, 2.0, 3.0, 4.0])
    h = np.array([1.0, 0.5, 0.0, 0.0])  # mit Nullen auf gleiche Laenge wie x gebracht

    y_linear = lineare_faltung(np.array([1.0, 2.0, 3.0, 4.0]), np.array([1.0, 0.5]))
    y_zirkular = zirkulaere_faltung(x, h)
    y_zirkular_dft = zirkulaere_faltung_per_dft(x, h)

    print("Lineare Faltung (Länge 5):     ", np.round(y_linear, 3))
    print("Zirkuläre Faltung (Länge 4):   ", np.round(y_zirkular, 3))
    print("Zirkuläre Faltung über DFT:    ", np.round(y_zirkular_dft, 3))
    print("-> Zirkulär und linear unterscheiden sich: der letzte Wert 'wickelt sich um'!")

    # --- Mit Zero-Padding stimmen zirkulaere und lineare Faltung ueberein ---
    y_schnell = schnelle_lineare_faltung(np.array([1.0, 2.0, 3.0, 4.0]), np.array([1.0, 0.5]))
    print("\nMit Zero-Padding (schnelle lineare Faltung über DFT):")
    print("Ergebnis:                      ", np.round(y_schnell, 3))
    print("Max. Abweichung zur echten linearen Faltung:", np.max(np.abs(y_schnell - y_linear)))

    # --- Visualisierung des Unterschieds ---
    fig1, achsen1 = plt.subplots(1, 2, figsize=(9, 3.5))
    achsen1[0].stem(y_linear, basefmt=" ")
    achsen1[0].set_title(f"Lineare Faltung\n(Länge {len(y_linear)})")
    achsen1[1].stem(y_zirkular, basefmt=" ")
    achsen1[1].set_title(f"Zirkuläre Faltung\n(Länge {len(y_zirkular)}, 'umgewickelt')")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel14_linear_vs_zirkulaer.png"), dpi=120)

    # --- Laufzeitvergleich an unserem Echo-Beispiel aus Kapitel 7 ---
    sr, gitarre = testsignal_gitarre(dauer=1.0)
    verzoegerung_samples = int(sr * 0.15)
    h_echo = np.zeros(verzoegerung_samples * 3 + 1)
    h_echo[0] = 1.0
    h_echo[verzoegerung_samples] = 0.6
    h_echo[2 * verzoegerung_samples] = 0.36
    h_echo[3 * verzoegerung_samples] = 0.216

    t0 = time.time()
    y_direkt = lineare_faltung(gitarre, h_echo)
    dauer_direkt = time.time() - t0

    t0 = time.time()
    y_fft = schnelle_lineare_faltung(gitarre, h_echo)
    dauer_fft = time.time() - t0

    print(f"\nEcho-Faltung auf 1 Sekunde Audio ({len(gitarre)} Samples):")
    print(f"  Direkte Faltung (Kapitel 7): {dauer_direkt*1000:.1f} ms")
    print(f"  Schnelle Faltung über FFT:   {dauer_fft*1000:.2f} ms")
    print(f"  Max. Abweichung zwischen beiden: {np.max(np.abs(y_direkt - y_fft)):.2e}")

    print("\nKapitel 14 Demo abgeschlossen, Grafik gespeichert.")
