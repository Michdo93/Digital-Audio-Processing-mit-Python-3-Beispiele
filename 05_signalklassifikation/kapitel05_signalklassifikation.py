"""
Kapitel 5 - Klassifikation von Signalen
=============================================
Implementiert Tests und Zerlegungen fuer die wichtigsten
Signalklassen: periodisch/aperiodisch, gerade/ungerade
(Symmetriezerlegung), Energie- vs. Leistungssignale, sowie den
Unterschied zwischen deterministischen und stochastischen Signalen.
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from dap_utils.testsignal import testsignal_gitarre


def ist_periodisch(signal: np.ndarray, max_periode: int, toleranz: float = 0.05) -> int:
    """Prueft, ob ein Signal (naeherungsweise) periodisch ist, indem es
    fuer jede Kandidatenperiode T das Signal mit einer um T
    verschobenen Kopie seiner selbst vergleicht (Autokorrelation-artig,
    Kapitel 8 vertieft das). Gibt die kleinste gefundene Periode
    zurueck, oder -1, wenn keine gefunden wurde."""
    for T in range(1, max_periode + 1):
        if len(signal) < 2 * T:
            break
        differenz = np.mean(np.abs(signal[:-T] - signal[T:]))
        norm = np.mean(np.abs(signal)) + 1e-12
        if differenz / norm < toleranz:
            return T
    return -1


def gerade_anteil(signal: np.ndarray) -> np.ndarray:
    """Der gerade (symmetrische) Anteil eines Signals:
        x_gerade[n] = (x[n] + x[-n]) / 2
    Fuer ein Signal endlicher Laenge wird x[-n] durch Spiegelung
    (Kapitel 4) angenaehert."""
    gespiegelt = signal[::-1]
    return (signal + gespiegelt) / 2


def ungerade_anteil(signal: np.ndarray) -> np.ndarray:
    """Der ungerade (antisymmetrische) Anteil eines Signals:
        x_ungerade[n] = (x[n] - x[-n]) / 2
    Addiert man geraden und ungeraden Anteil, ergibt sich wieder exakt
    das Originalsignal - jedes Signal laesst sich eindeutig in diese
    beiden Anteile zerlegen."""
    gespiegelt = signal[::-1]
    return (signal - gespiegelt) / 2


def energie(signal: np.ndarray) -> float:
    """Die Signalenergie: die Summe der quadrierten Amplituden.
    Endlich fuer Signale endlicher Laenge und endlicher Amplitude -
    ein sogenanntes Energiesignal."""
    return np.sum(signal.astype(np.float64) ** 2)


def leistung(signal: np.ndarray) -> float:
    """Die (mittlere) Signalleistung: die Energie geteilt durch die
    Anzahl der Samples. Fuer ein andauerndes (z.B. periodisches)
    Signal bleibt die Leistung endlich, waehrend die Energie mit der
    Signaldauer unbegrenzt waechst - ein sogenanntes
    Leistungssignal."""
    return np.mean(signal.astype(np.float64) ** 2)


if __name__ == "__main__":
    sr = 44100

    # --- Periodisch vs. aperiodisch ---
    dauer = 0.01
    t = np.arange(int(sr * dauer)) / sr
    periodisch = np.sin(2 * np.pi * 440 * t)
    rng = np.random.default_rng(0)
    aperiodisch = rng.normal(0, 0.3, len(t))

    periode_sinus = ist_periodisch(periodisch, max_periode=200)
    periode_rauschen = ist_periodisch(aperiodisch, max_periode=200)
    print(f"Sinuston: kleinste gefundene Periode = {periode_sinus} Samples "
          f"({sr/periode_sinus:.1f} Hz)" if periode_sinus > 0 else "Sinuston: periodisch nicht gefunden")
    print(f"Rauschen: kleinste gefundene Periode = {periode_rauschen} "
          f"(-1 bedeutet: kein periodisches Muster gefunden)")

    fig1, achsen1 = plt.subplots(1, 2, figsize=(9, 3))
    achsen1[0].plot(t * 1000, periodisch)
    achsen1[0].set_title(f"Periodisch (440 Hz Sinus)\nPeriode: {periode_sinus} Samples")
    achsen1[1].plot(t * 1000, aperiodisch)
    achsen1[1].set_title("Aperiodisch (weißes Rauschen)")
    for a in achsen1:
        a.set_xlabel("Zeit (ms)")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel05_periodizitaet.png"), dpi=120)

    # --- Gerade/ungerade Zerlegung ---
    _, gitarre = testsignal_gitarre(dauer=0.05)
    gerade = gerade_anteil(gitarre)
    ungerade = ungerade_anteil(gitarre)
    rekonstruiert = gerade + ungerade
    max_fehler = np.max(np.abs(rekonstruiert - gitarre))
    print(f"\nGerade+Ungerade-Zerlegung: max. Rekonstruktionsfehler = {max_fehler:.2e}")

    t_git = np.arange(len(gitarre)) / sr
    fig2, achsen2 = plt.subplots(1, 3, figsize=(11, 3))
    achsen2[0].plot(t_git, gitarre)
    achsen2[0].set_title("Original")
    achsen2[1].plot(t_git, gerade)
    achsen2[1].set_title("Gerader Anteil")
    achsen2[2].plot(t_git, ungerade)
    achsen2[2].set_title("Ungerader Anteil")
    for a in achsen2:
        a.set_xlabel("Zeit (s)")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel05_gerade_ungerade.png"), dpi=120)

    # --- Energie- vs. Leistungssignal ---
    dauern = [0.01, 0.1, 1.0]
    print("\nEnergie und Leistung eines 440-Hz-Dauertons bei wachsender Signallänge:")
    for d in dauern:
        t_d = np.arange(int(sr * d)) / sr
        signal_d = np.sin(2 * np.pi * 440 * t_d)
        print(f"  Dauer {d:>4.2f}s: Energie = {energie(signal_d):10.1f}   "
              f"Leistung = {leistung(signal_d):.4f}")

    print("\nKapitel 5 Demo abgeschlossen, Grafiken gespeichert.")
