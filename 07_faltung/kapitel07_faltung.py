"""
Kapitel 7 - Faltung
=========================
Implementiert die diskrete Faltung von Grund auf und zeigt an einem
einfachen Echo-Effekt, warum die Faltung mit der Impulsantwort eines
LTI-Systems dessen komplettes Verhalten beschreibt.
"""
import os
import sys
import time
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from dap_utils.testsignal import testsignal_gitarre


def falten(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Lineare Faltung zweier Signale, direkt aus der Definition:
        y[n] = sum_k x[k] * h[n-k]
    Das Ergebnis hat die Laenge len(x) + len(h) - 1. Diese direkte
    Implementierung ist O(N*M) und fuer lange Audiosignale langsam -
    Kapitel 14 zeigt, wie sich dieselbe Operation ueber die DFT
    (Kapitel 10) sehr viel schneller berechnen laesst."""
    N, M = len(x), len(h)
    y = np.zeros(N + M - 1)
    x_gepolstert = np.concatenate([np.zeros(M - 1), x, np.zeros(M - 1)])
    h_gespiegelt = h[::-1]
    for n in range(len(y)):
        y[n] = np.sum(x_gepolstert[n:n + M] * h_gespiegelt)
    return y


def impulsantwort_echo(samplerate: int, verzoegerung_s: float, daempfung: float,
                        anzahl_echos: int = 5) -> np.ndarray:
    """Baut die Impulsantwort eines einfachen Mehrfach-Echos: ein
    Direktschall-Impuls bei n=0, gefolgt von mehreren, zunehmend
    leiseren Echos im Abstand von jeweils verzoegerung_s Sekunden.
    Faltet man ein beliebiges Signal mit dieser Impulsantwort, erhaelt
    man automatisch dasselbe Signal plus alle Echos - das komplette
    Verhalten des Echo-'Systems' steckt vollstaendig in dieser einen
    Funktion."""
    verzoegerung_samples = int(samplerate * verzoegerung_s)
    laenge = verzoegerung_samples * anzahl_echos + 1
    h = np.zeros(laenge)
    h[0] = 1.0  # Direktschall
    for i in range(1, anzahl_echos + 1):
        h[i * verzoegerung_samples] = daempfung ** i
    return h


if __name__ == "__main__":
    # --- Faltung an einem einfachen Beispiel verifizieren ---
    x_test = np.array([1.0, 2.0, 3.0])
    h_test = np.array([0.5, 0.5])
    eigene_faltung = falten(x_test, h_test)
    numpy_faltung = np.convolve(x_test, h_test)
    print("Eigene Faltung:  ", eigene_faltung)
    print("numpy.convolve:  ", numpy_faltung)
    print("Max. Abweichung: ", np.max(np.abs(eigene_faltung - numpy_faltung)))

    # --- Laufzeitvergleich: eigene Faltung vs. numpy.convolve ---
    sr, gitarre = testsignal_gitarre(dauer=0.05)
    h_echo = impulsantwort_echo(sr, verzoegerung_s=0.08, daempfung=0.5, anzahl_echos=4)

    t0 = time.time()
    y_eigene = falten(gitarre, h_echo)
    dauer_eigene = time.time() - t0

    t0 = time.time()
    y_numpy = np.convolve(gitarre, h_echo)
    dauer_numpy = time.time() - t0

    print(f"\nEigene Faltung:   {dauer_eigene*1000:.1f} ms")
    print(f"numpy.convolve:   {dauer_numpy*1000:.1f} ms")
    print(f"Max. Abweichung zwischen beiden: {np.max(np.abs(y_eigene - y_numpy)):.2e}")

    # --- Echo-Effekt visualisieren ---
    fig1, achsen1 = plt.subplots(3, 1, figsize=(9, 7))
    t_git = np.arange(len(gitarre)) / sr
    achsen1[0].plot(t_git, gitarre)
    achsen1[0].set_title("Eingangssignal (Gitarrenton)")

    t_h = np.arange(len(h_echo)) / sr
    achsen1[1].stem(t_h, h_echo, basefmt=" ")
    achsen1[1].set_title("Impulsantwort des Echo-Systems\n(Direktschall + 4 abklingende Echos)")

    t_y = np.arange(len(y_eigene)) / sr
    achsen1[2].plot(t_y, y_eigene)
    achsen1[2].set_title("Ausgangssignal = Eingang GEFALTET MIT Impulsantwort")
    for a in achsen1:
        a.set_xlabel("Zeit (s)")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel07_echo_faltung.png"), dpi=120)

    print("\nKapitel 7 Demo abgeschlossen, Grafik gespeichert.")
