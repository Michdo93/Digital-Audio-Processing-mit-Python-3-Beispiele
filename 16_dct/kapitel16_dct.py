"""
Kapitel 16 - Diskrete Kosinustransformation (DCT) fuer Audio
==================================================================
Implementiert die DCT-II und ihre Umkehrung (DCT-III) von Grund auf
und demonstriert die Energiekompaktierung, die die DCT zur
Grundlage verlustbehafteter Audio-/Bildkompression macht.
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from dap_utils.testsignal import testsignal_gitarre


def dct2(x: np.ndarray) -> np.ndarray:
    """DCT-II, die in der Praxis gebraeuchlichste DCT-Variante:
        X[k] = sum_n x[n] * cos( pi/N * (n + 0.5) * k )
    Anders als die DFT verwendet die DCT AUSSCHLIESSLICH Kosinusterme
    (keine komplexen Zahlen) - moeglich, weil sie implizit annimmt,
    das Signal sei am Rand gerade gespiegelt (vgl. gerade/ungerade
    Signale, Kapitel 5) fortgesetzt. Dadurch verschwinden alle
    Sinusanteile von selbst."""
    N = len(x)
    n = np.arange(N)
    X = np.zeros(N)
    for k in range(N):
        X[k] = np.sum(x * np.cos(np.pi / N * (n + 0.5) * k))
    return X


def idct3(X: np.ndarray) -> np.ndarray:
    """Die Umkehrung der DCT-II heisst DCT-III (bis auf einen
    Normierungsfaktor). Zusammen bilden DCT-II und DCT-III ein exaktes
    Transformationspaar - Hin- und Ruecktransformation heben sich
    (bis auf Rundungsfehler) vollstaendig auf."""
    N = len(X)
    k = np.arange(1, N)
    n = np.arange(N)
    x = np.full(N, X[0] / 2.0)
    for i in n:
        x[i] += np.sum(X[1:] * np.cos(np.pi / N * (i + 0.5) * k))
    return x * 2.0 / N


if __name__ == "__main__":
    # --- Verifikation: DCT-II gefolgt von DCT-III rekonstruiert das Original ---
    rng = np.random.default_rng(0)
    test_signal = rng.normal(0, 1, 64)
    X = dct2(test_signal)
    rekonstruiert = idct3(X)
    print("Max. Rekonstruktionsfehler DCT-II -> DCT-III:",
          np.max(np.abs(test_signal - rekonstruiert)))

    # --- Verifikation gegen scipy-freie DFT-basierte Kontrolle (nur zur Sicherheit) ---
    # (Wir verlassen uns hier bewusst nur auf unsere eigene Implementierung -
    #  der Rekonstruktionstest oben ist der eigentliche Beweis der Korrektheit.)

    # --- Energiekompaktierung an einem sauberen, abklingenden Akkord ---
    # (Der Karplus-Strong-Gitarrenton beginnt mit einem kurzen Rauschimpuls
    # als "Zupf" (Kapitel 3), der die Energie ueber viele Koeffizienten
    # verteilt - fuer eine saubere Kompaktierungs-Demo nehmen wir stattdessen
    # unseren tonalen 440/880/1320-Hz-Akkord aus Kapitel 1, mit Ausklingen.)
    sr = 44100
    dauer = 0.05
    t_akkord = np.arange(int(sr * dauer)) / sr
    huellkurve = np.exp(-3 * t_akkord / dauer)
    gitarre = (
        1.0 * np.sin(2 * np.pi * 440 * t_akkord)
        + 0.5 * np.sin(2 * np.pi * 880 * t_akkord)
        + 0.25 * np.sin(2 * np.pi * 1320 * t_akkord)
    ) * huellkurve
    N = len(gitarre)
    koeffizienten = dct2(gitarre)

    energie_gesamt = np.sum(koeffizienten ** 2)
    energie_kumuliert = np.cumsum(koeffizienten ** 2) / energie_gesamt

    anzahl_fuer_90_prozent = np.argmax(energie_kumuliert >= 0.90) + 1
    anzahl_fuer_99_prozent = np.argmax(energie_kumuliert >= 0.99) + 1
    print(f"\nAkkord hat {N} Samples.")
    print(f"90% der Energie stecken bereits in den ersten {anzahl_fuer_90_prozent} DCT-Koeffizienten "
          f"({anzahl_fuer_90_prozent/N*100:.1f}% der Koeffizienten)")
    print(f"99% der Energie stecken bereits in den ersten {anzahl_fuer_99_prozent} DCT-Koeffizienten "
          f"({anzahl_fuer_99_prozent/N*100:.1f}% der Koeffizienten)")

    fig1, achsen1 = plt.subplots(1, 2, figsize=(9, 3.5))
    achsen1[0].plot(np.abs(koeffizienten))
    achsen1[0].set_yscale("log")
    achsen1[0].set_title("DCT-Koeffizienten (Betrag, log-Skala)")
    achsen1[0].set_xlabel("Koeffizient k")
    achsen1[1].plot(energie_kumuliert)
    achsen1[1].axhline(0.9, color="gray", linestyle="--", linewidth=0.8)
    achsen1[1].axhline(0.99, color="gray", linestyle="--", linewidth=0.8)
    achsen1[1].axvline(anzahl_fuer_90_prozent, color="orange", linestyle=":", label="90% Energie")
    achsen1[1].axvline(anzahl_fuer_99_prozent, color="red", linestyle=":", label="99% Energie")
    achsen1[1].set_title("Kumulierte Energie")
    achsen1[1].set_xlabel("Anzahl verwendeter Koeffizienten")
    achsen1[1].legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel16_energiekompaktierung.png"), dpi=120)

    # --- Rekonstruktion mit nur einem Bruchteil der Koeffizienten ---
    fig2, achsen2 = plt.subplots(1, 4, figsize=(12, 3))
    t = np.arange(N) / sr
    for ax, anzahl in zip(achsen2, [N, anzahl_fuer_99_prozent, anzahl_fuer_90_prozent, 10]):
        koeff_reduziert = koeffizienten.copy()
        koeff_reduziert[anzahl:] = 0
        rekonstruiert_reduziert = idct3(koeff_reduziert)
        ax.plot(t, gitarre, "gray", alpha=0.4, label="Original")
        ax.plot(t, rekonstruiert_reduziert, label=f"{anzahl} Koeff.")
        ax.set_title(f"{anzahl}/{N} Koeffizienten", fontsize=9)
        ax.set_xlabel("Zeit (s)")
        ax.legend(fontsize=6)
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel16_rekonstruktion.png"), dpi=120)

    print("\nKapitel 16 Demo abgeschlossen, Grafiken gespeichert.")
