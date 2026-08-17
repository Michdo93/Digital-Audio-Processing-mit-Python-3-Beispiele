"""
Kapitel 25 - Adaptive DPCM (ADPCM)
========================================
Loest das Problem des festen Restfehler-Wertebereichs aus Kapitel 24:
Die Quantisierungsschrittweite wird fortlaufend an die tatsaechliche
Groesse der letzten Restfehler angepasst - grob bei lauten
Transienten, fein bei ruhigen Passagen.
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from dap_utils.testsignal import testsignal_gitarre


def adpcm_kodieren_dekodieren(signal: np.ndarray, bits: int,
                                schrittweite_start: float = 0.02,
                                schrittweite_min: float = 0.0005,
                                schrittweite_max: float = 0.5) -> tuple:
    """Vollstaendiger ADPCM-Zyklus mit adaptiver Schrittweite (stark
    vereinfachte Variante des klassischen IMA-ADPCM-Prinzips):

    Fuer jedes Sample:
      1. Vorhersage = voriger REKONSTRUIERTER Wert (wie DPCM, Kapitel 24).
      2. Restfehler quantisieren MIT DER AKTUELLEN Schrittweite auf
         eine von 2**bits Stufen (Index im Bereich -M..M).
      3. Schrittweite ANPASSEN: Liegt der Quantisierungsindex nahe am
         Rand des darstellbaren Bereichs (die Schrittweite war zu
         klein, der Restfehler drohte 'abgeschnitten' zu werden),
         wird die Schrittweite vergroessert. Liegt er nahe bei Null
         (die Schrittweite war groesser als noetig), wird sie
         verkleinert. So folgt die Schrittweite automatisch der
         gerade herrschenden Signaldynamik."""
    N = len(signal)
    M = 2 ** (bits - 1) - 1  # groesster darstellbarer Quantisierungsindex

    rekonstruiert = np.zeros(N)
    schrittweiten = np.zeros(N)
    rekonstruiert[0] = signal[0]
    schrittweite = schrittweite_start

    for n in range(1, N):
        vorhersage = rekonstruiert[n - 1]
        restfehler = signal[n] - vorhersage

        index = np.clip(np.round(restfehler / schrittweite), -M, M)
        restfehler_q = index * schrittweite
        rekonstruiert[n] = vorhersage + restfehler_q
        schrittweiten[n] = schrittweite

        auslastung = abs(index) / M  # 0 = Index nahe Null, 1 = Index am Rand
        if auslastung > 0.8:
            schrittweite = min(schrittweite * 1.6, schrittweite_max)
        elif auslastung < 0.3:
            schrittweite = max(schrittweite * 0.85, schrittweite_min)

    return rekonstruiert, schrittweiten


def dpcm_fest_kodieren_dekodieren(signal: np.ndarray, bits: int, bereich: float) -> np.ndarray:
    """Die feste DPCM-Variante aus Kapitel 24, zum direkten Vergleich."""
    N = len(signal)
    M = 2 ** (bits - 1) - 1
    schrittweite = bereich / M
    rekonstruiert = np.zeros(N)
    rekonstruiert[0] = signal[0]
    for n in range(1, N):
        vorhersage = rekonstruiert[n - 1]
        restfehler = signal[n] - vorhersage
        index = np.clip(np.round(restfehler / schrittweite), -M, M)
        rekonstruiert[n] = vorhersage + index * schrittweite
    return rekonstruiert


def snr_db(original: np.ndarray, rekonstruiert: np.ndarray) -> float:
    rauschen = original - rekonstruiert
    return 10 * np.log10(np.mean(original ** 2) / (np.mean(rauschen ** 2) + 1e-15))


if __name__ == "__main__":
    sr, gitarre = testsignal_gitarre(dauer=0.3)

    print(f"{'Bits/Sample':<15}{'PCM-SNR':>12}{'DPCM fest-SNR':>16}{'ADPCM-SNR':>14}")
    print("-" * 57)
    for bits in [4, 5, 6, 8]:
        M = 2 ** (bits - 1) - 1
        pcm_rekonstruiert = np.round(np.clip(gitarre, -1, 1) * M) / M
        snr_pcm = snr_db(gitarre, pcm_rekonstruiert)

        dpcm_rekonstruiert = dpcm_fest_kodieren_dekodieren(gitarre, bits, bereich=2.0)
        snr_dpcm = snr_db(gitarre, dpcm_rekonstruiert)

        adpcm_rekonstruiert, _ = adpcm_kodieren_dekodieren(gitarre, bits)
        snr_adpcm = snr_db(gitarre, adpcm_rekonstruiert)

        print(f"{bits:<15}{snr_pcm:>12.1f}{snr_dpcm:>16.1f}{snr_adpcm:>14.1f}")

    # --- Visualisierung: Signal, Rekonstruktion und die adaptive Schrittweite ---
    bits_demo = 5
    rekonstruiert, schrittweiten = adpcm_kodieren_dekodieren(gitarre, bits_demo)

    fig1, achsen1 = plt.subplots(3, 1, figsize=(9, 7))
    t = np.arange(len(gitarre)) / sr
    achsen1[0].plot(t, gitarre, "gray", alpha=0.5, label="Original")
    achsen1[0].plot(t, rekonstruiert, linewidth=0.8, label=f"ADPCM ({bits_demo} Bit)")
    achsen1[0].set_title("Original vs. ADPCM-Rekonstruktion")
    achsen1[0].legend(fontsize=8)

    achsen1[1].plot(t, schrittweiten)
    achsen1[1].set_title("Adaptive Schrittweite über die Zeit")
    achsen1[1].set_yscale("log")

    achsen1[2].plot(t, gitarre - rekonstruiert, linewidth=0.5, color="red")
    achsen1[2].set_title("Restfehler (Original - ADPCM)")
    for a in achsen1:
        a.set_xlabel("Zeit (s)")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel25_adpcm_schrittweite.png"), dpi=120)

    print("\nKapitel 25 Demo abgeschlossen, Grafik gespeichert.")
