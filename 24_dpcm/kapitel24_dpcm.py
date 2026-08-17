"""
Kapitel 24 - Differential Pulse Code Modulation (DPCM)
=============================================================
Implementiert einen vollstaendigen DPCM-Encoder/Decoder: Der
Restfehler (vgl. Kapitel 22/23) wird nicht mehr verlustfrei
gespeichert, sondern selbst mit REDUZIERTER Bittiefe quantisiert -
echte, verlustbehaftete Kompression. Entscheidend: Der Praediktor
arbeitet auf den bereits REKONSTRUIERTEN (quantisierten) Werten,
nicht auf dem Original - nur so bleiben Encoder und Decoder exakt
synchron.
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from dap_utils.testsignal import testsignal_gitarre


def quantisieren(werte: np.ndarray, stufen: int, bereich: float) -> np.ndarray:
    """Rundet Werte auf 'stufen' gleich verteilte Quantisierungsstufen
    innerhalb von [-bereich, bereich]."""
    geclippt = np.clip(werte, -bereich, bereich)
    schrittweite = 2 * bereich / stufen
    return np.round(geclippt / schrittweite) * schrittweite


def dpcm_kodieren_dekodieren(signal: np.ndarray, bits_residual: int,
                              residual_bereich: float) -> tuple:
    """Vollstaendiger DPCM-Zyklus (Encoder UND Decoder gemeinsam
    simuliert, da beide bei DPCM untrennbar verzahnt sind):

    Fuer jedes Sample:
      1. Vorhersage aus dem VORIGEN REKONSTRUIERTEN Wert (nicht dem
         Original!) - der Decoder kennt das Original naemlich nie,
         nur die eigene bisherige Rekonstruktion.
      2. Restfehler = Original - Vorhersage.
      3. Restfehler quantisieren (REDUZIERTE Bittiefe -> hier
         entsteht die eigentliche Kompression/der Verlust).
      4. Rekonstruktion = Vorhersage + quantisierter Restfehler.

    Dieser rekonstruierte Wert ist gleichzeitig der 'Speicherwert' des
    Encoders UND das Ergebnis des Decoders - Encoder und Decoder
    bleiben dadurch exakt synchron, ohne sich aufschaukelnde Drift."""
    N = len(signal)
    rekonstruiert = np.zeros(N)
    residuen_quantisiert = np.zeros(N)
    stufen = 2 ** bits_residual

    rekonstruiert[0] = signal[0]  # erstes Sample unkomprimiert uebertragen
    for n in range(1, N):
        vorhersage = rekonstruiert[n - 1]
        restfehler = signal[n] - vorhersage
        restfehler_q = quantisieren(np.array([restfehler]), stufen, residual_bereich)[0]
        residuen_quantisiert[n] = restfehler_q
        rekonstruiert[n] = vorhersage + restfehler_q

    return rekonstruiert, residuen_quantisiert


def snr_db(original: np.ndarray, rekonstruiert: np.ndarray) -> float:
    rauschen = original - rekonstruiert
    leistung_signal = np.mean(original ** 2)
    leistung_rauschen = np.mean(rauschen ** 2)
    return 10 * np.log10(leistung_signal / (leistung_rauschen + 1e-15))


if __name__ == "__main__":
    sr, gitarre = testsignal_gitarre(dauer=0.3)

    # --- DPCM bei verschiedenen Restfehler-Bittiefen ---
    fig1, achsen1 = plt.subplots(1, 3, figsize=(11, 3.2))
    t = np.arange(len(gitarre)) / sr
    for ax, bits_res in zip(achsen1, [8, 5, 3]):
        rekonstruiert, _ = dpcm_kodieren_dekodieren(gitarre, bits_res, residual_bereich=2.0)
        snr = snr_db(gitarre, rekonstruiert)
        ax.plot(t, gitarre, "gray", alpha=0.4, label="Original")
        ax.plot(t, rekonstruiert, label=f"DPCM ({bits_res} Bit Restfehler)")
        ax.set_title(f"{bits_res} Bit Restfehler\nSNR={snr:.1f} dB", fontsize=9)
        ax.set_xlabel("Zeit (s)")
    achsen1[0].legend(fontsize=6)
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel24_dpcm_bittiefen.png"), dpi=120)

    # --- Fairer Vergleich: DPCM vs. direktes PCM bei GLEICHER Bitrate ---
    print(f"{'Bits/Sample':<15}{'PCM-SNR (dB)':>15}{'DPCM-SNR (dB)':>17}")
    print("--- Gitarrenton (mit scharfem Zupf-Transienten) ---")
    for bits in [4, 5, 6, 8]:
        stufen_pcm = 2 ** bits
        pcm_rekonstruiert = quantisieren(gitarre, stufen_pcm, bereich=1.0)
        snr_pcm = snr_db(gitarre, pcm_rekonstruiert)

        dpcm_rekonstruiert, _ = dpcm_kodieren_dekodieren(gitarre, bits, residual_bereich=2.0)
        snr_dpcm = snr_db(gitarre, dpcm_rekonstruiert)

        print(f"{bits:<15}{snr_pcm:>15.1f}{snr_dpcm:>17.1f}")

    # --- Zum Vergleich: ein glatter, tonaler Akkord (kein scharfer Transient) ---
    dauer_akkord = 0.3
    t_akkord = np.arange(int(sr * dauer_akkord)) / sr
    huellkurve = np.exp(-2 * t_akkord / dauer_akkord)
    akkord = (
        1.0 * np.sin(2 * np.pi * 440 * t_akkord)
        + 0.5 * np.sin(2 * np.pi * 880 * t_akkord)
        + 0.25 * np.sin(2 * np.pi * 1320 * t_akkord)
    ) * huellkurve
    akkord /= np.max(np.abs(akkord))

    print("\n--- Glatter, tonaler Akkord (kein scharfer Transient) ---")
    for bits in [4, 5, 6, 8]:
        stufen_pcm = 2 ** bits
        pcm_rekonstruiert = quantisieren(akkord, stufen_pcm, bereich=1.0)
        snr_pcm = snr_db(akkord, pcm_rekonstruiert)

        dpcm_rekonstruiert, _ = dpcm_kodieren_dekodieren(akkord, bits, residual_bereich=0.5)
        snr_dpcm = snr_db(akkord, dpcm_rekonstruiert)

        print(f"{bits:<15}{snr_pcm:>15.1f}{snr_dpcm:>17.1f}")

    print("\nKapitel 24 Demo abgeschlossen, Grafik gespeichert.")
