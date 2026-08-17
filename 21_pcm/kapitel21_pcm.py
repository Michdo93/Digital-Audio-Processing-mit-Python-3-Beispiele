"""
Kapitel 21 - Pulse Code Modulation (PCM) im Detail
========================================================
Verallgemeinert die Quantisierung aus Kapitel 2 auf beliebige
Bittiefen, formalisiert PCM als Standardverfahren, und berechnet
Bitrate und Dateigroesse fuer gaengige Audioformate.
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from dap_utils.testsignal import testsignal_gitarre


def pcm_kodieren(signal: np.ndarray, bits: int) -> np.ndarray:
    """Verallgemeinerte PCM-Kodierung fuer eine BELIEBIGE Bittiefe
    (nicht nur die festen 16 Bit aus Kapitel 3): quantisiert ein
    Signal im Bereich [-1, 1] auf 2**bits gleich verteilte,
    VORZEICHENBEHAFTETE Ganzzahlstufen."""
    max_wert = 2 ** (bits - 1) - 1
    geclippt = np.clip(signal, -1.0, 1.0)
    return np.round(geclippt * max_wert).astype(np.int64)


def pcm_dekodieren(codes: np.ndarray, bits: int) -> np.ndarray:
    """Kehrt pcm_kodieren() um: Ganzzahl-Codes zurueck in float64 [-1, 1]."""
    max_wert = 2 ** (bits - 1) - 1
    return codes.astype(np.float64) / max_wert


def bitrate_berechnen(samplerate: int, bits: int, kanaele: int) -> int:
    """Die PCM-Bitrate ist denkbar einfach: Samplerate * Bittiefe *
    Anzahl Kanaele - jedes Sample jedes Kanals braucht exakt 'bits'
    Bit, voellig unabhaengig vom Signalinhalt (im Gegensatz zu jedem
    Kompressionsverfahren aus den naechsten Kapiteln)."""
    return samplerate * bits * kanaele


def dateigroesse_mb(bitrate: int, dauer_s: float) -> float:
    """Dateigroesse in Megabyte aus Bitrate und Dauer."""
    return bitrate * dauer_s / 8 / (1024 ** 2)


if __name__ == "__main__":
    # --- PCM bei verschiedenen Bittiefen: Quantisierungsrauschen sichtbar machen ---
    sr, gitarre = testsignal_gitarre(dauer=0.05)

    fig1, achsen1 = plt.subplots(1, 4, figsize=(13, 3.2))
    for ax, bits in zip(achsen1, [16, 8, 4, 2]):
        codes = pcm_kodieren(gitarre, bits)
        zurueck = pcm_dekodieren(codes, bits)
        t = np.arange(len(gitarre)) / sr
        ax.plot(t, gitarre, "gray", alpha=0.4, label="Original")
        ax.plot(t, zurueck, label=f"{bits}-Bit-PCM")
        ax.set_title(f"{bits}-Bit-PCM\n({2**bits} Stufen)", fontsize=9)
        ax.set_xlabel("Zeit (s)")
    achsen1[0].legend(fontsize=6)
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel21_pcm_bittiefen.png"), dpi=120)

    # --- Bitrate und Dateigroesse gaengiger PCM-Formate ---
    formate = [
        ("Telefon (schmalbandig)", 8000, 8, 1),
        ("Sprachaufnahme (Podcast)", 22050, 16, 1),
        ("CD-Qualität", 44100, 16, 2),
        ("DVD-Audio / Studio", 96000, 24, 2),
        ("Hi-Res Audio", 192000, 24, 2),
    ]

    print(f"{'Format':<28}{'Bitrate':>14}{'Dateigröße/Minute':>20}")
    print("-" * 62)
    groessen_fuer_plot = []
    namen_fuer_plot = []
    for name, sr_f, bits_f, kanaele_f in formate:
        bitrate = bitrate_berechnen(sr_f, bits_f, kanaele_f)
        groesse_pro_minute = dateigroesse_mb(bitrate, 60)
        groessen_fuer_plot.append(groesse_pro_minute)
        namen_fuer_plot.append(name)
        print(f"{name:<28}{bitrate/1000:>10.1f} kbit/s{groesse_pro_minute:>15.2f} MB")

    fig2, ax2 = plt.subplots(figsize=(7, 4))
    ax2.barh(namen_fuer_plot, groessen_fuer_plot)
    ax2.set_xlabel("Dateigröße pro Minute (MB)")
    ax2.set_title("Unkomprimiertes PCM: Dateigröße je Format")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel21_dateigroessen.png"), dpi=120)

    print("\nKapitel 21 Demo abgeschlossen, Grafiken gespeichert.")
