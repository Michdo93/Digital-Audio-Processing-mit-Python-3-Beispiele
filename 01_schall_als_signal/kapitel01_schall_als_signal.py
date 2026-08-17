"""
Kapitel 1 - Grundlagen: Schall als Signal
=============================================
Demonstriert die physikalischen Grundgroessen von Schall (Amplitude,
Frequenz, Wellenlaenge) sowie den Unterschied zwischen einem reinen Ton
und einem Klang aus mehreren Obertoenen.
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from dap_utils.testsignal import testsignal_synthetisch


def reiner_ton(frequenz: float, dauer: float, samplerate: int = 44100,
               amplitude: float = 1.0) -> np.ndarray:
    """Erzeugt einen reinen Sinuston (nur eine einzige Frequenz) - das
    denkbar einfachste Schallsignal ueberhaupt."""
    t = np.arange(int(samplerate * dauer)) / samplerate
    return amplitude * np.sin(2 * np.pi * frequenz * t)


def wellenlaenge(frequenz: float, schallgeschwindigkeit: float = 343.0) -> float:
    """Berechnet die Wellenlaenge aus Frequenz und Schallgeschwindigkeit
    (in Luft bei ca. 20 Grad Celsius: 343 m/s):
        c = f * lambda  =>  lambda = c / f
    """
    return schallgeschwindigkeit / frequenz


def dezibel_schalldruckpegel(amplitude: np.ndarray, referenz: float = 1.0) -> np.ndarray:
    """Wandelt eine (relative) Amplitude in eine Dezibel-Angabe um -
    eine logarithmische Skala, die der menschlichen Lautstaerke-
    wahrnehmung deutlich naeher kommt als eine lineare Amplitude:
        L = 20 * log10(A / A_referenz)
    """
    return 20 * np.log10(np.maximum(amplitude, 1e-12) / referenz)


if __name__ == "__main__":
    samplerate = 44100

    # --- Amplitude, Frequenz, Wellenlaenge an drei reinen Toenen ---
    frequenzen = [110, 440, 1760]  # A2, A4, A6 - jeweils eine Oktave auseinander
    dauer_kurz = 0.02  # 20ms, damit man einzelne Schwingungen erkennt

    fig1, achsen1 = plt.subplots(1, 3, figsize=(11, 3))
    for ax, f in zip(achsen1, frequenzen):
        ton = reiner_ton(f, dauer_kurz, samplerate)
        t = np.arange(len(ton)) / samplerate * 1000  # in ms
        ax.plot(t, ton)
        ax.set_title(f"{f} Hz\nλ ≈ {wellenlaenge(f):.2f} m")
        ax.set_xlabel("Zeit (ms)")
    achsen1[0].set_ylabel("Amplitude")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel01_reine_toene.png"), dpi=120)

    for f in frequenzen:
        print(f"{f} Hz -> Wellenlaenge {wellenlaenge(f):.3f} m")

    # --- Dezibel-Skala: linear vs. logarithmisch ---
    amplituden = np.array([1.0, 0.5, 0.1, 0.01, 0.001])
    pegel = dezibel_schalldruckpegel(amplituden)
    for a, p in zip(amplituden, pegel):
        print(f"Amplitude {a:>6.3f} -> {p:6.1f} dB")

    fig2, ax2 = plt.subplots(figsize=(6, 4))
    ax2.plot(amplituden, pegel, "o-")
    ax2.set_xlabel("Lineare Amplitude")
    ax2.set_ylabel("Schalldruckpegel (dB)")
    ax2.set_title("Dezibel: eine logarithmische Skala")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel01_dezibel.png"), dpi=120)

    # --- Klangfarbe: reiner Ton vs. Ton + Obertoene ---
    dauer = 0.01
    grundton = reiner_ton(440, dauer, samplerate)
    klang = (
        1.0 * reiner_ton(440, dauer, samplerate)
        + 0.5 * reiner_ton(880, dauer, samplerate)
        + 0.25 * reiner_ton(1320, dauer, samplerate)
    )
    klang /= np.max(np.abs(klang))

    fig3, achsen3 = plt.subplots(1, 2, figsize=(9, 3.5))
    t_ms = np.arange(len(grundton)) / samplerate * 1000
    achsen3[0].plot(t_ms, grundton)
    achsen3[0].set_title("Reiner Ton (440 Hz)")
    achsen3[1].plot(t_ms, klang)
    achsen3[1].set_title("Klang: 440 Hz + Obertöne\n(880 Hz, 1320 Hz)")
    for a in achsen3:
        a.set_xlabel("Zeit (ms)")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel01_klangfarbe.png"), dpi=120)

    # --- Unser Testsignal aus dap_utils zum ersten Mal anzeigen ---
    sr, testsignal = testsignal_synthetisch()
    t_test = np.arange(len(testsignal)) / sr

    fig4, ax4 = plt.subplots(figsize=(9, 3))
    ax4.plot(t_test, testsignal, linewidth=0.5)
    ax4.set_xlabel("Zeit (s)")
    ax4.set_ylabel("Amplitude")
    ax4.set_title("Unser synthetisches Testsignal (Akkord + Rauschen + Klick)")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel01_testsignal.png"), dpi=120)

    print("Kapitel 1 Demo abgeschlossen, Grafiken gespeichert.")
