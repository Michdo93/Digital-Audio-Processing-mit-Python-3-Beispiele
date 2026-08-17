"""
Kapitel 18 - Digitale IIR-Filter
======================================
Implementiert einen einfachen IIR-Tiefpass erster Ordnung
(exponentiell gewichteter gleitender Mittelwert) und vergleicht ihn
mit dem FIR-Mittelwertfilter aus Kapitel 17.
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from dap_utils.testsignal import testsignal_gitarre


def iir_tiefpass_erster_ordnung(x: np.ndarray, a: float) -> np.ndarray:
    """Der einfachste IIR-Filter: ein exponentiell gewichteter
    gleitender Mittelwert (auch 'Leaky Integrator' genannt):
        y[n] = (1-a)*x[n] + a*y[n-1],  0 <= a < 1
    Dasselbe rueckgekoppelte System wie in Kapitel 6 und 15 (dort mit
    etwas anderer Konvention) - hier normiert, damit ein
    Gleichsignal unveraendert durchgelassen wird (Summe der
    Impulsantwort = 1)."""
    y = np.zeros_like(x)
    y[0] = (1 - a) * x[0]
    for n in range(1, len(x)):
        y[n] = (1 - a) * x[n] + a * y[n - 1]
    return y


def iir_impulsantwort(a: float, laenge: int) -> np.ndarray:
    """Berechnet die (theoretisch unendliche, hier auf 'laenge'
    Samples abgeschnittene) Impulsantwort des IIR-Tiefpasses: ein
    einzelner Impuls am Eingang erzeugt eine exponentiell abklingende
    Antwort h[n] = (1-a) * a^n - anders als beim FIR-Filter aus
    Kapitel 17 wird sie nie EXAKT null, nur beliebig klein."""
    n = np.arange(laenge)
    return (1 - a) * a ** n


def frequenzgang_iir(a: float, samplerate: int, n_fft: int = 4096) -> tuple:
    """Frequenzgang ueber eine ausreichend lange (praktisch
    abgeschnittene) Naeherung der unendlichen Impulsantwort - fuer
    |a| deutlich kleiner als 1 klingt sie schnell genug ab, dass eine
    endliche Naeherung sehr genau ist."""
    h_approx = iir_impulsantwort(a, laenge=n_fft)
    H = np.fft.rfft(h_approx, n=n_fft)
    freqs = np.fft.rfftfreq(n_fft, 1 / samplerate)
    return freqs, np.abs(H)


if __name__ == "__main__":
    sr, gitarre = testsignal_gitarre(dauer=0.2)
    rng = np.random.default_rng(3)
    verrauscht = gitarre + rng.normal(0, 0.08, len(gitarre))

    # --- IIR-Tiefpass bei verschiedenen a-Werten ---
    fig1, achsen1 = plt.subplots(1, 3, figsize=(11, 3.2))
    t = np.arange(len(gitarre)) / sr
    achsen1[0].plot(t, verrauscht, linewidth=0.5)
    achsen1[0].set_title("Verrauschtes Signal")
    for ax, a in zip(achsen1[1:], [0.7, 0.95]):
        geglaettet = iir_tiefpass_erster_ordnung(verrauscht, a)
        ax.plot(t, geglaettet, linewidth=0.7)
        ax.set_title(f"IIR-Tiefpass (a={a})")
    for ax in achsen1:
        ax.set_xlabel("Zeit (s)")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel18_iir_glaettung.png"), dpi=120)

    # --- Wie lange dauert es, bis die Impulsantwort praktisch verschwindet? ---
    print("Wie viele Samples, bis die IIR-Impulsantwort auf < 0.1% abgeklungen ist:")
    for a in [0.5, 0.7, 0.9, 0.95, 0.99]:
        h = iir_impulsantwort(a, laenge=100000)
        n_99_9 = np.argmax(h < 0.001 * h[0])
        print(f"  a={a}: nach {n_99_9} Samples ({n_99_9/sr*1000:.2f} ms)")

    # --- Vergleich: IIR (2 Koeffizienten) vs. FIR-Mittelwert (viele Koeffizienten) ---
    a_vergleich = 0.9
    freqs_iir, H_iir = frequenzgang_iir(a_vergleich, sr)

    # FIR-Mittelwert mit vergleichbarer -3dB-Grenzfrequenz (empirisch angenaehert)
    fir_laenge = 15
    b_fir = np.ones(fir_laenge) / fir_laenge
    H_fir = np.abs(np.fft.rfft(b_fir, n=4096))
    freqs_fir = np.fft.rfftfreq(4096, 1 / sr)

    fig2, ax2 = plt.subplots(figsize=(7, 4.5))
    ax2.plot(freqs_iir, 20 * np.log10(H_iir + 1e-6),
             label=f"IIR (a={a_vergleich}), nur 2 Koeffizienten")
    ax2.plot(freqs_fir, 20 * np.log10(H_fir + 1e-6),
             label=f"FIR-Mittelwert ({fir_laenge} Koeffizienten)")
    ax2.set_xlim(0, 5000)
    ax2.set_ylim(-60, 5)
    ax2.set_xlabel("Frequenz (Hz)")
    ax2.set_ylabel("Verstärkung (dB)")
    ax2.set_title("IIR (2 Koeffizienten) vs. FIR (15 Koeffizienten)")
    ax2.legend()
    ax2.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel18_iir_vs_fir.png"), dpi=120)

    # --- Stabilitaet: a < 1 stabil, a >= 1 instabil (vgl. Kapitel 6/15) ---
    sprung = np.ones(200) * 0.5
    y_stabil = iir_tiefpass_erster_ordnung(sprung, a=0.9)
    y_instabil_roh = np.zeros_like(sprung)
    y_instabil_roh[0] = sprung[0]
    for n in range(1, len(sprung)):
        y_instabil_roh[n] = sprung[n] + 1.1 * y_instabil_roh[n - 1]  # a > 1: instabil

    print(f"\nStabiler IIR-Filter (a=0.9): Ausgang konvergiert auf {y_stabil[-1]:.3f}")
    print(f"Instabiles System (a=1.1): letzter Ausgangswert = {y_instabil_roh[-1]:.3e}")

    print("\nKapitel 18 Demo abgeschlossen, Grafiken gespeichert.")
