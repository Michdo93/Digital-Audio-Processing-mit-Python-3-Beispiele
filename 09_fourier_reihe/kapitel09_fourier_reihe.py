"""
Kapitel 9 - Fourier-Reihe und Fourier-Transformation fuer Audiosignale
============================================================================
Berechnet die Fourier-Reihen-Koeffizienten eines periodischen Signals
direkt aus der Definition (als numerische Approximation des Integrals
ueber eine Periode) und rekonstruiert das Signal daraus - ganz ohne
FFT, die erst in Kapitel 11 eingefuehrt wird.
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt


def fourier_koeffizienten(signal: np.ndarray, samplerate: int, grundfrequenz: float,
                           anzahl_harmonische: int) -> tuple:
    """Berechnet die reellen Fourier-Reihen-Koeffizienten a_k, b_k eines
    (naeherungsweise) periodischen Signals ueber genau eine Grundperiode:

        a_k = (2/T) * Integral( x(t) * cos(2*pi*k*f0*t) dt )
        b_k = (2/T) * Integral( x(t) * sin(2*pi*k*f0*t) dt )

    Das Integral wird hier als Riemann-Summe ueber die Samples einer
    Periode angenaehert - fuer genuegend hohe Samplerate eine sehr
    gute Naeherung."""
    T = 1.0 / grundfrequenz
    n_periode = int(round(samplerate * T))
    periode = signal[:n_periode]
    t = np.arange(n_periode) / samplerate

    a0 = 2.0 / T * np.sum(periode) / samplerate
    a = np.zeros(anzahl_harmonische + 1)
    b = np.zeros(anzahl_harmonische + 1)
    a[0] = a0
    for k in range(1, anzahl_harmonische + 1):
        a[k] = 2.0 / T * np.sum(periode * np.cos(2 * np.pi * k * grundfrequenz * t)) / samplerate
        b[k] = 2.0 / T * np.sum(periode * np.sin(2 * np.pi * k * grundfrequenz * t)) / samplerate
    return a, b


def fourier_rekonstruktion(a: np.ndarray, b: np.ndarray, grundfrequenz: float,
                            t: np.ndarray) -> np.ndarray:
    """Baut ein Signal aus seinen Fourier-Reihen-Koeffizienten wieder
    zusammen:
        x(t) = a0/2 + sum_k [ a_k*cos(2*pi*k*f0*t) + b_k*sin(2*pi*k*f0*t) ]
    Je mehr Harmonische (je groesser k_max) verwendet werden, desto
    genauer die Rekonstruktion."""
    ergebnis = np.full_like(t, a[0] / 2)
    for k in range(1, len(a)):
        ergebnis += a[k] * np.cos(2 * np.pi * k * grundfrequenz * t)
        ergebnis += b[k] * np.sin(2 * np.pi * k * grundfrequenz * t)
    return ergebnis


if __name__ == "__main__":
    samplerate = 44100
    grundfrequenz = 100.0  # bewusst niedrig gewaehlt, damit wenige Harmonische reichen

    # --- Ein Rechtecksignal als klassisches Lehrbuchbeispiel ---
    dauer = 3 / grundfrequenz  # drei volle Perioden
    t = np.arange(int(samplerate * dauer)) / samplerate
    rechteck = np.sign(np.sin(2 * np.pi * grundfrequenz * t))

    for anzahl_harm in [1, 3, 9, 25]:
        a, b = fourier_koeffizienten(rechteck, samplerate, grundfrequenz, anzahl_harm)
        print(f"{anzahl_harm:2d} Harmonische: a_k (gerade Terme) = {np.round(a[:5], 3)}, "
              f"b_k (ungerade Terme) = {np.round(b[:5], 3)}")

    fig1, achsen1 = plt.subplots(2, 2, figsize=(10, 6))
    for ax, anzahl_harm in zip(achsen1.flat, [1, 3, 9, 25]):
        a, b = fourier_koeffizienten(rechteck, samplerate, grundfrequenz, anzahl_harm)
        rekonstruiert = fourier_rekonstruktion(a, b, grundfrequenz, t)
        ax.plot(t * 1000, rechteck, "gray", alpha=0.5, label="Original (Rechteck)")
        ax.plot(t * 1000, rekonstruiert, label=f"{anzahl_harm} Harmonische")
        ax.set_title(f"Rekonstruktion mit {anzahl_harm} Harmonischen")
        ax.set_xlabel("Zeit (ms)")
        ax.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel09_rechteck_rekonstruktion.png"), dpi=120)

    # --- Unser eigener Akkord: nur bekannte Frequenzen sollten grosse Koeffizienten liefern ---
    grundfrequenz2 = 440.0
    dauer2 = 4 / grundfrequenz2
    t2 = np.arange(int(samplerate * dauer2)) / samplerate
    akkord = (
        1.0 * np.sin(2 * np.pi * 440 * t2)
        + 0.5 * np.sin(2 * np.pi * 880 * t2)
        + 0.25 * np.sin(2 * np.pi * 1320 * t2)
    )

    a2, b2 = fourier_koeffizienten(akkord, samplerate, grundfrequenz2, anzahl_harmonische=6)
    amplituden = np.sqrt(a2 ** 2 + b2 ** 2)
    print("\nAkkord aus 440/880/1320 Hz (1./2./3. Harmonische):")
    for k, amp in enumerate(amplituden):
        print(f"  Harmonische {k} ({k*grundfrequenz2:.0f} Hz): Amplitude = {amp:.3f}")

    fig2, ax2 = plt.subplots(figsize=(7, 4))
    ax2.bar(np.arange(len(amplituden)) * grundfrequenz2, amplituden, width=60)
    ax2.set_xlabel("Frequenz (Hz)")
    ax2.set_ylabel("Amplitude des Koeffizienten")
    ax2.set_title("Fourier-Koeffizienten unseres 440/880/1320-Hz-Akkords")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel09_akkord_koeffizienten.png"), dpi=120)

    print("\nKapitel 9 Demo abgeschlossen, Grafiken gespeichert.")
