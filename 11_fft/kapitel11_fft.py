"""
Kapitel 11 - Schnelle Fourier-Transformation (FFT)
========================================================
Implementiert den rekursiven Radix-2-Cooley-Tukey-Algorithmus von
Grund auf und vergleicht seine Laufzeit gegen die direkte DFT aus
Kapitel 10 und gegen numpy.fft.fft.
"""
import os
import sys
import time
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))


def fft_rekursiv(x: np.ndarray) -> np.ndarray:
    """Radix-2-Cooley-Tukey-FFT (Decimation in Time), rekursiv.

    Grundidee (Teile und Herrsche): Die DFT der Laenge N laesst sich
    in zwei DFTs der Laenge N/2 aufteilen - eine ueber die Samples an
    GERADEN Positionen, eine ueber die Samples an UNGERADEN Positionen.
    Beide Teil-DFTs werden ueber den "Twiddle-Faktor"
    exp(-2*pi*i*k/N) wieder zur vollen DFT zusammengesetzt (die
    sogenannte "Butterfly"-Operation). Da beide Teil-DFTs wiederum
    dieselbe Aufteilung nutzen koennen, ergibt sich eine Rekursion mit
    Tiefe log2(N) - daher der Name 'schnelle' Fourier-Transformation.

    Voraussetzung: N ist eine Zweierpotenz."""
    N = len(x)
    if N == 1:
        return x.astype(complex)
    if N % 2 != 0:
        raise ValueError("Radix-2-FFT braucht eine Signallaenge, die eine Zweierpotenz ist")

    gerade = fft_rekursiv(x[0::2])
    ungerade = fft_rekursiv(x[1::2])

    twiddle = np.exp(-2j * np.pi * np.arange(N // 2) / N)
    erste_haelfte = gerade + twiddle * ungerade
    zweite_haelfte = gerade - twiddle * ungerade
    return np.concatenate([erste_haelfte, zweite_haelfte])


def naechste_zweierpotenz(n: int) -> int:
    """Rundet n auf die naechstgroessere Zweierpotenz auf - die FFT
    braucht eine Signallaenge, die eine Zweierpotenz ist. Fehlende
    Samples werden ueblicherweise mit Nullen aufgefuellt
    (Zero-Padding)."""
    return 1 << (n - 1).bit_length()


if __name__ == "__main__":
    # --- Verifikation gegen numpy.fft.fft ---
    rng = np.random.default_rng(0)
    test_signal = rng.normal(0, 1, 256)

    X_eigene = fft_rekursiv(test_signal)
    X_numpy = np.fft.fft(test_signal)
    print("Max. Abweichung eigene FFT vs. numpy.fft.fft:", np.max(np.abs(X_eigene - X_numpy)))

    # --- Zero-Padding auf die naechste Zweierpotenz ---
    for n in [100, 1000, 44100]:
        print(f"Signallänge {n:6d} -> aufgefüllt auf {naechste_zweierpotenz(n)} Samples")

    # --- Laufzeitvergleich: direkte DFT (O(N^2)) vs. eigene FFT (O(N log N)) vs. numpy ---
    def dft_direkt(x):
        N = len(x)
        n = np.arange(N)
        k = n.reshape((N, 1))
        return np.exp(-2j * np.pi * k * n / N) @ x

    groessen = [64, 256, 1024, 4096, 16384]
    groessen_dft = [64, 256, 1024, 4096]  # direkte O(N^2)-DFT braecht bei N=16384 zu viel RAM
    zeiten_dft = []
    zeiten_fft_eigen = []
    zeiten_fft_numpy = []

    print("\nLaufzeitvergleich (Sekunden):")
    for N in groessen:
        signal_n = rng.normal(0, 1, N)

        if N in groessen_dft:
            t0 = time.time()
            dft_direkt(signal_n)
            t_dft = time.time() - t0
            zeiten_dft.append(t_dft)
        else:
            t_dft = None

        t0 = time.time()
        fft_rekursiv(signal_n)
        t_fft_eigen = time.time() - t0
        zeiten_fft_eigen.append(t_fft_eigen)

        t0 = time.time()
        np.fft.fft(signal_n)
        t_fft_numpy = time.time() - t0
        zeiten_fft_numpy.append(t_fft_numpy)

        dft_text = f"{t_dft:.4f}s" if t_dft is not None else "(zu groß für O(N²)-Matrix, übersprungen)"
        print(f"  N={N:6d}: DFT direkt={dft_text}, eigene FFT={t_fft_eigen:.5f}s, "
              f"numpy.fft={t_fft_numpy:.6f}s")

    fig1, ax1 = plt.subplots(figsize=(7, 5))
    ax1.loglog(groessen_dft, zeiten_dft, "o-", label="DFT direkt O(N²)")
    ax1.loglog(groessen, zeiten_fft_eigen, "o-", label="Eigene FFT O(N log N)")
    ax1.loglog(groessen, zeiten_fft_numpy, "o-", label="numpy.fft.fft")
    ax1.set_xlabel("Signallänge N")
    ax1.set_ylabel("Laufzeit (s)")
    ax1.set_title("Laufzeitvergleich (log-log): O(N²) vs. O(N log N)")
    ax1.legend()
    ax1.grid(alpha=0.3, which="both")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel11_laufzeitvergleich.png"), dpi=120)

    print("\nKapitel 11 Demo abgeschlossen, Grafik gespeichert.")
