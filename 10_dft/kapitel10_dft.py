"""
Kapitel 10 - Diskrete Fourier-Transformation (DFT)
========================================================
Implementiert die DFT direkt aus ihrer Definition (als Doppelsumme,
bzw. vektorisiert als Matrixmultiplikation) und verifiziert das
Ergebnis gegen numpy.fft.fft.
"""
import os
import sys
import time
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from dap_utils.testsignal import testsignal_gitarre


def dft_direkt(x: np.ndarray) -> np.ndarray:
    """Die DFT direkt aus der Definition, mit verschachtelten Schleifen:
        X[k] = sum_n x[n] * exp(-i*2*pi*k*n/N)
    Aufwand: O(N^2) - fuer jede der N Ausgabefrequenzen eine komplette
    Summe ueber alle N Eingabesamples. Absichtlich langsam, um den
    Kontrast zur FFT in Kapitel 11 spaeter deutlich zu machen."""
    N = len(x)
    X = np.zeros(N, dtype=complex)
    for k in range(N):
        summe = 0j
        for n in range(N):
            summe += x[n] * np.exp(-2j * np.pi * k * n / N)
        X[k] = summe
    return X


def dft_matrix(x: np.ndarray) -> np.ndarray:
    """Dieselbe DFT, aber vektorisiert als Matrixmultiplikation mit der
    DFT-Matrix W (W[k,n] = exp(-i*2*pi*k*n/N)) - immer noch O(N^2)
    Rechenaufwand, aber durch numpy stark beschleunigt, da die
    Python-Schleifen wegfallen."""
    N = len(x)
    n = np.arange(N)
    k = n.reshape((N, 1))
    W = np.exp(-2j * np.pi * k * n / N)
    return W @ x


def frequenzachse(N: int, samplerate: int) -> np.ndarray:
    """Ordnet jedem DFT-Ausgabeindex k seine tatsaechliche Frequenz in
    Hz zu: f_k = k * samplerate / N."""
    return np.arange(N) * samplerate / N


if __name__ == "__main__":
    # --- Verifikation gegen numpy.fft.fft an einem kleinen Beispiel ---
    rng = np.random.default_rng(0)
    test_signal = rng.normal(0, 1, 64)

    X_direkt = dft_direkt(test_signal)
    X_matrix = dft_matrix(test_signal)
    X_numpy = np.fft.fft(test_signal)

    print("Max. Abweichung dft_direkt vs. numpy.fft.fft:", np.max(np.abs(X_direkt - X_numpy)))
    print("Max. Abweichung dft_matrix vs. numpy.fft.fft:", np.max(np.abs(X_matrix - X_numpy)))

    # --- Laufzeitvergleich bei wachsender Signallaenge ---
    print("\nLaufzeitvergleich (Sekunden):")
    for N in [64, 256, 1024]:
        signal_n = rng.normal(0, 1, N)
        t0 = time.time()
        dft_direkt(signal_n)
        t_direkt = time.time() - t0

        t0 = time.time()
        dft_matrix(signal_n)
        t_matrix = time.time() - t0

        t0 = time.time()
        np.fft.fft(signal_n)
        t_fft = time.time() - t0

        print(f"  N={N:5d}: direkt={t_direkt:.4f}s, matrix={t_matrix:.5f}s, numpy.fft={t_fft:.6f}s")

    # --- DFT unseres Akkord-Ausschnitts: Frequenzen wiederfinden ---
    sr = 44100
    dauer = 4 / 440.0  # vier volle Perioden der Grundfrequenz
    t = np.arange(int(sr * dauer)) / sr
    akkord = (
        1.0 * np.sin(2 * np.pi * 440 * t)
        + 0.5 * np.sin(2 * np.pi * 880 * t)
        + 0.25 * np.sin(2 * np.pi * 1320 * t)
    )

    X = dft_matrix(akkord)
    freqs = frequenzachse(len(akkord), sr)
    amplitude = np.abs(X) / len(akkord) * 2  # Normierung auf die urspruengliche Amplitude

    # Nur die untere Haelfte des Spektrums zeigen (obere Haelfte ist gespiegelt, siehe Text)
    halbe_laenge = len(freqs) // 2

    fig1, achsen1 = plt.subplots(1, 2, figsize=(10, 3.5))
    achsen1[0].plot(t * 1000, akkord)
    achsen1[0].set_title("Akkord im Zeitbereich")
    achsen1[0].set_xlabel("Zeit (ms)")
    achsen1[1].stem(freqs[:halbe_laenge], amplitude[:halbe_laenge], basefmt=" ")
    achsen1[1].set_xlim(0, 2000)
    achsen1[1].set_title("DFT-Amplitudenspektrum")
    achsen1[1].set_xlabel("Frequenz (Hz)")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel10_dft_spektrum.png"), dpi=120)

    staerkste_bins = np.argsort(amplitude[:halbe_laenge])[::-1][:3]
    print("\nStärkste 3 Frequenzen im Akkord-Spektrum:")
    for bin_idx in sorted(staerkste_bins):
        print(f"  {freqs[bin_idx]:.1f} Hz, Amplitude {amplitude[bin_idx]:.3f}")

    print("\nKapitel 10 Demo abgeschlossen, Grafik gespeichert.")
