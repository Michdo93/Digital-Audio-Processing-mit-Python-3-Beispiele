"""
Kapitel 13 - Fensterfunktionen fuer Audio
================================================
Demonstriert spektrales Verschmieren (spectral leakage) bei einem
einfachen Rechteckfenster und vergleicht Hann-, Hamming- und
Blackman-Fenster anhand ihrer eigenen Frequenzantwort und ihrer
Wirkung auf ein Testsignal.
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt


def rechteckfenster(n: int) -> np.ndarray:
    """Das 'Nichtstun': einfach n Samples unveraendert uebernehmen -
    entspricht implizit einer Multiplikation mit einer Rechteckfunktion
    (uberall 1). Genau das passiert, wenn man ein Signal einfach ohne
    Fensterfunktion abschneidet."""
    return np.ones(n)


def spektrum_db(fenster_signal: np.ndarray, n_fft: int = 4096) -> tuple:
    """Berechnet das (Zero-Padding-verfeinerte) Amplitudenspektrum eines
    Fensters in Dezibel, normiert auf den Hauptkeulen-Spitzenwert -
    so werden Haupt- und Nebenkeulen gut vergleichbar."""
    spektrum = np.abs(np.fft.rfft(fenster_signal, n=n_fft))
    spektrum_db_wert = 20 * np.log10(spektrum / np.max(spektrum) + 1e-12)
    freq_bins = np.fft.rfftfreq(n_fft, d=1.0)
    return freq_bins, spektrum_db_wert


if __name__ == "__main__":
    fenstergroesse = 64

    fenster = {
        "Rechteck": rechteckfenster(fenstergroesse),
        "Hann": np.hanning(fenstergroesse),
        "Hamming": np.hamming(fenstergroesse),
        "Blackman": np.blackman(fenstergroesse),
    }

    # --- Die Fensterfunktionen selbst im Zeitbereich ---
    fig1, ax1 = plt.subplots(figsize=(7, 4))
    for name, w in fenster.items():
        ax1.plot(w, label=name)
    ax1.set_xlabel("Sample")
    ax1.set_ylabel("Gewicht")
    ax1.set_title("Fensterfunktionen im Zeitbereich")
    ax1.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel13_fenster_zeitbereich.png"), dpi=120)

    # --- Ihre eigene Frequenzantwort: Hauptkeule vs. Nebenkeulen ---
    fig2, ax2 = plt.subplots(figsize=(8, 5))
    for name, w in fenster.items():
        freqs, db = spektrum_db(w)
        ax2.plot(freqs * fenstergroesse, db, label=name)  # in "Bins" statt Hz normiert
    ax2.set_xlim(0, 10)
    ax2.set_ylim(-100, 5)
    ax2.set_xlabel("Abstand von der Mittenfrequenz (Bins)")
    ax2.set_ylabel("Amplitude (dB, normiert)")
    ax2.set_title("Frequenzantwort der Fenster: Hauptkeulenbreite vs. Nebenkeulendämpfung")
    ax2.legend()
    ax2.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel13_fenster_frequenzantwort.png"), dpi=120)

    # --- Spektrales Verschmieren an einem konkreten Testton ---
    samplerate = 1000
    n = 128
    # Frequenz bewusst NICHT als exaktes Vielfaches von samplerate/n gewaehlt
    frequenz = 103.7
    t = np.arange(n) / samplerate
    testton = np.sin(2 * np.pi * frequenz * t)

    fig3, achsen3 = plt.subplots(1, len(fenster), figsize=(13, 3.2))
    fenster_n = {
        "Rechteck": rechteckfenster(n),
        "Hann": np.hanning(n),
        "Hamming": np.hamming(n),
        "Blackman": np.blackman(n),
    }
    for ax, (name, w) in zip(achsen3, fenster_n.items()):
        gefenstert = testton * w
        spektrum = np.abs(np.fft.rfft(gefenstert, n=2048))
        freqs = np.fft.rfftfreq(2048, 1 / samplerate)
        ax.plot(freqs, 20 * np.log10(spektrum / np.max(spektrum) + 1e-12))
        ax.set_xlim(0, 300)
        ax.set_ylim(-80, 5)
        ax.axvline(frequenz, color="red", linestyle="--", alpha=0.5, linewidth=0.8)
        ax.set_title(name, fontsize=9)
        ax.set_xlabel("Frequenz (Hz)")
    achsen3[0].set_ylabel("Amplitude (dB)")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel13_verschmieren_vergleich.png"), dpi=120)

    print("Kapitel 13 Demo abgeschlossen, Grafiken gespeichert.")
