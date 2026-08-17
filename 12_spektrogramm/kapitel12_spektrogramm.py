"""
Kapitel 12 - Spektrogramm und Short-Time Fourier Transform (STFT)
=======================================================================
Implementiert die STFT von Grund auf (Signal in ueberlappende Fenster
zerlegen, pro Fenster eine FFT) und zeigt den Zeit-Frequenz-
Aufloesungskompromiss bei unterschiedlichen Fensterlaengen.
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt


def stft(signal: np.ndarray, samplerate: int, fenstergroesse: int, hopgroesse: int) -> tuple:
    """Berechnet die Short-Time Fourier Transform: Das Signal wird in
    ueberlappende Fenster der Laenge fenstergroesse zerlegt (jeweils um
    hopgroesse Samples versetzt), jedes Fenster wird mit einem
    Hann-Fenster gewichtet (vgl. Fensterfunktionen, Kapitel 13) und
    einzeln per FFT transformiert. Das Ergebnis ist eine 2D-Matrix:
    Zeilen = Frequenzen, Spalten = Zeitpunkte."""
    fenster_funktion = np.hanning(fenstergroesse)
    anzahl_fenster = 1 + (len(signal) - fenstergroesse) // hopgroesse

    spektrogramm = np.zeros((fenstergroesse // 2 + 1, anzahl_fenster), dtype=complex)
    for i in range(anzahl_fenster):
        start = i * hopgroesse
        ausschnitt = signal[start:start + fenstergroesse] * fenster_funktion
        spektrum = np.fft.rfft(ausschnitt)
        spektrogramm[:, i] = spektrum

    zeitachse = np.arange(anzahl_fenster) * hopgroesse / samplerate
    frequenzachse = np.fft.rfftfreq(fenstergroesse, 1 / samplerate)
    return spektrogramm, zeitachse, frequenzachse


def erzeuge_tonfolge(samplerate: int) -> np.ndarray:
    """Erzeugt ein Testsignal mit klar wechselndem Frequenzinhalt ueber
    die Zeit: erst 440 Hz, dann 880 Hz, dann 220 Hz - ideal, um zu
    zeigen, dass ein Spektrogramm (anders als eine einzelne FFT ueber
    das GESAMTE Signal) diese zeitliche Abfolge sichtbar macht."""
    dauer_teil = 0.3
    n = int(samplerate * dauer_teil)
    t = np.arange(n) / samplerate
    teil1 = np.sin(2 * np.pi * 440 * t)
    teil2 = np.sin(2 * np.pi * 880 * t)
    teil3 = np.sin(2 * np.pi * 220 * t)
    huellkurve = np.hanning(n)  # weiche Uebergaenge zwischen den Toenen
    return np.concatenate([teil1 * huellkurve, teil2 * huellkurve, teil3 * huellkurve])


if __name__ == "__main__":
    sr = 44100
    tonfolge = erzeuge_tonfolge(sr)

    # --- Warum eine einzige FFT nicht reicht ---
    spektrum_gesamt = np.abs(np.fft.rfft(tonfolge))
    freqs_gesamt = np.fft.rfftfreq(len(tonfolge), 1 / sr)

    fig0, achsen0 = plt.subplots(1, 2, figsize=(10, 3.5))
    achsen0[0].plot(np.arange(len(tonfolge)) / sr, tonfolge)
    achsen0[0].set_title("Tonfolge: 440 Hz -> 880 Hz -> 220 Hz")
    achsen0[0].set_xlabel("Zeit (s)")
    achsen0[1].plot(freqs_gesamt, spektrum_gesamt)
    achsen0[1].set_xlim(0, 1200)
    achsen0[1].set_title("Eine einzige FFT über das GESAMTE Signal\n(zeigt WAS, aber nicht WANN)")
    achsen0[1].set_xlabel("Frequenz (Hz)")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel12_einzelne_fft.png"), dpi=120)

    # --- Spektrogramm derselben Tonfolge ---
    spek, t_achse, f_achse = stft(tonfolge, sr, fenstergroesse=2048, hopgroesse=512)
    amplitude_db = 20 * np.log10(np.abs(spek) + 1e-6)

    fig1, ax1 = plt.subplots(figsize=(8, 4))
    bild = ax1.pcolormesh(t_achse, f_achse, amplitude_db, shading="auto", cmap="magma")
    ax1.set_ylim(0, 1200)
    ax1.set_xlabel("Zeit (s)")
    ax1.set_ylabel("Frequenz (Hz)")
    ax1.set_title("Spektrogramm: WAS und WANN gleichzeitig sichtbar")
    plt.colorbar(bild, ax=ax1, label="Amplitude (dB)")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel12_spektrogramm.png"), dpi=120)

    # --- Zeit-Frequenz-Aufloesungskompromiss ---
    fig2, achsen2 = plt.subplots(1, 3, figsize=(12, 4))
    for ax, fenstergroesse in zip(achsen2, [256, 2048, 16384]):
        spek_i, t_i, f_i = stft(tonfolge, sr, fenstergroesse=fenstergroesse,
                                  hopgroesse=fenstergroesse // 4)
        amplitude_i = 20 * np.log10(np.abs(spek_i) + 1e-6)
        ax.pcolormesh(t_i, f_i, amplitude_i, shading="auto", cmap="magma")
        ax.set_ylim(0, 1200)
        ax.set_title(f"Fenstergröße {fenstergroesse}\n"
                     f"({fenstergroesse/sr*1000:.1f} ms)", fontsize=9)
        ax.set_xlabel("Zeit (s)")
    achsen2[0].set_ylabel("Frequenz (Hz)")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel12_aufloesungskompromiss.png"), dpi=120)

    print("Spektrogramm-Form (Frequenzen x Zeitfenster):", spek.shape)
    print("Kapitel 12 Demo abgeschlossen, Grafiken gespeichert.")
