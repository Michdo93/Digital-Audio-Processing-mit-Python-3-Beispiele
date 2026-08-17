"""
Kapitel 19 - Tiefpass, Hochpass, Bandpass, Bandsperre
===========================================================
Implementiert den Filterentwurf per Fenstermethode: aus der idealen
(unendlich langen) Sinc-Impulsantwort wird per Fensterfunktion ein
praktikabler, endlicher FIR-Tiefpass. Hochpass, Bandpass und
Bandsperre werden daraus durch Spektralinversion bzw. Kombination
abgeleitet.
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from dap_utils.testsignal import testsignal_gitarre


def tiefpass_entwerfen(grenzfrequenz: float, samplerate: int, laenge: int) -> np.ndarray:
    """Entwirft einen FIR-Tiefpass per Fenstermethode:
    1. Die IDEALE Tiefpass-Impulsantwort ist ein (unendlich langer,
       nichtkausaler) Sinc: h[n] = 2*fc/fs * sinc(2*fc/fs * (n - M/2))
    2. Diese wird mit einem Hann-Fenster (Kapitel 13) auf 'laenge'
       Samples zugeschnitten - das macht den Filter endlich (FIR) und
       kausal (das Maximum liegt in der Mitte des Fensters, nicht bei
       n=0, das entspricht einer festen Verzoegerung um laenge/2
       Samples).
    3. Normierung, damit ein Gleichsignal (0 Hz) unveraendert
       durchgelassen wird."""
    fc_normiert = grenzfrequenz / samplerate
    n = np.arange(laenge) - (laenge - 1) / 2
    h_ideal = 2 * fc_normiert * np.sinc(2 * fc_normiert * n)
    fenster = np.hanning(laenge)
    h = h_ideal * fenster
    return h / np.sum(h)


def hochpass_entwerfen(grenzfrequenz: float, samplerate: int, laenge: int) -> np.ndarray:
    """Hochpass per SPEKTRALINVERSION: Ein Hochpass laesst genau das
    durch, was ein Tiefpass mit derselben Grenzfrequenz UNTERDRUECKT.
    Zieht man die Tiefpass-Impulsantwort von einem einzelnen Impuls
    (delta-Funktion) ab, bleibt genau der komplementaere
    Frequenzbereich uebrig."""
    h_tief = tiefpass_entwerfen(grenzfrequenz, samplerate, laenge)
    delta = np.zeros(laenge)
    delta[(laenge - 1) // 2] = 1.0  # Impuls in der Mitte (passend zur Tiefpass-Verzoegerung)
    return delta - h_tief


def bandpass_entwerfen(f_unten: float, f_oben: float, samplerate: int, laenge: int) -> np.ndarray:
    """Bandpass = Tiefpass bei f_oben MINUS Tiefpass bei f_unten:
    Alles unterhalb f_unten wird durch den Tiefpass bei f_unten UND
    bei f_oben durchgelassen (hebt sich in der Subtraktion auf),
    alles zwischen f_unten und f_oben nur vom Tiefpass bei f_oben -
    bleibt also stehen. Alles oberhalb f_oben wird von keinem der
    beiden Tiefpaesse durchgelassen."""
    h_ober = tiefpass_entwerfen(f_oben, samplerate, laenge)
    h_unter = tiefpass_entwerfen(f_unten, samplerate, laenge)
    return h_ober - h_unter


def bandsperre_entwerfen(f_unten: float, f_oben: float, samplerate: int, laenge: int) -> np.ndarray:
    """Bandsperre per Spektralinversion des Bandpasses - laesst genau
    das durch, was der entsprechende Bandpass unterdrueckt."""
    h_band = bandpass_entwerfen(f_unten, f_oben, samplerate, laenge)
    delta = np.zeros(laenge)
    delta[(laenge - 1) // 2] = 1.0
    return delta - h_band


def frequenzgang(h: np.ndarray, samplerate: int, n_fft: int = 4096) -> tuple:
    H = np.fft.rfft(h, n=n_fft)
    freqs = np.fft.rfftfreq(n_fft, 1 / samplerate)
    return freqs, np.abs(H)


if __name__ == "__main__":
    sr = 44100
    laenge = 201  # ungerade Laenge, damit die Filtermitte exakt auf einem Sample liegt

    tiefpass = tiefpass_entwerfen(1000, sr, laenge)
    hochpass = hochpass_entwerfen(1000, sr, laenge)
    bandpass = bandpass_entwerfen(500, 2000, sr, laenge)
    bandsperre = bandsperre_entwerfen(500, 2000, sr, laenge)

    fig1, achsen1 = plt.subplots(figsize=(8, 5))
    for h, name in [(tiefpass, "Tiefpass (fc=1000 Hz)"), (hochpass, "Hochpass (fc=1000 Hz)"),
                    (bandpass, "Bandpass (500-2000 Hz)"), (bandsperre, "Bandsperre (500-2000 Hz)")]:
        freqs, H = frequenzgang(h, sr)
        achsen1.plot(freqs, 20 * np.log10(H + 1e-6), label=name)
    achsen1.set_xlim(0, 5000)
    achsen1.set_ylim(-80, 5)
    achsen1.set_xlabel("Frequenz (Hz)")
    achsen1.set_ylabel("Verstärkung (dB)")
    achsen1.set_title("Frequenzgang aller vier Filtertypen")
    achsen1.legend(fontsize=8)
    achsen1.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel19_frequenzgaenge.png"), dpi=120)

    # --- Anwendung auf unseren Gitarrenton: ein einfacher 3-Band-Equalizer ---
    sr2, gitarre = testsignal_gitarre(dauer=0.3)
    laenge_eq = 201

    baender = {
        "Bass (< 300 Hz)": tiefpass_entwerfen(300, sr2, laenge_eq),
        "Mitten (300-2000 Hz)": bandpass_entwerfen(300, 2000, sr2, laenge_eq),
        "Höhen (> 2000 Hz)": hochpass_entwerfen(2000, sr2, laenge_eq),
    }

    fig2, achsen2 = plt.subplots(1, 3, figsize=(11, 3.5))
    for ax, (name, h) in zip(achsen2, baender.items()):
        band_signal = np.convolve(gitarre, h, mode="same")
        t = np.arange(len(band_signal)) / sr2
        ax.plot(t, band_signal)
        ax.set_title(name, fontsize=9)
        ax.set_xlabel("Zeit (s)")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel19_equalizer_baender.png"), dpi=120)

    # Baender wieder zusammenmischen sollte (bis auf Filter-Ungenauigkeiten) das Original ergeben
    summe = sum(np.convolve(gitarre, h, mode="same") for h in baender.values())
    fehler = np.std(summe - gitarre)
    print(f"Summe aller drei Bänder vs. Original: Standardabweichung der Differenz = {fehler:.4f}")
    print(f"(zum Vergleich, Standardabweichung des Originals: {np.std(gitarre):.4f})")

    print("\nKapitel 19 Demo abgeschlossen, Grafiken gespeichert.")
