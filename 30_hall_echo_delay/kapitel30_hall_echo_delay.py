"""
Kapitel 30 - Hall, Echo und Delay-Effekte
================================================
Baut vom einfachen Delay ueber Feedback-Echo bis zum klassischen
Schroeder-Hall (parallele Kammfilter + serielle Allpassfilter) alle
gaengigen algorithmischen Verzoegerungseffekte von Grund auf.
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from dap_utils.testsignal import testsignal_gitarre


def delay_leitung(x: np.ndarray, verzoegerung: int, mischung: float = 0.5) -> np.ndarray:
    """Der einfachste Verzoegerungseffekt: eine einzelne, gedaempfte
    Kopie des Signals, verschoben um 'verzoegerung' Samples (vgl.
    Kapitel 4) und mit dem Original gemischt."""
    verschoben = np.concatenate([np.zeros(verzoegerung), x])[:len(x)]
    return (1 - mischung) * x + mischung * verschoben


def echo_mit_feedback(x: np.ndarray, verzoegerung: int, feedback: float = 0.5,
                       mischung: float = 0.4) -> np.ndarray:
    """Ein Delay MIT Rueckkopplung: Jedes Echo erzeugt beim naechsten
    Durchlauf ein weiteres, leiseres Echo - eine Kette abklingender
    Wiederholungen. y[n] = x[n] + feedback * y[n-D] - strukturell
    identisch zum IIR-Filter aus Kapitel 18, nur mit einer viel
    laengeren Verzoegerung D (Millisekunden statt einem Sample)."""
    y = np.zeros(len(x) + verzoegerung * 8)
    y[:len(x)] = x
    for n in range(verzoegerung, len(y)):
        y[n] += feedback * y[n - verzoegerung]
    trocken = np.concatenate([x, np.zeros(len(y) - len(x))])
    return (1 - mischung) * trocken + mischung * y


def kammfilter(x: np.ndarray, verzoegerung: int, feedback: float = 0.7) -> np.ndarray:
    """Ein Kammfilter (Comb Filter): dieselbe Rueckkopplungsstruktur
    wie echo_mit_feedback, aber mit sehr KURZER Verzoegerung (wenige
    Millisekunden) - dadurch verschmelzen die einzelnen Wiederholungen
    nicht mehr zu hoerbaren Echos, sondern erzeugen eine kammfoermige
    Verstaerkung/Abschwaechung im FREQUENZSPEKTRUM (daher der Name).
    Baustein des Schroeder-Halls weiter unten."""
    y = np.zeros(len(x) + verzoegerung)
    y[:len(x)] = x
    for n in range(verzoegerung, len(y)):
        y[n] += feedback * y[n - verzoegerung]
    return y[:len(x)]


def allpass_filter(x: np.ndarray, verzoegerung: int, g: float = 0.7) -> np.ndarray:
    """Ein Allpassfilter: veraendert (im Idealfall) NICHT das
    Amplitudenspektrum, sondern nur die Phase - er 'verschmiert' das
    Signal zeitlich, ohne es klanglich einzufaerben. Genau das macht
    Allpassfilter ideal, um einem Kammfilter-Hall zusaetzliche
    Diffusitaet zu geben, ohne die kammfoermige Verfaerbung noch zu
    verstaerken:
        y[n] = -g*x[n] + x[n-D] + g*y[n-D]
    """
    y = np.zeros(len(x) + verzoegerung)
    x_gepolstert = np.concatenate([x, np.zeros(verzoegerung)])
    for n in range(len(y)):
        verzoegertes_x = x_gepolstert[n - verzoegerung] if n >= verzoegerung else 0.0
        verzoegertes_y = y[n - verzoegerung] if n >= verzoegerung else 0.0
        y[n] = -g * x_gepolstert[n] + verzoegertes_x + g * verzoegertes_y
    return y[:len(x)]


def schroeder_hall(x: np.ndarray, samplerate: int) -> np.ndarray:
    """Der klassische Schroeder-Hall (1962): vier parallele
    Kammfilter mit bewusst UNTEREINANDER TEILERFREMDEN
    Verzoegerungslaengen (damit sich ihre Kammstrukturen im Spektrum
    nicht gegenseitig verstaerken, sondern gegenseitig auffuellen),
    gefolgt von zwei seriellen Allpassfiltern zur zusaetzlichen
    Diffusion. Dieselbe Grundarchitektur steckt - deutlich verfeinert
    - noch heute in vielen algorithmischen Hall-Plugins."""
    verzoegerungen_ms = [29.7, 37.1, 41.1, 43.7]  # teilerfremde Millisekunden-Werte
    kammfilter_ergebnisse = []
    for ms in verzoegerungen_ms:
        d = int(samplerate * ms / 1000)
        kammfilter_ergebnisse.append(kammfilter(x, d, feedback=0.75))

    summe = sum(kammfilter_ergebnisse) / len(kammfilter_ergebnisse)

    d1 = int(samplerate * 5.0 / 1000)
    d2 = int(samplerate * 1.7 / 1000)
    diffus = allpass_filter(summe, d1, g=0.6)
    diffus = allpass_filter(diffus, d2, g=0.6)
    return diffus


if __name__ == "__main__":
    sr, gitarre = testsignal_gitarre(dauer=0.4)

    verzoegerung_samples = int(sr * 0.25)  # 250ms, deutlich als Echo hoerbar
    delay = delay_leitung(gitarre, verzoegerung_samples, mischung=0.5)
    echo = echo_mit_feedback(gitarre, verzoegerung_samples, feedback=0.5, mischung=0.4)
    hall = schroeder_hall(gitarre, sr)
    hall = hall / np.max(np.abs(hall))

    fig1, achsen1 = plt.subplots(2, 2, figsize=(10, 6))
    for ax, signal, titel in zip(
        achsen1.flat,
        [gitarre, delay, echo, hall],
        ["Original (trocken)", "Einzelnes Delay (250ms)",
         "Echo mit Feedback (250ms, 50%)", "Schroeder-Hall"],
    ):
        t = np.arange(len(signal)) / sr
        ax.plot(t, signal, linewidth=0.5)
        ax.set_title(titel, fontsize=9)
        ax.set_xlabel("Zeit (s)")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel30_effekte_vergleich.png"), dpi=120)

    # --- Kammfilter im Frequenzbereich sichtbar machen ---
    d_kamm = int(sr * 0.003)  # 3ms - im hoerbaren Kammfilter-Bereich, kein Echo mehr
    kamm_ergebnis = kammfilter(gitarre, d_kamm, feedback=0.7)

    spektrum_original = np.abs(np.fft.rfft(gitarre))
    spektrum_kamm = np.abs(np.fft.rfft(kamm_ergebnis))
    freqs = np.fft.rfftfreq(len(gitarre), 1 / sr)

    fig2, ax2 = plt.subplots(figsize=(8, 4.5))
    ax2.plot(freqs, 20 * np.log10(spektrum_original + 1e-6), alpha=0.6, label="Original")
    ax2.plot(freqs, 20 * np.log10(spektrum_kamm + 1e-6), alpha=0.8, label=f"Kammfilter ({d_kamm} Samples)")
    ax2.set_xlim(0, 3000)
    ax2.set_xlabel("Frequenz (Hz)")
    ax2.set_ylabel("Amplitude (dB)")
    ax2.set_title("Kammfilter: charakteristische Kerben im Spektrum")
    ax2.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel30_kammfilter_spektrum.png"), dpi=120)

    erwarteter_kerbenabstand = sr / d_kamm
    print(f"Kammfilter-Verzögerung: {d_kamm} Samples")
    print(f"Erwarteter Abstand der Kerben im Spektrum: {erwarteter_kerbenabstand:.0f} Hz")

    print("\nKapitel 30 Demo abgeschlossen, Grafiken gespeichert.")
