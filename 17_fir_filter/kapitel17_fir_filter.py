"""
Kapitel 17 - Digitale FIR-Filter
======================================
Implementiert FIR-Filter (gleitender Mittelwert als Tiefpass,
Differenzierer als Hochpass) ueber Faltung mit ihren
Filterkoeffizienten, und berechnet ihren Frequenzgang.
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from dap_utils.testsignal import testsignal_gitarre


def fir_filtern(x: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Wendet einen FIR-Filter mit Koeffizienten b auf ein Signal x an:
        y[n] = sum_k b[k] * x[n-k]
    Das ist exakt dieselbe Faltung wie in Kapitel 7 - die
    Filterkoeffizienten b SIND die Impulsantwort des Filters. 'FIR'
    (Finite Impulse Response) bedeutet: diese Impulsantwort hat eine
    ENDLICHE Laenge, im Gegensatz zu den IIR-Filtern aus Kapitel 18."""
    return np.convolve(x, b, mode="same")


def gleitender_mittelwert_koeffizienten(laenge: int) -> np.ndarray:
    """Der einfachste FIR-Tiefpass: das arithmetische Mittel der
    letzten 'laenge' Samples. Alle Koeffizienten sind gleich gross
    (1/laenge) und summieren sich zu 1 (der Filter aendert die
    mittlere Lautstaerke eines Gleichsignals nicht)."""
    return np.ones(laenge) / laenge


def differenzierer_koeffizienten() -> np.ndarray:
    """Der einfachste FIR-Hochpass: die erste Differenz aus Kapitel 4,
    jetzt explizit als 2-Tap-FIR-Filter formuliert:
        y[n] = x[n] - x[n-1]"""
    return np.array([1.0, -1.0])


def frequenzgang(b: np.ndarray, samplerate: int, n_fft: int = 2048) -> tuple:
    """Berechnet den Frequenzgang H(e^jw) eines FIR-Filters: Die
    Filterkoeffizienten SIND die Impulsantwort - ihre (Zero-Padding-
    verfeinerte) DFT ist damit direkt die Uebertragungsfunktion des
    Filters, ausgewertet auf dem Einheitskreis (vgl. Kapitel 15)."""
    H = np.fft.rfft(b, n=n_fft)
    freqs = np.fft.rfftfreq(n_fft, 1 / samplerate)
    return freqs, np.abs(H)


if __name__ == "__main__":
    sr, gitarre = testsignal_gitarre(dauer=0.2)
    rng = np.random.default_rng(3)
    verrauscht = gitarre + rng.normal(0, 0.08, len(gitarre))

    # --- Gleitender Mittelwert als einfacher Tiefpass ---
    # Zur sauberen Demonstration der Rauschunterdrueckung verwenden wir
    # zunaechst REINES Rauschen: Fuer einen laenge-N gleitenden
    # Mittelwert sinkt die Standardabweichung von weissem Rauschen exakt
    # um den Faktor sqrt(N) - ein bekanntes, gut nachpruefbares Resultat.
    reines_rauschen = rng.normal(0, 1.0, 20000)
    for laenge in [5, 15, 45]:
        b_mittelwert = gleitender_mittelwert_koeffizienten(laenge)
        rauschen_gefiltert = fir_filtern(reines_rauschen, b_mittelwert)
        reduktionsfaktor = np.std(reines_rauschen) / np.std(rauschen_gefiltert)
        print(f"Gleitender Mittelwert (Länge {laenge}): Rauschen-Standardabweichung "
              f"um Faktor {reduktionsfaktor:.2f} reduziert (Theorie: sqrt({laenge})={np.sqrt(laenge):.2f})")

    b_kurz = gleitender_mittelwert_koeffizienten(5)
    b_lang = gleitender_mittelwert_koeffizienten(45)
    geglaettet_kurz = fir_filtern(verrauscht, b_kurz)
    geglaettet_lang = fir_filtern(verrauscht, b_lang)

    fig1, achsen1 = plt.subplots(1, 3, figsize=(11, 3.2))
    t = np.arange(len(gitarre)) / sr
    achsen1[0].plot(t, verrauscht, linewidth=0.5)
    achsen1[0].set_title("Verrauschtes Signal")
    achsen1[1].plot(t, geglaettet_kurz, linewidth=0.7)
    achsen1[1].set_title("Gleitender Mittelwert\n(Länge 5)")
    achsen1[2].plot(t, geglaettet_lang, linewidth=0.7)
    achsen1[2].set_title("Gleitender Mittelwert\n(Länge 45)")
    for a in achsen1:
        a.set_xlabel("Zeit (s)")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel17_gleitender_mittelwert.png"), dpi=120)

    # --- Differenzierer als einfacher Hochpass ---
    b_diff = differenzierer_koeffizienten()
    differenziert = fir_filtern(gitarre, b_diff)

    fig2, achsen2 = plt.subplots(1, 2, figsize=(9, 3.5))
    achsen2[0].plot(t, gitarre)
    achsen2[0].set_title("Original")
    achsen2[1].plot(t, differenziert)
    achsen2[1].set_title("Differenzierer-FIR\n(betont schnelle Änderungen)")
    for a in achsen2:
        a.set_xlabel("Zeit (s)")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel17_differenzierer.png"), dpi=120)

    # --- Frequenzgang aller drei Filter ---
    fig3, ax3 = plt.subplots(figsize=(7, 4.5))
    for b, name in [(b_kurz, "Gleitender MW (5)"), (b_lang, "Gleitender MW (45)"),
                    (b_diff, "Differenzierer")]:
        freqs, H = frequenzgang(b, sr)
        ax3.plot(freqs, 20 * np.log10(H + 1e-6), label=name)
    ax3.set_xlim(0, 5000)
    ax3.set_ylim(-60, 5)
    ax3.set_xlabel("Frequenz (Hz)")
    ax3.set_ylabel("Verstärkung (dB)")
    ax3.set_title("Frequenzgang der drei FIR-Filter")
    ax3.legend()
    ax3.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel17_frequenzgang.png"), dpi=120)

    print("\nKapitel 17 Demo abgeschlossen, Grafiken gespeichert.")
