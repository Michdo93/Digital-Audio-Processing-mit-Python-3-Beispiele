"""
Kapitel 4 - Grundlegende Signaloperationen
================================================
Implementiert die fuenf grundlegenden Operationen auf zeitdiskreten
Signalen: Verschiebung, Skalierung, Spiegelung, Differenzierung und
Integration.
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from dap_utils.testsignal import testsignal_gitarre


def verschieben(signal: np.ndarray, k: int) -> np.ndarray:
    """Verschiebt ein Signal um k Samples. k > 0 verzoegert das Signal
    (Verschiebung nach rechts, y[n] = x[n-k]), k < 0 laesst es
    vorzeitig einsetzen. Neu entstehende Raender werden mit Nullen
    aufgefuellt."""
    ergebnis = np.zeros_like(signal)
    if k > 0:
        ergebnis[k:] = signal[:-k] if k < len(signal) else 0
    elif k < 0:
        ergebnis[:k] = signal[-k:]
    else:
        ergebnis = signal.copy()
    return ergebnis


def skalieren_amplitude(signal: np.ndarray, faktor: float) -> np.ndarray:
    """Amplitudenskalierung: y[n] = faktor * x[n]. faktor > 1 macht das
    Signal lauter, faktor < 1 leiser, ein negativer Faktor kehrt zudem
    die Polaritaet um (Phasenumkehr)."""
    return faktor * signal


def skalieren_zeit(signal: np.ndarray, faktor: float) -> np.ndarray:
    """Zeitskalierung: y[n] = x[faktor * n]. faktor > 1 'staucht' das
    Signal (schneller abgespielt, hoehere Tonhoehe), faktor < 1
    'streckt' es (langsamer, tiefere Tonhoehe). Wir nutzen hier
    Nearest-Neighbour-Interpolation (vgl. Kapitel 7 im Schwesterbuch
    zur Bildverarbeitung) - fuer eine tonhoehenechte Zeitdehnung
    braucht es das aufwendigere Verfahren aus Kapitel 31."""
    n_neu = int(len(signal) / faktor)
    indizes = (np.arange(n_neu) * faktor).astype(int)
    indizes = np.clip(indizes, 0, len(signal) - 1)
    return signal[indizes]


def spiegeln(signal: np.ndarray) -> np.ndarray:
    """Zeitspiegelung (Reversal): y[n] = x[-n], in der Praxis y[n] =
    x[N-1-n] fuer ein Signal endlicher Laenge N - das Signal wird
    rueckwaerts abgespielt."""
    return signal[::-1]


def differenzieren(signal: np.ndarray) -> np.ndarray:
    """Diskrete Differentiation (erste Differenz):
        y[n] = x[n] - x[n-1]
    Verstaerkt schnelle Aenderungen (hohe Frequenzen) und unterdrueckt
    langsame - ein einfacher Hochpass-Effekt."""
    return np.diff(signal, prepend=signal[0])


def integrieren(signal: np.ndarray) -> np.ndarray:
    """Diskrete Integration (laufende Summe):
        y[n] = sum(x[0..n])
    Glaettet schnelle Aenderungen und verstaerkt niederfrequente
    Anteile - ein einfacher Tiefpass-Effekt, das Gegenstueck zur
    Differentiation."""
    return np.cumsum(signal)


if __name__ == "__main__":
    sr, gitarre = testsignal_gitarre(dauer=0.3)
    t = np.arange(len(gitarre)) / sr

    # --- Verschiebung ---
    verschiebung_samples = int(0.05 * sr)  # 50ms
    verschoben = verschieben(gitarre, verschiebung_samples)

    fig1, achsen1 = plt.subplots(1, 2, figsize=(9, 3))
    achsen1[0].plot(t, gitarre)
    achsen1[0].set_title("Original")
    achsen1[1].plot(t, verschoben)
    achsen1[1].set_title(f"Verschoben um {verschiebung_samples} Samples (50ms)")
    for a in achsen1:
        a.set_xlabel("Zeit (s)")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel04_verschiebung.png"), dpi=120)

    # --- Skalierung (Amplitude und Zeit) ---
    laut = skalieren_amplitude(gitarre, 1.5)
    leise = skalieren_amplitude(gitarre, 0.3)
    gestaucht = skalieren_zeit(gitarre, 1.5)  # schneller/hoeher
    gestreckt = skalieren_zeit(gitarre, 0.7)  # langsamer/tiefer

    fig2, achsen2 = plt.subplots(2, 2, figsize=(10, 6))
    achsen2[0, 0].plot(t, np.clip(laut, -1, 1))
    achsen2[0, 0].set_title("Amplitude x1.5 (mit Clipping)")
    achsen2[0, 1].plot(t, leise)
    achsen2[0, 1].set_title("Amplitude x0.3")
    achsen2[1, 0].plot(np.arange(len(gestaucht)) / sr, gestaucht)
    achsen2[1, 0].set_title(f"Zeit gestaucht (x1.5) - {len(gestaucht)} statt {len(gitarre)} Samples")
    achsen2[1, 1].plot(np.arange(len(gestreckt)) / sr, gestreckt)
    achsen2[1, 1].set_title(f"Zeit gestreckt (x0.7) - {len(gestreckt)} statt {len(gitarre)} Samples")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel04_skalierung.png"), dpi=120)

    # --- Spiegelung ---
    rueckwaerts = spiegeln(gitarre)

    fig3, achsen3 = plt.subplots(1, 2, figsize=(9, 3))
    achsen3[0].plot(t, gitarre)
    achsen3[0].set_title("Original")
    achsen3[1].plot(t, rueckwaerts)
    achsen3[1].set_title("Gespiegelt (rückwärts)")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel04_spiegelung.png"), dpi=120)

    # --- Differentiation und Integration ---
    diff = differenzieren(gitarre)
    integ = integrieren(gitarre)
    integ /= np.max(np.abs(integ))  # normieren, sonst waechst die Summe unbegrenzt

    fig4, achsen4 = plt.subplots(1, 3, figsize=(11, 3))
    achsen4[0].plot(t, gitarre)
    achsen4[0].set_title("Original")
    achsen4[1].plot(t, diff)
    achsen4[1].set_title("Differenziert\n(betont schnelle Änderungen)")
    achsen4[2].plot(t, integ)
    achsen4[2].set_title("Integriert (normiert)\n(glättet, betont Tieffrequentes)")
    for a in achsen4:
        a.set_xlabel("Zeit (s)")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel04_diff_integral.png"), dpi=120)

    print("Kapitel 4 Demo abgeschlossen, Grafiken gespeichert.")
