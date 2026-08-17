"""
Kapitel 8 - Korrelation
============================
Implementiert Autokorrelation (Aehnlichkeit eines Signals mit
verschobenen Kopien seiner selbst - Grundlage der
Grundfrequenzerkennung in Kapitel 34) und Kreuzkorrelation
(Aehnlichkeit zweier verschiedener Signale - Grundlage von
Audio-Fingerprinting in Kapitel 37).
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from dap_utils.testsignal import testsignal_gitarre


def autokorrelation(signal: np.ndarray, max_verschiebung: int) -> np.ndarray:
    """Vergleicht ein Signal mit VERSCHOBENEN KOPIEN SEINER SELBST fuer
    Verschiebungen von 0 bis max_verschiebung Samples:
        r[k] = sum_n x[n] * x[n+k]
    Ist das Signal (naeherungsweise) periodisch mit Periode T, zeigt
    r[k] ein deutliches lokales Maximum bei k=T - die Grundlage jeder
    einfachen Grundfrequenzerkennung (Kapitel 34)."""
    n = len(signal)
    r = np.zeros(max_verschiebung)
    for k in range(max_verschiebung):
        r[k] = np.sum(signal[:n - k] * signal[k:])
    return r


def kreuzkorrelation(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Vergleicht zwei VERSCHIEDENE Signale bei allen relativen
    Verschiebungen - liefert ein Maximum an der Stelle, an der beide
    Signale am besten uebereinstimmen. Nutzt np.correlate im Modus
    'full', was alle moeglichen Ueberlappungen liefert."""
    return np.correlate(a, b, mode="full")


def normierte_kreuzkorrelation(signal: np.ndarray, template: np.ndarray) -> np.ndarray:
    """Normierte Kreuzkorrelation mit GLEITENDER (lokaler) Normierung:
    Fuer jede moegliche Position wird nicht nur das Template, sondern
    auch der jeweils ueberlappende Signalausschnitt lokal auf
    Mittelwert 0 und Norm 1 gebracht. Das macht das Ergebnis
    unabhaengig von der lokalen Lautstaerke an der jeweiligen Position -
    wichtig bei einem Signal wie unserem Gitarrenton, dessen Amplitude
    ueber die Zeit stark abklingt (ohne lokale Normierung wuerde die
    naturgemaess lautere Anfangsphase jede Positionssuche verfaelschen).
    Dieselbe Idee wie die normierte Kreuzkorrelation aus dem
    Schwesterbuch zur Bildverarbeitung, hier eindimensional."""
    M = len(template)
    t_norm = (template - np.mean(template))
    t_norm_energie = np.sqrt(np.sum(t_norm ** 2))

    anzahl_positionen = len(signal) - M + 1
    ergebnis = np.full(anzahl_positionen, -1.0)
    for i in range(anzahl_positionen):
        fenster = signal[i:i + M]
        f_norm = fenster - np.mean(fenster)
        f_energie = np.sqrt(np.sum(f_norm ** 2))
        if f_energie > 0 and t_norm_energie > 0:
            ergebnis[i] = np.sum(f_norm * t_norm) / (f_energie * t_norm_energie)
    return ergebnis


if __name__ == "__main__":
    sr, gitarre = testsignal_gitarre(dauer=0.05)

    # --- Autokorrelation zur Periodenschaetzung ---
    max_verschiebung = 500
    r = autokorrelation(gitarre, max_verschiebung)

    # Erstes lokales Maximum nach der Anfangsspitze bei k=0 suchen
    # (die Grundperiode, nicht die triviale Uebereinstimmung bei k=0)
    kandidat = np.argmax(r[50:]) + 50
    geschaetzte_frequenz = sr / kandidat
    print(f"Autokorrelations-Maximum bei Verschiebung k={kandidat} Samples")
    print(f"Geschätzte Grundfrequenz: {geschaetzte_frequenz:.1f} Hz (erwartet: ~440 Hz)")

    fig1, achsen1 = plt.subplots(1, 2, figsize=(9, 3.5))
    t_git = np.arange(len(gitarre)) / sr
    achsen1[0].plot(t_git, gitarre)
    achsen1[0].set_title("Gitarrenton")
    achsen1[1].plot(r)
    achsen1[1].axvline(kandidat, color="red", linestyle="--",
                        label=f"Maximum bei k={kandidat}\n(~{geschaetzte_frequenz:.0f} Hz)")
    achsen1[1].set_title("Autokorrelation")
    achsen1[1].set_xlabel("Verschiebung k (Samples)")
    achsen1[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel08_autokorrelation.png"), dpi=120)

    # --- Kreuzkorrelation: einen bekannten Ausschnitt in einem laengeren Signal finden ---
    sr2, langes_signal = testsignal_gitarre(dauer=0.3)
    start_bekannt = 5000
    laenge_ausschnitt = 800
    ausschnitt = langes_signal[start_bekannt:start_bekannt + laenge_ausschnitt].copy()

    kreuz = normierte_kreuzkorrelation(langes_signal, ausschnitt)
    gefundene_position = np.argmax(kreuz)

    print(f"\nBekannte Position des Ausschnitts: Sample {start_bekannt}")
    print(f"Per Kreuzkorrelation gefundene Position: Sample {gefundene_position}")
    print(f"Korrelationswert an gefundener Position: {kreuz[gefundene_position]:.4f}")

    fig2, achsen2 = plt.subplots(2, 1, figsize=(9, 5))
    t_lang = np.arange(len(langes_signal)) / sr2
    achsen2[0].plot(t_lang, langes_signal, alpha=0.6, label="Gesamtes Signal")
    achsen2[0].axvspan(start_bekannt / sr2, (start_bekannt + laenge_ausschnitt) / sr2,
                        color="orange", alpha=0.4, label="Gesuchter Ausschnitt")
    achsen2[0].set_title("Signal mit markiertem Ausschnitt")
    achsen2[0].legend(fontsize=8)
    achsen2[1].plot(kreuz)
    achsen2[1].axvline(gefundene_position, color="red", linestyle="--",
                        label=f"Maximum -> Position {gefundene_position}")
    achsen2[1].set_title("Normierte Kreuzkorrelation (gleitende Normierung)")
    achsen2[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel08_kreuzkorrelation.png"), dpi=120)

    print("\nKapitel 8 Demo abgeschlossen, Grafiken gespeichert.")
