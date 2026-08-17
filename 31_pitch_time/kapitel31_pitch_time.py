"""
Kapitel 31 - Pitch-Shifting und Time-Stretching
=====================================================
Implementiert Time-Stretching per Overlap-Add (OLA) - Tempo aendern,
ohne die Tonhoehe zu veraendern - und kombiniert es mit einfacher
Resampling-Zeitskalierung (Kapitel 4) zu echtem Pitch-Shifting:
Tonhoehe aendern, ohne das Tempo zu veraendern.
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from dap_utils.testsignal import testsignal_gitarre


def zeitdehnen_ola(signal: np.ndarray, faktor: float, fenstergroesse: int = 1024,
                    hop_analyse: int = 256) -> np.ndarray:
    """Time-Stretching per Overlap-Add (OLA): Das Signal wird in
    ueberlappende, gefensterte Frames zerlegt (Analyse-Hop
    hop_analyse), die Frames werden UNVERAENDERT uebernommen, aber im
    Ausgabesignal mit einem ANDEREN Abstand (hop_synthese =
    hop_analyse * faktor) wieder zusammengesetzt. faktor > 1 dehnt das
    Signal (macht es LAENGER), faktor < 1 staucht es (macht es
    KUERZER) - die TONHOEHE bleibt dabei unveraendert, weil jeder
    einzelne Frame seinen ORIGINALEN Inhalt behaelt, nur seine
    Position im Zeitverlauf sich aendert."""
    hop_synthese = int(round(hop_analyse * faktor))
    fenster = np.hanning(fenstergroesse)

    anzahl_frames = (len(signal) - fenstergroesse) // hop_analyse
    ausgabe_laenge = anzahl_frames * hop_synthese + fenstergroesse
    ausgabe = np.zeros(ausgabe_laenge)
    normierung = np.zeros(ausgabe_laenge)

    for i in range(anzahl_frames):
        start_analyse = i * hop_analyse
        frame = signal[start_analyse:start_analyse + fenstergroesse] * fenster

        start_synthese = i * hop_synthese
        ausgabe[start_synthese:start_synthese + fenstergroesse] += frame
        normierung[start_synthese:start_synthese + fenstergroesse] += fenster

    normierung[normierung < 1e-6] = 1.0
    return ausgabe / normierung


def resampling_skalieren(signal: np.ndarray, faktor: float) -> np.ndarray:
    """Zeitskalierung per Resampling (wie Kapitel 4, hier mit linearer
    statt Nearest-Neighbour-Interpolation fuer bessere Qualitaet):
    faktor > 1 staucht das Signal (kuerzer, hoehere Tonhoehe),
    faktor < 1 streckt es (laenger, tiefere Tonhoehe) - TEMPO UND
    TONHOEHE aendern sich dabei zwangslaeufig GEMEINSAM."""
    n_neu = int(len(signal) / faktor)
    alte_indizes = np.arange(n_neu) * faktor
    alte_indizes = np.clip(alte_indizes, 0, len(signal) - 1.001)
    index_unten = alte_indizes.astype(int)
    rest = alte_indizes - index_unten
    return signal[index_unten] * (1 - rest) + signal[index_unten + 1] * rest


def pitch_shift(signal: np.ndarray, halbtoene: float, fenstergroesse: int = 1024,
                 hop_analyse: int = 256) -> np.ndarray:
    """Echtes Pitch-Shifting: TONHOEHE aendern, TEMPO beibehalten.
    Der klassische Trick kombiniert beide bisherigen Werkzeuge:
      1. Zeitdehnen per OLA um den Faktor 'faktor' (aendert NUR die
         Dauer, nicht die Tonhoehe).
      2. Das gedehnte Ergebnis per Resampling wieder auf die
         URSPRUENGLICHE Dauer zurueckstauchen - das aendert zwangslaeufig
         die Tonhoehe um genau 'faktor' mit, waehrend die Dauer wieder
         beim Original ankommt."""
    faktor = 2 ** (halbtoene / 12)
    gedehnt = zeitdehnen_ola(signal, faktor, fenstergroesse, hop_analyse)
    zurueckgestaucht = resampling_skalieren(gedehnt, faktor)
    return zurueckgestaucht


if __name__ == "__main__":
    sr, gitarre = testsignal_gitarre(dauer=0.5)

    # --- Time-Stretching: Dauer aendert sich, Tonhoehe (Grundfrequenz) bleibt ---
    gestreckt = zeitdehnen_ola(gitarre, faktor=1.5)
    gestaucht = zeitdehnen_ola(gitarre, faktor=0.7)

    def grundfrequenz_schaetzen(signal, sr, max_verschiebung=500, min_verschiebung=20):
        r = np.array([np.sum(signal[:len(signal)-k] * signal[k:]) for k in range(1, max_verschiebung)])
        k = np.argmax(r[min_verschiebung:]) + min_verschiebung + 1
        return sr / k

    f0_original = grundfrequenz_schaetzen(gitarre, sr)
    f0_gestreckt = grundfrequenz_schaetzen(gestreckt, sr)
    f0_gestaucht = grundfrequenz_schaetzen(gestaucht, sr)

    print(f"Original:  Dauer={len(gitarre)/sr:.3f}s, geschätzte Grundfrequenz={f0_original:.1f} Hz")
    print(f"Gestreckt: Dauer={len(gestreckt)/sr:.3f}s, geschätzte Grundfrequenz={f0_gestreckt:.1f} Hz")
    print(f"Gestaucht: Dauer={len(gestaucht)/sr:.3f}s, geschätzte Grundfrequenz={f0_gestaucht:.1f} Hz")

    fig1, achsen1 = plt.subplots(3, 1, figsize=(9, 7))
    for ax, signal, titel in zip(
        achsen1, [gitarre, gestreckt, gestaucht],
        [f"Original ({len(gitarre)/sr:.2f}s)", f"Zeitgedehnt x1.5 ({len(gestreckt)/sr:.2f}s)",
         f"Zeitgestaucht x0.7 ({len(gestaucht)/sr:.2f}s)"],
    ):
        t = np.arange(len(signal)) / sr
        ax.plot(t, signal, linewidth=0.5)
        ax.set_title(f"{titel} - f0≈{grundfrequenz_schaetzen(signal, sr):.0f} Hz", fontsize=9)
        ax.set_xlabel("Zeit (s)")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel31_time_stretching.png"), dpi=120)

    # --- Pitch-Shifting: Tonhoehe aendert sich, Dauer bleibt ---
    print()
    for halbtoene in [-12, -5, 0, 7, 12]:
        verschoben = pitch_shift(gitarre, halbtoene)
        f0 = grundfrequenz_schaetzen(verschoben, sr)
        erwartete_f0 = f0_original * 2 ** (halbtoene / 12)
        print(f"Pitch-Shift {halbtoene:+3d} Halbtöne: Dauer={len(verschoben)/sr:.3f}s "
              f"(Original: {len(gitarre)/sr:.3f}s), f0≈{f0:.1f} Hz (erwartet ≈{erwartete_f0:.1f} Hz)")

    fig2, achsen2 = plt.subplots(1, 3, figsize=(11, 3.2))
    for ax, halbtoene in zip(achsen2, [-12, 0, 12]):
        verschoben = pitch_shift(gitarre, halbtoene)
        t = np.arange(len(verschoben)) / sr
        ax.plot(t, verschoben, linewidth=0.5)
        ax.set_title(f"{halbtoene:+d} Halbtöne\nDauer={len(verschoben)/sr:.2f}s", fontsize=9)
        ax.set_xlabel("Zeit (s)")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel31_pitch_shifting.png"), dpi=120)

    print("\nKapitel 31 Demo abgeschlossen, Grafiken gespeichert.")
