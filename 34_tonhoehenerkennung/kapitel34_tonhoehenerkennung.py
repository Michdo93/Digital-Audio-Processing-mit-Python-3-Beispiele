"""
Kapitel 34 - Grundfrequenz- und Tonhoehenerkennung
========================================================
Vertieft die Autokorrelation aus Kapitel 8 zu einer vollstaendigen
Grundfrequenzerkennung, zeigt ihr klassisches Problem (Oktavfehler),
und implementiert einen vereinfachten YIN-Algorithmus, der dieses
Problem gezielt behebt.
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from dap_utils.testsignal import testsignal_gitarre


def zero_crossing_rate(signal: np.ndarray, samplerate: int) -> float:
    """Die Nulldurchgangsrate: wie oft pro Sekunde wechselt das Signal
    sein Vorzeichen. Ein einfaches, aber grobes Merkmal fuer die
    Grundfrequenz - fuer einen reinen Sinuston liefert es exakt die
    doppelte Frequenz (zwei Nulldurchgaenge pro Schwingung), bei
    obertonreichen Klaengen wird die ZCR aber schnell unzuverlaessig,
    da auch Obertoene eigene Nulldurchgaenge erzeugen."""
    vorzeichenwechsel = np.sum(np.abs(np.diff(np.sign(signal))) > 0)
    return vorzeichenwechsel * samplerate / (2 * len(signal))


def autokorrelation_pitch(signal: np.ndarray, samplerate: int,
                           f_min: float = 60.0, f_max: float = 1000.0) -> float:
    """Grundfrequenzschaetzung per Autokorrelation (Kapitel 8),
    diesmal auf einen PLAUSIBLEN Frequenzbereich beschraenkt - das
    verhindert bereits viele, aber nicht alle Fehldetektionen."""
    tau_min = int(samplerate / f_max)
    tau_max = min(int(samplerate / f_min), len(signal) - 1)

    r = np.array([np.sum(signal[:len(signal) - tau] * signal[tau:])
                  for tau in range(tau_min, tau_max)])
    tau_bestes = np.argmax(r) + tau_min
    return samplerate / tau_bestes


def yin_differenzfunktion(signal: np.ndarray, tau_max: int) -> np.ndarray:
    """Die YIN-Differenzfunktion (de Cheveigne & Kawahara, 2002):
    statt einer Aehnlichkeit (Autokorrelation, hohe Werte = aehnlich)
    wird eine UNAEHNLICHKEIT berechnet (niedrige Werte = aehnlich):
        d(tau) = sum( (x[j] - x[j+tau])^2 )
    Bei der wahren Periode ist d(tau) nahe Null - das Signal
    unterscheidet sich kaum von seiner eigenen, um die Periode
    verschobenen Kopie."""
    d = np.zeros(tau_max)
    for tau in range(1, tau_max):
        diff = signal[:len(signal) - tau] - signal[tau:]
        d[tau] = np.sum(diff ** 2)
    return d


def yin_pitch(signal: np.ndarray, samplerate: int, f_min: float = 60.0,
              f_max: float = 1000.0, schwelle: float = 0.15) -> float:
    """Vereinfachter YIN-Algorithmus: Die Differenzfunktion wird
    kumulativ gemittelt normiert (das unterdrueckt den natuerlichen
    Anstieg von d(tau) bei wachsendem tau) und dann das ERSTE
    (kleinste) tau gesucht, dessen normierter Wert unter eine feste
    Schwelle faellt - nicht einfach das globale Minimum wie bei
    reiner Autokorrelation. Das ist der entscheidende Unterschied:
    er verhindert systematisch, dass ein Vielfaches der wahren
    Periode (ein OKTAVFEHLER) gewaehlt wird, da man beim ERSTEN
    guten Kandidaten stehenbleibt, statt beim global besten."""
    tau_max = min(int(samplerate / f_min), len(signal) - 1)
    tau_min = int(samplerate / f_max)

    d = yin_differenzfunktion(signal, tau_max)
    d_normiert = np.ones_like(d)
    laufende_summe = 0.0
    for tau in range(1, tau_max):
        laufende_summe += d[tau]
        d_normiert[tau] = d[tau] * tau / laufende_summe if laufende_summe > 0 else 1.0

    for tau in range(tau_min, tau_max):
        if d_normiert[tau] < schwelle:
            return samplerate / tau, d_normiert
    # Kein Wert unter der Schwelle gefunden -> bestes Gesamtminimum nehmen
    tau_bestes = np.argmin(d_normiert[tau_min:]) + tau_min
    return samplerate / tau_bestes, d_normiert


if __name__ == "__main__":
    sr = 44100
    dauer = 0.05
    t = np.arange(int(sr * dauer)) / sr

    # --- Das eigentliche, klassische Problem: UNBESCHRAENKTE Autokorrelation ---
    ton_220 = 0.3 * np.sin(2 * np.pi * 220 * t) + 1.0 * np.sin(2 * np.pi * 440 * t)
    r_unbeschraenkt = np.array([np.sum(ton_220[:len(ton_220) - tau] * ton_220[tau:])
                                  for tau in range(1, 400)])
    tau_naiv = np.argmax(r_unbeschraenkt) + 1
    print("Naive Autokorrelation OHNE Bereichsbeschränkung (Suche ab τ=1):")
    print(f"  Gewähltes τ = {tau_naiv} Samples -> 'Grundfrequenz' = {sr/tau_naiv:.0f} Hz "
          f"(Unsinn - τ=1 ist einfach immer am 'ähnlichsten')")
    print("  Das ist der eigentliche Grund, warum man IMMER einen plausiblen")
    print("  Frequenzbereich vorgeben muss, bevor man das Maximum sucht.\n")

    # --- Ein Ton, bei dem die 2. Harmonische STAERKER als die Grundfrequenz ist ---
    tueckischer_ton = (
        0.3 * np.sin(2 * np.pi * 220 * t)      # Grundfrequenz, schwach
        + 1.0 * np.sin(2 * np.pi * 440 * t)    # 2. Harmonische, STARK
        + 0.2 * np.sin(2 * np.pi * 660 * t)
    )

    zcr = zero_crossing_rate(tueckischer_ton, sr)
    f0_autokorr = autokorrelation_pitch(tueckischer_ton, sr)
    f0_yin, d_normiert = yin_pitch(tueckischer_ton, sr)

    print("Testton: Grundfrequenz 220 Hz, aber 2. Harmonische (440 Hz) ist STÄRKER\n")
    print(f"Zero-Crossing-Rate (rohe Schätzung): {zcr:.1f} Hz")
    print(f"Autokorrelation:  geschätzte Grundfrequenz = {f0_autokorr:.1f} Hz "
          f"{'(FALSCH - Oktavfehler!)' if abs(f0_autokorr - 220) > 20 else '(richtig)'}")
    print(f"YIN:              geschätzte Grundfrequenz = {f0_yin:.1f} Hz "
          f"{'(richtig)' if abs(f0_yin - 220) < 20 else '(falsch)'}")

    # --- Testreihe: mehrere echte Frequenzen, jeweils mit starker 2. Harmonischer ---
    print(f"\n{'Wahre f0':>10}{'Autokorrelation':>18}{'YIN':>12}")
    testfrequenzen = [110, 165, 220, 330, 440]
    ergebnisse_autokorr = []
    ergebnisse_yin = []
    for f0_wahr in testfrequenzen:
        signal = (0.3 * np.sin(2 * np.pi * f0_wahr * t)
                  + 1.0 * np.sin(2 * np.pi * 2 * f0_wahr * t))
        f_auto = autokorrelation_pitch(signal, sr)
        f_yin, _ = yin_pitch(signal, sr)
        ergebnisse_autokorr.append(f_auto)
        ergebnisse_yin.append(f_yin)
        print(f"{f0_wahr:>9} Hz{f_auto:>15.1f} Hz{f_yin:>10.1f} Hz")

    fig1, ax1 = plt.subplots(figsize=(7, 5))
    ax1.plot(testfrequenzen, testfrequenzen, "k--", label="Ideal (perfekt erkannt)")
    ax1.plot(testfrequenzen, ergebnisse_autokorr, "o-", label="Autokorrelation")
    ax1.plot(testfrequenzen, ergebnisse_yin, "s-", label="YIN")
    ax1.set_xlabel("Wahre Grundfrequenz (Hz)")
    ax1.set_ylabel("Geschätzte Grundfrequenz (Hz)")
    ax1.set_title("Oktavfehler: Autokorrelation vs. YIN bei starker 2. Harmonischer")
    ax1.legend()
    ax1.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel34_oktavfehler.png"), dpi=120)

    # --- YIN an unserem echten Gitarrenton ---
    _, gitarre = testsignal_gitarre(dauer=0.05)
    f0_gitarre, d_gitarre = yin_pitch(gitarre, sr)
    print(f"\nUnser Karplus-Strong-Gitarrenton (Ziel: 440 Hz): YIN schätzt {f0_gitarre:.1f} Hz")

    fig2, ax2 = plt.subplots(figsize=(7, 4))
    tau_achse = np.arange(len(d_gitarre)) / sr * 1000
    ax2.plot(tau_achse, d_gitarre)
    ax2.axhline(0.15, color="gray", linestyle="--", label="Schwelle (0.15)")
    ax2.set_xlim(0, 10)
    ax2.set_xlabel("Verschiebung τ (ms)")
    ax2.set_ylabel("Normierte YIN-Differenzfunktion")
    ax2.set_title("YIN-Differenzfunktion unseres Gitarrentons")
    ax2.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel34_yin_differenzfunktion.png"), dpi=120)

    print("\nKapitel 34 Demo abgeschlossen, Grafiken gespeichert.")
