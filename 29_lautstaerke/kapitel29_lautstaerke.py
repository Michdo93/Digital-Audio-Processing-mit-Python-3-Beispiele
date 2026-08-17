"""
Kapitel 29 - Lautstaerke, Normalisierung, Dynamikkompression
==================================================================
Implementiert Peak- und RMS-Normalisierung sowie einen einfachen
Dynamikkompressor (Threshold, Ratio, Attack/Release) von Grund auf.
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from dap_utils.testsignal import testsignal_gitarre


def dbfs(wert: float) -> float:
    """Wandelt eine lineare Amplitude in dBFS um (Dezibel relativ zur
    Vollaussteuerung 1.0) - vgl. die Dezibel-Skala aus Kapitel 1."""
    return 20 * np.log10(np.maximum(np.abs(wert), 1e-12))


def peak_pegel_db(signal: np.ndarray) -> float:
    """Der Spitzenpegel: die groesste Amplitude im gesamten Signal."""
    return dbfs(np.max(np.abs(signal)))


def rms_pegel_db(signal: np.ndarray) -> float:
    """Der RMS-Pegel (quadratischer Mittelwert) - naeher an der
    WAHRGENOMMENEN Lautstaerke als der reine Spitzenpegel, da er die
    durchschnittliche Energie statt nur den lautesten Einzelmoment
    misst."""
    rms = np.sqrt(np.mean(signal.astype(np.float64) ** 2))
    return dbfs(rms)


def peak_normalisieren(signal: np.ndarray, ziel_dbfs: float = -1.0) -> np.ndarray:
    """Skaliert ein Signal so, dass sein SPITZENPEGEL exakt
    ziel_dbfs erreicht - die gebraeuchlichste Normalisierungsart,
    verhindert zuverlaessig Clipping, sagt aber nichts ueber die
    wahrgenommene Lautstaerke aus (zwei unterschiedlich 'kompakte'
    Signale koennen nach Peak-Normalisierung sehr unterschiedlich laut
    KLINGEN)."""
    ziel_amplitude = 10 ** (ziel_dbfs / 20)
    aktueller_peak = np.max(np.abs(signal))
    return signal * (ziel_amplitude / aktueller_peak)


def rms_normalisieren(signal: np.ndarray, ziel_dbfs: float = -20.0) -> np.ndarray:
    """Skaliert ein Signal so, dass sein RMS-PEGEL exakt ziel_dbfs
    erreicht - naeher an gleicher wahrgenommener Lautstaerke, kann
    aber (bei sehr dynamischen Signalen) zu Clipping der Spitzenwerte
    fuehren, wenn ziel_dbfs zu hoch gewaehlt wird."""
    ziel_rms = 10 ** (ziel_dbfs / 20)
    aktueller_rms = np.sqrt(np.mean(signal.astype(np.float64) ** 2))
    return signal * (ziel_rms / aktueller_rms)


def einhuellende_schaetzen(signal: np.ndarray, samplerate: int,
                            attack_s: float, release_s: float) -> np.ndarray:
    """Schaetzt die (geglaettete) Lautstaerke-Einhuellende eines
    Signals ueber einen einfachen Peak-Follower: Steigt der
    momentane Pegel an, folgt die Einhuellende schnell (attack_s);
    faellt er, folgt sie langsamer (release_s) - genau wie bei einem
    echten Kompressor-Schaltkreis."""
    attack_koeff = np.exp(-1.0 / (attack_s * samplerate))
    release_koeff = np.exp(-1.0 / (release_s * samplerate))

    einhuellende = np.zeros_like(signal)
    momentanwert = 0.0
    for n in range(len(signal)):
        eingang = abs(signal[n])
        if eingang > momentanwert:
            momentanwert = attack_koeff * momentanwert + (1 - attack_koeff) * eingang
        else:
            momentanwert = release_koeff * momentanwert + (1 - release_koeff) * eingang
        einhuellende[n] = momentanwert
    return einhuellende


def kompressor(signal: np.ndarray, samplerate: int, threshold_db: float = -20.0,
               ratio: float = 4.0, attack_s: float = 0.005, release_s: float = 0.1,
               makeup_gain_db: float = 0.0) -> np.ndarray:
    """Ein klassischer Dynamikkompressor: Pegel OBERHALB von
    threshold_db werden im Verhaeltnis 'ratio' gedaempft (ratio=4
    bedeutet: 4 dB Pegelanstieg am Eingang werden zu nur 1 dB am
    Ausgang), Pegel darunter bleiben unveraendert. Attack/Release
    steuern, wie schnell der Kompressor auf Pegelaenderungen
    reagiert."""
    einhuellende = einhuellende_schaetzen(signal, samplerate, attack_s, release_s)
    einhuellende_db = dbfs(einhuellende)

    ueberschreitung_db = np.maximum(einhuellende_db - threshold_db, 0)
    reduktion_db = ueberschreitung_db * (1 - 1 / ratio)

    verstaerkung_db = -reduktion_db + makeup_gain_db
    verstaerkung_linear = 10 ** (verstaerkung_db / 20)
    return signal * verstaerkung_linear


if __name__ == "__main__":
    sr, gitarre = testsignal_gitarre(dauer=0.5)
    # Ein zusaetzlicher leiser Ton, um den Dynamikumfang zu vergroessern
    rng = np.random.default_rng(1)
    leiser_teil = 0.05 * rng.normal(0, 1, len(gitarre)) * np.hanning(len(gitarre))
    signal = gitarre + leiser_teil

    print(f"Original: Peak={peak_pegel_db(signal):.1f} dBFS, RMS={rms_pegel_db(signal):.1f} dBFS")

    peak_norm = peak_normalisieren(signal, ziel_dbfs=-1.0)
    print(f"Peak-normalisiert (-1 dBFS): Peak={peak_pegel_db(peak_norm):.1f} dBFS, "
          f"RMS={rms_pegel_db(peak_norm):.1f} dBFS")

    rms_norm = rms_normalisieren(signal, ziel_dbfs=-14.0)
    print(f"RMS-normalisiert (-14 dBFS): Peak={peak_pegel_db(rms_norm):.1f} dBFS, "
          f"RMS={rms_pegel_db(rms_norm):.1f} dBFS")

    komprimiert = kompressor(signal, sr, threshold_db=-20.0, ratio=4.0, makeup_gain_db=0.0)
    print(f"Komprimiert (Threshold=-20dB, Ratio=4:1, ohne Makeup-Gain): "
          f"Peak={peak_pegel_db(komprimiert):.1f} dBFS, RMS={rms_pegel_db(komprimiert):.1f} dBFS")

    # --- Ein wichtiges Kompressor-Phaenomen: Attack-Lag und Ueberschwinger ---
    # Am ALLERERSTEN Sample ist die geschaetzte Einhuellende noch bei 0
    # (sie muss erst "hochlaufen") - ein sehr schneller, lauter Transient
    # ganz am Anfang wird deshalb noch KAUM reduziert. Wird danach ein
    # pauschales Makeup-Gain angewendet (das fuer den TYPISCHEN,
    # reduzierten Pegel gedacht ist), kann genau dieser unreduzierte
    # Transient ins Clipping ueberschwingen.
    komprimiert_hohes_makeup = kompressor(signal, sr, threshold_db=-20.0, ratio=4.0,
                                            makeup_gain_db=10.0)
    print(f"\nMit zu hohem Makeup-Gain (10 dB statt 5 dB): "
          f"Peak={peak_pegel_db(komprimiert_hohes_makeup):.1f} dBFS "
          f"(!) - der allererste Transient wird durch die Attack-Zeit\n"
          f"kaum reduziert und schiesst durch das pauschale Makeup-Gain über 0 dBFS hinaus.")

    # --- Visualisierung ---
    fig1, achsen1 = plt.subplots(2, 2, figsize=(10, 6))
    t = np.arange(len(signal)) / sr
    achsen1[0, 0].plot(t, signal)
    achsen1[0, 0].set_title(f"Original\nPeak={peak_pegel_db(signal):.1f} dBFS")
    achsen1[0, 1].plot(t, peak_norm)
    achsen1[0, 1].set_title(f"Peak-normalisiert\nPeak={peak_pegel_db(peak_norm):.1f} dBFS")
    achsen1[1, 0].plot(t, rms_norm)
    achsen1[1, 0].set_title(f"RMS-normalisiert\nRMS={rms_pegel_db(rms_norm):.1f} dBFS")
    achsen1[1, 1].plot(t, komprimiert)
    achsen1[1, 1].set_title(f"Komprimiert (4:1)\nPeak={peak_pegel_db(komprimiert):.1f} dBFS")
    for a in achsen1.flat:
        a.set_xlabel("Zeit (s)")
        a.set_ylim(-1.1, 1.1)
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel29_normalisierung.png"), dpi=120)

    # --- Kompressor-Wirkung: Einhuellende vor/nach ---
    einh_vorher = einhuellende_schaetzen(signal, sr, 0.005, 0.1)
    einh_nachher = einhuellende_schaetzen(komprimiert, sr, 0.005, 0.1)

    fig2, ax2 = plt.subplots(figsize=(8, 4.5))
    ax2.plot(t, dbfs(einh_vorher), label="Einhüllende vorher")
    ax2.plot(t, dbfs(einh_nachher), label="Einhüllende nachher (komprimiert)")
    ax2.axhline(-20, color="gray", linestyle="--", linewidth=0.8, label="Threshold (-20 dB)")
    ax2.set_xlabel("Zeit (s)")
    ax2.set_ylabel("Pegel (dBFS)")
    ax2.set_title("Wirkung des Kompressors: der Dynamikumfang schrumpft")
    ax2.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel29_kompressor_einhuellende.png"), dpi=120)

    print("\nKapitel 29 Demo abgeschlossen, Grafiken gespeichert.")
