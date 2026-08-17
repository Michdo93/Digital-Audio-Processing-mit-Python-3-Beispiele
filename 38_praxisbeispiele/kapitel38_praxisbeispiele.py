"""
Kapitel 38 - Praxisbeispiele: reale Aufgaben nachgerechnet
=================================================================
Zwei durchgaengige Praxisprojekte, die Werkzeuge aus dem gesamten
Buch kombinieren:
  1) Eine einfache Melodie automatisch transkribieren (Onset-
     Detection + Tonhoehenerkennung + Notennamen).
  2) Eine verrauschte Sprachaufnahme aufbereiten (Rauschunterdrueckung
     + Filterung + Normalisierung).
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from dap_utils.testsignal import karplus_strong


# ------------------------------------------------------------------
# Praxisbeispiel 1: Melodie-Transkription
# ------------------------------------------------------------------

NOTENNAMEN = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "H"]


def hz_zu_notenname(frequenz: float, referenz_a4: float = 440.0) -> str:
    """Wandelt eine Frequenz in den naechstgelegenen Notennamen um
    (12-Ton-gleichstufige Stimmung, vgl. die Halbtonschritte aus
    Kapitel 31): Jeder Halbtonschritt entspricht dem Faktor
    2^(1/12); A4 = 440 Hz ist der Referenzpunkt."""
    if frequenz <= 0:
        return "?"
    halbtoene_von_a4 = round(12 * np.log2(frequenz / referenz_a4))
    oktave = 4 + (halbtoene_von_a4 + 9) // 12
    index = (halbtoene_von_a4 + 9) % 12
    return f"{NOTENNAMEN[index]}{oktave}"


def stft_amplitude(signal, fenstergroesse, hopgroesse):
    fenster_funktion = np.hanning(fenstergroesse)
    anzahl_fenster = 1 + (len(signal) - fenstergroesse) // hopgroesse
    spektrogramm = np.zeros((fenstergroesse // 2 + 1, anzahl_fenster))
    for i in range(anzahl_fenster):
        start = i * hopgroesse
        ausschnitt = signal[start:start + fenstergroesse] * fenster_funktion
        spektrogramm[:, i] = np.abs(np.fft.rfft(ausschnitt))
    return spektrogramm


def spectral_flux(spektrogramm):
    differenz = np.diff(spektrogramm, axis=1)
    return np.sum(np.maximum(differenz, 0), axis=0)


def onsets_finden(fluss, samplerate, hopgroesse, schwelle_faktor=1.5, mindestabstand_s=0.15):
    kern = np.ones(5) / 5
    lokaler_mittelwert = np.convolve(fluss, kern, mode="same")
    schwelle = lokaler_mittelwert * schwelle_faktor
    onset_frames, letzter = [], -np.inf
    mindestabstand_frames = mindestabstand_s * samplerate / hopgroesse
    for i in range(1, len(fluss) - 1):
        if fluss[i] > schwelle[i] and fluss[i] > fluss[i - 1] >= fluss[i + 1]:
            if i - letzter >= mindestabstand_frames:
                onset_frames.append(i)
                letzter = i
    return np.array(onset_frames) * hopgroesse / samplerate


def yin_pitch(signal, samplerate, f_min=80.0, f_max=1000.0, schwelle=0.15):
    tau_max = min(int(samplerate / f_min), len(signal) - 1)
    tau_min = int(samplerate / f_max)
    if tau_max <= tau_min:
        return 0.0
    d = np.zeros(tau_max)
    for tau in range(1, tau_max):
        diff = signal[:len(signal) - tau] - signal[tau:]
        d[tau] = np.sum(diff ** 2)
    d_normiert = np.ones_like(d)
    laufende_summe = 0.0
    for tau in range(1, tau_max):
        laufende_summe += d[tau]
        d_normiert[tau] = d[tau] * tau / laufende_summe if laufende_summe > 0 else 1.0
    for tau in range(tau_min, tau_max):
        if d_normiert[tau] < schwelle:
            return samplerate / tau
    tau_bestes = np.argmin(d_normiert[tau_min:]) + tau_min
    return samplerate / tau_bestes


def melodie_transkribieren(signal, samplerate, notenlaenge_s: float,
                            fenstergroesse=1024, hopgroesse=256):
    """Transkribiert eine Melodie mit BEKANNTER, fester Notenlaenge
    (z.B. aus einer vorherigen Tempo-Schaetzung, Kapitel 36) in
    Notennamen: Fuer jedes feste Zeitfenster wird per YIN
    (Kapitel 34) die Grundfrequenz geschaetzt und in einen
    Notennamen uebersetzt.

    Hinweis zur Vereinfachung: Automatische Onset-Erkennung
    (Kapitel 36) funktioniert zuverlaessig vor allem bei PERKUSSIVEN
    Einsaetzen mit einer scharfen, ploetzlichen Energiezunahme. Bei
    sanft einsetzenden, gezupften Toenen wie unserem Karplus-Strong-
    Testsignal ist der Spectral-Flux-Sprung beim Notenwechsel oft zu
    schwach fuer eine zuverlaessige automatische Segmentierung -
    genau das haben wir beim ersten Versuch mit diesem Signal auch
    beobachtet. In der Praxis kombiniert man deshalb haeufig eine
    grobe Tempo-Schaetzung (Kapitel 36) mit fester Notenraster-
    Segmentierung, statt sich ausschliesslich auf Onset-Erkennung zu
    verlassen."""
    laenge_samples = int(notenlaenge_s * samplerate)
    noten = []
    anzahl_noten = len(signal) // laenge_samples
    for i in range(anzahl_noten):
        start = i * laenge_samples
        analyse_start = start + int(0.02 * samplerate)  # Einschwingen ueberspringen
        analyse_ende = min(start + laenge_samples, analyse_start + int(0.15 * samplerate))
        segment = signal[analyse_start:analyse_ende]
        if len(segment) < 200:
            continue
        f0 = yin_pitch(segment, samplerate)
        noten.append((start / samplerate, f0, hz_zu_notenname(f0)))
    return noten


# ------------------------------------------------------------------
# Praxisbeispiel 2: Sprachaufnahme aufbereiten
# ------------------------------------------------------------------

def istft(spektrogramm, fenstergroesse, hopgroesse):
    fenster_funktion = np.hanning(fenstergroesse)
    anzahl_fenster = spektrogramm.shape[1]
    ausgabe_laenge = (anzahl_fenster - 1) * hopgroesse + fenstergroesse
    ausgabe = np.zeros(ausgabe_laenge)
    normierung = np.zeros(ausgabe_laenge)
    for i in range(anzahl_fenster):
        frame = np.fft.irfft(spektrogramm[:, i], n=fenstergroesse) * fenster_funktion
        start = i * hopgroesse
        ausgabe[start:start + fenstergroesse] += frame
        normierung[start:start + fenstergroesse] += fenster_funktion ** 2
    normierung[normierung < 1e-6] = 1.0
    return ausgabe / normierung


def stft_komplex(signal, fenstergroesse, hopgroesse):
    fenster_funktion = np.hanning(fenstergroesse)
    anzahl_fenster = 1 + (len(signal) - fenstergroesse) // hopgroesse
    spektrogramm = np.zeros((fenstergroesse // 2 + 1, anzahl_fenster), dtype=complex)
    for i in range(anzahl_fenster):
        start = i * hopgroesse
        ausschnitt = signal[start:start + fenstergroesse] * fenster_funktion
        spektrogramm[:, i] = np.fft.rfft(ausschnitt)
    return spektrogramm


def spektrale_subtraktion(signal, samplerate, rauschprofil_dauer_s,
                           ueberschussfaktor=1.5, floor=0.05,
                           fenstergroesse=1024, hopgroesse=256):
    spek = stft_komplex(signal, fenstergroesse, hopgroesse)
    amplitude, phase = np.abs(spek), np.angle(spek)
    n_rausch_frames = max(1, int(rauschprofil_dauer_s * samplerate / hopgroesse))
    rauschprofil = np.mean(amplitude[:, :n_rausch_frames], axis=1, keepdims=True)
    amplitude_bereinigt = np.maximum(amplitude - ueberschussfaktor * rauschprofil, floor * amplitude)
    return istft(amplitude_bereinigt * np.exp(1j * phase), fenstergroesse, hopgroesse)


def hochpass_entwerfen(grenzfrequenz, samplerate, laenge=201):
    """Einfacher FIR-Hochpass per Fenstermethode (Kapitel 19), um
    tieffrequentes Netzbrummen/Poltern aus einer Sprachaufnahme zu
    entfernen."""
    fc_normiert = grenzfrequenz / samplerate
    n = np.arange(laenge) - (laenge - 1) / 2
    h_ideal = 2 * fc_normiert * np.sinc(2 * fc_normiert * n)
    delta = np.zeros(laenge)
    delta[(laenge - 1) // 2] = 1.0
    h_tief = h_ideal * np.hanning(laenge)
    h_tief /= np.sum(h_tief)
    return delta - h_tief


def peak_normalisieren(signal, ziel_dbfs=-1.0):
    ziel_amplitude = 10 ** (ziel_dbfs / 20)
    return signal * (ziel_amplitude / np.max(np.abs(signal)))


def rms_db(signal):
    return 20 * np.log10(np.sqrt(np.mean(signal.astype(np.float64) ** 2)) + 1e-12)


def sprachaufnahme_aufbereiten(signal, samplerate, rauschprofil_dauer_s):
    """Eine komplette, realistische Aufbereitungskette: Rauschunter-
    drueckung (Kapitel 32) -> Hochpassfilter gegen tieffrequentes
    Poltern (Kapitel 19) -> Peak-Normalisierung (Kapitel 29)."""
    entrauscht = spektrale_subtraktion(signal, samplerate, rauschprofil_dauer_s)
    # Die ersten/letzten Samples der ISTFT-Rekonstruktion (Kapitel 31/32)
    # koennen kleine Randartefakte enthalten, wo die Overlap-Add-
    # Normierung nahe Null durch einen Sicherheits-Floor ersetzt wird.
    # Fuer eine peak-basierte Normierung schneiden wir diesen Rand
    # vorsichtshalber ab, damit kein einzelnes Randartefakt faelschlich
    # als lautester Punkt des gesamten Signals gilt.
    rand = 512
    entrauscht = entrauscht[rand:-rand]
    hochpass = hochpass_entwerfen(80.0, samplerate)
    gefiltert = np.convolve(entrauscht, hochpass, mode="same")
    normalisiert = peak_normalisieren(gefiltert, ziel_dbfs=-1.0)
    return normalisiert


if __name__ == "__main__":
    sr = 44100

    # ================= Praxisbeispiel 1: Melodie-Transkription =================
    print("=" * 60)
    print("PRAXISBEISPIEL 1: Melodie-Transkription")
    print("=" * 60)

    # Eine kleine Melodie aus bekannten Noten bauen: C4-D4-E4-F4-G4
    noten_frequenzen = {"C4": 261.63, "D4": 293.66, "E4": 329.63, "F4": 349.23, "G4": 392.00}
    melodie = np.array([])
    for name, f0 in noten_frequenzen.items():
        ton = karplus_strong(f0, dauer=0.4, samplerate=sr, seed=hash(name) % 1000)
        pause = np.zeros(int(0.05 * sr))
        melodie = np.concatenate([melodie, ton, pause])
    melodie /= np.max(np.abs(melodie))

    erkannte_noten = melodie_transkribieren(melodie, sr, notenlaenge_s=0.45)
    print(f"\nGespielte Melodie: {' - '.join(noten_frequenzen.keys())}")
    print("\nErkannte Noten:")
    for zeit, f0, name in erkannte_noten:
        print(f"  t={zeit:.2f}s: {f0:6.1f} Hz -> {name}")

    fig1, ax1 = plt.subplots(figsize=(9, 4))
    t = np.arange(len(melodie)) / sr
    ax1.plot(t, melodie, linewidth=0.4, color="gray", alpha=0.6)
    for zeit, f0, name in erkannte_noten:
        ax1.axvline(zeit, color="red", linestyle="--", linewidth=0.8)
        ax1.text(zeit + 0.02, 0.85, name, fontsize=11, color="red")
    ax1.set_xlabel("Zeit (s)")
    ax1.set_title("Automatische Melodie-Transkription: C4-D4-E4-F4-G4")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel38_melodie_transkription.png"), dpi=120)

    # ================= Praxisbeispiel 2: Sprachaufnahme aufbereiten =================
    print("\n" + "=" * 60)
    print("PRAXISBEISPIEL 2: Sprachaufnahme aufbereiten")
    print("=" * 60)

    stille_dauer = 0.3
    stille = np.zeros(int(sr * stille_dauer))
    sprachaehnlich = karplus_strong(180.0, dauer=1.0, samplerate=sr, seed=7)
    sauber = np.concatenate([stille, sprachaehnlich]) * 0.3

    rng = np.random.default_rng(3)
    brummen = 0.05 * np.sin(2 * np.pi * 50 * np.arange(len(sauber)) / sr)  # 50-Hz-Netzbrummen
    rauschen = 0.05 * rng.normal(0, 1, len(sauber))
    aufnahme = sauber + brummen + rauschen

    aufbereitet = sprachaufnahme_aufbereiten(aufnahme, sr, rauschprofil_dauer_s=stille_dauer)

    print(f"\nPegel vor der Aufbereitung:  RMS = {rms_db(aufnahme):.1f} dBFS")
    print(f"Pegel nach der Aufbereitung: RMS = {rms_db(aufbereitet):.1f} dBFS, "
          f"Peak = {20*np.log10(np.max(np.abs(aufbereitet))):.1f} dBFS")

    fig2, achsen2 = plt.subplots(2, 1, figsize=(9, 6))
    t2 = np.arange(len(aufnahme)) / sr
    achsen2[0].plot(t2, aufnahme, linewidth=0.4)
    achsen2[0].set_title(f"Vor der Aufbereitung (mit Netzbrummen + Rauschen), RMS={rms_db(aufnahme):.1f} dBFS")
    t3 = np.arange(len(aufbereitet)) / sr
    achsen2[1].plot(t3, aufbereitet, linewidth=0.4)
    achsen2[1].set_title(f"Nach Rauschunterdrückung + Hochpass + Normalisierung, "
                          f"RMS={rms_db(aufbereitet):.1f} dBFS")
    for a in achsen2:
        a.set_xlabel("Zeit (s)")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel38_sprachaufbereitung.png"), dpi=120)

    print("\nKapitel 38 Demo abgeschlossen, Grafiken gespeichert.")
