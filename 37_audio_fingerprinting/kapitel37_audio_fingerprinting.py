"""
Kapitel 37 - Audio-Fingerprinting
=======================================
Implementiert das Shazam-Grundprinzip (Wang, 2003): eine
Constellation Map aus spektralen Spitzen, kombinatorisches Hashing
von Spitzenpaaren, und Identifikation ueber Hash-Uebereinstimmung mit
konsistentem Zeitversatz.
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from dap_utils.testsignal import karplus_strong


def stft_amplitude(signal: np.ndarray, fenstergroesse: int, hopgroesse: int) -> np.ndarray:
    fenster_funktion = np.hanning(fenstergroesse)
    anzahl_fenster = 1 + (len(signal) - fenstergroesse) // hopgroesse
    spektrogramm = np.zeros((fenstergroesse // 2 + 1, anzahl_fenster))
    for i in range(anzahl_fenster):
        start = i * hopgroesse
        ausschnitt = signal[start:start + fenstergroesse] * fenster_funktion
        spektrogramm[:, i] = np.abs(np.fft.rfft(ausschnitt))
    return spektrogramm


def constellation_map(spektrogramm: np.ndarray, nachbarschaft: int = 10,
                       anzahl_peaks_pro_frame: int = 3) -> list:
    """Extrahiert eine 'Constellation Map': die staerksten, lokal
    hervorstechenden (Zeit, Frequenz)-Punkte des Spektrogramms. Diese
    Punkte sind der Kern von Shazams Ansatz, weil sie ROBUST
    gegenueber Hintergrundrauschen und Kompressionsartefakten sind -
    ein Peak bleibt ein Peak, auch wenn das Signal insgesamt leiser
    oder leicht verrauscht aufgenommen wird."""
    peaks = []
    Z, S = spektrogramm.shape
    for t in range(S):
        frame = spektrogramm[:, t]
        kandidaten = []
        for f in range(1, Z - 1):
            fenster = frame[max(0, f - nachbarschaft):f + nachbarschaft + 1]
            if frame[f] == np.max(fenster) and frame[f] > 0:
                kandidaten.append((f, frame[f]))
        kandidaten.sort(key=lambda x: -x[1])
        for f, staerke in kandidaten[:anzahl_peaks_pro_frame]:
            peaks.append((t, f))
    return peaks


def hashes_erzeugen(peaks: list, fan_out: int = 5, max_zeit_delta: int = 40) -> list:
    """Baut aus der Constellation Map kombinatorische Hashes: Jeder
    Peak wird als 'Anker' mit den naechsten 'fan_out' Peaks INNERHALB
    eines Zielfensters kombiniert. Jeder Hash besteht aus
    (Frequenz_Anker, Frequenz_Ziel, Zeitabstand) - drei Zahlen, die
    zusammen HOCHGRADIG spezifisch fuer genau diese Kombination sind
    (viel spezifischer als ein einzelner Peak allein), aber weiterhin
    robust gegenueber Rauschen, das einzelne, isolierte Peaks kaum
    verschiebt."""
    peaks_sortiert = sorted(peaks, key=lambda p: p[0])
    hashes = []
    for i, (t1, f1) in enumerate(peaks_sortiert):
        ziele = 0
        for t2, f2 in peaks_sortiert[i + 1:]:
            dt = t2 - t1
            if dt <= 0:
                continue
            if dt > max_zeit_delta:
                break
            hash_wert = (f1, f2, dt)
            hashes.append((hash_wert, t1))
            ziele += 1
            if ziele >= fan_out:
                break
    return hashes


def datenbank_aufbauen(songs: dict, fenstergroesse: int = 1024, hopgroesse: int = 256) -> dict:
    """Baut die Fingerprint-Datenbank: fuer jeden 'Song' werden Hashes
    berechnet und in einem Dictionary hash -> [(song_id, anker_zeit), ...]
    gespeichert - im Kern eine einzige riesige Hash-Tabelle ueber
    alle bekannten Songs hinweg."""
    datenbank = defaultdict(list)
    for song_id, signal in songs.items():
        spek = stft_amplitude(signal, fenstergroesse, hopgroesse)
        peaks = constellation_map(spek)
        hashes = hashes_erzeugen(peaks)
        for hash_wert, anker_zeit in hashes:
            datenbank[hash_wert].append((song_id, anker_zeit))
    return datenbank


def identifizieren(schnipsel: np.ndarray, datenbank: dict,
                    fenstergroesse: int = 1024, hopgroesse: int = 256) -> tuple:
    """Identifiziert einen kurzen Audio-Schnipsel: Fuer jeden Hash des
    Schnipsels wird in der Datenbank nachgeschaut, welche Songs
    denselben Hash enthalten. Fuer jeden Treffer wird der ZEITVERSATZ
    (Datenbank-Ankerzeit minus Schnipsel-Ankerzeit) berechnet. Ein
    ECHTER Treffer erzeugt viele Hashes mit demselben, KONSISTENTEN
    Zeitversatz (der Schnipsel beginnt an einer festen Stelle im
    Song); zufaellige Hash-Kollisionen verteilen sich dagegen
    zufaellig auf viele verschiedene Zeitversaetze."""
    spek = stft_amplitude(schnipsel, fenstergroesse, hopgroesse)
    peaks = constellation_map(spek)
    hashes = hashes_erzeugen(peaks)

    versatz_zaehler = defaultdict(lambda: defaultdict(int))
    for hash_wert, schnipsel_zeit in hashes:
        for song_id, db_zeit in datenbank.get(hash_wert, []):
            versatz = db_zeit - schnipsel_zeit
            versatz_zaehler[song_id][versatz] += 1

    beste_song, beste_uebereinstimmung = None, 0
    for song_id, versaetze in versatz_zaehler.items():
        bester_versatz_treffer = max(versaetze.values())
        if bester_versatz_treffer > beste_uebereinstimmung:
            beste_uebereinstimmung = bester_versatz_treffer
            beste_song = song_id
    return beste_song, beste_uebereinstimmung


if __name__ == "__main__":
    sr = 22050  # fuer Fingerprinting reicht eine niedrigere Samplerate

    # --- Eine kleine 'Datenbank' aus vier unterschiedlichen Toenen bauen ---
    rng = np.random.default_rng(0)
    songs = {}
    frequenzen_db = {"song_A": 220.0, "song_B": 330.0, "song_C": 440.0, "song_D": 550.0}
    for name, f0 in frequenzen_db.items():
        dauer = 3.0
        t = np.arange(int(sr * dauer)) / sr
        # Jeder "Song" ist eine Folge mehrerer Toene, um genuegend Struktur zu haben
        segment = karplus_strong(f0, dauer=0.5, samplerate=sr, seed=hash(name) % 1000)
        akkord = karplus_strong(f0 * 1.5, dauer=0.5, samplerate=sr, seed=(hash(name) + 1) % 1000)
        song = np.tile(np.concatenate([segment, akkord]), 3)[:len(t)]
        songs[name] = song

    datenbank = datenbank_aufbauen(songs)
    print(f"Datenbank aufgebaut: {len(datenbank)} eindeutige Hashes über {len(songs)} Songs")

    # --- Einen kurzen, verrauschten Ausschnitt aus 'song_C' identifizieren ---
    start_sample = int(1.2 * sr)
    schnipsel_dauer = 1.0
    original_schnipsel = songs["song_C"][start_sample:start_sample + int(sr * schnipsel_dauer)]
    verrauschter_schnipsel = original_schnipsel + 0.15 * rng.normal(0, 1, len(original_schnipsel))

    erkannt, uebereinstimmung = identifizieren(verrauschter_schnipsel, datenbank)
    print(f"\nGesuchter Ausschnitt stammt tatsächlich aus: song_C")
    print(f"Identifiziert als: {erkannt} (mit {uebereinstimmung} übereinstimmenden Hashes "
          f"bei konsistentem Zeitversatz)")

    # --- Alle vier Songs durchtesten, um Verwechslungsfestigkeit zu pruefen ---
    print("\nTest: Ausschnitte aus allen vier Songs (mit Rauschen):")
    for wahrer_song in songs:
        start = int(1.0 * sr)
        ausschnitt = songs[wahrer_song][start:start + int(sr * 1.0)]
        verrauscht = ausschnitt + 0.15 * rng.normal(0, 1, len(ausschnitt))
        erkannt, score = identifizieren(verrauscht, datenbank)
        richtig = "✓" if erkannt == wahrer_song else "✗"
        print(f"  Wahrer Song: {wahrer_song} -> Erkannt: {erkannt} (Score={score}) {richtig}")

    # --- Visualisierung: Constellation Map von song_C ---
    spek_c = stft_amplitude(songs["song_C"][:int(sr * 1.0)], 1024, 256)
    peaks_c = constellation_map(spek_c)

    fig1, ax1 = plt.subplots(figsize=(8, 4.5))
    db = 20 * np.log10(spek_c + 1e-6)
    ax1.imshow(db, aspect="auto", origin="lower", cmap="Greys",
               extent=[0, 1.0, 0, sr / 2])
    if peaks_c:
        zeiten, freqs = zip(*peaks_c)
        zeiten_s = np.array(zeiten) * 256 / sr
        freqs_hz = np.array(freqs) * sr / 1024
        ax1.scatter(zeiten_s, freqs_hz, color="red", s=8)
    ax1.set_ylim(0, 3000)
    ax1.set_xlabel("Zeit (s)")
    ax1.set_ylabel("Frequenz (Hz)")
    ax1.set_title("Constellation Map von song_C (rote Punkte = Fingerprint-Anker)")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel37_constellation_map.png"), dpi=120)

    print("\nKapitel 37 Demo abgeschlossen, Grafik gespeichert.")
