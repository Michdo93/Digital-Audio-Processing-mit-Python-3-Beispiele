"""
Kapitel 36 - Onset-Detection und einfaches Beat-Tracking
==============================================================
Implementiert Onset-Detection per Spectral Flux (STFT-basiert) und
schaetzt daraus per Autokorrelation der Onset-Staerke das Tempo
(BPM) eines rhythmischen Signals.
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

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


def spectral_flux(spektrogramm: np.ndarray) -> np.ndarray:
    """Der Spectral Flux misst, wie stark sich das Amplitudenspektrum
    von einem STFT-Frame zum naechsten aendert - aber nur die
    ZUNAHME wird gezaehlt (negative Aenderungen auf 0 gesetzt). Ein
    perkussiver Einsatz (Onset) erzeugt typischerweise eine ploetzliche,
    breitbandige Zunahme an Energie - genau das macht Spectral Flux
    sichtbar."""
    differenz = np.diff(spektrogramm, axis=1)
    zunahme = np.maximum(differenz, 0)
    return np.sum(zunahme, axis=0)


def onsets_finden(fluss: np.ndarray, samplerate: int, hopgroesse: int,
                   fenstergroesse_glaettung: int = 5, schwelle_faktor: float = 1.5,
                   mindestabstand_s: float = 0.2) -> np.ndarray:
    """Findet Onsets als lokale Maxima im Spectral-Flux-Verlauf,
    die deutlich (um schwelle_faktor) ueber ihrem lokalen,
    gleitenden Mittelwert liegen - eine adaptive statt einer festen
    Schwelle, damit die Erkennung auch bei schwankender
    Gesamtlautstaerke funktioniert. Ein zusaetzlicher
    Mindestabstand (Refraktaerzeit) verhindert, dass das Ausklingen
    EINES Schlages (das selbst noch einmal kurz aufflackern kann)
    faelschlich als zweiter, eigener Onset gezaehlt wird - reale
    Onset-Detektoren nutzen aus demselben Grund immer eine solche
    Sperrzeit nach jedem erkannten Ereignis."""
    kern = np.ones(fenstergroesse_glaettung) / fenstergroesse_glaettung
    lokaler_mittelwert = np.convolve(fluss, kern, mode="same")
    schwelle = lokaler_mittelwert * schwelle_faktor

    onset_frames = []
    letzter_onset_frame = -np.inf
    mindestabstand_frames = mindestabstand_s * samplerate / hopgroesse
    for i in range(1, len(fluss) - 1):
        if fluss[i] > schwelle[i] and fluss[i] > fluss[i - 1] and fluss[i] >= fluss[i + 1]:
            if i - letzter_onset_frame >= mindestabstand_frames:
                onset_frames.append(i)
                letzter_onset_frame = i
    onset_zeiten = np.array(onset_frames) * hopgroesse / samplerate
    return onset_zeiten


def tempo_schaetzen(onset_zeiten: np.ndarray, bpm_min: float = 60, bpm_max: float = 200) -> float:
    """Schaetzt das Tempo (BPM) aus den erkannten Onset-Zeiten: Die
    Inter-Onset-Intervalle (Abstaende zwischen aufeinanderfolgenden
    Onsets) werden gesammelt, und das am haeufigsten vorkommende
    Intervall (im plausiblen Tempobereich) bestimmt die Schlagdauer -
    dieselbe Grundidee wie die Autokorrelation zur Tonhoehenerkennung
    (Kapitel 8/34), nur auf Onset-Zeiten statt auf Samples angewendet."""
    if len(onset_zeiten) < 2:
        return 0.0
    intervalle = np.diff(onset_zeiten)

    intervall_min = 60.0 / bpm_max
    intervall_max = 60.0 / bpm_min
    gueltige_intervalle = intervalle[(intervalle >= intervall_min) & (intervalle <= intervall_max)]
    if len(gueltige_intervalle) == 0:
        return 0.0

    bins = np.linspace(intervall_min, intervall_max, 60)
    histogramm, kanten = np.histogram(gueltige_intervalle, bins=bins)
    bestes_intervall = (kanten[np.argmax(histogramm)] + kanten[np.argmax(histogramm) + 1]) / 2
    return 60.0 / bestes_intervall


def erzeuge_rhythmus(bpm: float, anzahl_schlaege: int, samplerate: int,
                      jitter_s: float = 0.0, seed: int = 0) -> np.ndarray:
    """Baut ein einfaches rhythmisches Testsignal: perkussive
    Klick-Ereignisse (kurze Karplus-Strong-Anschlaege) im exakten
    BPM-Abstand, optional mit leichtem zeitlichen Jitter fuer mehr
    Realismus (kein Mensch spielt perfekt im Takt)."""
    rng = np.random.default_rng(seed)
    schlag_abstand_s = 60.0 / bpm
    schlag = karplus_strong(frequenz=150.0, dauer=0.15, samplerate=samplerate, daempfung=0.98)

    gesamtlaenge = int(samplerate * (schlag_abstand_s * anzahl_schlaege + 1.0))
    signal = np.zeros(gesamtlaenge)
    for i in range(anzahl_schlaege):
        zeit = i * schlag_abstand_s + rng.uniform(-jitter_s, jitter_s)
        start = int(zeit * samplerate)
        ende = min(start + len(schlag), len(signal))
        signal[start:ende] += schlag[:ende - start]
    return signal / np.max(np.abs(signal))


if __name__ == "__main__":
    sr = 44100
    bpm_wahr = 120.0
    rhythmus = erzeuge_rhythmus(bpm_wahr, anzahl_schlaege=16, samplerate=sr, jitter_s=0.01)

    fenstergroesse, hopgroesse = 1024, 256
    spek = stft_amplitude(rhythmus, fenstergroesse, hopgroesse)
    fluss = spectral_flux(spek)
    onset_zeiten = onsets_finden(fluss, sr, hopgroesse)
    bpm_geschaetzt = tempo_schaetzen(onset_zeiten)

    print(f"Wahres Tempo: {bpm_wahr:.0f} BPM (Schlagabstand {60/bpm_wahr*1000:.0f} ms)")
    print(f"Anzahl erkannter Onsets: {len(onset_zeiten)} (erwartet: 16)")
    print(f"Geschätztes Tempo: {bpm_geschaetzt:.1f} BPM")
    if len(onset_zeiten) > 1:
        print(f"Erste 5 Inter-Onset-Intervalle (ms): "
              f"{np.round(np.diff(onset_zeiten)[:5] * 1000, 1)}")

    fig1, achsen1 = plt.subplots(2, 1, figsize=(10, 6))
    t = np.arange(len(rhythmus)) / sr
    achsen1[0].plot(t, rhythmus, linewidth=0.5)
    for zeit in onset_zeiten:
        achsen1[0].axvline(zeit, color="red", linestyle="--", linewidth=0.8, alpha=0.7)
    achsen1[0].set_title(f"Rhythmisches Signal ({bpm_wahr:.0f} BPM) mit erkannten Onsets (rot)")
    achsen1[0].set_xlabel("Zeit (s)")

    fluss_zeiten = np.arange(len(fluss)) * hopgroesse / sr
    achsen1[1].plot(fluss_zeiten, fluss)
    achsen1[1].scatter(onset_zeiten, fluss[(onset_zeiten * sr / hopgroesse).astype(int)],
                        color="red", zorder=5, s=20)
    achsen1[1].set_title("Spectral-Flux-Verlauf mit erkannten Onsets")
    achsen1[1].set_xlabel("Zeit (s)")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel36_onset_detection.png"), dpi=120)

    # --- Tempo-Robustheit bei leichtem Timing-Jitter ---
    print("\nTemposchätzung bei unterschiedlich starkem Timing-Jitter:")
    for jitter_ms in [0, 10, 30, 60]:
        rhythmus_jitter = erzeuge_rhythmus(bpm_wahr, 16, sr, jitter_s=jitter_ms / 1000, seed=1)
        spek_j = stft_amplitude(rhythmus_jitter, fenstergroesse, hopgroesse)
        fluss_j = spectral_flux(spek_j)
        onsets_j = onsets_finden(fluss_j, sr, hopgroesse)
        bpm_j = tempo_schaetzen(onsets_j)
        print(f"  Jitter ±{jitter_ms:3d} ms: {len(onsets_j)} Onsets erkannt, "
              f"geschätztes Tempo = {bpm_j:.1f} BPM")

    print("\nKapitel 36 Demo abgeschlossen, Grafik gespeichert.")
