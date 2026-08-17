"""
Kapitel 32 - Rauschunterdrueckung fuer Audio
==================================================
Implementiert Spectral Subtraction: das Rauschspektrum wird aus einem
bekannten "nur Rauschen"-Abschnitt geschaetzt und anschliessend aus
jedem STFT-Frame des verrauschten Signals abgezogen.
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from dap_utils.testsignal import testsignal_gitarre


def stft(signal: np.ndarray, fenstergroesse: int, hopgroesse: int) -> tuple:
    fenster_funktion = np.hanning(fenstergroesse)
    anzahl_fenster = 1 + (len(signal) - fenstergroesse) // hopgroesse
    spektrogramm = np.zeros((fenstergroesse // 2 + 1, anzahl_fenster), dtype=complex)
    for i in range(anzahl_fenster):
        start = i * hopgroesse
        ausschnitt = signal[start:start + fenstergroesse] * fenster_funktion
        spektrogramm[:, i] = np.fft.rfft(ausschnitt)
    return spektrogramm


def istft(spektrogramm: np.ndarray, fenstergroesse: int, hopgroesse: int) -> np.ndarray:
    """Die Umkehrung der STFT: jedes Frame per inverser FFT
    zuruecktransformieren und per Overlap-Add (Kapitel 31) wieder
    zusammensetzen."""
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


def spektrale_subtraktion(signal: np.ndarray, samplerate: int, rauschprofil_dauer_s: float,
                           ueberschussfaktor: float = 1.5, floor: float = 0.05,
                           fenstergroesse: int = 1024, hopgroesse: int = 256) -> np.ndarray:
    """Spectral Subtraction (Boll, 1979), die klassische
    Rauschunterdrueckungsmethode:
      1. Die ersten 'rauschprofil_dauer_s' Sekunden gelten als
         reines Rauschen (z.B. eine kurze Stille am Anfang einer
         Aufnahme) - daraus wird das mittlere Rauschspektrum geschaetzt.
      2. Fuer jeden STFT-Frame des GESAMTEN Signals wird dieses
         Rauschspektrum (leicht ueberschaetzt um 'ueberschussfaktor')
         vom Amplitudenspektrum abgezogen - NUR die Amplitude, die
         Phase bleibt unangetastet.
      3. Ein 'floor' verhindert negative oder Null-Amplituden (die
         sonst zu starken, klickenden Artefakten fuehren wuerden)."""
    spek = stft(signal, fenstergroesse, hopgroesse)
    amplitude = np.abs(spek)
    phase = np.angle(spek)

    n_rausch_frames = max(1, int(rauschprofil_dauer_s * samplerate / hopgroesse))
    rauschprofil = np.mean(amplitude[:, :n_rausch_frames], axis=1, keepdims=True)

    amplitude_bereinigt = amplitude - ueberschussfaktor * rauschprofil
    amplitude_bereinigt = np.maximum(amplitude_bereinigt, floor * amplitude)

    spek_bereinigt = amplitude_bereinigt * np.exp(1j * phase)
    return istft(spek_bereinigt, fenstergroesse, hopgroesse)


def snr_db(original: np.ndarray, rekonstruiert: np.ndarray) -> float:
    n = min(len(original), len(rekonstruiert))
    rauschen = original[:n] - rekonstruiert[:n]
    return 10 * np.log10(np.mean(original[:n] ** 2) / (np.mean(rauschen ** 2) + 1e-15))


if __name__ == "__main__":
    sr, gitarre = testsignal_gitarre(dauer=1.0)

    # --- Testsignal: etwas Stille am Anfang (fuer die Rauschschaetzung), dann das Signal ---
    stille_dauer = 0.2
    stille = np.zeros(int(sr * stille_dauer))
    sauber = np.concatenate([stille, gitarre])

    rng = np.random.default_rng(2)
    rauschpegel = 0.06
    verrauscht = sauber + rauschpegel * rng.normal(0, 1, len(sauber))

    snr_vorher = snr_db(sauber, verrauscht)
    print(f"SNR vor Rauschunterdrückung: {snr_vorher:.1f} dB")

    for ueberschuss in [1.0, 1.5, 2.5]:
        bereinigt = spektrale_subtraktion(verrauscht, sr, rauschprofil_dauer_s=stille_dauer,
                                            ueberschussfaktor=ueberschuss)
        snr_nachher = snr_db(sauber, bereinigt)
        print(f"Überschussfaktor {ueberschuss}: SNR nachher = {snr_nachher:.1f} dB")

    bereinigt = spektrale_subtraktion(verrauscht, sr, rauschprofil_dauer_s=stille_dauer,
                                        ueberschussfaktor=1.5)

    # --- Visualisierung: Zeitbereich ---
    fig1, achsen1 = plt.subplots(3, 1, figsize=(9, 7))
    t = np.arange(len(sauber)) / sr
    achsen1[0].plot(t, sauber, linewidth=0.5)
    achsen1[0].set_title("Original (sauber, mit Stille-Abschnitt am Anfang)")
    achsen1[1].plot(t, verrauscht, linewidth=0.5)
    achsen1[1].set_title(f"Verrauscht (SNR={snr_vorher:.1f} dB)")
    t_bereinigt = np.arange(len(bereinigt)) / sr
    achsen1[2].plot(t_bereinigt, bereinigt, linewidth=0.5)
    achsen1[2].set_title(f"Nach Spectral Subtraction (SNR={snr_db(sauber, bereinigt):.1f} dB)")
    for a in achsen1:
        a.set_xlabel("Zeit (s)")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel32_rauschunterdrueckung.png"), dpi=120)

    # --- Spektrogramme vorher/nachher ---
    spek_verrauscht = np.abs(stft(verrauscht, 1024, 256))
    spek_bereinigt = np.abs(stft(bereinigt, 1024, 256))

    fig2, achsen2 = plt.subplots(1, 2, figsize=(10, 4))
    for ax, spek, titel in zip(achsen2, [spek_verrauscht, spek_bereinigt],
                                 ["Verrauscht", "Nach Spectral Subtraction"]):
        db = 20 * np.log10(spek + 1e-6)
        ax.imshow(db, aspect="auto", origin="lower", cmap="magma",
                   extent=[0, len(sauber)/sr, 0, sr/2])
        ax.set_ylim(0, 4000)
        ax.set_title(titel, fontsize=9)
        ax.set_xlabel("Zeit (s)")
    achsen2[0].set_ylabel("Frequenz (Hz)")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel32_spektrogramm_vergleich.png"), dpi=120)

    print("\nKapitel 32 Demo abgeschlossen, Grafiken gespeichert.")
