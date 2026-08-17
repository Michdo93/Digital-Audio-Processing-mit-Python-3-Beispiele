"""
Kapitel 28 - Ein vereinfachtes, MP3-aehnliches Verfahren
==============================================================
Kombiniert blockweise DCT (Kapitel 16), Ruhehoerschwelle und
Maskierung (Kapitel 27) zu einem stark vereinfachten, aber
funktionierenden verlustbehafteten Audio-Codec: Pro Block werden nur
die Frequenzanteile behalten, die ueber der (durch den lautesten
Anteil angehobenen) Hoerschwelle liegen - alles andere wird verworfen.
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from dap_utils.testsignal import testsignal_gitarre


def dct2(x: np.ndarray) -> np.ndarray:
    N = len(x)
    n = np.arange(N)
    X = np.zeros(N)
    for k in range(N):
        X[k] = np.sum(x * np.cos(np.pi / N * (n + 0.5) * k))
    return X


def idct3(X: np.ndarray) -> np.ndarray:
    N = len(X)
    k = np.arange(1, N)
    n = np.arange(N)
    x = np.full(N, X[0] / 2.0)
    for i in n:
        x[i] += np.sum(X[1:] * np.cos(np.pi / N * (i + 0.5) * k))
    return x * 2.0 / N


def ruhehoerschwelle_db(frequenz_hz: np.ndarray) -> np.ndarray:
    f = np.maximum(frequenz_hz, 1.0) / 1000.0
    return (3.64 * f ** -0.8 - 6.5 * np.exp(-0.6 * (f - 3.3) ** 2) + 1e-3 * f ** 4)


def maskierungsschwelle_db(frequenzen: np.ndarray, maskierer_freq: float,
                            maskierer_pegel_db: float) -> np.ndarray:
    delta_bark = 13 * np.arctan(0.00076 * (frequenzen - maskierer_freq)) + \
                 3.5 * np.arctan(((frequenzen - maskierer_freq) / 7500) ** 2)
    abstand = frequenzen - maskierer_freq
    steigung = np.where(abstand < 0, -27, -12)
    return maskierer_pegel_db + steigung * np.abs(delta_bark)


def amplitude_zu_db(amplitude: np.ndarray) -> np.ndarray:
    """Wandelt eine DCT-Koeffizienten-Amplitude in einen groben
    dB-SPL-Schaetzwert um (willkuerliche, aber feste Referenz - fuer
    unsere Demo reicht eine konsistente relative Skala)."""
    return 20 * np.log10(np.abs(amplitude) + 1e-9) + 90


def block_psychoakustisch_komprimieren(block: np.ndarray, samplerate: int) -> tuple:
    """Verarbeitet einen einzelnen Signalblock:
    1. DCT berechnen.
    2. Jedem Koeffizienten seine ungefaehre Frequenz zuordnen.
    3. Den lautesten Koeffizienten als 'Maskierer' verwenden und
       daraus die Gesamt-Hoerschwelle ueber den ganzen Block berechnen.
    4. Alle Koeffizienten UNTER dieser Schwelle auf Null setzen
       (komplett verwerfen) - der eigentliche Kompressionsschritt."""
    N = len(block)
    koeffizienten = dct2(block)
    frequenzen = np.arange(N) * samplerate / (2 * N)

    pegel = amplitude_zu_db(koeffizienten)
    lautester_index = np.argmax(pegel)

    schwelle = np.maximum(
        ruhehoerschwelle_db(frequenzen),
        maskierungsschwelle_db(frequenzen, frequenzen[lautester_index], pegel[lautester_index])
    )

    hoerbar = pegel > schwelle
    koeffizienten_komprimiert = np.where(hoerbar, koeffizienten, 0.0)
    return koeffizienten_komprimiert, hoerbar


if __name__ == "__main__":
    sr, gitarre = testsignal_gitarre(dauer=0.3)
    blockgroesse = 512
    anzahl_bloecke = len(gitarre) // blockgroesse
    gitarre_zugeschnitten = gitarre[:anzahl_bloecke * blockgroesse]

    rekonstruiert = np.zeros_like(gitarre_zugeschnitten)
    anteil_behalten_liste = []

    for i in range(anzahl_bloecke):
        block = gitarre_zugeschnitten[i * blockgroesse:(i + 1) * blockgroesse]
        koeff_komprimiert, hoerbar = block_psychoakustisch_komprimieren(block, sr)
        rekonstruiert[i * blockgroesse:(i + 1) * blockgroesse] = idct3(koeff_komprimiert)
        anteil_behalten_liste.append(np.mean(hoerbar))

    anteil_behalten_mittel = np.mean(anteil_behalten_liste)
    kompressionsrate = 1 / anteil_behalten_mittel

    fehler = gitarre_zugeschnitten - rekonstruiert
    snr = 10 * np.log10(np.mean(gitarre_zugeschnitten ** 2) / np.mean(fehler ** 2))

    print(f"Blockgröße: {blockgroesse} Samples ({blockgroesse/sr*1000:.1f} ms)")
    print(f"Im Mittel behaltene Koeffizienten pro Block: {anteil_behalten_mittel*100:.1f}%")
    print(f"Kompressionsrate (grob, nur Koeffizientenanzahl): {kompressionsrate:.2f}x")
    print(f"SNR nach Rekonstruktion: {snr:.1f} dB")

    fig1, achsen1 = plt.subplots(3, 1, figsize=(9, 7))
    t = np.arange(len(gitarre_zugeschnitten)) / sr
    achsen1[0].plot(t, gitarre_zugeschnitten)
    achsen1[0].set_title("Original")
    achsen1[1].plot(t, rekonstruiert)
    achsen1[1].set_title(f"Rekonstruiert (nur {anteil_behalten_mittel*100:.0f}% der Koeffizienten behalten)")
    achsen1[2].plot(t, fehler, color="red", linewidth=0.5)
    achsen1[2].set_title(f"Fehler (Original - Rekonstruiert), SNR={snr:.1f} dB")
    for a in achsen1:
        a.set_xlabel("Zeit (s)")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel28_mp3_rekonstruktion.png"), dpi=120)

    # --- Ein einzelner Block im Detail: welche Koeffizienten ueberleben? ---
    beispiel_block = gitarre_zugeschnitten[10 * blockgroesse:11 * blockgroesse]
    koeff_original = dct2(beispiel_block)
    koeff_komprimiert, hoerbar = block_psychoakustisch_komprimieren(beispiel_block, sr)

    fig2, ax2 = plt.subplots(figsize=(8, 4.5))
    frequenzen_block = np.arange(blockgroesse) * sr / (2 * blockgroesse)
    ax2.plot(frequenzen_block, amplitude_zu_db(koeff_original), label="Alle Koeffizienten")
    ax2.scatter(frequenzen_block[hoerbar], amplitude_zu_db(koeff_original)[hoerbar],
                color="green", s=10, label="Behalten (hörbar)", zorder=5)
    ax2.scatter(frequenzen_block[~hoerbar], amplitude_zu_db(koeff_original)[~hoerbar],
                color="red", s=5, alpha=0.3, label="Verworfen (maskiert)", zorder=4)
    ax2.set_xlim(0, 5000)
    ax2.set_xlabel("Frequenz (Hz)")
    ax2.set_ylabel("Pegel (dB, geschätzt)")
    ax2.set_title("Ein einzelner Block: welche Koeffizienten überleben die Maskierung?")
    ax2.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel28_block_detail.png"), dpi=120)

    print("\nKapitel 28 Demo abgeschlossen, Grafiken gespeichert.")
