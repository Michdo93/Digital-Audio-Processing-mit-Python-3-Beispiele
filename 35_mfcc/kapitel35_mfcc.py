"""
Kapitel 35 - MFCCs (Mel-Frequency Cepstral Coefficients)
==============================================================
Implementiert Mel-Skala, Mel-Filterbank und den Cepstrum-Trick zu
vollstaendigen MFCCs - dem Standardmerkmal fuer Klangfarbe statt
Tonhoehe, Grundlage klassischer Spracherkennung.
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from dap_utils.testsignal import testsignal_gitarre


def hz_zu_mel(f: np.ndarray) -> np.ndarray:
    """Wandelt Hertz in die Mel-Skala um - eine perzeptuelle
    Tonhoehenskala (Stevens, Volkmann, Newman, 1937), auf der gleiche
    Abstaende ungefaehr gleichen WAHRGENOMMENEN Tonhoehenunterschieden
    entsprechen. Dieselbe Grundidee wie die Dezibel-Skala aus
    Kapitel 1, hier fuer Frequenz statt Lautstaerke."""
    return 2595 * np.log10(1 + f / 700)


def mel_zu_hz(m: np.ndarray) -> np.ndarray:
    """Kehrt hz_zu_mel() um."""
    return 700 * (10 ** (m / 2595) - 1)


def mel_filterbank(anzahl_filter: int, fenstergroesse: int, samplerate: int,
                    f_min: float = 0, f_max: float = None) -> np.ndarray:
    """Baut eine Bank aus dreieckigen Filtern, gleichmaessig auf der
    MEL-Skala verteilt (nicht auf der linearen Hz-Skala!) - dadurch
    haben tiefe Frequenzen (wo das Gehoer fein aufloest) schmale,
    dicht beieinanderliegende Filter, hohe Frequenzen breite, weit
    auseinanderliegende Filter. Genau das bildet nach, wie fein das
    menschliche Gehoer Frequenzunterschiede tatsaechlich wahrnimmt."""
    f_max = f_max or samplerate / 2
    mel_min, mel_max = hz_zu_mel(np.array([f_min, f_max]))
    mel_punkte = np.linspace(mel_min, mel_max, anzahl_filter + 2)
    hz_punkte = mel_zu_hz(mel_punkte)
    bin_punkte = np.floor((fenstergroesse + 1) * hz_punkte / samplerate).astype(int)

    filterbank = np.zeros((anzahl_filter, fenstergroesse // 2 + 1))
    for i in range(1, anzahl_filter + 1):
        links, mitte, rechts = bin_punkte[i - 1], bin_punkte[i], bin_punkte[i + 1]
        for k in range(links, mitte):
            if mitte > links:
                filterbank[i - 1, k] = (k - links) / (mitte - links)
        for k in range(mitte, rechts):
            if rechts > mitte:
                filterbank[i - 1, k] = (rechts - k) / (rechts - mitte)
    return filterbank


def mfcc(signal: np.ndarray, samplerate: int, anzahl_koeffizienten: int = 13,
         anzahl_filter: int = 26, fenstergroesse: int = 2048) -> np.ndarray:
    """Berechnet die MFCCs eines (kurzen) Signalausschnitts:
      1. Leistungsspektrum per FFT (Kapitel 11).
      2. Mel-Filterbank anwenden: Energie in jedem Mel-Band bündeln.
      3. Logarithmus der Bandenergien (vgl. Dezibel, Kapitel 1).
      4. DCT (Kapitel 16) der log-Bandenergien - der eigentliche
         'Cepstrum'-Trick: Er trennt die GROBE FORM der spektralen
         Huellkurve (niedrige DCT-Koeffizienten, das ist die
         Klangfarbe) von den FEINEN, schnell schwankenden Details
         (hohe Koeffizienten, groesstenteils die eigentliche Tonhoehe/
         Harmonische-Struktur) - nur die ersten paar Koeffizienten
         werden behalten."""
    fenster = signal[:fenstergroesse] * np.hanning(min(fenstergroesse, len(signal)))
    if len(fenster) < fenstergroesse:
        fenster = np.pad(fenster, (0, fenstergroesse - len(fenster)))

    spektrum = np.abs(np.fft.rfft(fenster)) ** 2
    filterbank = mel_filterbank(anzahl_filter, fenstergroesse, samplerate)
    bandenergien = filterbank @ spektrum
    log_energien = np.log(bandenergien + 1e-10)

    # DCT-II (wie Kapitel 16), aber nur direkt fuer die ersten Koeffizienten berechnet
    N = anzahl_filter
    n = np.arange(N)
    koeffizienten = np.zeros(anzahl_koeffizienten)
    for k in range(anzahl_koeffizienten):
        koeffizienten[k] = np.sum(log_energien * np.cos(np.pi / N * (n + 0.5) * k))
    return koeffizienten


if __name__ == "__main__":
    sr = 44100

    # --- Die Mel-Skala selbst: linear in Hz vs. gleichmaessig in Mel ---
    frequenzen = np.linspace(20, 20000, 500)
    mel_werte = hz_zu_mel(frequenzen)

    fig1, ax1 = plt.subplots(figsize=(6, 4.5))
    ax1.plot(frequenzen, mel_werte)
    ax1.set_xlabel("Frequenz (Hz)")
    ax1.set_ylabel("Mel")
    ax1.set_title("Die Mel-Skala: komprimiert hohe Frequenzen stark")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel35_mel_skala.png"), dpi=120)

    # --- Die Mel-Filterbank visualisieren ---
    bank = mel_filterbank(anzahl_filter=13, fenstergroesse=2048, samplerate=sr)
    freq_achse = np.fft.rfftfreq(2048, 1 / sr)

    fig2, ax2 = plt.subplots(figsize=(8, 4))
    for filt in bank:
        ax2.plot(freq_achse, filt)
    ax2.set_xlim(0, 8000)
    ax2.set_xlabel("Frequenz (Hz)")
    ax2.set_ylabel("Filtergewicht")
    ax2.set_title("Mel-Filterbank: schmale Filter bei tiefen, breite bei hohen Frequenzen")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel35_filterbank.png"), dpi=120)

    # --- MFCCs: klangfarben-aehnlich trotz unterschiedlicher Tonhoehe? ---
    _, gitarre_440 = testsignal_gitarre(dauer=0.1)  # Grundton A4 = 440 Hz

    def einfache_oktave(signal, faktor):
        n_neu = int(len(signal) / faktor)
        indizes = np.clip((np.arange(n_neu) * faktor).astype(int), 0, len(signal) - 1)
        return signal[indizes]

    gitarre_220 = einfache_oktave(gitarre_440, 0.5)   # eine Oktave tiefer
    gitarre_880 = einfache_oktave(gitarre_440, 2.0)   # eine Oktave hoeher

    rng = np.random.default_rng(5)
    weisses_rauschen = rng.normal(0, 0.3, 4096)

    mfcc_440 = mfcc(gitarre_440, sr)
    mfcc_220 = mfcc(gitarre_220, sr)
    mfcc_880 = mfcc(gitarre_880, sr)
    mfcc_rauschen = mfcc(weisses_rauschen, sr)

    def abstand(a, b):
        return np.sqrt(np.sum((a - b) ** 2))

    print("Euklidischer Abstand der MFCC-Vektoren (kleiner = ähnlichere Klangfarbe):")
    print(f"  Gitarre 440Hz <-> Gitarre 220Hz (eine Oktave tiefer): {abstand(mfcc_440, mfcc_220):.2f}")
    print(f"  Gitarre 440Hz <-> Gitarre 880Hz (eine Oktave höher):  {abstand(mfcc_440, mfcc_880):.2f}")
    print(f"  Gitarre 440Hz <-> weißes Rauschen (andere Klangfarbe): {abstand(mfcc_440, mfcc_rauschen):.2f}")

    fig3, ax3 = plt.subplots(figsize=(8, 4.5))
    breite = 0.2
    x = np.arange(13)
    ax3.bar(x - breite, mfcc_220, width=breite, label="Gitarre 220 Hz")
    ax3.bar(x, mfcc_440, width=breite, label="Gitarre 440 Hz")
    ax3.bar(x + breite, mfcc_880, width=breite, label="Gitarre 880 Hz")
    ax3.set_xlabel("MFCC-Koeffizient")
    ax3.set_ylabel("Wert")
    ax3.set_title("MFCCs derselben Gitarre bei drei verschiedenen Tonhöhen")
    ax3.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel35_mfcc_vergleich.png"), dpi=120)

    print("\nKapitel 35 Demo abgeschlossen, Grafiken gespeichert.")
