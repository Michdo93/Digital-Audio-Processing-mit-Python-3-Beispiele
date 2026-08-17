"""
Kapitel 22 - Differenzielle Codierung
===========================================
Zeigt, warum benachbarte Audio-Samples meist sehr aehnlich sind, und
wie das Speichern von DIFFERENZEN statt Rohwerten die Entropie (und
damit den fuer verlustfreie Kompression benoetigten Speicherplatz)
deutlich senkt.
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from dap_utils.testsignal import testsignal_gitarre


def pcm_kodieren(signal: np.ndarray, bits: int) -> np.ndarray:
    """Wie in Kapitel 21: Quantisierung auf 2**bits vorzeichenbehaftete
    Ganzzahlstufen."""
    max_wert = 2 ** (bits - 1) - 1
    geclippt = np.clip(signal, -1.0, 1.0)
    return np.round(geclippt * max_wert).astype(np.int64)


def differenzieren(codes: np.ndarray) -> np.ndarray:
    """Differenzencodierung: statt der Rohwerte werden nur die
    Unterschiede zum jeweils vorigen Sample gespeichert:
        d[n] = x[n] - x[n-1],  d[0] = x[0]
    Bei typischem Audio (benachbarte Samples aehneln sich) sind diese
    Differenzen im Mittel deutlich kleiner als die Rohwerte selbst."""
    d = np.empty_like(codes)
    d[0] = codes[0]
    d[1:] = np.diff(codes)
    return d


def rekonstruieren(differenzen: np.ndarray) -> np.ndarray:
    """Kehrt differenzieren() um - dieselbe laufende Summe
    (Integration) wie in Kapitel 4."""
    return np.cumsum(differenzen)


def empirische_entropie(werte: np.ndarray) -> float:
    """Schaetzt die Entropie (in Bit) einer Ganzzahlfolge aus ihrer
    empirischen Haeufigkeitsverteilung:
        H = -sum( p(x) * log2(p(x)) )
    Die Entropie ist die theoretische UNTERGRENZE der mittleren
    Bitanzahl pro Sample, die ein perfekter verlustfreier Kodierer
    (z.B. Huffman-Codierung, Kapitel 22-Vertiefung folgt in der
    Bewegtbildcodierung) im Mittel erreichen koennte."""
    werte_eindeutig, haeufigkeiten = np.unique(werte, return_counts=True)
    wahrscheinlichkeiten = haeufigkeiten / len(werte)
    return -np.sum(wahrscheinlichkeiten * np.log2(wahrscheinlichkeiten))


if __name__ == "__main__":
    sr, gitarre = testsignal_gitarre(dauer=0.3)
    bits = 12
    codes = pcm_kodieren(gitarre, bits)

    differenzen = differenzieren(codes)
    rekonstruiert = rekonstruieren(differenzen)
    print("Max. Rekonstruktionsfehler:", np.max(np.abs(codes - rekonstruiert)))

    # --- Wertebereich: Rohwerte vs. Differenzen ---
    print(f"\nRohwerte:    Bereich [{codes.min()}, {codes.max()}], "
          f"Standardabweichung {codes.std():.1f}")
    print(f"Differenzen: Bereich [{differenzen.min()}, {differenzen.max()}], "
          f"Standardabweichung {differenzen.std():.1f}")

    # --- Entropie: Rohwerte vs. Differenzen ---
    entropie_roh = empirische_entropie(codes)
    entropie_diff = empirische_entropie(differenzen)
    print(f"\nEntropie der Rohwerte:    {entropie_roh:.2f} Bit/Sample "
          f"(PCM verwendet fest {bits} Bit/Sample)")
    print(f"Entropie der Differenzen: {entropie_diff:.2f} Bit/Sample")
    print(f"Theoretisches Einsparpotenzial: {(1 - entropie_diff/entropie_roh)*100:.1f}%")

    # --- Visualisierung ---
    fig1, achsen1 = plt.subplots(2, 2, figsize=(10, 6))
    t = np.arange(len(codes)) / sr
    achsen1[0, 0].plot(t, codes, linewidth=0.5)
    achsen1[0, 0].set_title("Rohwerte (PCM-Codes)")
    achsen1[0, 1].plot(t, differenzen, linewidth=0.5)
    achsen1[0, 1].set_title("Differenzen zum Vorwert")

    achsen1[1, 0].hist(codes, bins=60)
    achsen1[1, 0].set_title(f"Histogramm Rohwerte\nEntropie={entropie_roh:.2f} Bit")
    achsen1[1, 1].hist(differenzen, bins=60)
    achsen1[1, 1].set_title(f"Histogramm Differenzen\nEntropie={entropie_diff:.2f} Bit")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel22_differenzen_histogramm.png"), dpi=120)

    print("\nKapitel 22 Demo abgeschlossen, Grafik gespeichert.")
