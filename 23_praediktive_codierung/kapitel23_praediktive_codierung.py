"""
Kapitel 23 - Verlustfreie praediktive Codierung
=====================================================
Verallgemeinert die einfache Differenzencodierung aus Kapitel 22 zu
einer linearen Praediktion aus MEHREREN vergangenen Samples, und
zeigt, wie ein per kleinste-Quadrate optimierter Praediktor die
Entropie des Restfehlers weiter senkt.
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from dap_utils.testsignal import testsignal_gitarre


def pcm_kodieren(signal: np.ndarray, bits: int) -> np.ndarray:
    max_wert = 2 ** (bits - 1) - 1
    geclippt = np.clip(signal, -1.0, 1.0)
    return np.round(geclippt * max_wert).astype(np.int64)


def praediktor_ordnung_1(x: np.ndarray) -> np.ndarray:
    """Vorhersage 1. Ordnung: 'der naechste Wert wird wie der letzte
    sein' - x_vorhersage[n] = x[n-1]. Das ist exakt die
    Differenzencodierung aus Kapitel 22, nur als expliziter
    Praediktor formuliert."""
    vorhersage = np.empty_like(x)
    vorhersage[0] = 0
    vorhersage[1:] = x[:-1]
    return vorhersage


def praediktor_ordnung_2(x: np.ndarray) -> np.ndarray:
    """Vorhersage 2. Ordnung: 'der Trend der letzten beiden Werte
    setzt sich fort' - lineare Extrapolation:
        x_vorhersage[n] = 2*x[n-1] - x[n-2]
    Nutzt nicht nur den letzten Wert, sondern auch die zuletzt
    beobachtete STEIGUNG."""
    vorhersage = np.zeros_like(x)
    vorhersage[1] = x[0]
    vorhersage[2:] = 2 * x[1:-1] - x[:-2]
    return vorhersage


def optimalen_praediktor_anpassen(x: np.ndarray, ordnung: int) -> np.ndarray:
    """Bestimmt per kleinste-Quadrate-Anpassung die Koeffizienten
    a_1...a_p, die den Vorhersagefehler ueber das GESAMTE Signal
    minimieren:
        x_vorhersage[n] = a_1*x[n-1] + a_2*x[n-2] + ... + a_p*x[n-p]
    Das ist die Grundidee der linearen praediktiven Codierung (LPC),
    wie sie auch in ADPCM (Kapitel 25) und Sprachkompression verwendet
    wird - die Koeffizienten werden direkt aus den Daten gelernt,
    statt fest vorgegeben zu sein."""
    N = len(x)
    A = np.zeros((N - ordnung, ordnung))
    ziel = x[ordnung:]
    for k in range(ordnung):
        A[:, k] = x[ordnung - 1 - k: N - 1 - k]
    koeffizienten, _, _, _ = np.linalg.lstsq(A, ziel, rcond=None)
    vorhersage = np.zeros_like(x, dtype=np.float64)
    vorhersage[ordnung:] = A @ koeffizienten
    return vorhersage, koeffizienten


def empirische_entropie(werte: np.ndarray) -> float:
    werte_gerundet = np.round(werte).astype(np.int64)
    _, haeufigkeiten = np.unique(werte_gerundet, return_counts=True)
    p = haeufigkeiten / len(werte_gerundet)
    return -np.sum(p * np.log2(p))


if __name__ == "__main__":
    sr, gitarre = testsignal_gitarre(dauer=0.3)
    bits = 12
    codes = pcm_kodieren(gitarre, bits).astype(np.float64)

    ergebnisse = {}

    vorhersage_1 = praediktor_ordnung_1(codes)
    ergebnisse["Ordnung 1 (= Kapitel 22)"] = codes - vorhersage_1

    vorhersage_2 = praediktor_ordnung_2(codes)
    ergebnisse["Ordnung 2 (linear extrapoliert)"] = codes - vorhersage_2

    for ordnung in [2, 4, 8]:
        vorhersage_opt, koeff = optimalen_praediktor_anpassen(codes, ordnung)
        # Wie ein echter Codec muss auch dieser Praediktor auf ganze
        # Sample-Werte runden, bevor der Restfehler gebildet wird -
        # sonst waere der Restfehler nicht mehr verlustfrei rekonstruierbar
        # und der Vergleich mit den anderen (integer-basierten) Verfahren unfair.
        vorhersage_opt_gerundet = np.round(vorhersage_opt)
        rest = codes[ordnung:] - vorhersage_opt_gerundet[ordnung:]
        ergebnisse[f"Optimal, Ordnung {ordnung}"] = rest
        if ordnung == 4:
            print(f"Optimale Koeffizienten (Ordnung 4): {np.round(koeff, 3)}")

    entropie_roh = empirische_entropie(codes)
    print(f"\nEntropie der Rohwerte: {entropie_roh:.2f} Bit/Sample\n")
    print(f"{'Verfahren':<32}{'Entropie (Bit)':>16}{'Einsparung':>14}")
    print("-" * 62)
    for name, rest in ergebnisse.items():
        entropie = empirische_entropie(rest)
        einsparung = (1 - entropie / entropie_roh) * 100
        print(f"{name:<32}{entropie:>16.2f}{einsparung:>13.1f}%")

    # --- Visualisierung: Restfehler bei wachsender Praediktorordnung ---
    fig1, achsen1 = plt.subplots(1, 4, figsize=(13, 3.2))
    namen_plot = ["Ordnung 1 (= Kapitel 22)", "Ordnung 2 (linear extrapoliert)",
                  "Optimal, Ordnung 4", "Optimal, Ordnung 8"]
    for ax, name in zip(achsen1, namen_plot):
        rest = ergebnisse[name]
        ax.hist(rest, bins=60)
        entropie = empirische_entropie(rest)
        ax.set_title(f"{name}\nEntropie={entropie:.2f} Bit", fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel23_praediktoren_vergleich.png"), dpi=120)

    print("\nKapitel 23 Demo abgeschlossen, Grafik gespeichert.")
