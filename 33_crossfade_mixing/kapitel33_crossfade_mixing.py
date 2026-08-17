"""
Kapitel 33 - Crossfades und Audio-Mixing
==============================================
Implementiert einfaches additives Mischen mehrerer Spuren sowie
lineares und energieerhaltendes ("equal power") Crossfading - und
zeigt, warum lineares Crossfading bei unkorrelierten Signalen zu
einem hoerbaren Lautstaerkeeinbruch in der Mitte fuehrt.
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from dap_utils.testsignal import testsignal_gitarre


def mischen(spuren: list, normalisieren: bool = True) -> np.ndarray:
    """Mischt mehrere Audiospuren durch einfache Addition - das
    physikalisch korrekte Modell fuer sich ueberlagernden Schalldruck
    (Kapitel 1). Da die Summe mehrerer Spuren leicht den Bereich
    [-1, 1] verlaesst, wird optional auf den lautesten Spitzenwert
    normalisiert (Peak-Normalisierung, Kapitel 29)."""
    laenge = max(len(s) for s in spuren)
    summe = np.zeros(laenge)
    for spur in spuren:
        summe[:len(spur)] += spur
    if normalisieren and np.max(np.abs(summe)) > 0:
        summe = summe / np.max(np.abs(summe))
    return summe


def crossfade_linear(a: np.ndarray, b: np.ndarray, ueberlapp: int) -> np.ndarray:
    """Lineares Crossfade: Signal a klingt linear aus (Faktor 1->0),
    Signal b klingt linear ein (Faktor 0->1), waehrend sich beide im
    Uebergangsbereich ueberlappen."""
    ausgabe = np.concatenate([a[:-ueberlapp], np.zeros(len(b) - ueberlapp + ueberlapp)])
    fade_out = np.linspace(1, 0, ueberlapp)
    fade_in = np.linspace(0, 1, ueberlapp)

    ausgabe = np.zeros(len(a) + len(b) - ueberlapp)
    ausgabe[:len(a) - ueberlapp] = a[:-ueberlapp]
    ausgabe[len(a) - ueberlapp:len(a)] = a[-ueberlapp:] * fade_out + b[:ueberlapp] * fade_in
    ausgabe[len(a):] = b[ueberlapp:]
    return ausgabe


def crossfade_equal_power(a: np.ndarray, b: np.ndarray, ueberlapp: int) -> np.ndarray:
    """Energieerhaltendes ('Equal Power') Crossfade: statt linearer
    Rampen werden Viertelwellen von Kosinus/Sinus verwendet:
        fade_out = cos(t * pi/2), fade_in = sin(t * pi/2),  t in [0,1]
    Der entscheidende Unterschied: fade_out^2 + fade_in^2 = 1 GENAU
    an jeder Stelle (trigonometrischer Pythagoras) - die addierte
    LEISTUNG zweier unkorrelierter Signale bleibt damit ueber den
    gesamten Uebergang konstant, waehrend sie bei linearen Rampen in
    der Mitte einbricht."""
    t = np.linspace(0, 1, ueberlapp)
    fade_out = np.cos(t * np.pi / 2)
    fade_in = np.sin(t * np.pi / 2)

    ausgabe = np.zeros(len(a) + len(b) - ueberlapp)
    ausgabe[:len(a) - ueberlapp] = a[:-ueberlapp]
    ausgabe[len(a) - ueberlapp:len(a)] = a[-ueberlapp:] * fade_out + b[:ueberlapp] * fade_in
    ausgabe[len(a):] = b[ueberlapp:]
    return ausgabe


def lokale_rms(signal: np.ndarray, fenstergroesse: int) -> np.ndarray:
    """Gleitender RMS-Pegel (vgl. Kapitel 29), um den
    Lautstaerkeverlauf ueber die Zeit sichtbar zu machen."""
    quadrat = signal ** 2
    kern = np.ones(fenstergroesse) / fenstergroesse
    return np.sqrt(np.convolve(quadrat, kern, mode="same"))


if __name__ == "__main__":
    sr, gitarre = testsignal_gitarre(dauer=0.3)

    # --- Einfaches Mischen mehrerer Spuren ---
    rng = np.random.default_rng(4)
    spur_a = gitarre
    spur_b = 0.5 * np.sin(2 * np.pi * 220 * np.arange(len(gitarre)) / sr)
    spur_c = 0.2 * rng.normal(0, 1, len(gitarre))

    gemischt = mischen([spur_a, spur_b, spur_c])
    print(f"Drei Spuren gemischt: Peak vorher (unnormalisiert) = "
          f"{np.max(np.abs(spur_a + spur_b[:len(spur_a)] + spur_c[:len(spur_a)])):.2f}, "
          f"nach Normalisierung = {np.max(np.abs(gemischt)):.2f}")

    # --- Crossfade zwischen zwei UNKORRELIERTEN Rauschsignalen ---
    # (Rauschen zeigt den Effekt am deutlichsten, da es keine zufaellige
    # Phasenuebereinstimmung gibt, die den Effekt verdecken koennte)
    dauer_teil = 0.5
    n = int(sr * dauer_teil)
    rauschen_a = rng.normal(0, 0.3, n)
    rauschen_b = rng.normal(0, 0.3, n)
    ueberlapp = int(sr * 0.15)  # 150ms Uebergang

    linear = crossfade_linear(rauschen_a, rauschen_b, ueberlapp)
    equal_power = crossfade_equal_power(rauschen_a, rauschen_b, ueberlapp)

    rms_linear = lokale_rms(linear, fenstergroesse=int(sr * 0.02))
    rms_equal = lokale_rms(equal_power, fenstergroesse=int(sr * 0.02))

    print(f"\nMittlerer RMS am Rand (nur ein Signal): {np.mean(rms_linear[:1000]):.4f}")
    print(f"Linear-Crossfade:      RMS in der Mitte des Übergangs = "
          f"{rms_linear[len(rauschen_a) - ueberlapp//2]:.4f}")
    print(f"Equal-Power-Crossfade: RMS in der Mitte des Übergangs = "
          f"{rms_equal[len(rauschen_a) - ueberlapp//2]:.4f}")

    fig1, achsen1 = plt.subplots(2, 1, figsize=(9, 6))
    t = np.arange(len(linear)) / sr
    achsen1[0].plot(t, rms_linear, label="Lineares Crossfade")
    achsen1[0].plot(t, rms_equal, label="Equal-Power-Crossfade")
    achsen1[0].axvspan((len(rauschen_a)-ueberlapp)/sr, len(rauschen_a)/sr,
                        color="gray", alpha=0.2, label="Übergangsbereich")
    achsen1[0].set_title("Lokaler RMS-Pegel über den Crossfade hinweg")
    achsen1[0].set_ylabel("RMS")
    achsen1[0].legend(fontsize=8)

    achsen1[1].plot(t, linear, linewidth=0.4, alpha=0.7, label="Linear")
    achsen1[1].plot(t, equal_power, linewidth=0.4, alpha=0.7, label="Equal Power")
    achsen1[1].set_title("Zeitsignal beider Crossfade-Varianten")
    achsen1[1].set_xlabel("Zeit (s)")
    achsen1[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel33_crossfade_vergleich.png"), dpi=120)

    # --- Die Fade-Kurven selbst ---
    fig2, ax2 = plt.subplots(figsize=(6, 4))
    t_kurve = np.linspace(0, 1, 200)
    ax2.plot(t_kurve, 1 - t_kurve, "--", label="Linear: fade out")
    ax2.plot(t_kurve, t_kurve, "--", label="Linear: fade in")
    ax2.plot(t_kurve, np.cos(t_kurve * np.pi / 2), label="Equal Power: fade out")
    ax2.plot(t_kurve, np.sin(t_kurve * np.pi / 2), label="Equal Power: fade in")
    ax2.set_xlabel("Position im Übergang (0=Anfang, 1=Ende)")
    ax2.set_ylabel("Gewicht")
    ax2.set_title("Lineare vs. Equal-Power-Fade-Kurven")
    ax2.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel33_fadekurven.png"), dpi=120)

    print("\nKapitel 33 Demo abgeschlossen, Grafiken gespeichert.")
