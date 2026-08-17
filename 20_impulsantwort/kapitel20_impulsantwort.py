"""
Kapitel 20 - Impulsantwort und eigene Filterkerne
=======================================================
Baut eine synthetische Raum-Impulsantwort (viele abklingende,
zufaellig verteilte Reflexionen) und nutzt sie, um unseren
Gitarrenton per Faltung mit einem Hall-Effekt (Convolution Reverb)
zu versehen - der direkte Praxisnutzen der Faltung aus Kapitel 7,
jetzt mit einer deutlich realistischeren Impulsantwort als dem
einfachen Mehrfach-Echo von damals.
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from dap_utils.testsignal import testsignal_gitarre


def synthetische_raumimpulsantwort(samplerate: int, nachhallzeit_s: float,
                                    dichte_pro_sekunde: int = 2000, seed: int = 0) -> np.ndarray:
    """Baut eine stark vereinfachte 'Raum'-Impulsantwort: Ein
    Direktschall-Impuls bei n=0, gefolgt von vielen zufaellig
    verteilten, mit der Zeit exponentiell abklingenden Reflexionen -
    eine grobe, aber brauchbare Naeherung an die tatsaechliche
    Akustik eines echten Raums (unzaehlige Wandreflexionen, die mit
    der Zeit leiser werden). 'nachhallzeit_s' bestimmt ungefaehr, wie
    lange es dauert, bis der Nachhall auf 1/1000 seiner urspruenglichen
    Staerke abgeklungen ist (angelehnt an die RT60-Kenngroesse echter
    Raumakustik)."""
    laenge = int(samplerate * nachhallzeit_s)
    rng = np.random.default_rng(seed)

    h = np.zeros(laenge)
    h[0] = 1.0  # Direktschall

    anzahl_reflexionen = int(dichte_pro_sekunde * nachhallzeit_s)
    zeitpunkte = rng.integers(1, laenge, size=anzahl_reflexionen)
    # Abklingfaktor so gewaehlt, dass bei t=nachhallzeit_s die Amplitude auf 1/1000 gesunken ist
  
    tau = nachhallzeit_s / np.log(1000)
    amplituden = np.exp(-zeitpunkte / samplerate / tau) * rng.uniform(-1, 1, anzahl_reflexionen)

    for t, a in zip(zeitpunkte, amplituden):
        h[t] += a * 0.3  # Skalierung, damit der Hall das Signal nicht uebersteuert

    return h


if __name__ == "__main__":
    sr = 44100

    # --- Zwei "Raeume" mit unterschiedlicher Nachhallzeit ---
    kleiner_raum = synthetische_raumimpulsantwort(sr, nachhallzeit_s=0.3, dichte_pro_sekunde=3000)
    grosser_raum = synthetische_raumimpulsantwort(sr, nachhallzeit_s=1.5, dichte_pro_sekunde=2000)

    fig1, achsen1 = plt.subplots(1, 2, figsize=(9, 3.5))
    for ax, h, titel in zip(achsen1, [kleiner_raum, grosser_raum],
                              ["Kleiner Raum (0.3s Nachhall)", "Großer Raum (1.5s Nachhall)"]):
        t = np.arange(len(h)) / sr
        ax.plot(t, h, linewidth=0.4)
        ax.set_title(titel, fontsize=9)
        ax.set_xlabel("Zeit (s)")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel20_impulsantworten.png"), dpi=120)

    # --- Convolution Reverb: unseren Gitarrenton in beiden Raeumen "spielen" ---
    _, gitarre = testsignal_gitarre(dauer=0.5)

    ziel_laenge_klein = len(gitarre) + len(kleiner_raum) - 1
    hall_klein = np.real(np.fft.ifft(
        np.fft.fft(gitarre, n=ziel_laenge_klein) * np.fft.fft(kleiner_raum, n=ziel_laenge_klein)))

    ziel_laenge_gross = len(gitarre) + len(grosser_raum) - 1
    hall_gross = np.real(np.fft.ifft(
        np.fft.fft(gitarre, n=ziel_laenge_gross) * np.fft.fft(grosser_raum, n=ziel_laenge_gross)))

    hall_klein /= np.max(np.abs(hall_klein))
    hall_gross /= np.max(np.abs(hall_gross))

    fig2, achsen2 = plt.subplots(3, 1, figsize=(9, 7))
    t_original = np.arange(len(gitarre)) / sr
    achsen2[0].plot(t_original, gitarre)
    achsen2[0].set_title("Original (trocken, ohne Hall)")
    t_klein = np.arange(len(hall_klein)) / sr
    achsen2[1].plot(t_klein, hall_klein)
    achsen2[1].set_title("Gefaltet mit kleinem Raum (0.3s Nachhall)")
    t_gross = np.arange(len(hall_gross)) / sr
    achsen2[2].plot(t_gross, hall_gross)
    achsen2[2].set_title("Gefaltet mit großem Raum (1.5s Nachhall)")
    for a in achsen2:
        a.set_xlabel("Zeit (s)")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel20_convolution_reverb.png"), dpi=120)

    print(f"Trockenes Signal: {len(gitarre)} Samples ({len(gitarre)/sr:.2f}s)")
    print(f"Mit kleinem Raum gefaltet: {len(hall_klein)} Samples ({len(hall_klein)/sr:.2f}s)")
    print(f"Mit großem Raum gefaltet: {len(hall_gross)} Samples ({len(hall_gross)/sr:.2f}s)")
    print("(die Faltung VERLAENGERT das Signal automatisch um die Nachhallzeit, vgl. Kapitel 7)")

    print("\nKapitel 20 Demo abgeschlossen, Grafiken gespeichert.")
