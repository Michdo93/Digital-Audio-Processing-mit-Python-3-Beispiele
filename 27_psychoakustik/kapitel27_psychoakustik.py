"""
Kapitel 27 - Psychoakustik und Maskierungseffekte
=======================================================
Implementiert die Ruhehoerschwelle (frequenzabhaengige
Hoerempfindlichkeit) und ein vereinfachtes Modell der simultanen
(frequenzbezogenen) Maskierung - die Grundlage jeder
psychoakustischen Audiokompression wie MP3.
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))


def ruhehoerschwelle_db(frequenz_hz: np.ndarray) -> np.ndarray:
    """Modelliert die Ruhehoerschwelle (absolute threshold of hearing):
    wie laut (in dB SPL) ein reiner Ton bei gegebener Frequenz sein
    muss, um GERADE NOCH wahrgenommen zu werden - in voelliger Stille,
    ohne jede Maskierung durch andere Toene. Das menschliche Ohr ist
    im Bereich von ca. 2-5 kHz am empfindlichsten (dort liegt die
    Schwelle am niedrigsten) und deutlich unempfindlicher an den
    Raendern des Hoerbereichs (vgl. Kapitel 1). Wir verwenden die
    bekannte Naeherungsformel nach Terhardt (1979)."""
    f = frequenz_hz / 1000.0  # in kHz
    return (3.64 * f ** -0.8
            - 6.5 * np.exp(-0.6 * (f - 3.3) ** 2)
            + 1e-3 * f ** 4)


def maskierungsschwelle_db(frequenzen: np.ndarray, maskierer_freq: float,
                            maskierer_pegel_db: float) -> np.ndarray:
    """Vereinfachtes Modell der simultanen Maskierung: Ein lauter Ton
    bei maskierer_freq hebt die Hoerschwelle in seiner NAEHERUNG an -
    leisere Toene darunter werden dadurch unhoerbar, obwohl sie ohne
    den lauten Ton problemlos wahrnehmbar waeren. Die Maskierungskurve
    faellt (grob vereinfacht, asymmetrisch) zu beiden Seiten hin ab -
    steiler zu tieferen, sanfter zu hoeheren Frequenzen hin, wie bei
    echten Verdeckungskurven typisch."""
    delta_bark = 13 * np.arctan(0.00076 * (frequenzen - maskierer_freq)) + \
                 3.5 * np.arctan(((frequenzen - maskierer_freq) / 7500) ** 2)
    abstand = frequenzen - maskierer_freq
    steigung = np.where(abstand < 0, -27, -12)  # dB pro "Bark" grob genaehert
    daempfung = steigung * np.abs(delta_bark)
    return maskierer_pegel_db + daempfung


def globale_maskierungsschwelle(frequenzen: np.ndarray, maskierer_liste: list) -> np.ndarray:
    """Kombiniert Ruhehoerschwelle und alle einzelnen Maskierungskurven
    zu einer GESAMTEN Hoerschwelle: An jeder Frequenz gilt das lauteste
    aller Schwellwerte (Ruhehoerschwelle ODER irgendeine
    Maskierungskurve) - alles darunter ist fuer das menschliche Ohr in
    diesem Kontext nicht wahrnehmbar."""
    gesamt = ruhehoerschwelle_db(frequenzen).copy()
    for freq, pegel in maskierer_liste:
        maske = maskierungsschwelle_db(frequenzen, freq, pegel)
        gesamt = np.maximum(gesamt, maske)
    return gesamt


if __name__ == "__main__":
    frequenzen = np.linspace(20, 20000, 2000)

    # --- Die Ruhehoerschwelle ueber den gesamten Hoerbereich ---
    schwelle = ruhehoerschwelle_db(frequenzen)
    minimum_freq = frequenzen[np.argmin(schwelle)]
    print(f"Empfindlichster Bereich des menschlichen Gehörs: ca. {minimum_freq:.0f} Hz")

    fig1, ax1 = plt.subplots(figsize=(7, 4.5))
    ax1.semilogx(frequenzen, schwelle)
    ax1.set_xlabel("Frequenz (Hz)")
    ax1.set_ylabel("Ruhehörschwelle (dB SPL)")
    ax1.set_title("Ruhehörschwelle: wie laut ein Ton mindestens sein muss,\num in Stille gehört zu werden")
    ax1.grid(alpha=0.3, which="both")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel27_ruhehoerschwelle.png"), dpi=120)

    # --- Simultane Maskierung: ein lauter Ton verdeckt seine Nachbarschaft ---
    maskierer_freq = 1000.0
    maskierer_pegel = 60.0  # dB SPL - ein deutlich hoerbarer Ton

    gesamtschwelle = globale_maskierungsschwelle(frequenzen, [(maskierer_freq, maskierer_pegel)])

    # Zwei Testtoene: einer nah am Maskierer (sollte verdeckt werden),
    # einer weit weg (sollte trotz geringer Lautstaerke hoerbar bleiben)
    test_naeher = (1100.0, 25.0)   # 100 Hz Abstand, leise
    test_weiter = (5000.0, 25.0)   # weit entfernt, gleich leise

    def ist_hoerbar(freq, pegel, schwellenfunktion, freq_achse):
        schwelle_hier = np.interp(freq, freq_achse, schwellenfunktion)
        return pegel > schwelle_hier, schwelle_hier

    hoerbar_naeher, schwelle_naeher = ist_hoerbar(*test_naeher, gesamtschwelle, frequenzen)
    hoerbar_weiter, schwelle_weiter = ist_hoerbar(*test_weiter, gesamtschwelle, frequenzen)

    print(f"\nMaskierer: {maskierer_freq:.0f} Hz bei {maskierer_pegel:.0f} dB SPL")
    print(f"Testton bei {test_naeher[0]:.0f} Hz, {test_naeher[1]:.0f} dB SPL: "
          f"Hörschwelle dort = {schwelle_naeher:.1f} dB -> "
          f"{'HÖRBAR' if hoerbar_naeher else 'MASKIERT (unhörbar)'}")
    print(f"Testton bei {test_weiter[0]:.0f} Hz, {test_weiter[1]:.0f} dB SPL: "
          f"Hörschwelle dort = {schwelle_weiter:.1f} dB -> "
          f"{'HÖRBAR' if hoerbar_weiter else 'MASKIERT (unhörbar)'}")

    fig2, ax2 = plt.subplots(figsize=(8, 5))
    ax2.semilogx(frequenzen, ruhehoerschwelle_db(frequenzen), "gray", linestyle="--",
                 label="Ruhehörschwelle")
    ax2.semilogx(frequenzen, gesamtschwelle, label="Gesamte Hörschwelle (mit Maskierer)")
    ax2.scatter([maskierer_freq], [maskierer_pegel], color="red", zorder=5,
                label=f"Maskierer ({maskierer_freq:.0f} Hz, {maskierer_pegel:.0f} dB)")
    ax2.scatter([test_naeher[0]], [test_naeher[1]],
                marker="x", color="orange", s=100, zorder=5,
                label=f"Testton nah ({test_naeher[0]:.0f} Hz) - maskiert")
    ax2.scatter([test_weiter[0]], [test_weiter[1]],
                marker="x", color="green", s=100, zorder=5,
                label=f"Testton fern ({test_weiter[0]:.0f} Hz) - hörbar")
    ax2.set_xlabel("Frequenz (Hz)")
    ax2.set_ylabel("Pegel (dB SPL)")
    ax2.set_title("Simultane Maskierung: ein lauter 1-kHz-Ton verdeckt seine Nachbarschaft")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3, which="both")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel27_maskierung.png"), dpi=120)

    print("\nKapitel 27 Demo abgeschlossen, Grafiken gespeichert.")
