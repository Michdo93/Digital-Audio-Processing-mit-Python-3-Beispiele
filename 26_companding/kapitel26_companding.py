"""
Kapitel 26 - Companding: mu-law und A-law
================================================
Implementiert mu-law- und A-law-Companding (nichtlineare
Quantisierung, die die logarithmische Lautstaerkewahrnehmung des
Gehoers aus Kapitel 1 ausnutzt) und zeigt, wie 8-Bit-companded PCM
bei leisen Signalen deutlich besser abschneidet als 8-Bit-lineares PCM.
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from dap_utils.testsignal import testsignal_gitarre


def mu_law_kompandieren(x: np.ndarray, mu: float = 255) -> np.ndarray:
    """mu-law-Kompandierung (Nordamerika/Japan-Telefonstandard):
        F(x) = sign(x) * ln(1 + mu*|x|) / ln(1 + mu)
    Komprimiert den Wertebereich [-1,1] NICHTLINEAR: kleine Amplituden
    werden relativ gesehen STARK gespreizt (mehr Quantisierungsstufen
    fuer leise Signale), grosse Amplituden gestaucht (weniger Stufen
    fuer laute Signale, wo ein grober Quantisierungsfehler ohnehin
    kaum auffaellt - vgl. die Dezibel-Wahrnehmung aus Kapitel 1)."""
    return np.sign(x) * np.log1p(mu * np.abs(x)) / np.log1p(mu)


def mu_law_expandieren(y: np.ndarray, mu: float = 255) -> np.ndarray:
    """Kehrt mu_law_kompandieren() um (Dekompandierung)."""
    return np.sign(y) * ((1 + mu) ** np.abs(y) - 1) / mu


def a_law_kompandieren(x: np.ndarray, A: float = 87.6) -> np.ndarray:
    """A-law-Kompandierung (europaeischer Telefonstandard) - stueckweise
    definiert: linear nahe Null (unterhalb 1/A), logarithmisch darueber."""
    abs_x = np.abs(x)
    schwelle = 1.0 / A
    linear_teil = A * abs_x / (1 + np.log(A))
    log_teil = (1 + np.log(A * abs_x)) / (1 + np.log(A))
    ergebnis = np.where(abs_x < schwelle, linear_teil, log_teil)
    return np.sign(x) * ergebnis


def a_law_expandieren(y: np.ndarray, A: float = 87.6) -> np.ndarray:
    """Kehrt a_law_kompandieren() um."""
    abs_y = np.abs(y)
    schwelle = 1.0 / (1 + np.log(A))
    linear_teil = abs_y * (1 + np.log(A)) / A
    log_teil = np.exp(abs_y * (1 + np.log(A)) - 1) / A
    ergebnis = np.where(abs_y < schwelle, linear_teil, log_teil)
    return np.sign(y) * ergebnis


def quantisieren(werte: np.ndarray, bits: int) -> np.ndarray:
    M = 2 ** (bits - 1) - 1
    return np.round(np.clip(werte, -1, 1) * M) / M


def snr_db(original: np.ndarray, rekonstruiert: np.ndarray) -> float:
    rauschen = original - rekonstruiert
    leistung_signal = np.mean(original ** 2)
    leistung_rauschen = np.mean(rauschen ** 2)
    if leistung_rauschen == 0 or leistung_signal == 0:
        return np.inf
    return 10 * np.log10(leistung_signal / leistung_rauschen)


if __name__ == "__main__":
    # --- Verifikation: kompandieren + expandieren = Identitaet ---
    rng = np.random.default_rng(0)
    test = rng.uniform(-1, 1, 1000)
    fehler_mu = np.max(np.abs(mu_law_expandieren(mu_law_kompandieren(test)) - test))
    fehler_a = np.max(np.abs(a_law_expandieren(a_law_kompandieren(test)) - test))
    print(f"Max. Fehler mu-law kompandieren+expandieren: {fehler_mu:.2e}")
    print(f"Max. Fehler A-law kompandieren+expandieren:  {fehler_a:.2e}")

    # --- Die Kompandierungskurven selbst ---
    x = np.linspace(-1, 1, 500)
    fig1, ax1 = plt.subplots(figsize=(6, 5))
    ax1.plot(x, x, "gray", linestyle="--", label="Linear (kein Companding)")
    ax1.plot(x, mu_law_kompandieren(x), label="mu-law (mu=255)")
    ax1.plot(x, a_law_kompandieren(x), label="A-law (A=87.6)")
    ax1.set_xlabel("Eingang x")
    ax1.set_ylabel("Kompandiert F(x)")
    ax1.set_title("Kompandierungskurven: mehr Auflösung bei kleinen Amplituden")
    ax1.legend()
    ax1.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel26_kompandierungskurven.png"), dpi=120)

    # --- SNR ueber verschiedene Signalpegel: linear vs. mu-law, bei 8 Bit ---
    sr = 44100
    dauer = 0.1
    t = np.arange(int(sr * dauer)) / sr
    bits = 8

    pegel_db = np.linspace(-40, 0, 20)  # von leise (-40dB) bis voll ausgesteuert (0dB)
    snr_linear = []
    snr_mu = []
    for pegel in pegel_db:
        amplitude = 10 ** (pegel / 20)
        ton = amplitude * np.sin(2 * np.pi * 1000 * t)

        linear_q = quantisieren(ton, bits)
        snr_linear.append(snr_db(ton, linear_q))

        kompandiert = mu_law_kompandieren(ton)
        kompandiert_q = quantisieren(kompandiert, bits)
        dekompandiert = mu_law_expandieren(kompandiert_q)
        snr_mu.append(snr_db(ton, dekompandiert))

    fig2, ax2 = plt.subplots(figsize=(7, 4.5))
    ax2.plot(pegel_db, snr_linear, "o-", label="Lineares 8-Bit-PCM")
    ax2.plot(pegel_db, snr_mu, "o-", label="8-Bit mu-law-companded")
    ax2.set_xlabel("Signalpegel (dB relativ zur Vollaussteuerung)")
    ax2.set_ylabel("SNR (dB)")
    ax2.set_title("SNR über den Signalpegel: linear vs. mu-law-Companding (je 8 Bit)")
    ax2.legend()
    ax2.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel26_snr_vergleich.png"), dpi=120)

    print(f"\nBei -40 dB (leises Signal): linear={snr_linear[0]:.1f} dB, "
          f"mu-law={snr_mu[0]:.1f} dB")
    print(f"Bei   0 dB (volle Aussteuerung): linear={snr_linear[-1]:.1f} dB, "
          f"mu-law={snr_mu[-1]:.1f} dB")

    print("\nKapitel 26 Demo abgeschlossen, Grafiken gespeichert.")
