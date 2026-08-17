"""
Kapitel 2 - Digitalisierung von Schall: Abtastung, Quantisierung, Encoding
=============================================================================
Demonstriert die drei Schritte der Digitalisierung eines analogen
Signals: Abtastung (inkl. Nyquist-Theorem und Aliasing), Quantisierung
(inkl. Quantisierungsfehler und Signal-Rausch-Verhaeltnis) und
Binaer-Encoding.
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from dap_utils.testsignal import testsignal_synthetisch


def analoges_signal(t: np.ndarray, frequenz: float = 440.0) -> np.ndarray:
    """Ein 'analoges' (hier: extrem fein abgetastetes) Referenzsignal,
    das wir anschliessend mit unterschiedlichen Raten abtasten."""
    return np.sin(2 * np.pi * frequenz * t)


def abtasten(frequenz: float, samplerate: int, dauer: float) -> tuple:
    """Tastet einen reinen Sinuston mit der gegebenen Samplerate ab.
    Liefert die Zeitpunkte und die zugehoerigen Abtastwerte."""
    n = int(samplerate * dauer)
    t = np.arange(n) / samplerate
    return t, np.sin(2 * np.pi * frequenz * t)


def quantisieren(signal: np.ndarray, bits: int) -> np.ndarray:
    """Quantisiert ein Signal im Bereich [-1, 1] auf 2**bits gleich
    verteilte Stufen - der zweite Digitalisierungsschritt nach der
    Abtastung."""
    stufen = 2 ** bits
    # Auf [0, stufen-1] verschieben, runden, zurueckrechnen
    verschoben = (signal + 1) / 2 * (stufen - 1)
    quantisiert = np.round(verschoben)
    zurueck = quantisiert / (stufen - 1) * 2 - 1
    return zurueck


def quantisierungsfehler(original: np.ndarray, quantisiert: np.ndarray) -> np.ndarray:
    """Die Differenz zwischen Original und Quantisiertem - das
    Quantisierungsrauschen."""
    return original - quantisiert


def signal_rausch_verhaeltnis(signal: np.ndarray, rauschen: np.ndarray) -> float:
    """Signal-Rausch-Verhaeltnis (SNR) in Dezibel:
        SNR = 10 * log10(Leistung_Signal / Leistung_Rauschen)
    Je hoeher der SNR, desto weniger faellt das Quantisierungsrauschen
    im Vergleich zum eigentlichen Signal ins Gewicht."""
    leistung_signal = np.mean(signal ** 2)
    leistung_rauschen = np.mean(rauschen ** 2)
    if leistung_rauschen == 0:
        return np.inf
    return 10 * np.log10(leistung_signal / leistung_rauschen)


def binaer_kodieren(quantisiert_index: np.ndarray, bits: int) -> list:
    """Wandelt quantisierte Integer-Indizes in ihre Binaerdarstellung
    um - der dritte und letzte Digitalisierungsschritt (Encoding)."""
    return [format(int(w), f"0{bits}b") for w in quantisiert_index]


if __name__ == "__main__":
    dauer = 0.01  # 10ms
    frequenz = 440.0

    # --- Abtastung bei verschiedenen Raten ---
    raten = [44100, 4000, 800]  # letzte beide bewusst zu niedrig fuer Aliasing-Demo
    fig1, achsen1 = plt.subplots(1, 3, figsize=(11, 3.2))

    t_fein = np.linspace(0, dauer, 2000)
    referenz = analoges_signal(t_fein, frequenz)

    for ax, sr in zip(achsen1, raten):
        t_abgetastet, werte = abtasten(frequenz, sr, dauer)
        ax.plot(t_fein * 1000, referenz, "gray", alpha=0.5, label="Analog (Referenz)")
        ax.stem(t_abgetastet * 1000, werte, linefmt="b-", markerfmt="bo", basefmt=" ")
        ax.set_title(f"Samplerate {sr} Hz\n({sr/frequenz:.1f}x Grundfrequenz)", fontsize=9)
        ax.set_xlabel("Zeit (ms)")
    achsen1[0].legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel02_abtastraten.png"), dpi=120)

    # --- Nyquist/Aliasing: 440 Hz bei 500 Hz Samplerate abgetastet erscheint als tiefere Frequenz ---
    dauer_lang = 0.05
    sr_alias = 500
    t_alias, werte_alias = abtasten(440.0, sr_alias, dauer_lang)
    t_fein2 = np.linspace(0, dauer_lang, 4000)
    referenz2 = analoges_signal(t_fein2, 440.0)

    # Die scheinbare (Alias-)Frequenz laesst sich vorhersagen:
    alias_frequenz = abs(440.0 - sr_alias * round(440.0 / sr_alias))
    print(f"Nyquist-Frequenz bei {sr_alias} Hz Samplerate: {sr_alias/2} Hz")
    print(f"440 Hz > Nyquist-Frequenz -> erscheint als Alias bei {alias_frequenz:.1f} Hz")

    fig2, ax2 = plt.subplots(figsize=(7, 3.5))
    ax2.plot(t_fein2 * 1000, referenz2, "gray", alpha=0.4, label="Echte 440 Hz (analog)")
    ax2.stem(t_alias * 1000, werte_alias, linefmt="b-", markerfmt="bo", basefmt=" ", label="Abtastwerte")
    # Interpolierte "wahrgenommene" Kurve durch die Abtastwerte
    t_interp = np.linspace(0, dauer_lang, 500)
    alias_kurve = np.sin(2 * np.pi * alias_frequenz * t_interp + np.pi)
    ax2.plot(t_interp * 1000, alias_kurve, "r--", label=f"Wahrgenommener Alias (~{alias_frequenz:.0f} Hz)")
    ax2.set_xlabel("Zeit (ms)")
    ax2.legend(fontsize=8)
    ax2.set_title(f"Aliasing: 440 Hz abgetastet bei nur {sr_alias} Hz")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel02_aliasing.png"), dpi=120)

    # --- Quantisierung bei verschiedenen Bittiefen ---
    sr_fein = 44100
    _, sauber = abtasten(frequenz, sr_fein, dauer)

    fig3, achsen3 = plt.subplots(1, 3, figsize=(11, 3.2))
    for ax, bits in zip(achsen3, [8, 4, 2]):
        quant = quantisieren(sauber, bits)
        fehler = quantisierungsfehler(sauber, quant)
        snr = signal_rausch_verhaeltnis(sauber, fehler)
        t_ms = np.arange(len(sauber)) / sr_fein * 1000
        ax.plot(t_ms, sauber, "gray", alpha=0.4, label="Original")
        ax.plot(t_ms, quant, "b-", label="Quantisiert")
        ax.set_title(f"{bits} Bit ({2**bits} Stufen)\nSNR = {snr:.1f} dB", fontsize=9)
        ax.set_xlabel("Zeit (ms)")
    achsen3[0].legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel02_quantisierung.png"), dpi=120)

    for bits in [16, 8, 4, 2]:
        quant = quantisieren(sauber, bits)
        fehler = quantisierungsfehler(sauber, quant)
        snr = signal_rausch_verhaeltnis(sauber, fehler)
        print(f"{bits:2d} Bit ({2**bits:5d} Stufen): SNR = {snr:6.2f} dB")

    # --- Binaer-Encoding an einem kurzen Ausschnitt ---
    kurzer_ausschnitt = sauber[:8]
    bits_demo = 4
    stufen = 2 ** bits_demo
    indizes = np.round((kurzer_ausschnitt + 1) / 2 * (stufen - 1))
    codewoerter = binaer_kodieren(indizes, bits_demo)
    print(f"\nErste 8 Samples als {bits_demo}-Bit-Codewoerter:")
    for wert, code in zip(kurzer_ausschnitt, codewoerter):
        print(f"  {wert:+.3f} -> {code}")

    print("\nKapitel 2 Demo abgeschlossen, Grafiken gespeichert.")
