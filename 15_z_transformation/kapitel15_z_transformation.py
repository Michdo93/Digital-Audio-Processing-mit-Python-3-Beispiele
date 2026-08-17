"""
Kapitel 15 - Die Z-Transformation
=======================================
Berechnet die Z-Transformation einfacher Folgen direkt aus ihrer
Definition, zeigt den Zusammenhang zur DFT (Auswertung auf dem
Einheitskreis), und stellt Pole/Nullstellen eines einfachen
rueckgekoppelten Systems dar - Grundlage fuer die
Stabilitaetsbetrachtung in Kapitel 18.
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt


def z_transformation_auswerten(folge: np.ndarray, z_werte: np.ndarray) -> np.ndarray:
    """Wertet die Z-Transformation einer ENDLICHEN Folge direkt aus
    ihrer Definition an gegebenen komplexen z-Werten aus:
        X(z) = sum_n x[n] * z^(-n)
    Fuer unendliche Folgen (z.B. a^n * u[n]) muesste man stattdessen
    die geschlossene Formel verwenden - hier arbeiten wir bewusst mit
    endlichen, direkt berechenbaren Folgen."""
    ergebnis = np.zeros_like(z_werte, dtype=complex)
    for n, wert in enumerate(folge):
        ergebnis += wert * z_werte ** (-n)
    return ergebnis


def exponentialfolge(a: float, laenge: int) -> np.ndarray:
    """Die Folge x[n] = a^n fuer n = 0, 1, ..., laenge-1 (eine
    endliche Naeherung der unendlichen Folge a^n * u[n]) - das
    zeitdiskrete Gegenstueck zur e-Funktion, und die Impulsantwort
    des rueckgekoppelten Systems aus Kapitel 6."""
    n = np.arange(laenge)
    return a ** n


if __name__ == "__main__":
    # --- Die Z-Transformation auf dem Einheitskreis = die DFT ---
    laenge = 32
    folge = exponentialfolge(a=0.7, laenge=laenge)

    # Einheitskreis: z = e^(i*omega) fuer omega von 0 bis 2*pi
    omega = np.linspace(0, 2 * np.pi, 200, endpoint=False)
    z_einheitskreis = np.exp(1j * omega)
    X_z = z_transformation_auswerten(folge, z_einheitskreis)

    # Vergleich mit der direkten DFT derselben (mit Nullen aufgefuellten) Folge
    X_dft = np.fft.fft(folge, n=200)
    freqs_dft = 2 * np.pi * np.arange(200) / 200

    fig1, ax1 = plt.subplots(figsize=(7, 4))
    ax1.plot(omega, np.abs(X_z), label="Z-Transformation auf dem Einheitskreis")
    ax1.plot(freqs_dft, np.abs(X_dft), "--", label="DFT derselben Folge (200-Punkt)")
    ax1.set_xlabel("Winkel ω (rad)")
    ax1.set_ylabel("Amplitude |X|")
    ax1.set_title("Z-Transformation auf dem Einheitskreis = DFT")
    ax1.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel15_einheitskreis_dft.png"), dpi=120)

    max_abweichung = np.max(np.abs(np.abs(X_z) - np.abs(X_dft)))
    print(f"Max. Abweichung zwischen Z-Transformation (Einheitskreis) und DFT: {max_abweichung:.2e}")

    # --- Pole und Nullstellen des rueckgekoppelten Systems aus Kapitel 6 ---
    # y[n] = x[n] + a*y[n-1]  <=>  H(z) = 1 / (1 - a*z^-1) = z / (z - a)
    # Das System hat eine einzige Polstelle bei z = a.
    fig2, achsen2 = plt.subplots(1, 2, figsize=(9, 4.5))
    theta = np.linspace(0, 2 * np.pi, 200)
    einheitskreis_x, einheitskreis_y = np.cos(theta), np.sin(theta)

    for ax, a, titel in zip(achsen2, [0.5, 1.5], ["Stabil (a=0.5)", "Instabil (a=1.5)"]):
        ax.plot(einheitskreis_x, einheitskreis_y, "gray", linestyle="--", label="Einheitskreis")
        ax.scatter([a], [0], marker="x", color="red", s=100, label=f"Polstelle bei z={a}")
        ax.scatter([0], [0], marker="o", facecolors="none", edgecolors="blue", s=100, label="Nullstelle bei z=0")
        ax.set_xlim(-2, 2)
        ax.set_ylim(-2, 2)
        ax.set_aspect("equal")
        ax.axhline(0, color="black", linewidth=0.5)
        ax.axvline(0, color="black", linewidth=0.5)
        ax.set_title(titel)
        ax.legend(fontsize=7, loc="upper right")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel15_pole_nullstellen.png"), dpi=120)

    print("\nStabiles System (a=0.5): Polstelle liegt INNERHALB des Einheitskreises")
    print("Instabiles System (a=1.5): Polstelle liegt AUSSERHALB des Einheitskreises")

    print("\nKapitel 15 Demo abgeschlossen, Grafiken gespeichert.")
